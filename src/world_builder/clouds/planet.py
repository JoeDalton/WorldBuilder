"""
A planet's clouds as one part: the low clouds and the cirrus above them,
one raymarch.

:class:`PlanetClouds` is what a game (or :class:`world_builder.world.World`)
builds for a planet. It owns the **volume**: the low clouds by genus
(:class:`genera.GeneraSpec`), raymarched (:class:`march.CloudMarch`; it
needs the depth camera, :meth:`PlanetClouds.use_depth_camera`), with a deck
sphere for the sea's reflection, and the high genera in the march's high
layer, the weather's cirrus among them with
:attr:`genera.GeneraSpec.cirrus_weather` (:func:`weather.cirrus_cover_map`;
clouds.md, "The high layer").

The layers follow the planet's weather (the same cyclones carry the cumulus
and bend the cirrus), the sun, the settings and the camera. They have rules
of their own (:func:`check_layers`): the high layer's slab must lie above
the volume's slabs (all the genera's) and inside the air; the genera must
fit the march (how many, and their bands of sky).

Design notes: docs/source/clouds.md and docs/source/atmosphere.md, "Planet
clouds".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import NodePath

from world_builder.atmosphere import Atmospheres
from world_builder.clouds.cloud import PRESETS, CloudSettings
from world_builder.clouds.genera import GeneraSpec, genus_specs
from world_builder.clouds.lightning import LightningScheduler, in_reach, storm_sites
from world_builder.clouds.march import MAX_SKY_BANDS, CloudMarch, sky_bands
from world_builder.clouds.motion import (
    CloudWind,
    Winds,
    motion_at,
    weather_swirls,
    weather_winds,
    wind_frame,
)
from world_builder.clouds.noise import MAX_GENERA, DensityField
from world_builder.clouds.tiers import deck_fade
from world_builder.clouds.weather import WeatherSpec
from world_builder.lightning_light import (
    BoltLight,
    clear_lightning_light,
    set_lightning_light,
)
from world_builder.ocean.lava_light import LavaLight
from world_builder.plasma import BoltShape, PlasmaBolts
from world_builder.utils.chart import TangentFrame

if TYPE_CHECKING:
    from world_builder.clouds.light_volume import CloudLightVolumes
    from world_builder.clouds.shadow_map import CloudShadowMaps
    from world_builder.depth import ReversedDepthCamera
    from world_builder.terrain.workers import ChunkExecutor

# The clouds' clock runs this many times the game's: their drift with the
# wind, their boiling and their morphing (not the lightning, in real time)
CLOUD_TIME_SCALE = 4.0

#: Frames a tier's cross-fade takes at least, between the march alone and the
#: decks alone (:meth:`PlanetClouds.set_tier`): a teleport's or a handover's
#: fade, the march's history filling meanwhile.
TIER_FADE_FRAMES = 24


def layer_slabs(
    genera: GeneraSpec, altitude: float | None
) -> list[tuple[float, float]]:
    """The volume's slabs, as the march builds them: one per genus
    (:func:`genera.genus_specs`).

    :param genera: the genera (:mod:`genera`)
    :param altitude: the convective genus's base, metres; None = its preset's
    :returns: each slab's (base, thickness) above sea level, metres
    """
    slabs = []
    for _, kind, base, thickness, _ in genus_specs(genera, altitude):
        preset = PRESETS[kind].field.slab
        slabs.append(
            (
                float(preset[0] if base is None else base),
                float(preset[1] if thickness is None else thickness),
            )
        )
    return slabs


def check_layers(
    genera: GeneraSpec, altitude: float | None, air_top: float | None = None
) -> None:
    """Refuse layers the march or the air cannot hold: no more than
    :data:`noise.MAX_GENERA` genera, their slabs in no more than
    :data:`march.MAX_SKY_BANDS` bands of sky (:func:`march.sky_bands`; the
    genera's slabs may overlap: the march takes them as one); the high
    layer's slab (:attr:`genera.GeneraSpec.high_slab_m`), where it has a
    genus or the weather's cirrus, must clear the union of the slabs, its
    top stay under the air's.

    :param genera: the genera (:mod:`genera`)
    :param altitude: the convective genus's base, metres; None = its preset's
    :param air_top: the air's top above sea level, metres; None = unchecked
    :raises ValueError: for layers that do not fit
    """
    if len(genera.genera) > MAX_GENERA:
        raise ValueError(
            f"{len(genera.genera)} genera: the march takes at most {MAX_GENERA}"
        )
    slabs = layer_slabs(genera, altitude)
    try:
        bands = sky_bands(slabs)
    except ValueError:
        raise ValueError(
            f"the genera's slabs make more than {MAX_SKY_BANDS} bands of sky "
            f"(slabs {slabs}): merge or overlap some"
        ) from None
    top = bands[-1][0] + bands[-1][1]
    if genera.high:
        # The high layer: a band of its own above the union (its crossings
        # come before and after the bands'), inside the air
        base, thickness = genera.high_slab_m
        if base <= top:
            raise ValueError(
                f"the high layer's base ({base:g} m) must be above the "
                f"clouds' top ({top:g} m)"
            )
        if air_top is not None and base + thickness >= air_top:
            raise ValueError(
                f"the high layer's top ({base + thickness:g} m) must be inside "
                f"the air ({air_top:g} m)"
            )


class PlanetClouds:
    """One planet's clouds: the low clouds' volume by genus and the high
    genera above them (see the module).

    Usage::

        genera = GeneraSpec(weather, cirrus_weather=True)
        clouds = PlanetClouds(render, planet_radius, executor, genera,
                              atmospheres=atmospheres, atmosphere=0)
        clouds.set_sun(sun_direction)
        # every frame, camera in the world frame (float64):
        clouds.update(camera_world)

    :ivar root: the node the volume hangs under (:meth:`set_visible` hides
        the clouds: a march draws in passes of its own)
    :ivar volume: the low clouds and the cirrus (:class:`march.CloudMarch`)
    :ivar weather: the weather they follow
    :ivar radius: the planet's sea-level radius, metres
    :ivar position: its centre, world frame
    """

    #: The settings it takes (``WorldSettings.apply``, ``settings_for``).
    SETTINGS_TYPE: ClassVar = CloudSettings

    def __init__(
        self,
        parent: NodePath,
        radius: float,
        executor: ChunkExecutor,
        genera: GeneraSpec,
        position: ArrayLike = (0.0, 0.0, 0.0),
        atmospheres: Atmospheres | None = None,
        atmosphere: int | None = None,
        altitude_m: float | None = None,
        seed: int = 7,
        settings: CloudSettings | None = None,
        sun_brightness: float = 2.8,
        sky_strength: float = 0.35,
        sky_occlusion: float = 0.55,
        cloud_albedo: tuple[float, float, float] = (1.0, 1.0, 1.0),
        exposure: float = 0.9,
        wind: CloudWind | None = CloudWind(),
        clock: Callable[[], float] | None = None,
    ):
        """
        :param parent: usually ``render``
        :param radius: the planet's sea-level radius, metres
        :param executor: the world's :class:`terrain.workers.ChunkExecutor`
        :param genera: the low clouds by genus (:mod:`genera`), their weather
            and the high genera: the march marches every genus as one
        :param position: the planet centre in the world frame (float64)
        :param atmospheres: the world's atmospheres (the clouds are seen
            through them)
        :param atmosphere: the planet's own atmosphere index (reddens the
            clouds' sunlight, and its top bounds the high layer); None = none
        :param altitude_m: the convective genus's base above sea level,
            metres; None keeps its preset's
        :param seed: the volume's noise seed (field and placement)
        :param settings: what the clouds cost (:class:`cloud.CloudSettings`;
            :meth:`set_settings` changes it); None = HIGH
        :param sun_brightness: direct-term gain
        :param sky_strength: ambient sky weight (live:
            :meth:`set_sky_light`)
        :param sky_occlusion: the volume's share of sky light reaching its
            slab's underside
        :param cloud_albedo: the clouds' colour, linear (every light they
            send back times it)
        :param exposure: radiance scale before the sky's tonemap
        :param wind: how the clouds move with the time (:mod:`motion`: the
            winds, the morph, the boiling); None = they do not (without a
            *clock* they stand at time 0 either way)
        :param clock: the game time, seconds (``load_world``'s *clock*: a
            pure function of it); None = time 0
        :raises ValueError: a high layer not above the volume or not inside
            the air, too many genera or bands of sky (:func:`check_layers`)
        """
        air_top = None
        if atmospheres is not None and atmosphere is not None:
            air_top = atmospheres.params(atmosphere).height_m
        check_layers(genera, altitude_m, air_top)
        settings = settings or CloudSettings()
        self.genera = genera
        self.weather: WeatherSpec = genera.weather
        self.radius = float(radius)
        self.position = np.asarray(position, dtype=np.float64)
        self._settings = settings
        self.root = parent.attach_new_node("planet_clouds")
        # What the volume is built from.
        self._volume_args = dict(
            radius=radius,
            executor=executor,
            genera=genera,
            position=position,
            atmospheres=atmospheres,
            atmosphere=atmosphere,
            altitude=altitude_m,
            seed=seed,
            sun_brightness=sun_brightness,
            sky_strength=sky_strength,
            sky_occlusion=sky_occlusion,
            cloud_albedo=tuple(cloud_albedo),
            exposure=exposure,
        )
        self._camera: tuple[Any, ReversedDepthCamera] | None = None
        # The motion (update): its winds, their reference frame
        # (where they blow as given), the game clock.
        self._reference = tuple(genera.focus_deg)
        self._clock = clock
        self._wind: CloudWind | None = None
        #: The winds the clouds move with: the weather's own at the
        #: reference (:func:`motion.weather_winds`); None: they stand
        self.winds: Winds | None = None
        self._wind_frame: TangentFrame | None = None
        self._resolve_wind(wind)
        # The live state a new volume is given (set_sun, set_sky_light,
        # set_debug).
        self._sun: tuple = ((0.0, 0.0, 1.0), None, None)
        self._sky_light: float | None = None
        self._debug = 0
        # The light resources' binders (bind_maps), again for a new volume.
        self._map_binders: list[Callable[[NodePath], None]] = []
        # The ground shadow pass's readers (the terrain) and its card's binders
        self._ground_nodes: list[NodePath] = []
        self._ground_binders: list[Callable[[NodePath], None]] = []
        # The nodes the clouds shade (bind_shadow_inputs), again for a new
        # volume.
        self._shadow_nodes: list[NodePath] = []
        # The tier (set_tier): None until set (the march alone, unmanaged),
        # the light volume and shadow maps adopted from their owner (adopt)
        # and their sizes (set_shadow_sizes), what is left to free.
        self._tier: str | None = None
        self._light: CloudLightVolumes | None = None
        self._maps: CloudShadowMaps | None = None
        self._light_tile: int | None = None
        self._map_size: int | None = None
        self._to_free: list[Callable[[], None]] = []
        # What going near makes again, a thing a frame before the warm-up
        # (set_tier): each its own frame, its GL buffers made in its draw
        self._to_make: list[Callable[[], None]] = []
        self._warm = False
        # Near and shown once (ready): a rebake of the light volume or the
        # maps (set_shadow_sizes) neither fades it out nor makes it warming
        self._shown = False
        self.volume = self._make_volume(settings)
        # Lightning (clouds.lightning): the storms' scheduler, made with the
        # genera; its bolts (plasma.PlasmaBolts) once there is a view.
        self.lightning: LightningScheduler | None = None
        self.bolts: PlasmaBolts | None = None
        self._bolt_shape = BoltShape()
        self._struck: set[tuple[int, int, int]] = set()
        self._still_motion = None  # the clouds at time 0 (lightning's carry)
        self.lightning_on = bool(settings.lightning)
        self._lit_scene = False  # this planet's lightning lights the scene
        base, thickness = self.volume.genus_slab(0)
        sites = storm_sites(genera, base, base + thickness)
        if sites:
            self.lightning = LightningScheduler(sites, self.radius)

    def _make_volume(self, settings: CloudSettings) -> CloudMarch:
        volume = CloudMarch(self.root, settings=settings, **self._volume_args)
        if self._camera is not None:
            volume.attach(*self._camera)
        return volume

    # ── tiers ─────────────────────────────────────────────────────────────────

    def adopt(
        self,
        light: CloudLightVolumes | None,
        maps: CloudShadowMaps | None,
    ) -> None:
        """The light volume and shadow maps these clouds free while far and
        make again near (:meth:`set_tier`); their owner (``World``'s body)
        keeps them. Their sizes now are the ones kept until
        :meth:`set_shadow_sizes`.

        :param light: the clouds' light volume; None = none
        :param maps: the clouds' shadow maps; None = none
        """
        self._light, self._maps = light, maps
        if self._light_tile is None and light is not None:
            self._light_tile = light.tile
        if self._map_size is None and maps is not None:
            self._map_size = maps.size

    def set_shadow_sizes(self, light_tile: int, map_size: int) -> None:
        """The adopted light volume's slice size and shadow maps' size
        (``ShadowSettings.cloud_light_size``, ``cloud_map_size``): applied
        now while near, kept for the next time near while far."""
        self._light_tile, self._map_size = int(light_tile), int(map_size)
        if self.tier == "near":
            self._make_shadows()

    def _make_shadows(self) -> None:
        self._to_make = []
        self._make_light()
        self._make_maps()

    def _make_light(self) -> None:
        if self._light is not None and self._light_tile is not None:
            self._light.set_tile(self._light_tile)

    def _make_maps(self) -> None:
        if self._maps is not None and self._map_size is not None:
            self._maps.set_size(self._map_size)

    @property
    def tier(self) -> str:
        """``"near"``: the march, its light volume and shadow maps;
        ``"far"``: the decks alone, those freed (:meth:`set_tier`; near until
        set)."""
        return "far" if self._tier == "far" else "near"

    @property
    def ready(self) -> bool:
        """Near, the march built and set up, the light volume and the maps
        whole: the march may draw (until then a body coming near draws its
        decks; ``World.loading``)."""
        if self.tier != "near" or self._to_make or not self.volume.built:
            return False
        if self.volume.weather is None:
            return False
        light, maps = self._light, self._maps
        if (
            light is not None
            and light.tile
            and (light.volume is None or light.volume.front is None)
        ):
            return False
        if (
            maps is not None
            and maps.size
            and (maps.pair is None or any(m.drawn is None for m in maps.pair))
        ):
            return False
        return True

    @property
    def warming(self) -> bool:
        """Set near (:meth:`set_tier`) but not yet shown: the decks drawn
        while the march, its light volume and maps are made (``World.loading``).
        Latched: once :attr:`ready` while near, a rebake (new shadow sizes)
        does not make it warming again; False unmanaged."""
        return self._tier == "near" and not self._shown

    @property
    def deck_fade(self) -> float:
        """The decks' share of the view's clouds now
        (:meth:`march.CloudMarch.set_deck_fade`)."""
        return self.volume.deck_fade

    def footprint(self, camera_world: ArrayLike) -> float:
        """The clouds' footprint at their slab's nearest point
        (:meth:`march.CloudMarch.footprint`): what the tiers are chosen by."""
        return self.volume.footprint(camera_world)

    def set_tier(self, near: bool) -> None:
        """Near or far (see the module; ``World`` chooses, a body near at
        most, with :class:`tiers.TierChooser`), carried out by :meth:`update`:

        - far: the decks fade in (:data:`TIER_FADE_FRAMES`), then a thing a
          frame is freed: the march's passes, the light volume, the shadow
          maps;
        - near: the maps, then the light volume made again at their sizes
          (:meth:`set_shadow_sizes`), a frame each, then the passes built
          over frames (:meth:`march.CloudMarch.warm`): no frame does two
          of these (a handover's frame spike); the decks alone until
          :attr:`ready`, then the fade the footprint gives
          (:func:`tiers.deck_fade`).
        """
        tier = "near" if near else "far"
        if tier == self._tier:
            return
        self._tier = tier
        self._warm = False
        self._shown = False
        if near:
            self._to_free = []
            self._to_make = [self._make_maps, self._make_light]
        else:
            self._to_make = []
            self._to_free = [self.volume.detach]
            if self._light is not None:
                self._to_free.append(lambda: self._light.set_tile(0))
            if self._maps is not None:
                self._to_free.append(lambda: self._maps.set_size(0))

    def _step_tier(self, camera_world: ArrayLike) -> None:
        """Per frame: the fade toward the tier's, the warm-up or the
        freeing (:meth:`set_tier`)."""
        if self._tier is None:
            return  # unmanaged: the march alone, as set
        volume = self.volume
        if self._tier == "near":
            if self._to_make:
                self._to_make.pop(0)()
            elif not self._warm:
                self._warm = volume.warm()
            if not self._shown and self.ready:
                self._shown = True
            if self._shown:
                settings = self._settings
                target = deck_fade(
                    self.footprint(camera_world),
                    settings.deck_fade_start,
                    settings.deck_fade_end,
                )
            else:
                target = 1.0
        else:
            target = 1.0
        fade = volume.deck_fade
        drawing = any(layer.active for layer in volume._layers)
        if target > fade and not drawing:
            fade = target  # nothing of the march to fade out
        else:
            step = 1.0 / TIER_FADE_FRAMES
            fade = min(max(target, fade - step), fade + step)
        if fade != volume.deck_fade:
            volume.set_deck_fade(fade)
        if self._tier == "far" and fade >= 1.0 and self._to_free:
            self._to_free.pop(0)()

    # ── settings ──────────────────────────────────────────────────────────────

    @property
    def settings(self) -> CloudSettings:
        """What the clouds cost (:meth:`set_settings`)."""
        return self._settings

    def set_settings(self, settings: CloudSettings) -> None:
        """Change what the clouds cost (see
        :meth:`march.CloudMarch.set_settings`).

        :param settings: the new settings
        """
        old = self._settings
        self._settings = settings
        self.set_lightning(settings.lightning)
        # Lightning alone is the clouds' own to switch: the march repacks
        # on any change it is given.
        if set(old.changes(settings)) - {"lightning", "lightning_light"}:
            self.volume.set_settings(settings)

    def bind_maps(self, bind: Callable[[NodePath], None]) -> None:
        """Have a raymarched volume read a body's cloud shadow maps for its own
        light (:meth:`march.CloudMarch.bind_maps`).

        :param bind: sets the maps' inputs on a node
            (:meth:`shadow_map.CloudShadowMaps.bind`)
        """
        self._map_binders.append(bind)
        self.volume.bind_maps(bind)

    def bind_ground_shadow(
        self, node: NodePath, binders: list[Callable[[NodePath], None]]
    ) -> None:
        """Let a node's shaders (the planet's terrain: terrain_frag.glsl's
        ``uGroundShadow``) read the clouds' shadow on the view's scene from a
        raymarch's pass (:meth:`march.CloudMarch.bind_ground_shadow`) instead of
        shading it per pixel.

        :param node: the node that reads it
        :param binders: set the pass's own inputs beyond the clouds' (the
            world's ``Shadows.bind``: the shadow's steps)
        """
        self._ground_nodes.append(node)
        self._ground_binders.extend(binders)
        self._bind_ground()

    def _bind_ground(self) -> None:
        self._ground_nodes = [n for n in self._ground_nodes if not n.is_empty()]
        for node in self._ground_nodes:
            self.volume.bind_ground_shadow(node, self._ground_binders)

    def shadow_caster(self) -> Any:
        """The caster of the clouds' shadow, all their genera's together
        (:meth:`march.CloudMarch.shadow_caster`)."""
        return self.volume.shadow_caster()

    def bind_shadow_inputs(self, node: NodePath) -> None:
        """Let the shaders on a node (the planet's terrain, the light
        resources' bakes) darken the sun under the clouds: all their genera's
        shadow (:meth:`march.CloudMarch.bind_shadow_inputs`).

        :param node: the node whose shaders include cloud_field.glsl's
            ``planetCloudShadow``
        """
        self._shadow_nodes = [n for n in self._shadow_nodes if not n.is_empty()]
        self._shadow_nodes.append(node)
        self._shade([node])

    def _shade(self, nodes: list[NodePath]) -> None:
        for node in nodes:
            self.volume.bind_shadow_inputs(node)

    @property
    def top_radius(self) -> float:
        """How far from the planet's centre the clouds reach, metres: the
        highest layer's top (the high layer's, when it draws). What a ray
        meets past where it enters this sphere is behind them (a ring's
        haze, :meth:`asteroids.haze.FieldHaze.set_clouds_top`)."""
        band = self.volume.sky_bands[-1]  # the genera's union's top
        tops = [self.radius + band[0] + band[1]]
        if self.volume.high_slab is not None:  # the high layer's, drawn
            tops.append(self.radius + sum(self.volume.high_slab))
        return max(tops)

    @property
    def high_slab(self) -> tuple[float, float] | None:
        """The high layer's slab while it draws (the cirrus's;
        :attr:`march.CloudMarch.high_slab`), (base, thickness) above sea
        level, metres; None = no high layer."""
        return self.volume.high_slab

    @property
    def shadow_layer(self) -> int:
        """The volume's layer its shadow is marched in
        (:attr:`march.CloudMarch.shadow_layer`); -1 = none (not ready)."""
        return self.volume.shadow_layer

    @property
    def shadow_field(self) -> DensityField:
        """The field the volume's shadow is marched in."""
        return self.volume.shadow_field

    def sun_visibility(
        self, points_world: ArrayLike, sun_direction: ArrayLike, max_steps: int
    ) -> np.ndarray:
        """The share of the sun the clouds leave points under them (or in
        them), as their shaders draw it on the ground: all the genera's
        (:func:`field_setup.sun_visibility`).

        :param points_world: (..., 3) world frame, metres
        :param sun_direction: toward the sun, world frame (any length)
        :param max_steps: the most samples a chord takes
            (``ShadowSettings.cloud_shadow_steps``; 0 = none)
        :returns: (...) in [0, 1]
        """
        return self.volume.sun_visibility(points_world, sun_direction, max_steps)

    # ── live ──────────────────────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        """``pending``: the volume's set-up still to come."""
        return dict(self.volume.stats)

    def set_sun(
        self,
        direction: ArrayLike,
        sun_colour: ArrayLike | None = None,
        sky_colour: ArrayLike | None = None,
    ) -> None:
        """Move the sun and/or restate its colours (uniform writes only).

        :param direction: toward the sun, world frame (need not be unit)
        :param sun_colour: RGB of direct sunlight, or None to keep
        :param sky_colour: RGB of the ambient sky light, or None to keep
        """
        self._sun = (
            direction,
            sun_colour if sun_colour is not None else self._sun[1],
            sky_colour if sky_colour is not None else self._sun[2],
        )
        self.volume.set_sun(direction, sun_colour=sun_colour, sky_colour=sky_colour)

    def set_exposure(self, exposure: float) -> None:
        """The clouds' pre-tonemap exposure (:class:`AutoExposureLook`'s factor
        times the look's own), kept for a new volume."""
        self._volume_args["exposure"] = float(exposure)
        self.volume.set_exposure(exposure)
        if self.bolts is not None:
            self.bolts.set_exposure(exposure)

    def set_lava_light(self, light: LavaLight | None) -> None:
        """Light the clouds' undersides by the planet's lava
        (:class:`ocean.lava_light.LavaLight`; None: none), kept for a new
        volume."""
        self._volume_args["lava_light"] = light
        self.volume.set_lava_light(light)

    def set_sky_light(self, strength: float) -> None:
        """The sky's (ambient) light on the clouds, as ``sky_strength``."""
        self._sky_light = strength
        self.volume.set_sky_light(strength)

    def set_pixel_angle(self, radians: float, volume_scale: float = 1.0) -> None:
        """The angle one pixel of the view spans (vertical fov / its height):
        how far the volume draws its own detail before averaging it.

        :param radians: the angle per pixel of the view
        :param volume_scale: the volume's pixels over the view's
        """
        self.volume.set_pixel_angle(radians * volume_scale)
        if self.bolts is not None:
            self.bolts.set_pixel_angle(radians)

    def set_debug(self, flags: int) -> None:
        """Profiling switches (cloud_field.glsl's ``uCloudDebug`` bits).

        :param flags: the bits, 0 = normal
        """
        self._debug = flags
        self.volume.set_debug(flags)

    @property
    def genus_names(self) -> list[str]:
        """The low clouds' genera, by index (:attr:`march.CloudMarch.genus_names`)."""
        return self.volume.genus_names

    def set_draw_order(self, order: int) -> None:
        """Where these clouds are composited among the other planets' and
        the fields' haze (:meth:`march.CloudMarch.set_composite_order`):
        farther first."""
        self.volume.set_composite_order(order)

    def set_genus_visible(self, genus: int | str, visible: bool) -> None:
        """Draw a genus of the low clouds, or a high genus (``"cirrus"``),
        or not, live (:meth:`march.CloudMarch.set_genus_visible`)."""
        self.volume.set_genus_visible(genus, visible)

    def genus_visible(self, genus: int | str) -> bool:
        """:returns: whether a genus is drawn"""
        return self.volume.genus_visible(genus)

    def set_visible(self, visible: bool) -> None:
        """Show or hide the clouds (a march's passes included)."""
        if visible:
            self.root.show()
        else:
            self.root.hide()
        self.volume.set_visible(visible)
        if self.bolts is not None:
            if visible:
                self.bolts.root.show()
            else:
                self.bolts.root.hide()

    def use_depth_camera(self, app: Any, depth: ReversedDepthCamera) -> None:
        """The game's depth camera, which a raymarched volume draws its
        passes with (:meth:`march.CloudMarch.attach`).

        :param app: the ShowBase
        :param depth: the reversed camera
        """
        self._camera = (app, depth)
        # A far body's passes wait for it to come near (warm)
        self.volume.attach(app, depth, build=self.tier == "near")
        if self.lightning is not None:
            if self.bolts is None:
                self.bolts = PlasmaBolts(app.render, name="lightning")
                self.bolts.set_exposure(self._volume_args.get("exposure", 0.9))
            self.bolts.set_depth_mode(depth.mode)

    def update(
        self, camera_world: ArrayLike, camera_render: ArrayLike = (0.0, 0.0, 0.0)
    ) -> None:
        """Per frame: the clouds moved to the clock's time (times
        :data:`CLOUD_TIME_SCALE`), then drawn.

        :param camera_world: camera in the world frame, metres (float64)
        :param camera_render: camera in the render frame (the origin when
            the scene is drawn camera-relative)
        """
        time_s = float(self._clock()) if self._clock is not None else 0.0
        if self._wind is not None:
            self.set_time(CLOUD_TIME_SCALE * time_s)
        self._update_lightning(time_s, camera_world, camera_render)
        self.volume.update(camera_world, camera_render)
        self._step_tier(camera_world)

    def set_lightning(self, on: bool) -> None:
        """Lightning in the storms on or off (none without storms)."""
        self.lightning_on = bool(on)
        if not on:
            self._quiet_lightning()

    def _quiet_lightning(self) -> None:
        """No flash in the clouds, no bolt, no light on the scene."""
        self.volume.set_flashes([])
        if self._lit_scene:
            clear_lightning_light()
            self._lit_scene = False
        if self.bolts is not None:
            self.bolts.clear()
        self._struck.clear()

    def _light_scene(self, time_s, camera, lit, flashes) -> None:
        """The lit bolts as line lights on the scene, the flashes as its sky
        light brightened (lightning_light.glsl), with
        ``CloudSettings.lightning_light``."""
        if not self._settings.lightning_light:
            if self._lit_scene:
                clear_lightning_light()
                self._lit_scene = False
            return
        rates = self.lightning.rates
        colour = np.asarray(rates.colour)
        bolts = []
        for strike in lit:
            _, _, brightness = self.lightning.timeline.at(time_s - strike.start_s)
            if brightness <= 0.0:
                continue
            a, b = strike.top - camera, strike.bottom - camera
            ab = b - a
            t = np.clip(-(a @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            bolts.append(
                (
                    float(np.linalg.norm(a + ab * t)),
                    BoltLight(a, b, rates.bolt_light * brightness * colour),
                )
            )
        bolts.sort(key=lambda pair: pair[0])
        ambient = np.zeros(3)
        for flash in flashes:
            d2 = float(np.sum((flash.position - camera) ** 2))
            reach2 = rates.flash_ambient_reach_m**2
            ambient += (
                rates.flash_ambient * np.asarray(flash.light) * reach2 / (reach2 + d2)
            )
        set_lightning_light([light for _, light in bolts], ambient)
        self._lit_scene = True

    def _carry(self):
        """:returns: a point at time 0 to where the wind has carried the
        clouds now, None while they stand"""
        motion = self.volume.motion
        if self._wind is None or motion is None:
            return None
        if self._still_motion is None or self._still_motion.wind is not self.winds:
            self._still_motion = motion_at(
                self.winds, 0.0, self._wind_frame, self.radius
            )
        still = self._still_motion
        return lambda point: motion.carried(still, point)

    def _update_lightning(
        self, time_s: float, camera_world: ArrayLike, camera_render: ArrayLike
    ) -> None:
        """Per frame: the storms' flashes in the clouds, their new bolts
        struck, the lit ones animated."""
        if self.lightning is None or not self.lightning_on:
            return
        if self._tier == "far":
            # Its decks: no flash pass to light them, and in lightning's
            # reach (LIGHTNING_REACH_M) at a low resolution, bolts without
            # their cloud's glow.
            self._quiet_lightning()
            return
        camera = np.asarray(camera_world, dtype=np.float64) - self.volume.position
        carry = self._carry()
        flashes = self.lightning.flashes(time_s, camera, carry)
        self.volume.set_flashes([(f.position, f.size, f.light) for f in flashes])
        lit = self.lightning.strikes(time_s)
        if carry is not None:  # where the wind has taken their clouds
            lit = [replace(s, top=carry(s.top), bottom=carry(s.bottom)) for s in lit]
        lit = [s for s in lit if in_reach(s.top, camera)]  # far storms unseen
        self._light_scene(time_s, camera, lit, flashes)
        if self.bolts is None:
            return
        for strike in lit:
            if strike.key in self._struck:
                continue
            self._struck.add(strike.key)
            self.bolts.strike(
                strike.branches(self._bolt_shape),
                strike.start_s,
                anchor=strike.top,
                timeline=self.lightning.timeline,
            )
        self._struck &= {strike.key for strike in lit}
        origin = np.asarray(camera_render, dtype=np.float64) - camera
        self.bolts.update(time_s, origin)

    @property
    def wind(self) -> CloudWind | None:
        """How the clouds move (the ``wind`` they were made with), None: they
        do not."""
        return self._wind

    def _resolve_wind(self, wind: CloudWind | None) -> None:
        self._wind = wind
        if wind is None:
            self.winds = self._wind_frame = None
            self._swirls = ()
            return
        self._wind_frame = wind_frame(self._reference)
        self.winds = weather_winds(wind, self.weather, self._wind_frame)
        # The clouds turning round the cyclones' eyes (motion.weather_swirls)
        self._swirls = weather_swirls(self.weather)

    def set_time(self, time_s: float) -> None:
        """The clouds as they are at game time *time_s* (:mod:`motion`; done
        by :meth:`update` from the clock)."""
        if self._wind is None:
            return
        motion = self.volume.motion
        if motion is not None and motion.time_s == time_s and motion.wind is self.winds:
            self.volume.set_motion(motion)  # the same: nothing moved this frame
            return
        self.volume.set_motion(
            motion_at(self.winds, time_s, self._wind_frame, self.radius, self._swirls)
        )

    @property
    def motion(self):
        """The clouds' motion now (:mod:`motion`), None until set."""
        return self.volume.motion

    def motion_snapshot(self) -> tuple:
        """:meth:`march.CloudMarch.motion_snapshot`."""
        return self.volume.motion_snapshot()

    def cover_inputs(self):
        """The clouds composited this frame, for a game's translucent
        surfaces (:meth:`march.CloudMarch.cover_inputs`); None while none are."""
        return self.volume.cover_inputs()

    def remove(self) -> None:
        """Take the clouds off the scene and drop the volume's queued tiles."""
        self.volume.remove()
        if self._lit_scene:
            clear_lightning_light()
            self._lit_scene = False
        if self.bolts is not None:
            self.bolts.destroy()
            self.bolts = None
        self.root.remove_node()
