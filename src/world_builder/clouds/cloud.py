"""
cloud.py — The cloud types and what they cost (CPU only).

There is no "cloud" object: a cloud type is one density field over a slab of sky
(noise.py), and clouds are its features. The raymarch (march.py) samples that
field along each pixel's ray, so the field alone bounds each cloud and its crisp
edge is the field's edge.

Here: the per-type presets (:data:`PRESETS`) and what the clouds cost
(:class:`CloudSettings` and its presets; :func:`with_settings`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import ClassVar

from world_builder.clouds.noise import (
    DETAIL_LEVELS,
    MIE_ASYMMETRY_ICE,
    MIE_ASYMMETRY_WATER,
    CloudOptics,
    DensityField,
    delta_eddington,
    field_offset,
)
from world_builder.quality import (
    REBUILD,
    RESTART,
    QualityLevel,
    QualitySettings,
    knob,
)

#: Most distance bands of the march's detail (each a detail level of a
#: genus, plus its far level): they fit ``DETAIL_LEVELS``.
MAX_OCTAVE_BANDS = 6
assert MAX_OCTAVE_BANDS < DETAIL_LEVELS


class CloudType(Enum):
    """The preset cloud types: the keys of :data:`PRESETS`, the genera's
    fields (:data:`genera.GENUS_PRESETS`) and the high layer's ice optics."""

    STRATUS = "stratus"
    #: The high layer's ice (its optics; ``march.CloudMarch._high_inputs``)
    CIRRUS = "cirrus"
    #: Cumulus that grow with the weather's convective depth through
    #: congestus to cumulonimbus (:mod:`genera`)
    CONVECTIVE = "convective"


@dataclass(frozen=True)
class CloudSpec:
    """Everything that defines one cloud type.

    field            its :class:`DensityField` — shape; a change needs a
                     rebuild
    optics           its :class:`CloudOptics` — shading only, changeable live
    """

    field: DensityField
    optics: CloudOptics = CloudOptics()


PRESETS = {
    CloudType.CONVECTIVE: CloudSpec(
        # The cumulus field, its clouds' top rising with the depth from 1 km
        # to the cap, 8.3 km above the base: congestus at 4-6 km, the
        # cumulonimbus's anvil spreading under the cap, a smooth lens reaching
        # past the tower. A cell octave (8 km features) gathers the deep ones
        # into towers.
        field=DensityField(
            slab=(2200.0, 8300.0),
            noise_scale=(0.002, 0.002, 0.002),
            coverage=0.3,
            edge_softness=1.3,
            base_ramp=6.0,
            offset=field_offset(0),
            min_top=1000.0 / 8300.0,
            anvil=0.2,
            # Deep clouds tower: the cell octave gathers a congestus nearly
            # as it does a cumulonimbus (as the square root of the depth),
            # and the threshold stays low up the column and rises late
            # (tests/test_clouds_congestus.py: at depth 1/2 the tops stopped
            # 1.5-2 km under their local top, and what rose was scattered).
            cell_weight=1.0,
            cell_power=0.5,
            deep_exponent=10.0,
            deep_erosion=0.25,
        ),
        optics=CloudOptics(
            shadow_strength=0.3,
            forward_gain=8.0,
            forward_anisotropy=delta_eddington(MIE_ASYMMETRY_WATER),
        ),
    ),
    CloudType.STRATUS: CloudSpec(
        # Overcast: a sheet with holes, soft-edged, flat underneath. Its top
        # undulates under the slab's (a strong erosion): cut flat there, the
        # deck seen from above turns to blocks.
        field=DensityField(
            slab=(600.0, 500.0),
            density=0.05,
            noise_scale=(0.0015, 0.0015, 0.006),
            coverage=0.25,
            edge_softness=2,
            base_ramp=8.0,
            top_erosion=0.35,
            top_exponent=2.0,
            offset=field_offset(1),
        ),
        # Optically thickest: phase washed out, no silver lining to speak of.
        # Its sunward depth scaled as the cumulus's is (CONVECTIVE's 0.3,
        # their stand-in for multiple scattering): at 1 (physical, single
        # scattering) the sheets self-shadowed three times the cumulus's,
        # grey tops at noon and navy undersides.
        optics=CloudOptics(
            sun_steps=3,
            sun_step_length=90.0,
            shadow_strength=0.35,
            multiple_scattering=0.10,
            powder_length=150.0,
            max_optical_depth=1.8,
            forward_gain=2.2,
            backward_gain=1.3,
            forward_anisotropy=delta_eddington(MIE_ASYMMETRY_WATER),
        ),
    ),
    CloudType.CIRRUS: CloudSpec(
        # Anisotropy IS the fibrous look: 10 km along X, 1.6 km along Y, 130 m in Z.
        field=DensityField(
            slab=(8000.0, 400.0),
            density=0.008,
            noise_scale=(0.0004, 0.0025, 0.03),
            # A veil over most of the sky that hides almost none of it.
            coverage=0.81,
            edge_softness=0.76,
            base_ramp=3.0,
            top_erosion=0.10,
            top_exponent=2.0,
            offset=field_offset(2),
        ),
        # Thin ice cloud: near single scattering, so it keeps most of its raw
        # anisotropy and lights up strongly around the sun.
        optics=CloudOptics(
            sun_steps=2,
            sun_step_length=120.0,
            shadow_strength=0.6,
            multiple_scattering=0.45,
            powder_strength=0.25,
            powder_length=300.0,
            max_optical_depth=0.8,
            forward_gain=12.0,
            backward_gain=1.1,
            forward_anisotropy=delta_eddington(MIE_ASYMMETRY_ICE, applicability=0.15),
        ),
        # Gentler than the field's 6.25:1, or the anisotropy is double-counted.
    ),
}


# ── Quality ────────────────────────────────────────────────────────────────────


#: A planet's noise octaves per shell (the last repeats, and goes to the
#: deck), cheapest first: :attr:`CloudSettings.shell_octaves`' choices. The
#: finest octave (~125 m features for cumulus) is still ~6 px at shell 1's far
#: edge (27 km) at 1600x900, ~3 px at shell 2's (54 km), so dropping it is
#: only invisible from shell 3 on.
_OCTAVE_SCHEDULES = ((4, 3, 3, 2), (4, 4, 3, 3), (4, 4, 4, 3), (4,))


@dataclass(frozen=True)
class CloudSettings(QualitySettings):
    """What the clouds cost (:mod:`world_builder.quality`), for a planet's
    (:class:`march.CloudMarch`, a raymarch at a fraction of the view's
    resolution on the view's depth camera, its high layer the cirrus).

    :ivar march_steps: most steps of the raymarch per pixel (it stops
        sooner once the cloud is opaque). Live
    :ivar far_step_gain: how much longer the raymarch's steps grow where
        the clouds' shapes have faded to their mean (past twice the march's
        ``nearReach``, ramped in from it). Live
    :ivar far_step_start: where that growth begins, as a share of
        ``nearReach``. Live
    :ivar light_local_footprint: the view footprint (a raymarched pixel's
        share of the clouds' feature) up to which a lit sample takes the sun
        march's local steps through the field before the light volume:
        its own shape's lit and shaded faces; past it, the volume's light
        alone, kilometres coarse. 0: none. Live
    :ivar light_local_steps: how many local steps those samples take (each
        a field read toward the sun, ~54 m at HIGH's cumulus). Live
    :ivar deck_fade_start: the footprint (a view pixel's share of the clouds'
        largest feature, at the slab's nearest point) where a body's march
        starts to fade to its deck: the march's ``detail`` is 0 there. Live
    :ivar deck_fade_end: the footprint from which the deck alone draws. Live
    :ivar march_warm: the footprint below which a body is a candidate for the
        raymarch: built while its decks still draw alone, before the fade
        needs it; above :attr:`deck_fade_end` (released past 1.2 times it,
        the fade at 1 by then). Live
    :ivar march_block: the view's pixels per raymarched pixel, (across,
        up): the march traces one pixel of each block a frame, in turn
        (``march.block_order``). Live
    :ivar march_scale: sun-march steps relative to the types', over the same
        reach (:func:`scale_march`). Live
    :ivar shell_octaves: noise octaves per distance band of the march, the
        last repeating (and going to the deck). Rebuild
    :ivar octave_bands: the march's distance bands before the deck's far field,
        each twice as far as the last. Rebuild
    :ivar reflected: drawn in the ocean's reflection. Live
    :ivar light_refresh_growth: the march's light (the sun's colour through
        the air, twilight, eclipses: cloudSunAndSky) is taken anew at a cloud
        sample once the ray is this many times farther than where it was
        last taken (and at least :attr:`light_refresh_min` farther): a far
        cloud behind a near one gets its own light, not the near one's. 0:
        once a pixel, at its first cloud. Live
    :ivar light_refresh_min: the least distance between two takes, metres on
        a 600 km planet (scaled by the planet's radius). Live
    :ivar lightning: lightning in the storms (bolts and flashes:
        :mod:`clouds.lightning`). Live
    :ivar lightning_light: lightning lights the scene (the terrain, its
        trees, the models: ``lightning_light.glsl``); off under LOW. Live
    :ivar weather_nimbostratus: the weather's nimbostratus drawn (its
        stratus thickening into it, genera.GeneraSpec.weather_nimbostratus):
        off under the high preset, where a front's rain clouds cost 2-6 ms.
        Restart
    :ivar genera: the genera a world file's clouds draw (the weather decides
        where; ``climate.GENERA_CAPS``): ``"convective"`` (the convective
        clouds alone: the cumulus on the weather's cover and the towers, the
        cheapest), ``"stratiform"`` (with the stratus family), ``"all"``;
        the weather's cirrus above each. Each genus drawn costs as a full
        one wherever it is. Restart
    """

    march_steps: int = knob(
        96,
        "Raymarch steps",
        unit="steps",
        range=(8, 256),
        help="Most samples per pixel of the raymarch: its smoothness along "
        "the view (raymarch only).",
    )
    far_step_gain: float = knob(
        3.0,
        "Far step gain",
        range=(1.0, 6.0),
        help="How much longer the raymarch's steps grow where the clouds' "
        "shapes fade to their mean (past nearReach): fewer far samples, the "
        "same budget.",
    )
    far_step_start: float = knob(
        1.0,
        "Far step start",
        range=(0.1, 1.0),
        help="Where the raymarch's longer far steps begin, as a share of the "
        "distance where the clouds' shapes fade to their mean (nearReach): "
        "lower, fewer samples, the shapes there sampled coarser.",
    )
    light_local_footprint: float = knob(
        0.6,
        "Near cloud shading reach",
        range=(0.0, 1.0),
        help="How far the clouds keep their own lit and shaded sides, as a "
        "view pixel's share of a cloud (0.6: as far as their shapes go; 0: "
        "nowhere, the light volume's coarse light alone): one more field read "
        "per lit sample per step.",
    )
    light_local_steps: int = knob(
        1,
        "Near cloud shading steps",
        range=(1, 2),
        help="Steps through the cloud toward the sun before the light volume, "
        "where the clouds keep their own shading: 2, finer lit edges, one more "
        "field read per lit sample.",
    )
    deck_fade_start: float = knob(
        0.6,
        "Deck fade start",
        range=(0.3, 0.9),
        advanced=True,
        help="Where a planet's raymarched clouds start to fade into its "
        "flat decks, as a view pixel's share of a cloud (the march's shapes "
        "are flat there).",
    )
    deck_fade_end: float = knob(
        1.0,
        "Deck fade end",
        range=(0.95, 1.25),
        advanced=True,
        help="Where the fade is done and a far planet draws its decks alone.",
    )
    march_warm: float = knob(
        1.3,
        "Raymarch warm-up",
        range=(1.3, 4.0),
        advanced=True,
        help="How near a planet's clouds must be (a view pixel's share of a "
        "cloud) for the raymarch to be built for it: before the fade needs "
        "it, while its decks still draw alone. Above the fade's end; the "
        "raymarch is freed past 1.2 times it.",
    )
    march_block: tuple[int, int] = knob(
        (4, 2),
        "Raymarch resolution",
        choices={
            "Quarter": (4, 4),
            "Ninth (3 x 3)": (3, 3),
            "Eighth (4 x 2)": (4, 2),
            "Half": (2, 2),
            "Full": (1, 1),
        },
        help="The share of the view's pixels the raymarch traces each frame (it "
        "gathers the others over the frames): a quarter of the resolution per axis "
        "traces one pixel in 16, a ninth one in 9, an eighth one in 8, a half one "
        "in 4 (raymarch only).",
    )
    march_scale: float = knob(
        1.5,
        "Lighting",
        unit="x",
        range=(0.25, 2.0),
        help="Steps of each sample's march toward the sun: the clouds' self-shadowing.",
    )
    shell_octaves: tuple[int, ...] = knob(
        (4, 4, 4, 3),
        "Detail",
        REBUILD,
        choices={"-".join(map(str, v)): v for v in _OCTAVE_SCHEDULES},
        help="Noise octaves near to far: the clouds' fine detail in the distance.",
    )
    octave_bands: int = knob(
        4,
        "Detail distance",
        REBUILD,
        unit="bands",
        range=(1, MAX_OCTAVE_BANDS),
        advanced=True,
        help="Distance bands of the raymarch's detail, each twice as far as "
        "the last, before the deck's far field takes over.",
    )
    reflected: bool = knob(
        True,
        "In reflections",
        help="Draw the clouds in the sea's reflection (about 1-1.7 ms).",
    )
    lightning: bool = knob(
        True,
        "Lightning",
        help="Lightning in the thunderstorms: bolts to the ground and flashes "
        "inside the clouds (clouds.lightning). Nothing where no storm is.",
    )
    lightning_light: bool = knob(
        True,
        "Lightning lights the scene",
        help="The lit bolts light the ground, trees and models (line lights, "
        "no shadows), the flashes brighten the sky's light. A few hundredths "
        "of a millisecond while a bolt is lit, nothing otherwise.",
    )
    light_refresh_growth: float = knob(
        1.4,
        "Light along the view",
        choices={
            "Once a pixel": 0.0,
            "Coarse (2x)": 2.0,
            "1.6x": 1.6,
            "1.4x": 1.4,
            "Fine (1.25x)": 1.25,
        },
        help="How often the clouds' light (the sun's colour, twilight) is taken "
        "again along a view ray: each time the ray is this many times farther. "
        "Far clouds behind near ones get their own sunset colour; finer costs "
        "a little more where a ray crosses many clouds.",
    )
    light_refresh_min: float = knob(
        2000.0,
        "Light refresh distance",
        unit="m",
        range=(100.0, 50000.0),
        advanced=True,
        help="The least distance between two takes of the clouds' light along a "
        "ray, on a 600 km planet (scaled by the planet's size).",
    )
    weather_nimbostratus: bool = knob(
        True,
        "Rain clouds",
        RESTART,
        help="The weather's nimbostratus: its stratus thickening into a dark "
        "rain cloud up to 2 km over fronts and lows (2-6 ms where they are in "
        "view). Applies when the clouds are next built.",
    )
    genera: str = knob(
        "stratiform",
        "Cloud genera",
        RESTART,
        choices={
            "Convective only": "convective",
            "Convective and stratus": "stratiform",
            "All": "all",
        },
        help="Which genera a world's clouds draw, the weather deciding where: "
        "each costs as a full one wherever it is. Convective only draws the "
        "cumulus and the towers (the cheapest). Applies when the world is "
        "next built.",
    )

    def __post_init__(self):
        super().__post_init__()
        if not self.deck_fade_start < self.deck_fade_end < self.march_warm:
            raise ValueError(
                "CloudSettings needs deck_fade_start < deck_fade_end < "
                f"march_warm, got {self.deck_fade_start}, "
                f"{self.deck_fade_end}, {self.march_warm}"
            )

    LABEL: ClassVar = "Clouds"
    # Saved by label: "Quarter", "Half" and "Full" keep their blocks.
    # The sun march carries the clouds' form, so it is stepped gently.
    PRESETS: ClassVar = {
        QualityLevel.LOW: {
            "march_scale": 1.0,
            "shell_octaves": (4, 3, 3, 2),
            "reflected": False,
            "march_steps": 32,
            "march_block": (4, 4),
            "light_local_footprint": 0.0,
            "weather_nimbostratus": False,
            "lightning_light": False,
            "light_refresh_growth": 2.0,
            "genera": "convective",
        },
        QualityLevel.MID: {
            "march_scale": 1.0,
            "shell_octaves": (4, 4, 3, 3),
            "march_steps": 64,
            "march_block": (4, 4),
            "light_local_footprint": 0.0,
            "weather_nimbostratus": False,
            "light_refresh_growth": 1.6,
            "genera": "convective",
        },
        QualityLevel.ULTRA: {
            "shell_octaves": (4,),
            "march_steps": 128,
            "light_local_steps": 2,
            "light_refresh_growth": 1.25,
            "genera": "all",
        },
    }


def scale_march(spec: CloudSpec, march: float) -> CloudSpec:
    """A cloud type with *march* times its sun-march steps over the same
    REACH (steps x length): a coarser sampling of the same path approximates
    Beer-Lambert well; a shorter path does not.

    :returns: a scaled copy (*spec* itself at 1)
    """
    if march == 1.0:
        return spec
    optics = spec.optics
    # int(x + 0.5), not round(): half-to-even would make a 3-step type lose a step
    # going UP to ULTRA.
    steps = max(1, int(optics.sun_steps * march + 0.5))
    reach = optics.sun_steps * optics.sun_step_length
    return replace(
        spec, optics=replace(optics, sun_steps=steps, sun_step_length=reach / steps)
    )


def with_settings(spec: CloudSpec, settings: CloudSettings) -> CloudSpec:
    """A cloud type at the settings' cost (:func:`scale_march`)."""
    return scale_march(spec, settings.march_scale)
