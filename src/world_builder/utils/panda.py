"""
Panda3D plumbing the features share: their GLSL shaders loaded once, cull
bins, render targets, offscreen buffers and the fullscreen cards their bakes
and passes draw. Set-up time only: nothing here runs per frame.
"""

from __future__ import annotations

import functools
from pathlib import Path

from panda3d.core import (
    CardMaker,
    CullBinManager,
    FrameBufferProperties,
    GraphicsOutput,
    NodePath,
    OmniBoundingVolume,
    SamplerState,
    Shader,
    Texture,
    WindowProperties,
)


@functools.cache
def load_shader(folder: Path, vertex: str, fragment: str) -> Shader:
    """:returns: the GLSL shader of *folder*'s files *vertex* and *fragment*,
    loaded once (Panda keeps a table of what it loaded too: the same
    Shader either way)"""
    return Shader.load(
        Shader.SL_GLSL, vertex=folder / vertex, fragment=folder / fragment
    )


def ensure_cull_bin(name: str, kind: int, sort: int) -> None:
    """Make the cull bin *name* (``CullBinManager.BT_*`` *kind*, drawn at
    *sort*) unless it is there already."""
    manager = CullBinManager.get_global_ptr()
    if manager.find_bin(name) == -1:
        manager.add_bin(name, kind, sort)


def render_target(name: str, linear: bool = True) -> Texture:
    """:returns: a render target a pass may read by index or sample: no
    mipmaps (a texture with none is complete for ``texelFetch``), clamped,
    bilinear (*linear*) or nearest"""
    texture = Texture(name)
    texture.set_wrap_u(SamplerState.WM_clamp)
    texture.set_wrap_v(SamplerState.WM_clamp)
    filtering = SamplerState.FT_linear if linear else SamplerState.FT_nearest
    texture.set_minfilter(filtering)
    texture.set_magfilter(filtering)
    return texture


def float_colour_props(r: int, g: int, b: int, a: int) -> FrameBufferProperties:
    """:returns: framebuffer properties of float colour, these bits a
    channel"""
    props = FrameBufferProperties()
    props.set_rgba_bits(r, g, b, a)
    props.set_float_color(True)
    return props


def offscreen_buffer(
    output: GraphicsOutput,
    name: str,
    sort: int,
    props: FrameBufferProperties,
    size: tuple[int, int],
    flags: int,
    what: str,
) -> GraphicsOutput:
    """An offscreen buffer sharing *output*'s GSG (its host).

    :param sort: its draw order among the outputs
    :param flags: ``GraphicsPipe.BF_*``
    :param what: what it is for, to say so when Panda cannot make it
    :raises RuntimeError: when Panda cannot make it
    """
    buffer = output.get_engine().make_output(
        output.get_pipe(),
        name,
        sort,
        props,
        WindowProperties.size(*size),
        flags,
        output.get_gsg(),
        output,
    )
    if buffer is None:
        raise RuntimeError(what)
    return buffer


def fullscreen_card(parent: NodePath, maker: CardMaker | str) -> NodePath:
    """A card covering the whole of the region that draws it, under
    *parent*: for vertex shaders that write its vertices' x, z as clip
    space (they ignore the camera), never culled, two-sided, without depth.

    :param maker: a :func:`fullscreen_maker` (a card per call), or a name
        for a new one
    :returns: the card
    """
    if isinstance(maker, str):
        maker = fullscreen_maker(maker)
    card = parent.attach_new_node(maker.generate())
    card.node().set_bounds(OmniBoundingVolume())
    card.node().set_final(True)
    card.set_two_sided(True)
    card.set_depth_test(False)
    card.set_depth_write(False)
    return card


def fullscreen_maker(name: str) -> CardMaker:
    """:returns: a CardMaker of fullscreen cards (:func:`fullscreen_card`)"""
    maker = CardMaker(name)
    maker.set_frame(-1.0, 1.0, -1.0, 1.0)
    return maker
