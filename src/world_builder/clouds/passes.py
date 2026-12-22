"""
The clouds' composite card: a fullscreen card laying a premultiplied
texture over the view in the clouds' slot (the raymarch's, :mod:`march`).
Its depth passes' cameras and states went when the clouds took the view's
own depth (FRAME_COST_PLAN.md, Task 7).
"""

from __future__ import annotations

from typing import Any

from panda3d.core import (
    BitMask32,
    CardMaker,
    ColorBlendAttrib,
    CullBinManager,
    LVecBase2f,
    NodePath,
    OmniBoundingVolume,
    Shader,
    Texture,
    TransparencyAttrib,
)

from world_builder.clouds.noise import MAX_GENERA
from world_builder.utils.panda import ensure_cull_bin

#: The composites' cull bin: after the sky (21), where the clouds draw
#: without this pass (22-28), before the transparent bin (30).
LAYER_BIN = "cloud_layer"
LAYER_BIN_SORT = 22
#: The draw orders a planet's clouds take in :data:`LAYER_BIN` (a fixed
#: bin: one order a node): from the order ``World`` gives it, its view decks
#: (a genus each, the lowest first) then its march's composite
#: (``march.CloudMarch.set_composite_order``), and one spare. ``World``
#: gives its bodies and the fields' haze orders this far apart.
ORDER_STRIDE = MAX_GENERA + 2

_VERTEX = """
#version 330
in vec4 p3d_Vertex;
uniform vec2 uScale;
out vec2 vUv;
void main() {
    // The card's x and z span -1..1: clip space directly, whatever the lens.
    vUv = (p3d_Vertex.xz * 0.5 + 0.5) * uScale;
    gl_Position = vec4(p3d_Vertex.x, p3d_Vertex.z, 0.0, 1.0);
}
"""

_FRAGMENT = """
#version 330
uniform sampler2D uClouds;
in vec2 vUv;
out vec4 fragColour;
void main() {
    fragColour = texture(uClouds, vUv);  // premultiplied
}
"""


def composite_card(app: Any, name: str, texture: Texture, shown_to: int) -> NodePath:
    """A fullscreen card laying *texture* (premultiplied) over one depth
    range's pass, in the clouds' slot (:data:`LAYER_BIN`), upsampled
    bilinearly. Its ``uScale`` input is the share of the texture in use.

    :param shown_to: the bit of the only main camera that draws it
    :returns: the card
    """
    ensure_layer_bin()
    maker = CardMaker(name)
    maker.set_frame(-1.0, 1.0, -1.0, 1.0)
    card = app.camera.attach_new_node(maker.generate())
    card.node().set_bounds(OmniBoundingVolume())
    card.node().set_final(True)
    card.set_shader(_composite_shader())
    card.set_shader_input("uClouds", texture)
    card.set_shader_input("uScale", LVecBase2f(1.0, 1.0))
    card.set_bin(LAYER_BIN, 0)
    card.set_depth_test(False)
    card.set_depth_write(False)
    card.set_transparency(TransparencyAttrib.M_none)
    card.set_attrib(
        ColorBlendAttrib.make(
            ColorBlendAttrib.M_add,
            ColorBlendAttrib.O_one,
            ColorBlendAttrib.O_one_minus_incoming_alpha,
        )
    )
    card.set_two_sided(True)
    # Only its own range's main camera lays it on.
    card.hide(BitMask32.all_on() & ~BitMask32.bit(shown_to))
    return card


_SHADER: list[Shader] = []


def _composite_shader() -> Shader:
    if not _SHADER:
        _SHADER.append(Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=_FRAGMENT))
    return _SHADER[0]


def ensure_layer_bin() -> None:
    """Make :data:`LAYER_BIN` if it is not there yet."""
    ensure_cull_bin(LAYER_BIN, CullBinManager.BT_fixed, LAYER_BIN_SORT)
