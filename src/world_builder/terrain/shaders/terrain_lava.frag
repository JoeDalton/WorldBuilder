#version 330

// The terrain of a planet whose lowlands hold lava (world_builder.ocean.lava):
// the sea's far look is the magma (shaders/magma.glsl), lit crust over
// blackbody light; the shore glows red.
#define LAVA
#pragma include "terrain_frag.glsl"
