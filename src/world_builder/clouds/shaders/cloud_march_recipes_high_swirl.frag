#version 330
// A planet's low clouds, raymarched, the recipe genera's density and the
// high layer's crossings with them: cloud_march.glsl with CLOUD_RECIPES and
// CLOUD_HIGH.
#define CLOUD_RECIPES
#define CLOUD_HIGH
// ... with the clouds' swirls round tropical cyclones (cloud_swirl.glsl:
// the march's variant while a storm's reach can be in view).
#define CLOUD_SWIRL
#pragma include "cloud_march.glsl"
