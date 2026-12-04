#version 330
// A planet's low clouds, raymarched: cloud_march.glsl, without the recipe
// genera (cloud_march_recipes.frag has them).
// ... with the clouds' swirls round tropical cyclones (cloud_swirl.glsl:
// the march's variant while a storm's reach can be in view).
#define CLOUD_SWIRL
#pragma include "cloud_march.glsl"
