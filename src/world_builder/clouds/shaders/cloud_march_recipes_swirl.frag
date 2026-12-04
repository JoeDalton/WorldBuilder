#version 330
// A planet's low clouds, raymarched, the recipe genera's density with them
// (clouds.md, "The recipe genera"): cloud_march.glsl with CLOUD_RECIPES.
#define CLOUD_RECIPES
// ... with the clouds' swirls round tropical cyclones (cloud_swirl.glsl:
// the march's variant while a storm's reach can be in view).
#define CLOUD_SWIRL
#pragma include "cloud_march.glsl"
