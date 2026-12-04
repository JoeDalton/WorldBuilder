#version 330
// A planet's low clouds, raymarched, with the high layer's thin-layer
// crossings (clouds.md, "The high layer"): cloud_march.glsl with CLOUD_HIGH.
#define CLOUD_HIGH
// ... with the clouds' swirls round tropical cyclones (cloud_swirl.glsl:
// the march's variant while a storm's reach can be in view).
#define CLOUD_SWIRL
#pragma include "cloud_march.glsl"
