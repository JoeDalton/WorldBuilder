// 2-D value noise: the sea's streaks and foam (sea.glsl's seaFbm) and the
// heat shimmer's eddies (heat_shimmer.frag). No CPU twin: nothing on the CPU
// reads them. Include with #pragma include (guarded: once per shader).

#ifndef NOISE_2D_GLSL
#define NOISE_2D_GLSL

#pragma include "hash_float.glsl"

// Value noise in [0, 1) (mean 0.5): hashFloat at the cell's corners,
// smoothstep-blended (C1: enough for a texture, as these are).
float valueNoise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 j = i + 1.0;
    return mix(
        mix(hashFloat(vec3(i.x, i.y, i.x)), hashFloat(vec3(j.x, i.y, j.x)), u.x),
        mix(hashFloat(vec3(i.x, j.y, i.x)), hashFloat(vec3(j.x, j.y, j.x)), u.x),
        u.y);
}

#endif  // NOISE_2D_GLSL
