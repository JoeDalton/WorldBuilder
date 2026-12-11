// What the two shadow bakes share (shadow_bake_cube.frag, the mountains'
// ceiling; shadow_bake_local.frag, the nearby ridges'). Include with
// #pragma include (guarded: once per shader).

#ifndef SHADOW_BAKE_GLSL
#define SHADOW_BAKE_GLSL

// How far the ray toward the sun (zenith: its angle from the vertical) has
// risen over the sphere of radius lifted, angle radians along the great
// circle on (shadow_map.ray_gain): r (sin z / sin(z - a) - 1), without the
// cancellation: 2 cos(z - a/2) sin(a/2) / sin(z - a).
float rayGain(float lifted, float zenith, float angle) {
    return lifted * 2.0 * cos(zenith - 0.5 * angle) * sin(0.5 * angle)
         / max(sin(zenith - angle), 1e-9);
}

#endif  // SHADOW_BAKE_GLSL
