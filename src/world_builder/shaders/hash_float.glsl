// The shaders' float hash: Dave Hoskins' "hash without sine" (hash13, the
// 0.1031 scale), a number in [0, 1) for a vec3. Pure float arithmetic, so it
// needs no integer cell; fine for lattice coordinates up to about 1e4
// (fract keeps the scaled point's fraction). Its NumPy twin is
// world_builder.noise.hashing.hash_float (float32, bit for bit on the CPU).
// Users: noise_1d.glsl (the bolts' gradients, hashFloat(vec3(i))) and
// noise_2d.glsl (the sea's and the shimmer's value noise, hashFloat(i.xyx)).
// The cloud, sun and magma noises use hash_noise.glsl's integer pcg3d instead:
// exact at any cell, and twinned on the CPU in 64-bit numpy and in C.
// Include with #pragma include (guarded: once per shader).

#ifndef HASH_FLOAT_GLSL
#define HASH_FLOAT_GLSL

float hashFloat(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

#endif  // HASH_FLOAT_GLSL
