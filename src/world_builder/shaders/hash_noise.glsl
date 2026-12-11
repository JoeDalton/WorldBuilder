// Hashes and value noise shared by the shaders (the sun's surface, the
// magma): pure functions; their NumPy twins are world_builder.noise's
// (hashing: pcg3d, hash01; value: value_noise, value_fbm). Include with
// #pragma include.

#ifndef HASH_NOISE_GLSL
#define HASH_NOISE_GLSL

// pcg3d (Jarzynski & Olano 2020): three 32-bit hashes of three integers.
uvec3 hashPcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Three numbers in [0, 1) for an integer cell and a seed.
vec3 hash01(vec3 cell, uint seed) {
    uvec3 v = uvec3(ivec3(cell)) + seed * uvec3(1u, 7919u, 104729u);
    return vec3(hashPcg3d(v) >> 8u) * (1.0 / 16777216.0);
}

// Value noise in [0, 1], quintic between the lattice's hashes.
float valueNoise(vec3 p, uint seed) {
    vec3 c = floor(p);
    vec3 f = p - c;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float x00 = mix(hash01(c, seed).x, hash01(c + vec3(1, 0, 0), seed).x, u.x);
    float x10 = mix(hash01(c + vec3(0, 1, 0), seed).x, hash01(c + vec3(1, 1, 0), seed).x, u.x);
    float x01 = mix(hash01(c + vec3(0, 0, 1), seed).x, hash01(c + vec3(1, 0, 1), seed).x, u.x);
    float x11 = mix(hash01(c + vec3(0, 1, 1), seed).x, hash01(c + vec3(1, 1, 1), seed).x, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Octaves of value noise, each twice the frequency and half the weight,
// normalised to [0, 1].
float valueFbm(vec3 p, uint seed, int octaves) {
    float sum = 0.0;
    float weight = 0.5;
    float total = 0.0;
    for (int i = 0; i < octaves; ++i) {
        sum += weight * valueNoise(p, seed + uint(i));
        total += weight;
        p *= 2.0;
        weight *= 0.5;
    }
    return sum / total;
}

#endif
