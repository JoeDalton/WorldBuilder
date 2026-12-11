// The swell's 3-D value noise (ocean/shaders/swell.glsl): integer lattice
// hash, smoothstep blend, analytic gradient. The CPU's copies give the same
// bits: terrain/native/swell.h and world_builder.noise.value.swell_noise.
// Its hash is not hash_noise.glsl's pcg3d, on purpose: the three copies must
// change together (with the native library's ABI), or the water drawn and
// the water the CPU floats things on part ways. Merging it into pcg3d was
// considered and dropped: see world_builder.noise.hashing.swell_lattice.
// Include with #pragma include (guarded: once per shader).

#ifndef NOISE_SWELL_GLSL
#define NOISE_SWELL_GLSL

// The lattice's value at an integer cell, in [0, 1): integer arithmetic, so
// the CPU's copy (swell.h) gives the same bits.
float swellLattice(ivec3 c) {
    uvec3 u = uvec3(c);
    uint h = (u.x * 0x8da6b343u) ^ (u.y * 0xd8163841u) ^ (u.z * 0xcb1ab31fu);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h >> 8u) * (1.0 / 16777216.0);
}

// Value noise in [0, 1] at q (lattice units), smoothstep-interpolated, and its
// gradient per lattice unit.
float swellNoise(vec3 q, out vec3 grad) {
    vec3 i = floor(q);
    vec3 f = q - i;
    vec3 u = f * f * (3.0 - 2.0 * f);
    vec3 du = 6.0 * f * (1.0 - f);
    ivec3 c = ivec3(i);
    float v000 = swellLattice(c);
    float v100 = swellLattice(c + ivec3(1, 0, 0));
    float v010 = swellLattice(c + ivec3(0, 1, 0));
    float v110 = swellLattice(c + ivec3(1, 1, 0));
    float v001 = swellLattice(c + ivec3(0, 0, 1));
    float v101 = swellLattice(c + ivec3(1, 0, 1));
    float v011 = swellLattice(c + ivec3(0, 1, 1));
    float v111 = swellLattice(c + ivec3(1, 1, 1));
    float x00 = mix(v000, v100, u.x), x10 = mix(v010, v110, u.x);
    float x01 = mix(v001, v101, u.x), x11 = mix(v011, v111, u.x);
    float y0 = mix(x00, x10, u.y), y1 = mix(x01, x11, u.y);
    grad.x = du.x * mix(mix(v100 - v000, v110 - v010, u.y),
                        mix(v101 - v001, v111 - v011, u.y), u.z);
    grad.y = du.y * mix(x10 - x00, x11 - x01, u.z);
    grad.z = du.z * (y1 - y0);
    return mix(y0, y1, u.z);
}

#endif  // NOISE_SWELL_GLSL
