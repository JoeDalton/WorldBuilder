// 1-D noise: the plasma bolts' channel wiggle (1-D Perlin and its fbm). Pure
// functions; their NumPy twins are world_builder.noise.perlin's (bolt_hash,
// bolt_noise_1d, bolt_fbm). Include with #pragma include (guarded: once per
// shader).

#ifndef NOISE_1D_GLSL
#define NOISE_1D_GLSL

// A float hash in [0, 1) (Dave Hoskins' hash11 with the reference's scale).
float boltHash(float p) {
    vec3 p3 = fract(vec3(p) * 0.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

// 1D Perlin noise, about [-1, 1]: a gradient of +-1 at each integer, a
// quintic between them.
float boltNoise1D(float p) {
    float i = floor(p);
    float f = p - i;
    float w = f * f * f * (f * (6.0 * f - 15.0) + 10.0);
    float g0 = (int(1e4 * boltHash(i)) & 1) == 0 ? f : -f;
    float g1 = (int(1e4 * boltHash(i + 1.0)) & 1) == 0 ? f - 1.0 : 1.0 - f;
    return mix(g0, g1, w) * 2.0;
}

// Octaves of boltNoise1D, each twice the frequency and half the weight, from
// frequency 1. The octaves past the third drift with time (the reference's
// flicker of the channel's fine kinks): time 0 holds the channel still.
float boltFbm(float p, int octaves, float time) {
    float total = 0.0;
    float frequency = 1.0;
    float amplitude = 1.0;
    for (int i = 0; i < octaves; ++i) {
        if (i > 2) {
            p += 0.5 * time;
        }
        total += boltNoise1D(p * frequency) * amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    return total;
}

#endif  // NOISE_1D_GLSL
