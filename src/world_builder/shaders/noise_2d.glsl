// 2-D value noise. Include with #pragma include (guarded: once per shader).

#ifndef NOISE_2D_GLSL
#define NOISE_2D_GLSL

// The sea's: its streaks' and its foam's texture (sea.glsl). A hash in
// [0, 1), smoothstep-blended value noise in [0, 1], two octaves of it.
float seaHash(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 19.19);
    return fract(p.x * p.y);
}

float seaNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(seaHash(i + vec2(0,0)), seaHash(i + vec2(1,0)), u.x),
        mix(seaHash(i + vec2(0,1)), seaHash(i + vec2(1,1)), u.x),
        u.y);
}

float seaFbm(vec2 p) {
    return seaNoise(p) * 0.6
         + seaNoise(p * 2.1 + vec2(5.3, 1.7)) * 0.4;
}

// The heat shimmer's eddies (heat_shimmer.frag): Dave Hoskins' hash12 in
// [0, 1), smoothstep-blended value noise in [-1, 1].
float shimmerHash(vec2 p) {
    p = fract(p * vec2(0.1031, 0.1030));
    p += dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * p.x);
}

float shimmerNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = shimmerHash(i);
    float b = shimmerHash(i + vec2(1.0, 0.0));
    float c = shimmerHash(i + vec2(0.0, 1.0));
    float d = shimmerHash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y) * 2.0 - 1.0;
}

#endif  // NOISE_2D_GLSL
