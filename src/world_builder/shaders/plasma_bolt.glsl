// Plasma bolts: the glow of an electrical discharge, shared by every effect
// that draws one (world_builder.plasma: the clouds' lightning, and a game's
// arcs, beams and sparks). Pure functions, no uniforms; their NumPy twins are
// world_builder.plasma's (bolt_hash, bolt_noise_1d, bolt_fbm, bolt_glow,
// flash_glow). Include with #pragma include.
//
// After al-ro's "ray marched lightning with a volumetric cloud" (Shadertoy,
// https://al-ro.github.io/projects/cloud/): a bolt is a channel displaced by
// 1D Perlin FBM, its light a distance glow pow(radius / distance, power)
// about it (0.8 for the channel, 2.2 to 3.2 for a flash in a cloud). There the
// glow was accumulated along a 32-step march of the channels' distance field
// per pixel; here the channel is a ribbon (plasma_bolt.vert) and the glow is
// read at the fragment's distance from its axis, so a bolt costs only the
// pixels it covers.

#ifndef PLASMA_BOLT_GLSL
#define PLASMA_BOLT_GLSL

// The bolt's tint in the reference (an electric blue; the core goes white).
const vec3 PLASMA_TINT = vec3(0.3, 0.6, 1.0);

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

// A distance glow: (radius / distance)^power, 1 at the radius, brighter
// inside it (the reference's getGlow, its epsilon kept).
float boltGlow(float distance, float radius, float power) {
    return pow(radius / max(distance, 1e-6), power);
}

// A glow that ends: boltGlow, held at its value at a fifth of the radius
// inside (no infinite peak to alias) and faded to 0 at reach (a ribbon's
// edge, a light's range) from the axis out, squared: no slope where it
// ends, so the ribbon's edge does not show.
float boltGlowWithin(float distance, float radius, float power, float reach) {
    float g = boltGlow(max(distance, 0.2 * radius), radius, power);
    float fade = 1.0 - smoothstep(0.0, reach, distance);
    return g * fade * fade;
}

// A flash's light in a cloud at a distance from its source: the reference's
// glow (radius the flash's size, power 2.2 to 3.2) held at half the size
// inside, times the cloud's own attenuation over the distance, exp(-d /
// (reach x size)): a cloud diffuses a flash, it does not carry it far.
float flashGlow(float distance, float size, float power, float reach) {
    return boltGlow(max(distance, 0.5 * size), size, power)
         * exp(-distance / (reach * size));
}

// The bolt's colour at a distance from its axis, linear, per unit of its
// brightness: a white core, a Gaussian about the radius (half at it, no hard
// rim), the tinted glow about it to reach.
vec3 plasmaColour(float distance, float radius, float power, float reach, vec3 tint) {
    float x = distance / radius;
    float core = exp2(-x * x);
    return tint * boltGlowWithin(distance, radius, power, reach) + vec3(core);
}

#endif
