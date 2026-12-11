// The sea's swell: a height field of the planet-frame point, the same for
// every camera. terrain.vert raises the water by it, and hands its value and
// gradient to sea.glsl, which tilts the normal by them. The native library
// computes the very same field on the CPU (noise.c's wb_swell_heights, from
// swell.h), so collisions follow the drawn water.
//
// The product of two layers of two-octave value noise, each layer turning
// slowly about its own axis through the planet's centre (uSwellRotA, B, from
// the CPU in float64): the pattern drifts with the wind and changes shape
// instead of sliding past. Octaves finer than a chunk's vertex spacing can
// carry fade to their mean, as the terrain's own noise does, so the swell
// flattens with distance through the terrain's LOD.

uniform float uSwellAmplitude;  // the water's height per unit of field, deep water, metres
uniform float iSwellScale;      // the first layer's frequency, cycles per metre
uniform mat3  uSwellRotA;       // each layer's drift: a rotation of the point
uniform mat3  uSwellRotB;
// The swell's share of its deep-water amplitude by depth.
uniform int   uSwellByDepth;
uniform float uSwellShallow;
uniform float uSwellDeep;

#pragma include "../../shaders/noise_swell.glsl"

// One layer at q: two octaves, each faded toward its mean (1/2) by its
// weight in w.
float swellLayer(vec3 q, vec2 w, out vec3 grad) {
    vec3 g0, g1;
    float n0 = swellNoise(q, g0);
    float n1 = swellNoise(q * 2.1 + vec3(5.3, 1.7, 3.1), g1);
    grad = 0.6 * w.x * g0 + 0.4 * w.y * 2.1 * g1;
    return 0.6 * mix(0.5, n0, w.x) + 0.4 * mix(0.5, n1, w.y);
}

// An octave's share at this frequency for a resolution (noise.octave_weight):
// all of it below half the cut-off frequency, none at it. maxFreq <= 0 = no
// limit.
float swellBand(float freq, float maxFreq) {
    if (maxFreq <= 0.0) {
        return 1.0;
    }
    return smoothstep(0.0, 1.0, (2.0 * maxFreq - 2.0 * freq) / maxFreq);
}

// The swell field at a planet-frame point P (metres), in [0, 1], its octaves
// above maxFreq (cycles per metre) faded to their mean; grad: its gradient
// per metre, planet axes.
float swellField(vec3 P, float maxFreq, out vec3 grad) {
    float s = iSwellScale;
    vec2 wa = vec2(swellBand(s, maxFreq), swellBand(2.1 * s, maxFreq));
    vec2 wb = vec2(swellBand(1.7 * s, maxFreq), swellBand(3.57 * s, maxFreq));
    vec3 ga, gb;
    float a = swellLayer((uSwellRotA * P) * s, wa, ga);
    float b = swellLayer((uSwellRotB * P) * (1.7 * s), wb, gb);
    grad = transpose(uSwellRotA) * ga * (s * b)
         + transpose(uSwellRotB) * gb * (1.7 * s * a);
    return a * b;
}

// The swell's share of its deep-water amplitude over this depth (metres):
// none on the beach, all of it past uSwellDeep. 1 when off.
float swellDepthFactor(float depth) {
    return uSwellByDepth == 1 ? smoothstep(uSwellShallow, uSwellDeep, depth) : 1.0;
}

// The field's mean, which faded octaves tend to (each layer's is 1/2).
#define SWELL_MEAN 0.25
