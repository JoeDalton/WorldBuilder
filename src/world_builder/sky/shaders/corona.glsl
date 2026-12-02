// The star's corona (world_builder.sky.corona: its look, its inputs and the
// NumPy twins): its envelope's light along a view ray, falling as r^-k, its
// structure random rays (a noise of direction) or a dipole field's (helmets
// over the closed loops, the streamer sheet past the cusp, the holes and
// their plumes over the poles). Include with #pragma include.

#ifndef CORONA_GLSL
#define CORONA_GLSL

#pragma include "../../shaders/hash_noise.glsl"
#pragma include "../../shaders/envelope.glsl"

const uint CORONA_SEED = 53u;
const uint CORONA_WARP_SEED = 59u;
const uint CORONA_PLUME_SEED = 61u;
const float CORONA_PLUME_FREQUENCY = 24.0;
const float CORONA_WARP_FREQUENCY = 1.5;
// The field line tops (shares of the cusp) over which the helmets fade out
const float CORONA_HELMET_FROM = 0.6;
const float CORONA_HELMET_TO = 1.4;

// The dipole's noises in direction n (unit, the star's frame): the sheet's
// folds and the plumes, each in [0, 1]. Read once a ray (where it passes
// nearest the star): two noises a step cost more than the rest of it.
vec2 coronaNoises(vec3 n, uint seed) {
    return vec2(valueNoise(n * CORONA_WARP_FREQUENCY + 3.0, seed + CORONA_WARP_SEED),
                valueNoise(n * CORONA_PLUME_FREQUENCY, seed + CORONA_PLUME_SEED));
}

// The dipole structure's light at q (the star's frame, radii) against a
// plain r^-k corona's: 1 + helmet over the loops closing under the cusp and
// in the sheet past it, the holes' (and their plumes) over the open field.
// dipole: helmet, holes, cusp, sheet width; shape: warp, plumes, tilt (rad);
// noises: coronaNoises's.
float coronaDipole(vec3 q, vec4 dipole, vec4 shape, vec2 noises) {
    float r = length(q);
    vec3 n = q / r;
    vec3 axis = vec3(sin(shape.z), 0.0, cos(shape.z));
    float mu = dot(n, axis) - shape.x * (2.0 * noises.x - 1.0);
    float apex = r / max(1.0 - mu * mu, 1e-4);  // its field line's top
    float cusp = dipole.z;
    // the helmets' edge soft: their loops fade out over a wide band of tops
    float closed = 1.0 - smoothstep(CORONA_HELMET_FROM * cusp, CORONA_HELMET_TO * cusp, apex);
    float sheet = exp(-pow(mu / dipole.w, 2.0)) * smoothstep(0.85 * cusp, cusp, r);
    float open_ = dipole.y * max(1.0 + shape.y * (2.0 * noises.y - 1.0), 0.0);
    return open_ + (1.0 + dipole.x - open_) * max(closed, sheet);
}

// The corona's light along a ray, against what it is at the limb seen from
// afar (1): along a ray of impact h > 1 (radii) and closest approach at tc
// (from the camera), h^(1-k) times the integral of cos^(k-2) over theta from
// the camera's to where it leaves the corona's reach, over beta (that
// integral whole), in steps; each step's light times the dipole's structure
// (field 1: its noises, the folds and plumes, read where the ray passes
// nearest the star in front of the camera), or the whole ray's times the
// rays' (field 0: a noise of that direction).
// o: the camera from the star's centre, d: the ray, its frame. corona: k,
// beta(k), the rays' contrast, the reach (radii).
float sunCorona(vec3 o, vec3 d, float h, float tc, vec4 corona, vec4 dipole, vec4 shape,
                int field, int steps, uint seed) {
    float k = corona.x;
    float reach = corona.w;
    // Into the disc (h <= 1 ahead of the camera): the disc's light. A ray
    // leaving the star (its closest approach behind the camera) has the
    // corona in front whatever its h: no edge at h = 1 there.
    if ((h <= 1.0 && tc > 0.0) || h >= reach || steps <= 0) {
        return 0.0;
    }
    h = max(h, 1e-4);
    vec2 arc = envelopeArc(h, tc, reach);
    if (arc.y <= arc.x) {
        return 0.0;
    }
    float span = (arc.y - arc.x) / float(steps);
    vec3 nearest = o + d * max(tc, 0.0);  // where the ray passes nearest
    vec2 noises = field == 1 ? coronaNoises(normalize(nearest), seed) : vec2(0.0);
    float sum = 0.0;
    for (int i = 0; i < steps; ++i) {
        float theta = arc.x + (float(i) + 0.5) * span;
        float weight = pow(cos(theta), k - 2.0);
        if (field == 1) {
            weight *= coronaDipole(envelopePoint(o, d, h, tc, theta), dipole, shape, noises);
        }
        sum += weight;
    }
    if (field != 1) {
        vec3 dirq = normalize(nearest);
        float n = valueFbm(dirq * 4.0 + vec3(0.0, 0.0, 0.3 * length(nearest)),
                           seed + CORONA_SEED, 2);
        float equator = 1.0 - abs(dirq.z);
        sum *= max(1.0 + corona.z * (2.0 * n - 1.0 + 0.5 * (equator - 0.5)), 0.0);
    }
    float light = pow(h, 1.0 - k) * sum * span / corona.y;
    return light * (1.0 - smoothstep(0.7 * reach, reach, h));
}

#endif
