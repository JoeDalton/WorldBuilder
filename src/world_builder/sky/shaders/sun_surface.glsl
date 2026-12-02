// The sun seen from the camera: its disc as a sphere, its surface's light and
// its glare (world_builder.sky.sun: the inputs, and the CPU twins disc_along
// and limb_darkening). The sky (sky.frag) draws the glare over its pixels,
// the sun impostor (sun.frag) the disc and the sky round it. Include with
// #pragma include.

#ifndef SUN_SURFACE_GLSL
#define SUN_SURFACE_GLSL

#pragma include "../../shaders/hash_noise.glsl"
#pragma include "../../shaders/magma.glsl"
#pragma include "corona.glsl"

uniform vec3  uSunRadiance;     // the disc's linear radiance (before the air)
uniform vec4  uSunDisc;         // toward the sun (unit), its distance in its radii
uniform float uSunGlare;        // the lens glare (SunSurfaceLook.glare; 0: off)
uniform float uSunPixelAngle;   // a pixel's angle, radians

// The low sun (sunLightAlong): how much further its hue saturates at the rim
// and in the glare, how much less at the centre (a power of its hue: > 1
// redder, < 1 paler and brighter), and its glare's radiance (a share of the
// disc's) and width (in disc radii).
const float SUN_REDDEN = 0.6;
const float SUN_CORE = 0.9;
const float SUN_GLARE = 0.004;
const float SUN_GLARE_RADII = 2.0;

// The disc along a view ray dir (unit), the sun toward L (unit) at a distance
// of D of its radii (inside it, D < 1: every ray is its surface), one pixel
// spanning pixelAngle radians: (coverage, mu, impact). coverage: the pixel's
// share of the sphere, antialiased over the pixel's footprint at the sun;
// mu: the cosine between the surface's normal and the ray where it hits (1
// at the centre, 0 at the limb); impact: the ray's closest approach to the
// centre, in radii (h^2 = |oc|^2 - (oc.d)^2, from the cross product: exact
// for a far, small disc).
vec3 sunDiscAlong(vec3 dir, vec3 L, float D, float pixelAngle) {
    if (D <= 1.0) {
        return vec3(1.0, 1.0, 0.0);
    }
    float along = dot(dir, L);
    float h = D * length(cross(dir, L));
    float footprint = max(D * pixelAngle, 1e-6);
    float coverage = along > 0.0 ? clamp((1.0 - h) / footprint + 0.5, 0.0, 1.0) : 0.0;
    float hit = min(h, 1.0);
    return vec3(coverage, sqrt(max(1.0 - hit * hit, 0.0)), h);
}

// Limb darkening, per channel: I = 1 - u (1 - mu) - v (1 - mu)^2 (the limb
// redder: u and v larger in blue).
vec3 limbDarkening(float mu, vec3 u, vec3 v) {
    float x = 1.0 - mu;
    return max(1.0 - u * x - v * x * x, vec3(0.0));
}

// The sun's light reaching the camera along dir through the air in front
// (transmittance: the air's along this very ray): its disc (disc from
// sunDiscAlong, limb its darkening; none: coverage 0) and its glare. Low,
// the sun's light is no brighter than the glow round it on screen (both past
// white), and the disc was lost in it. So a low sun is drawn as an
// overexposed one looks: a hotter core (its own colour, half way to the pale
// one of an overexposed sun), a redder rim, and a glare of its own light
// round it. How low is read off its light (green against red), so it holds
// on any planet and leaves a high sun as it was. A lens's glare is added in
// space too, as the disc's solid angle.
vec3 sunLightAlong(vec3 dir, vec3 transmittance, vec3 disc, vec3 limb) {
    vec3 L = uSunDisc.xyz;
    float alpha = asin(min(1.0 / uSunDisc.w, 1.0));  // the disc's angular radius
    float angle = atan(length(cross(dir, L)), dot(dir, L));
    vec3 sunLight = uSunRadiance * transmittance;
    float sunPeak = max(max(sunLight.r, sunLight.g), max(sunLight.b, 1e-12));
    float low = smoothstep(0.75, 0.45, sunLight.g / sunPeak);
    float glare = SUN_GLARE * low * exp(-pow(angle / (SUN_GLARE_RADII * alpha), 2.0));
    float a2 = alpha * alpha;
    glare += uSunGlare * a2 / (angle * angle + a2);
    float rim = clamp(disc.z, 0.0, 1.0);
    float hue = 1.0 + low * mix(SUN_CORE - 1.0, SUN_REDDEN, rim * rim);
    return sunPeak * pow(sunLight / sunPeak, vec3(hue)) * (disc.x * limb + glare);
}

// ── the surface and what is above it (SUN_PLAN.md parts E, F) ──────────────
// Pure functions of their arguments (sun.frag passes the inputs); the CPU
// twins are world_builder.sky.sun_surface's of the same names. Points are in
// the sun's own frame (turned with it), in its radii.

// A layer's share kept: its features cellRadii across against a pixel's
// footprint at the surface (radii): 0 under 1.5 pixels (drawn as its mean,
// no shimmer), all over 4.
float sunFadeIn(float cellRadii, float footprint) {
    return smoothstep(1.5, 4.0, cellRadii / max(footprint, 1e-9));
}

// Sunspots and faculae: an fbm of the sphere's point, its spots where it
// passes threshold in their latitude bands.
const float SUN_SPOT_FREQUENCY = 9.0;
const int SUN_SPOT_OCTAVES = 3;
const float SUN_SPOT_SIZE = 0.03;        // a spot's width, radii (its fade)
const float SUN_PENUMBRA = 0.6;          // the penumbra's light
const float SUN_UMBRA = 0.35;            // the umbra's, of the penumbra's
const float SUN_SPOT_MEAN_DARK = 0.5;    // a spot's mean darkening (sub-pixel)
// Soft edges: where the penumbra starts against the threshold (its fbm
// rises 0.15 past it) and the rise it comes in over, and the umbra's
const float SUN_PENUMBRA_FROM = -0.03;
const float SUN_PENUMBRA_EDGE = 0.08;
const float SUN_UMBRA_FROM = 0.04;
const float SUN_UMBRA_EDGE = 0.06;
// A spot cools: its green and blue darken faster than its red (a power of
// its darkening per channel), so it is dark red, not brown
const vec3 SUN_SPOT_COOLING = vec3(1.0, 1.8, 2.6);

// The spots' band at a point (sun frame: z its pole): 5 to 35 degrees.
float sunSpotBand(vec3 p) {
    float z = abs(p.z);
    return smoothstep(0.06, 0.12, z) * (1.0 - smoothstep(0.52, 0.62, z));
}

// The surface's light at point p (its frame, unit), mu the cosine to the
// view, footprint a pixel's width at the disc's centre (radii; wider by 1 /
// mu toward the limb), against a smooth disc's: its magma (the first detail
// scales: granules, supergranules, finer granules; at its clock,
// uMagmaPhase; its colours, 1 in brightness on average however many are
// faded) and its spots (spots:
// threshold, in [0, 1], faculae gain, cover; the faculae from detail 2).
vec3 sunSurface(vec3 p, float mu, float footprint, int detail, vec4 spots, uint seed) {
    float wide = footprint / max(mu, 0.05);
    vec3 light = magmaLight(magmaHeat(p, p, wide, detail), detail);
    // Spots in their bands; faculae round them, bright toward the limb.
    float band = sunSpotBand(p);
    if (band > 0.0 && spots.z > 0.0) {
        float n = valueFbm(p * SUN_SPOT_FREQUENCY, seed + 31u, SUN_SPOT_OCTAVES);
        float threshold = spots.x;
        float penumbra = smoothstep(threshold + SUN_PENUMBRA_FROM,
                                    threshold + SUN_PENUMBRA_FROM + SUN_PENUMBRA_EDGE, n)
                         * band;
        float umbra = smoothstep(threshold + SUN_UMBRA_FROM,
                                 threshold + SUN_UMBRA_FROM + SUN_UMBRA_EDGE, n) * band;
        float spotted = mix(1.0, SUN_PENUMBRA, penumbra) * mix(1.0, SUN_UMBRA, umbra);
        float mean = 1.0 - band * spots.z * SUN_SPOT_MEAN_DARK;
        float kept = sunFadeIn(SUN_SPOT_SIZE, wide);
        light *= pow(vec3(mix(mean, spotted, kept)), SUN_SPOT_COOLING);
        if (detail >= 2) {
            float faculae = (smoothstep(threshold - 0.08, threshold - 0.02, n) * band
                             - penumbra) * (1.0 - mu) * (1.0 - mu);
            light += spots.y * kept * max(faculae, 0.0);
        }
    }
    return light;
}

// Abramowitz & Stegun 7.1.26: erfc(x) = sunErfcP(x) exp(-x^2), x >= 0,
// within 1.5e-7.
float sunErfcP(float x) {
    float t = 1.0 / (1.0 + 0.3275911 * x);
    return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
           + t * (-1.453152027 + t * 1.061405429))));
}

// The chromosphere: an exponential layer over the surface, its light
// falling by e every height (radii) up. Its column along a ray of impact h
// whose closest approach is tc ahead of the camera, from the camera on,
// against the limb's seen from afar: sqrt(h) exp(-(h - 1) / height) whole
// (r ~ h + s^2 / 2h along it), times the share ahead of the camera,
// erfc(-tc / sqrt(2 h height)) / 2: whole from afar, and seen from inside
// the layer or near it as well (a ray climbing from a near camera, its
// closest approach behind it, under a radius). 0 into the disc ahead.
// Box-filtered over a pixel's footprint (radii) where it is wide.
float sunChromosphere(float h, float tc, float height, float footprint) {
    float hh = max(h, 1e-3);
    float x = -tc / sqrt(2.0 * hh * height);
    float ax = abs(x);
    if (footprint < height / 16.0) {
        if (h < 1.0 && tc > 0.0) {
            return 0.0;
        }
        // the share's exponent joined to the layer's: no overflow under
        // the limb, where exp(-(h - 1) / height) is huge
        float layer = -(hh - 1.0) / height;
        float tail = 0.5 * sunErfcP(ax) * exp(min(layer - ax * ax, 80.0));
        float whole = exp(min(layer, 80.0));
        return sqrt(hh) * (x >= 0.0 ? tail : whole - tail);
    }
    float lo = max(h - 0.5 * footprint, 1.0);
    float hi = h + 0.5 * footprint;
    if (hi <= lo) {
        return 0.0;
    }
    float column = height * (exp(-(lo - 1.0) / height) - exp(-(hi - 1.0) / height));
    float tail = 0.5 * sunErfcP(ax) * exp(-ax * ax);
    return sqrt(max(h, 1.0)) * column / footprint * (x >= 0.0 ? tail : 1.0 - tail);
}

// The prominences' column (radii of density) along a ray of impact h (from
// the limb out to the shell's top, top radii) and closest approach tc: flames
// of an fbm of the direction, thinning with height, marched in steps;
// threshold and mean (its share past threshold: what a pixel too wide for
// them shows) from the look; footprint a pixel's width there (radii).
const float SUN_PROMINENCE_FREQUENCY = 14.0;
// Their fbm of direction (valueFbm(dir * SUN_PROMINENCE_FREQUENCY, seed + 71u,
// 2)), baked in a cube map: one fetch a step for its sixteen hashes
uniform samplerCube uProminenceNoise;
const float SUN_PROMINENCE_TAPER = 0.5;  // the threshold's rise a radius up
const float SUN_PROMINENCE_SIZE = 0.03;  // their width, radii (the fade)
// A ray's steps follow the angle it sweeps round the sun inside the shell
// (a near camera's climbing ray: tens of degrees): one this many radians
// apart, from steps up to SUN_PROMINENCE_MAX_STEPS times them
const float SUN_PROMINENCE_STEP_ANGLE = 0.008;
const int SUN_PROMINENCE_MAX_STEPS = 8;

// The steps a ray from ta to tb takes for a setting of steps.
int sunProminenceSteps(vec3 o, vec3 d, float ta, float tb, int steps) {
    float swept = acos(clamp(dot(normalize(o + d * ta), normalize(o + d * tb)), -1.0, 1.0));
    int wanted = int(ceil(swept / SUN_PROMINENCE_STEP_ANGLE));
    return clamp(wanted, steps, SUN_PROMINENCE_MAX_STEPS * steps);
}
float sunProminences(vec3 o, vec3 d, float h, float tc, float threshold, float mean,
                     float top, float footprint, int steps, uint seed) {
    // Into the disc ahead: behind it. A ray leaving the sun (its closest
    // approach behind the camera, under a radius from a camera near it)
    // crosses the shell all the same (they were cut there, a flat line).
    if ((h < 1.0 && tc > 0.0) || h >= top || steps <= 0) {
        return 0.0;
    }
    float half_ = sqrt(top * top - h * h);
    float ta = max(tc - half_, 0.0);
    float tb = tc + half_;
    if (tb <= ta) {
        return 0.0;
    }
    float kept = sunFadeIn(SUN_PROMINENCE_SIZE, footprint);
    steps = sunProminenceSteps(o, d, ta, tb, steps);
    float dt = (tb - ta) / float(steps);
    float column = 0.0;
    for (int i = 0; i < steps; ++i) {
        vec3 q = o + d * (ta + (float(i) + 0.5) * dt);
        float r = length(q);
        float above = r - 1.0;
        float thinning = 1.0 - smoothstep(0.0, top - 1.0, above);
        float density = mean * thinning;
        if (kept > 0.0) {
            // the fbm of direction, baked (sun_surface.prominence_noise)
            float n = textureLod(uProminenceNoise, q, 0.0).r;
            float at = threshold + above * SUN_PROMINENCE_TAPER;
            density = mix(density, smoothstep(at, at + 0.1, n), kept);
        }
        column += density * dt;
    }
    return column;
}

// What is above the surface along a view ray, with its inputs (the sky's
// node: the impostor sets them; the sky draws it on its pixels, the impostor
// over its cap): the corona, the chromosphere and the prominences, as light
// (before the air in front), against the disc's light; coverage: the disc's
// share of the pixel (they are behind it).
uniform mat3  uSunFrame;         // world -> the sun's own frame (turned with it)
uniform int   uSunSeed;
// The corona (world_builder.sky.corona.shader_inputs; StarLook.corona)
uniform vec4  uCorona;           // falloff k, beta(k), the rays' contrast, reach (radii)
uniform vec4  uCoronaDipole;     // helmet, holes, cusp (radii), sheet width
uniform vec4  uCoronaShape;      // warp, plumes, tilt (radians)
uniform vec3  uCoronaColour;
uniform int   uCoronaField;      // 0 rays, 1 dipole
uniform int   uCoronaSeed;
uniform float uCoronaGain;       // at the limb, a share of the disc's light
uniform int   uCoronaSteps;
uniform vec2  uChromosphere;     // gain (0: none), scale height (radii)
uniform vec3  uChromosphereColour;  // its glow, against the disc's light
// The prominences' glow, against the disc's light
// (SunSurfaceLook.prominence_color)
uniform vec3  uProminenceColour;
uniform vec4  uProminence;       // gain, threshold, mean, top (radii)
uniform int   uProminenceSteps;

vec3 sunAboveAlong(vec3 dir, vec3 disc) {
    vec3 L = uSunDisc.xyz;
    float D = uSunDisc.w;
    float h = disc.z;
    if (D <= 1.0 || disc.x >= 1.0 || h >= max(uCorona.w, uProminence.w)) {
        return vec3(0.0);
    }
    // The camera from the sun's centre and the ray, in its own frame, its
    // radii; tc: the ray's closest approach to the centre.
    vec3 o = uSunFrame * (-L * D);
    vec3 ds = uSunFrame * dir;
    float tc = D * dot(dir, L);
    uint seed = uint(uSunSeed);
    float footprint = max(tc, 1e-3) * uSunPixelAngle;
    vec3 above = uCoronaGain * uCoronaColour
                 * sunCorona(o, ds, h, tc, uCorona, uCoronaDipole, uCoronaShape, uCoronaField,
                             uCoronaSteps, uint(uCoronaSeed));
    if (uChromosphere.x > 0.0) {
        above += uChromosphere.x * uChromosphereColour
                 * sunChromosphere(h, tc, uChromosphere.y, footprint);
    }
    above += uProminence.x * uProminenceColour
             * sunProminences(o, ds, h, tc, uProminence.y, uProminence.z, uProminence.w,
                              footprint, uProminenceSteps, seed);
    return above * (1.0 - disc.x);
}

#endif
