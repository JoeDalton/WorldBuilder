// The sun seen from the camera: its disc as a sphere, its surface's light and
// its glare (world_builder.sky.sun: the inputs, and the CPU twins disc_along
// and limb_darkening). The sky (sky.frag) draws the glare over its pixels,
// the sun impostor (sun.frag) the disc and the sky round it. Include with
// #pragma include.

#ifndef SUN_SURFACE_GLSL
#define SUN_SURFACE_GLSL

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

// pcg3d (Jarzynski & Olano 2020): three 32-bit hashes of three integers.
uvec3 sunHash(uvec3 v) {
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
vec3 sunHash01(vec3 cell, uint seed) {
    uvec3 v = uvec3(ivec3(cell)) + seed * uvec3(1u, 7919u, 104729u);
    return vec3(sunHash(v) >> 8u) * (1.0 / 16777216.0);
}

// Cellular noise: (F1, F2), the distances to the nearest two feature points
// (one a unit cell, kept to its middle half: the 2 x 2 x 2 cells nearest p
// then hold the nearest, 8 hashes instead of 27).
vec2 sunCells(vec3 p, uint seed) {
    vec3 c = floor(p - 0.5);
    vec3 f = p - c;
    float f1 = 8.0;
    float f2 = 8.0;
    for (int z = 0; z <= 1; ++z) {
        for (int y = 0; y <= 1; ++y) {
            for (int x = 0; x <= 1; ++x) {
                vec3 o = vec3(x, y, z);
                vec3 q = o + 0.25 + 0.5 * sunHash01(c + o, seed) - f;
                float d = dot(q, q);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return sqrt(vec2(f1, f2));
}

// Value noise in [0, 1], quintic between the lattice's hashes.
float sunValueNoise(vec3 p, uint seed) {
    vec3 c = floor(p);
    vec3 f = p - c;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float x00 = mix(sunHash01(c, seed).x, sunHash01(c + vec3(1, 0, 0), seed).x, u.x);
    float x10 = mix(sunHash01(c + vec3(0, 1, 0), seed).x, sunHash01(c + vec3(1, 1, 0), seed).x, u.x);
    float x01 = mix(sunHash01(c + vec3(0, 0, 1), seed).x, sunHash01(c + vec3(1, 0, 1), seed).x, u.x);
    float x11 = mix(sunHash01(c + vec3(0, 1, 1), seed).x, sunHash01(c + vec3(1, 1, 1), seed).x, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Octaves of value noise, each twice the frequency and half the weight,
// normalised to [0, 1].
float sunFbm(vec3 p, uint seed, int octaves) {
    float sum = 0.0;
    float weight = 0.5;
    float total = 0.0;
    for (int i = 0; i < octaves; ++i) {
        sum += weight * sunValueNoise(p, seed + uint(i));
        total += weight;
        p *= 2.0;
        weight *= 0.5;
    }
    return sum / total;
}

// A layer's share kept: its features cellRadii across against a pixel's
// footprint at the surface (radii): 0 under 1.5 pixels (drawn as its mean,
// no shimmer), all over 4.
float sunFadeIn(float cellRadii, float footprint) {
    return smoothstep(1.5, 4.0, cellRadii / max(footprint, 1e-9));
}

// A granule's brightness from its cells: bright centres, dark lanes.
const float SUN_GRANULE_MEAN = 0.4970;
float sunGranuleShape(vec2 cells) {
    return clamp((cells.y - cells.x) * 2.5, 0.0, 1.0);
}

// The supergranules' network: bright along their edges.
const float SUN_NETWORK_MEAN = 0.5630;
float sunNetworkShape(vec2 cells) {
    return 1.0 - smoothstep(0.0, 0.45, cells.y - cells.x);
}

// Sunspots and faculae: an fbm of the sphere's point, its spots where it
// passes threshold in their latitude bands.
const float SUN_SPOT_FREQUENCY = 9.0;
const int SUN_SPOT_OCTAVES = 3;
const float SUN_SPOT_SIZE = 0.03;        // a spot's width, radii (its fade)
const float SUN_PENUMBRA = 0.6;          // the penumbra's light
const float SUN_UMBRA = 0.35;            // the umbra's, of the penumbra's
const float SUN_SPOT_MEAN_DARK = 0.5;    // a spot's mean darkening (sub-pixel)

// The spots' band at a point (sun frame: z its pole): 5 to 35 degrees.
float sunSpotBand(vec3 p) {
    float z = abs(p.z);
    return smoothstep(0.06, 0.12, z) * (1.0 - smoothstep(0.52, 0.62, z));
}

// The surface's light at point p (its frame, unit), mu the cosine to the
// view, footprint a pixel's width at the disc's centre (radii; wider by 1 /
// mu toward the limb), against a smooth disc's: granulation (granules:
// frequency, contrast; time: the two seeds' first, and the crossfade),
// supergranules (network: frequency, contrast), spots (spots: threshold, in
// [0, 1], faculae gain, cover), detail 1 to 3 (2: the network and faculae,
// 3: a finer granulation octave).
float sunSurface(vec3 p, float mu, float footprint, int detail, vec4 granules,
                 vec2 time, vec4 spots, uint seed) {
    float wide = footprint / max(mu, 0.05);
    float light = 1.0;
    // Granulation: a pattern held most of a granule's life, then
    // crossfaded into the next seed's (time.y: 0 held, to 1).
    float fade = sunFadeIn(1.0 / granules.x, wide);
    if (fade > 0.0) {
        uint a = uint(time.x) + seed * 131u;
        vec3 q = p * granules.x;
        float g = sunGranuleShape(sunCells(q, a));
        if (time.y > 0.0) {
            g = mix(g, sunGranuleShape(sunCells(q, a + 1u)), time.y);
        }
        light *= 1.0 + granules.y * fade * (g / SUN_GRANULE_MEAN - 1.0);
        if (detail >= 3) {
            float fine = sunFadeIn(0.5 / granules.x, wide);
            if (fine > 0.0) {
                float h = sunGranuleShape(sunCells(2.0 * q, a + 7u));
                if (time.y > 0.0) {
                    h = mix(h, sunGranuleShape(sunCells(2.0 * q, a + 8u)), time.y);
                }
                light *= 1.0 + 0.5 * granules.y * fine * (h / SUN_GRANULE_MEAN - 1.0);
            }
        }
    }
    if (detail >= 2) {
        float net = sunFadeIn(1.0 / granules.z, wide);
        if (net > 0.0) {
            float n = sunNetworkShape(sunCells(p * granules.z, seed + 17u));
            light *= 1.0 + granules.w * net * (n / SUN_NETWORK_MEAN - 1.0);
        }
    }
    // Spots in their bands; faculae round them, bright toward the limb.
    float band = sunSpotBand(p);
    if (band > 0.0 && spots.z > 0.0) {
        float n = sunFbm(p * SUN_SPOT_FREQUENCY, seed + 31u, SUN_SPOT_OCTAVES);
        float threshold = spots.x;
        float penumbra = smoothstep(threshold, threshold + 0.015, n) * band;
        float umbra = smoothstep(threshold + 0.03, threshold + 0.045, n) * band;
        float spotted = mix(1.0, SUN_PENUMBRA, penumbra) * mix(1.0, SUN_UMBRA, umbra);
        float mean = 1.0 - band * spots.z * SUN_SPOT_MEAN_DARK;
        float kept = sunFadeIn(SUN_SPOT_SIZE, wide);
        light *= mix(mean, spotted, kept);
        if (detail >= 2) {
            float faculae = (smoothstep(threshold - 0.08, threshold - 0.02, n) * band
                             - penumbra) * (1.0 - mu) * (1.0 - mu);
            light += spots.y * kept * max(faculae, 0.0);
        }
    }
    return light;
}

// The chromosphere: a shell from the surface to 1 + width radii, its light
// as the column through it at impact h (radii), box-filtered over a pixel's
// footprint there; 1 at the limb.
float sunChromosphere(float h, float width, float footprint) {
    float a = 1.0 + width;
    float peak = 2.0 * sqrt(a * a - 1.0);
    if (footprint < width / 16.0) {
        return h < 1.0 || h > a ? 0.0 : 2.0 * sqrt(a * a - h * h) / peak;
    }
    float lo = max(h - 0.5 * footprint, 1.0);
    float hi = min(h + 0.5 * footprint, a);
    if (hi <= lo) {
        return 0.0;
    }
    // The column's integral, 2 F with F(x) = (x sqrt(a^2 - x^2) + a^2
    // asin(x / a)) / 2, asin(x / a) = pi / 2 - 2 asin(sqrt((a - x) / 2a)):
    // stable near the shell's top, where asin(x / a) is not in float32.
    float uhi = a - hi;
    float ulo = a - lo;
    float fhi = hi * sqrt(uhi * (a + hi)) - 2.0 * a * a * asin(sqrt(uhi / (2.0 * a)));
    float flo = lo * sqrt(ulo * (a + lo)) - 2.0 * a * a * asin(sqrt(ulo / (2.0 * a)));
    return (fhi - flo) / (footprint * peak);
}

// The corona's light along a ray, against what it is at the limb seen from
// afar (1): its brightness falls as r^-k, so along a ray of impact h > 1
// (radii) and closest approach at tc (from the camera) it is h^(1-k) times
// the integral of cos^(k-2) over the angle theta (s = h tan theta) from the
// camera's to the far end, over beta (that integral whole): steps of it,
// exact for a far camera. Streamers: an fbm of the direction where the ray
// passes nearest the sun in front of the camera (o: the camera from the
// sun's centre, d: the ray, sun frame), as much as streamers says (once a
// ray: its brightest part); reach: where it has faded out.
float sunCorona(vec3 o, vec3 d, float h, float tc, vec4 corona, int steps, uint seed) {
    float k = corona.x;
    // Into the disc (h <= 1 ahead of the camera): the disc's light. A ray
    // leaving the sun (its closest approach behind the camera) has the
    // corona in front whatever its h: no edge at h = 1 there.
    if ((h <= 1.0 && tc > 0.0) || h >= corona.w || steps <= 0) {
        return 0.0;
    }
    h = max(h, 1e-4);
    float t0 = atan(-tc, h);
    float t1 = 0.5 * 3.14159265;
    float span = (t1 - t0) / float(steps);
    float sum = 0.0;
    for (int i = 0; i < steps; ++i) {
        float theta = t0 + (float(i) + 0.5) * span;
        sum += pow(cos(theta), k - 2.0);
    }
    vec3 q = o + d * max(tc, 0.0);
    vec3 dirq = normalize(q);
    float n = sunFbm(dirq * 4.0 + vec3(0.0, 0.0, 0.3 * length(q)), seed + 53u, 2);
    float equator = 1.0 - abs(dirq.z);
    float streamer = max(1.0 + corona.z * (2.0 * n - 1.0 + 0.5 * (equator - 0.5)), 0.0);
    float light = pow(h, 1.0 - k) * sum * span / corona.y * streamer;
    return light * (1.0 - smoothstep(0.7 * corona.w, corona.w, h));
}

// The prominences' column (radii of density) along a ray of impact h (from
// the limb out to the shell's top, top radii) and closest approach tc: flames
// of an fbm of the direction, thinning with height, marched in steps;
// threshold and mean (its share past threshold: what a pixel too wide for
// them shows) from the look; footprint a pixel's width there (radii).
const float SUN_PROMINENCE_FREQUENCY = 14.0;
const float SUN_PROMINENCE_TAPER = 0.5;  // the threshold's rise a radius up
const float SUN_PROMINENCE_SIZE = 0.03;  // their width, radii (the fade)
float sunProminences(vec3 o, vec3 d, float h, float tc, float threshold, float mean,
                     float top, float footprint, int steps, uint seed) {
    if (h < 1.0 || h >= top || steps <= 0) {
        return 0.0;
    }
    float half_ = sqrt(top * top - h * h);
    float ta = max(tc - half_, 0.0);
    float tb = tc + half_;
    if (tb <= ta) {
        return 0.0;
    }
    float kept = sunFadeIn(SUN_PROMINENCE_SIZE, footprint);
    float dt = (tb - ta) / float(steps);
    float column = 0.0;
    for (int i = 0; i < steps; ++i) {
        vec3 q = o + d * (ta + (float(i) + 0.5) * dt);
        float r = length(q);
        float above = r - 1.0;
        float thinning = 1.0 - smoothstep(0.0, top - 1.0, above);
        float density = mean * thinning;
        if (kept > 0.0) {
            float n = sunFbm(q / r * SUN_PROMINENCE_FREQUENCY, seed + 71u, 2);
            float at = threshold + above * SUN_PROMINENCE_TAPER;
            density = mix(density, smoothstep(at, at + 0.1, n), kept);
        }
        column += density * dt;
    }
    return column;
}

// What is above the surface along a view ray, with its inputs (the sky's
// node: the impostor sets them; the sky draws it on its pixels, the impostor
// over its cap): the corona, the chromosphere and prominences, as light
// (before the air in front), against the disc's light; coverage: the disc's
// share of the pixel (they are behind it).
uniform mat3  uSunFrame;         // world -> the sun's own frame (turned with it)
uniform int   uSunSeed;
uniform vec4  uCorona;           // falloff k, beta(k), streamers, reach (radii)
uniform float uCoronaGain;       // at the limb, a share of the disc's light
uniform int   uCoronaSteps;
uniform vec2  uChromosphere;     // gain, height (radii)
uniform vec4  uProminence;       // gain, threshold, mean, top (radii)
uniform int   uProminenceSteps;

// The chromosphere's and the prominences' light (H-alpha red), against the
// disc's
const vec3 SUN_CHROMOSPHERE_COLOUR = vec3(1.0, 0.32, 0.42);
const vec3 SUN_PROMINENCE_COLOUR = vec3(1.0, 0.28, 0.34);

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
    vec3 above = vec3(uCoronaGain * sunCorona(o, ds, h, tc, uCorona, uCoronaSteps, seed));
    if (tc > 0.0) {  // the rim ahead of the camera (behind it: none)
        above += uChromosphere.x * sunChromosphere(h, uChromosphere.y, footprint)
                 * SUN_CHROMOSPHERE_COLOUR;
    }
    above += uProminence.x * SUN_PROMINENCE_COLOUR
             * sunProminences(o, ds, h, tc, uProminence.y, uProminence.z, uProminence.w,
                              footprint, uProminenceSteps, seed);
    return above * (1.0 - disc.x);
}

#endif
