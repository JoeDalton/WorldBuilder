// Atmospheres: aerial perspective, sky colour and sunlight.
//
// Include with #pragma include (relative to the including shader). Bind the
// uniforms with world_builder.atmosphere.Atmospheres.bind(node).
//
// Each atmosphere is an exponential Rayleigh + Mie medium around a sphere. A
// view ray is marched in ATMO_STEPS samples through each atmosphere it
// crosses; at every sample, the sunlight's transmittance comes from a table
// (atmoTransmittance: the analytic Chapman optical depth, precomputed). The
// planet's shadow is found analytically along the ray, and each sample counts
// the lit share of its stretch, so the shadow's edge moves smoothly
// (all-or-nothing samples drew hard bands across the dusk sky). Single
// scattering, plus the light scattered more than once from a table
// (atmoMultiple: Hillaire 2020's approximation; world_builder.atmosphere.tables).
// Lengths in metres, positions relative to
// each planet's centre. Each sample's sunlight is eclipsed by the other
// bodies (shadows.glsl), and the multiply scattered light dims with it.

#pragma include "../../shadows/shaders/shadows.glsl"

#define MAX_ATMOSPHERES 2

uniform int  uAtmoCount;
// Samples per atmosphere along a view ray: per pixel, and in the per-vertex
// marches (stars, cloud billboards). Quality knobs
// (world_builder.atmosphere.AtmosphereSettings).
uniform int  uAtmoSteps;
uniform int  uAtmoVertexSteps;
#define ATMO_STEPS uAtmoSteps
// xyz: camera relative to the planet centre; w: |cam|^2 - top^2 (float64 on
// the CPU: as a float32 difference of squares it would be noise).
uniform vec4 uAtmoCam[MAX_ATMOSPHERES];
// x: ground radius, y: top radius, z: Rayleigh scale height, w: Mie scale
// height.
uniform vec4 uAtmoShape[MAX_ATMOSPHERES];
// rgb: Rayleigh scattering per metre at the ground; a: Mie scattering.
uniform vec4 uAtmoScatter[MAX_ATMOSPHERES];
// x: Mie extinction per metre, y: Mie anisotropy g, z: sun intensity,
// w: |cam|^2 - ground^2 (float64 on the CPU).
uniform vec4 uAtmoMie[MAX_ATMOSPHERES];
// x: the multiply scattered light's scale (1 physical; atmoMultiple); y: the
// slant path's curvature scale (atmoDepthToward), >= 1; z: the ozone layer's
// peak altitude, w: its half-width (a tent).
uniform vec4 uAtmoExtra[MAX_ATMOSPHERES];
// rgb: the ozone's absorption per metre at its peak.
uniform vec4 uAtmoOzone[MAX_ATMOSPHERES];
// The shadow body (shadows.glsl) whose air each atmosphere is: its own
// planet does not eclipse it (that is atmoShadow's work), -1 none. Bound by
// world_builder.shadows.Shadows.
uniform int uAtmoBody[MAX_ATMOSPHERES];
// The transmittance tables (world_builder.atmosphere.tables), every
// atmosphere's, stacked along v: atmoTransmittance.
uniform sampler2D uAtmoTransmittance;
const vec2 ATMO_TRANSMITTANCE_SIZE = vec2(256.0, 64.0);
// The multiple-scattering tables (Hillaire's Psi_ms), stacked the same way:
// atmoMultiple.
uniform sampler2D uAtmoMultiple;
const vec2 ATMO_MULTIPLE_SIZE = vec2(32.0, 32.0);
// The aerial-perspective cells (world_builder.atmosphere.aerial): what
// atmosphereAlong gives from the camera to each cell of a 32 x 32 x 32 grid
// over the main camera's view, baked each frame; an atlas of its 32 slices,
// 8 x 4 tiles of 32 x 32, in-scatter in the lower half (rows 0-127),
// transmittance in the upper. applyAtmospheres reads it (aerialAlong).
uniform sampler2D uAerial;
uniform int uAerialOn;
// A camera-relative world point to the main camera's clip space.
uniform mat4 uAerialToClip;
// x: where the slices start, y: their length (slice k ends at
// x + y ((k + 1) / 32)^2).
uniform vec4 uAerialRange;
const float AERIAL_CELLS = 32.0;
const vec2 AERIAL_ATLAS = vec2(256.0, 256.0);

const float ATMO_PI = 3.14159265;
// A sight line takes every sample once it climbs this many Mie scale heights,
// or is this many long (atmoSegment); fewer below. Measured against always
// taking them all: within one 8-bit level of colour.
const float ATMO_FULL_CLIMB = 2.0;
const float ATMO_FULL_LENGTH = 32.0;
// The most samples a segment takes (AtmosphereSettings' range).
const int ATMO_MAX_STEPS = 16;

// exp(y^2) erfc(y) for y >= 0, within 0.33 %.
vec2 atmoErfcx(vec2 y) {
    return 1.0 / (1.1635781 * y + sqrt(0.3707296 * y * y + 1.0));
}

// Chapman function for a ray leaving radius x (in scale heights) at an angle
// whose cosine is >= 0: optical depth / (scale height * local density).
vec2 atmoChapman(vec2 x, float cosChi) {
    return sqrt(1.5707963 * x) * atmoErfcx(sqrt(0.5 * x) * cosChi);
}

// Optical depth (density-weighted metres) from radius r toward a direction
// at cosine cosChi from the vertical, through layers of scale heights H (x:
// Rayleigh, y: Mie, which share everything but the scale height) over a
// ground of radius R. Huge if the planet is in the way. curve >= 1 takes the
// slant through the air as over a planet that many times larger: the same
// overhead, longer near the horizon (redder sunsets on a small planet;
// atmosphere.AtmosphereParams.sunset_radius).
vec2 atmoDepthToward(float r, float cosChi, float R, vec2 H, float curve) {
    vec2 density = exp(-(r - R) / H);
    vec2 k = curve / H;
    if (cosChi >= 0.0) {
        return H * density * atmoChapman(r * k, cosChi);
    }
    float sinChi = sqrt(max(0.0, 1.0 - cosChi * cosChi));
    float tangent = r * sinChi;  // closest approach to the centre
    if (tangent < R) {
        return vec2(1e9);
    }
    // Both sides of the tangent point, minus the side behind the start. At
    // the tangent the ray is horizontal: Chapman is sqrt(pi x / 2) there.
    return H * (2.0 * exp(-(tangent - R) / H) * sqrt(1.5707963 * (tangent * k))
                - density * atmoChapman(r * k, -cosChi));
}

// Sunlight reaching radius r from a direction at cosine mu from the vertical
// through atmosphere i: atmoDepthToward's transmittance (the sunset_radius
// curvature with it), from its table (Bruneton's (r, mu) mapping,
// tables.transmittance_uv). 0 into the ground; r clamped to the air.
// Differences of squares are factored: as float32 r^2 - R^2 near the ground
// would be noise.
// rgb: that, a: the ozone's optical depth along the way, km (with the rgb).
vec4 atmoTransmittanceTexel(int i, float r, float mu) {
    float R = uAtmoShape[i].x;
    float top = uAtmoShape[i].y;
    r = clamp(r, R, top);
    float rho2 = (r - R) * (r + R);
    float rmu = r * mu;
    if (mu < 0.0 && rmu * rmu > rho2) {
        return vec4(0.0);  // the ground is in the way
    }
    float H = sqrt((top - R) * (top + R));
    float rho = sqrt(rho2);
    float d = max(-rmu + sqrt(max((top - r) * (top + r) + rmu * rmu, 0.0)), 0.0);
    float dMin = top - r;
    float xMu = clamp((d - dMin) / max(rho + H - dMin, 1e-3), 0.0, 1.0);
    vec2 size = ATMO_TRANSMITTANCE_SIZE;
    vec2 uv = vec2((0.5 + xMu * (size.x - 1.0)) / size.x,
                   (float(i) * size.y + 0.5 + rho / H * (size.y - 1.0))
                       / (size.y * float(MAX_ATMOSPHERES)));
    return texture(uAtmoTransmittance, uv);
}

vec3 atmoTransmittance(int i, float r, float mu) {
    return atmoTransmittanceTexel(i, r, mu).rgb;
}

// The ozone layer's density over its peak's at radius r (a tent).
float atmoOzone(int i, float r) {
    vec4 extra = uAtmoExtra[i];
    return max(0.0, 1.0 - abs(r - uAtmoShape[i].x - extra.z) / extra.w);
}

// Light scattered more than once reaching radius r of atmosphere i with the
// sun at cosine muS from the vertical, per unit of scattering and sunlight
// (tables.multiple_table): a sample's share is this times its scattering
// coefficient, with no phase function.
vec3 atmoMultiple(int i, float r, float muS) {
    vec4 shape = uAtmoShape[i];
    vec2 x = clamp(vec2(muS * 0.5 + 0.5, (r - shape.x) / (shape.y - shape.x)), 0.0, 1.0);
    vec2 size = ATMO_MULTIPLE_SIZE;
    vec2 uv = vec2((0.5 + x.x * (size.x - 1.0)) / size.x,
                   (float(i) * size.y + 0.5 + x.y * (size.y - 1.0))
                       / (size.y * float(MAX_ATMOSPHERES)));
    return texture(uAtmoMultiple, uv).rgb;
}

// Entry and exit distances along a ray from o (relative to the centre) with
// |o|^2 - radius^2 = c; false if it misses.
bool atmoSphere(vec3 o, vec3 dir, float c, out float t0, out float t1) {
    float b = dot(o, dir);
    float disc = b * b - c;
    if (disc <= 0.0) {
        return false;
    }
    float q = b >= 0.0 ? -b - sqrt(disc) : -b + sqrt(disc);  // stable roots
    t0 = q;
    t1 = c / q;
    if (t0 > t1) {
        float t = t0; t0 = t1; t1 = t;
    }
    return true;
}

// Where a ray from o (relative to the centre) is in the planet's shadow: a
// cylinder of radius R along the sun's axis, behind the planet. Returns
// [s0, s1], empty when s0 >= s1.
vec2 atmoShadow(vec3 o, vec3 dir, vec3 sunDir, float R) {
    vec3 op = o - sunDir * dot(o, sunDir);
    vec3 dp = dir - sunDir * dot(dir, sunDir);
    float a = dot(dp, dp);
    float b = dot(op, dp);
    float c = dot(op, op) - R * R;
    vec2 s;
    if (a < 1e-10) {  // along the axis: in it everywhere or nowhere
        s = c < 0.0 ? vec2(-1e30, 1e30) : vec2(1e30, -1e30);
    } else {
        float disc = b * b - a * c;
        if (disc <= 0.0) {
            return vec2(1e30, -1e30);
        }
        float root = sqrt(disc);
        s = vec2(-b - root, -b + root) / a;
    }
    float along = dot(dir, sunDir);
    float start = dot(o, sunDir);
    if (abs(along) < 1e-9) {
        if (start >= 0.0) {
            s = vec2(1e30, -1e30);
        }
    } else if (along > 0.0) {
        s.y = min(s.y, -start / along);
    } else {
        s.x = max(s.x, -start / along);
    }
    return s;
}

// The aerial cells' bake sets it: a ray goes on through the ground, the air
// held at the ground's density, so the cells past a point on the ground
// continue its value smoothly (stopped there, the slice past the ground held
// the ground's value, and a point between two slices was interpolated toward
// it: up to ~10 % low near the camera). Everything else stops at the ground.
bool atmoThroughGround = false;

#ifdef ATMO_GOD_RAYS
// The share of the direct sun the clouds and the mountains leave a point p of
// atmosphere i's planet frame, toward sunDir (god_rays.glsl, which the
// includer brings after the clouds' field): the bakes' god rays.
float atmoGodRays(int i, vec3 p, vec3 sunDir);
#endif

// One atmosphere's effect on the segment [0, tmax] of a view ray: what the
// background is multiplied by, and the light scattered toward the eye, from
// steps samples. near is where the segment starts (for ordering several
// atmospheres).
void atmoSegment(int i, vec3 dir, float tmax, vec3 sunDir, int steps,
                 out vec3 transmittance, out vec3 inscatter, out float near) {
    transmittance = vec3(1.0);
    inscatter = vec3(0.0);
    near = 1e30;
    vec3 o = uAtmoCam[i].xyz;
    vec4 shape = uAtmoShape[i];
    float t0, t1;
    if (!atmoSphere(o, dir, uAtmoCam[i].w, t0, t1) || t1 <= 0.0) {
        return;
    }
    // Rays that reach the ground stop there (the sky below the horizon, and
    // anything drawn past it on the far side); not in the aerial cells' bake
    // (atmoThroughGround).
    float g0, g1;
    if (!atmoThroughGround
        && atmoSphere(o, dir, uAtmoMie[i].w, g0, g1) && g1 > 0.0 && g0 > 0.0) {
        tmax = min(tmax, g0);
    }
    t0 = max(t0, 0.0);
    t1 = min(t1, tmax);
    if (t1 <= t0) {
        return;
    }
    near = t0;
    float R = shape.x;
    float Hr = shape.z;
    float Hm = shape.w;
    vec3 betaR = uAtmoScatter[i].rgb;
    float betaM = uAtmoScatter[i].a;
    float betaMExt = uAtmoMie[i].x;

    // Fewer samples where the integrand barely changes: a sight line that
    // climbs little and is short against the Mie scale height (the tighter
    // one), such as to nearby ground.
    float tLow = clamp(-dot(o, dir), t0, t1);  // closest to the centre
    float climb = max(length(o + dir * t0), length(o + dir * t1))
                - length(o + dir * tLow);
    float span = max(climb / ATMO_FULL_CLIMB, (t1 - t0) / ATMO_FULL_LENGTH) / Hm;
    steps = clamp(int(ceil(float(steps) * span)), min(2, steps), max(steps, 1));
    float ds = (t1 - t0) / float(steps);
    vec2 shadow = atmoShadow(o, dir, sunDir, R);
    float multiple = uAtmoExtra[i].x;
    // Other bodies hiding the sun from each sample (at its centre, relative
    // to the camera), gathered first, and only where a shadow can reach
    // this air: inside the loop below the eclipse's code cost every pixel
    // ~0.5 ms a frame, eclipsed or not.
    bool eclipsable = eclipseCanReach(uAtmoBody[i]);
    float eclipses[ATMO_MAX_STEPS];
    if (eclipsable) {
        for (int k = 0; k < steps && k < ATMO_MAX_STEPS; ++k) {
            eclipses[k] = eclipseVisibility(dir * (t0 + (float(k) + 0.5) * ds), sunDir,
                                            uAtmoBody[i]);
        }
    }
    // The rings' shadow on the air: at a quarter and three quarters of the
    // segment, linear between (its edges are kilometres wide, the air's
    // light a smooth integral). Per sample it cost ~2.5 ms a frame with a
    // ring in the sky.
    bool ringed = uRingCount > 0;
    float ringNear = 1.0;
    float ringFar = 1.0;
    if (ringed) {
        ringNear = ringVisibility(dir * (t0 + 0.25 * (t1 - t0)), sunDir);
        ringFar = ringVisibility(dir * (t0 + 0.75 * (t1 - t0)), sunDir);
    }
    float depthR = 0.0;
    float depthM = 0.0;
    float depthO = 0.0;
    vec3 betaO = uAtmoOzone[i].rgb;
    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);
    vec3 sumMultiple = vec3(0.0);
    for (int k = 0; k < steps; ++k) {
        float ta = t0 + float(k) * ds;
        float tc = ta + 0.5 * ds;
        vec3 p = o + dir * tc;
        // Through the ground (the aerial cells' bake), the air at the ground's.
        float r = atmoThroughGround ? max(length(p), R) : length(p);
        float densityR = exp(-(r - R) / Hr) * ds;
        float densityM = exp(-(r - R) / Hm) * ds;
        float densityO = atmoOzone(i, r) * ds;
        depthR += 0.5 * densityR;
        depthM += 0.5 * densityM;
        depthO += 0.5 * densityO;
        // The lit share of this sample's stretch, and a lit point in it to
        // take the sun's depth at (just outside the shadow if the centre is
        // in it: there the sunlight grazes the ground, deep red, finite).
        float shaded = max(0.0, min(ta + ds, shadow.y) - max(ta, shadow.x));
        float lit = 1.0 - shaded / ds;
        float ts = tc;
        if (tc > shadow.x && tc < shadow.y) {
            ts = tc - shadow.x < shadow.y - tc ? shadow.x - 50.0 : shadow.y + 50.0;
        }
        vec3 ps = o + dir * ts;
        float rs = length(ps);
        float cosSun = dot(ps, sunDir) / rs;
        float eclipse = eclipsable ? eclipses[min(k, ATMO_MAX_STEPS - 1)] : 1.0;
        // The rings dim the direct sun, not the lit sky's fill.
        float ring = mix(ringNear, ringFar,
                         clamp(2.0 * (tc - t0) / (t1 - t0) - 0.5, 0.0, 1.0));
        // Back to the camera through the air.
        vec3 view = exp(-(betaR * depthR + betaMExt * depthM + betaO * depthO));
        vec3 direct = vec3(0.0);
        if (lit > 0.0) {
#ifdef ATMO_ANALYTIC_SUN
            float curve = max(uAtmoExtra[i].y, 1.0);
            vec2 sun = atmoDepthToward(rs, cosSun, R, vec2(Hr, Hm), curve);
            vec3 toSun = exp(-(betaR * sun.x + betaMExt * sun.y));
#else
            vec3 toSun = atmoTransmittance(i, rs, cosSun);
#endif
            direct = view * toSun * (lit * eclipse * ring);
#ifdef ATMO_GOD_RAYS
            direct *= atmoGodRays(i, ps, sunDir);
#endif
        }
        // Light scattered more than once (its table, lit by the sky above
        // through twilight and the planet's shadow; dimmed in an eclipse as
        // the sky's light is), isotropic, seen through the air back to the
        // camera.
        vec3 psi = atmoMultiple(i, r, dot(p, sunDir) / r)
                 * (multiple * mix(ECLIPSE_SKY_FLOOR, 1.0, eclipse));
        sumMultiple += view * psi * (betaR * densityR + betaM * densityM);
        sumR += direct * densityR;
        sumM += direct * densityM;
        depthR += 0.5 * densityR;
        depthM += 0.5 * densityM;
        depthO += 0.5 * densityO;
    }
    float mu = dot(dir, sunDir);
    float phaseR = 3.0 / (16.0 * ATMO_PI) * (1.0 + mu * mu);
    float g = uAtmoMie[i].y;
    float g2 = g * g;
    float phaseM = 3.0 / (8.0 * ATMO_PI) * (1.0 - g2) * (1.0 + mu * mu)
                 / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
    inscatter = uAtmoMie[i].z * (sumR * betaR * phaseR + sumM * betaM * phaseM
                                 + sumMultiple);
    transmittance = exp(-(betaR * depthR + betaMExt * depthM + betaO * depthO));
}

// One slice k of the aerial cells at a cell position (in cells), both
// halves.
void aerialSlice(float k, vec2 cell, out vec3 transmittance, out vec3 inscatter) {
    vec2 tile = vec2(mod(k, 8.0), floor(k / 8.0));
    vec2 uv = (tile * AERIAL_CELLS + cell) / AERIAL_ATLAS;
    inscatter = textureLod(uAerial, uv, 0.0).rgb;
    transmittance = textureLod(uAerial, uv + vec2(0.0, 0.5), 0.0).rgb;
}

// The air between the camera and a point at dist along dir, from the aerial
// cells: atmosphereAlong's, interpolated between cells. False where they hold
// none (not baked, outside the main camera's view, as the sea's reflection's
// rays, or beyond their reach, as a moon's: march then).
bool aerialAlong(vec3 dir, float dist, out vec3 transmittance, out vec3 inscatter) {
    transmittance = vec3(1.0);
    inscatter = vec3(0.0);
    if (uAerialOn == 0) {
        return false;
    }
    vec4 clip = uAerialToClip * vec4(dir, 1.0);
    if (clip.w <= 0.0) {
        return false;
    }
    vec2 ndc = clip.xy / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || dist > uAerialRange.x + uAerialRange.y) {
        return false;
    }
    vec2 cell = clamp((ndc * 0.5 + 0.5) * AERIAL_CELLS, 0.5, AERIAL_CELLS - 0.5);
    float s = sqrt(max(dist - uAerialRange.x, 0.0) / uAerialRange.y) * AERIAL_CELLS - 1.0;
    s = clamp(s, -1.0, AERIAL_CELLS - 1.0);
    float k = floor(s);
    float f = s - k;
    vec3 t0 = vec3(1.0);  // slice -1: the camera (or where the air begins)
    vec3 s0 = vec3(0.0);
    if (k >= 0.0) {
        aerialSlice(k, cell, t0, s0);
    }
    vec3 t1 = t0;
    vec3 s1 = s0;
    if (k + 1.0 < AERIAL_CELLS) {
        aerialSlice(k + 1.0, cell, t1, s1);
    }
    transmittance = mix(t0, t1, f);
    inscatter = mix(s0, s1, f);
    return true;
}

// Whether a view ray from the camera meets the ground of a planet with an
// atmosphere (the stars and the sun are behind it).
bool atmoHitsGround(vec3 dir) {
    for (int i = 0; i < MAX_ATMOSPHERES; ++i) {
        float g0, g1;
        if (i < uAtmoCount
            && atmoSphere(uAtmoCam[i].xyz, dir, uAtmoMie[i].w, g0, g1)
            && g0 > 0.0) {
            return true;
        }
    }
    return false;
}

// What every atmosphere along a view ray does to whatever lies at distance
// dist in direction dir: seen = background * transmittance + inscatter.
// Atmospheres are composed far to near (they normally do not overlap).
// steps: samples per atmosphere (ATMO_STEPS per pixel, the overload below;
// uAtmoVertexSteps per vertex).
void atmosphereAlong(vec3 dir, float dist, vec3 sunDir, int steps,
                     out vec3 transmittance, out vec3 inscatter) {
    transmittance = vec3(1.0);
    inscatter = vec3(0.0);
    if (uAtmoCount <= 0) {
        return;
    }
    vec3 t[MAX_ATMOSPHERES];
    vec3 s[MAX_ATMOSPHERES];
    float near[MAX_ATMOSPHERES];
    for (int i = 0; i < MAX_ATMOSPHERES; ++i) {
        if (i < uAtmoCount) {
            atmoSegment(i, dir, dist, sunDir, steps, t[i], s[i], near[i]);
        } else {
            t[i] = vec3(1.0);
            s[i] = vec3(0.0);
            near[i] = 1e30;
        }
    }
    int first = near[0] < near[1] ? 0 : 1;  // the nearer one
    int second = 1 - first;
    transmittance = t[first] * t[second];
    inscatter = s[first] + t[first] * s[second];
}

void atmosphereAlong(vec3 dir, float dist, vec3 sunDir,
                     out vec3 transmittance, out vec3 inscatter) {
    atmosphereAlong(dir, dist, sunDir, ATMO_STEPS, transmittance, inscatter);
}

// What every atmosphere but own (index, -1 none) along a view ray does to
// whatever lies at distance dist in direction dir: a planet's clouds take
// no air of their own planet in front of them (atmosphere.md, "Clouds at the
// horizon"), but another's, the camera's seen from its ground, as its
// terrain does. Marched (ATMO_STEPS; a ray missing one costs a sphere test).
// With MAX_ATMOSPHERES 2 at most one other: composed as found.
void otherAtmospheresAlong(int own, vec3 dir, float dist, vec3 sunDir,
                           out vec3 transmittance, out vec3 inscatter) {
    transmittance = vec3(1.0);
    inscatter = vec3(0.0);
    for (int i = 0; i < MAX_ATMOSPHERES; ++i) {
        if (i < uAtmoCount && i != own) {
            vec3 t, s;
            float near;
            atmoSegment(i, dir, dist, sunDir, ATMO_STEPS, t, s, near);
            inscatter += transmittance * s;
            transmittance *= t;
        }
    }
}

// What every atmosphere along a view ray does to whatever lies at distance
// dist in direction dir, once for several colours there (seen = colour *
// transmittance + inscatter, as applyAtmospheres): from the aerial volume
// where it holds the point, else marched (ATMO_STEPS).
void atmospheresSeen(vec3 dir, float dist, vec3 sunDir, out vec3 transmittance,
                     out vec3 inscatter) {
    if (uAtmoCount <= 0 || !aerialAlong(dir, dist, transmittance, inscatter)) {
        atmosphereAlong(dir, dist, sunDir, transmittance, inscatter);
    }
}

// The colour seen through every atmosphere along a view ray: background
// (linear radiance) at distance dist in direction dir from the camera.
vec3 applyAtmospheres(vec3 background, vec3 dir, float dist, vec3 sunDir) {
    if (uAtmoCount <= 0) {
        return background;
    }
    vec3 cellT, cellS;
    if (aerialAlong(dir, dist, cellT, cellS)) {
        return background * cellT + cellS;
    }
    vec3 transmittance[MAX_ATMOSPHERES];
    vec3 inscatter[MAX_ATMOSPHERES];
    float near[MAX_ATMOSPHERES];
    for (int i = 0; i < MAX_ATMOSPHERES; ++i) {
        if (i < uAtmoCount) {
            atmoSegment(i, dir, dist, sunDir, ATMO_STEPS, transmittance[i], inscatter[i],
                        near[i]);
        } else {
            transmittance[i] = vec3(1.0);
            inscatter[i] = vec3(0.0);
            near[i] = 1e30;
        }
    }
    vec3 colour = background;
    if (near[0] < near[1]) {  // the nearer atmosphere goes on last
        colour = colour * transmittance[1] + inscatter[1];
        colour = colour * transmittance[0] + inscatter[0];
    } else {
        colour = colour * transmittance[0] + inscatter[0];
        colour = colour * transmittance[1] + inscatter[1];
    }
    return colour;
}

// Sunlight reaching a point (relative to atmosphere i's centre) through that
// atmosphere: 1 above it, reddened near the terminator, 0 in the planet's
// shadow. Multiply the sun's colour by it. The sun is a disc
// (uSunAngularRadius, sun.glsl): within its radius of the geometric
// horizon, the share of it above (ownShadow's straight limb), seen through
// the air along the middle of that part. Atmospheres.transmittance_to_sun
// on the CPU.
vec3 atmoSunlight(int i, vec3 p, vec3 sunDir) {
    vec4 shape = uAtmoShape[i];
    float r = max(length(p), shape.x);
    float cosSun = dot(p, sunDir) / r;
    float share = 1.0;
    float a = uSunAngularRadius;
    float ratio = shape.x / r;
    float dip = acos(min(ratio, 1.0));  // the horizon under the horizontal
    float above = asin(clamp(cosSun, -1.0, 1.0)) + dip;  // the centre over it
    if (above < a) {
        float x = clamp(-above / a, -1.0, 1.0);
        share = 0.5 - (x * sqrt(1.0 - x * x) + asin(x)) / 3.14159265;
        if (share <= 0.0) {
            return vec3(0.0);
        }
        cosSun = sin(0.5 * (above + a) - dip);  // the visible part's middle
    }
    float curve = max(uAtmoExtra[i].y, 1.0);
    vec2 depth = atmoDepthToward(r, cosSun, shape.x, shape.zw, curve);
    float ozone = atmoTransmittanceTexel(i, r, cosSun).a * 1e3;  // km to metres
    return share * exp(-(uAtmoScatter[i].rgb * depth.x + uAtmoMie[i].x * depth.y
                         + uAtmoOzone[i].rgb * ozone));
}
