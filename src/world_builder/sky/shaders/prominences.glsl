// The star's prominences (world_builder.sky.prominences: their look, their
// lifecycle, what they are given and the NumPy twins of these functions):
// arches, arcades of them and hedgerows, each a volume of fine threads in
// the star's frame (radii), marched along a view ray inside its bounding
// sphere. Include with #pragma include.

#ifndef PROMINENCES_GLSL
#define PROMINENCES_GLSL

// Each instance's 7 vec4s (prominences.Instance.pack): centre, radius;
// chord axis, the feet's angle; plane normal, tube radius; kind, loops,
// spacing, envelope; bounding centre, radius; noise offset, twist; flow,
// sagitta.
uniform vec4  uProm[84];
uniform int   uPromCount;
uniform vec4  uPromLook;         // threads, thread contrast, foot glow, the threads' mean
uniform float uPromOpacity;      // optical depth a radius of full density through
uniform sampler3D uPromVolume;   // the magma's noise volume (A: its height)

const int   PROM_VEC4S = 7;
const float PROM_VOLUME = 128.0;
const float PROM_THREAD_TEXELS = 4.0;
const float PROM_ELONGATION = 12.0;
const float PROM_THREAD_LO = 0.50;
const float PROM_THREAD_HI = 0.60;
// A ray takes at most this many times the steps through one
const int   PROM_MAX_STEPS = 8;

// A thread's light against its mean: the noise volume's height through a
// step, read at tex (texels), faded to its mean where a thread is narrower
// than its pixels (kept), contrast mixing it with a smooth 1.
float promThreads(vec3 tex, float kept) {
    float h = textureLod(uPromVolume, tex / PROM_VOLUME, 0.0).a;
    float thread = smoothstep(PROM_THREAD_LO, PROM_THREAD_HI, h);
    float t = mix(uPromLook.w, thread, kept) / uPromLook.w;
    return mix(1.0, t, uPromLook.y);
}

// Instance i's density at q (the star's frame, radii; full: 1) and its
// glow (brighter toward the feet), a pixel footprint wide there (radii):
// vec2(density, glow). A tube narrower than its pixels is widened to them,
// its density thinned as much (its column kept: no shimmer far away).
vec2 prominenceDensity(int i, vec3 q, float footprint) {
    int at = i * PROM_VEC4S;
    vec4 a = uProm[at];
    vec4 b = uProm[at + 1];
    vec4 c = uProm[at + 2];
    vec4 k = uProm[at + 3];
    vec4 nz = uProm[at + 5];
    vec4 f = uProm[at + 6];
    vec3 axis = b.xyz;
    vec3 normal = c.xyz;
    vec3 up = cross(normal, axis);
    float footAngle = b.w;
    float w = c.w;
    float wide = max(w, 1.5 * footprint);
    float thin = w / wide;
    vec3 rel = q - a.xyz;
    float d = dot(rel, normal);
    float x = dot(rel, axis);
    float y = dot(rel, up);
    float phi = atan(x, y);  // 0 at the top
    float across = uPromLook.x * PROM_THREAD_TEXELS / (2.0 * w);  // texels a radius
    float along = across / PROM_ELONGATION;
    float kept = smoothstep(1.5, 4.0, 2.0 * w / uPromLook.x / max(footprint, 1e-9));
    int kind = int(k.x + 0.5);
    if (kind == 2) {  // a hedgerow: the sheet under the arc
        float rho = length(vec2(x, y)) - a.w;
        float height = length(q) - 1.0;
        if (rho >= 0.0 || abs(phi) >= footAngle || height <= 0.0) {
            return vec2(0.0);
        }
        float shape = (1.0 - smoothstep(0.5 * wide, wide, abs(d)))
                      * smoothstep(0.0, 0.2 * f.y, -rho);
        if (shape <= 0.0) {
            return vec2(0.0);
        }
        vec3 tex = nz.xyz + vec3(x * across, d * across, height * along + f.x);
        float density = shape * thin * promThreads(tex, kept) * k.w;
        float glow = 1.0 + uPromLook.z * (1.0 - clamp(height / f.y, 0.0, 1.0));
        return vec2(density, glow);
    }
    // an arch, or an arcade's nearest loop (side by side along the normal)
    if (k.y > 1.5) {
        float half_ = 0.5 * (k.y - 1.0);
        float j = clamp(floor(d / k.z + half_ + 0.5), 0.0, k.y - 1.0) - half_;
        d -= j * k.z;
    }
    float u = (phi + footAngle) / (2.0 * footAngle);
    if (u <= 0.0 || u >= 1.0) {
        return vec2(0.0);
    }
    float rho = length(vec2(x, y)) - a.w;
    float shape = 1.0 - smoothstep(0.5 * wide, wide, length(vec2(rho, d)));
    if (shape <= 0.0) {
        return vec2(0.0);
    }
    float s = min(u, 1.0 - u);  // 0 at the feet, 0.5 at the top
    float twist = nz.w * (u - 0.5);
    vec2 section = mat2(cos(twist), sin(twist), -sin(twist), cos(twist)) * vec2(rho, d);
    float fromFoot = 2.0 * s * footAngle * a.w;  // radii along the arc
    vec3 tex = nz.xyz + vec3(section * across, fromFoot * along + f.x);
    float density = shape * thin * promThreads(tex, kept) * k.w;
    return vec2(density, 1.0 + uPromLook.z * (1.0 - 2.0 * s));
}

// The prominences along a ray from o (the camera, the star's frame, radii)
// along d (unit) to tEnd (the surface ahead, or far): vec2(their light, a
// radius of full density and glow 1 through being 1; the transmittance of
// what is behind them). Each instance is marched inside its bounding sphere
// only (most rays meet none), front to back, from the camera if it is
// inside one; on a grid of distances from the camera, finer with steps (the
// quality's). Instances overlapping on a ray are taken one after another.
vec2 prominencesAlong(vec3 o, vec3 d, float tEnd, float pixelAngle, int steps) {
    float light = 0.0;
    float transmittance = 1.0;
    if (steps <= 0) {
        return vec2(0.0, 1.0);
    }
    for (int i = 0; i < uPromCount; ++i) {
        int at = i * PROM_VEC4S;
        if (uProm[at + 3].w <= 0.0) {
            continue;
        }
        vec4 bound = uProm[at + 4];
        vec3 oc = o - bound.xyz;
        float half_b = dot(oc, d);
        float disc = half_b * half_b - (dot(oc, oc) - bound.w * bound.w);
        if (disc <= 0.0) {
            continue;
        }
        float root = sqrt(disc);
        float t0 = max(-half_b - root, 0.0);
        float t1 = min(-half_b + root, tEnd);
        if (t1 <= t0) {
            continue;
        }
        // Samples on a grid of distances from the camera (the same for every
        // ray: neighbouring pixels sample nearly the same points, no pattern
        // jumping between them), half a tube apart at 12 steps (the
        // tube as wide as its pixels at least); doubled as often as it takes
        // to stay under PROM_MAX_STEPS times the steps.
        float wide = max(uProm[at + 2].w, 1.5 * max(t0 * pixelAngle, 1e-7));
        float dt = 6.0 * wide / float(steps);
        float most = float(PROM_MAX_STEPS * steps);
        dt *= exp2(max(ceil(log2((t1 - t0) / (dt * most))), 0.0));
        float k0 = floor(t0 / dt);
        int n = int(ceil(t1 / dt) - k0);
        for (int j = 0; j < n; ++j) {
            float t = (k0 + float(j) + 0.5) * dt;
            if (t < t0 || t > t1) {
                continue;
            }
            vec3 q = o + d * t;
            vec2 dg = prominenceDensity(i, q, max(t * pixelAngle, 1e-7));
            light += transmittance * dg.x * dg.y * dt;
            transmittance *= exp(-dg.x * uPromOpacity * dt);
        }
    }
    return vec2(light, transmittance);
}

#endif
