// The clouds' swirl round tropical cyclones' eyes (clouds.motion's swirls;
// noise.swirl_points on the CPU). Include with #pragma include (cloud_field.glsl
// does). Within a swirl's reach the noise point turns about the eye's axis
// by -omega(r) tau before the wind's turn (uCloudSpin), at two phases half a
// period apart (uSwirlPhase: their turning times and weights, motion.
// swirl_phases). The view's density blends the two where both weigh
// (swirlBlend: the coverage holds); the sun's and the shadows' marches take
// the heavier phase alone, turned once for the whole march (swirlTurnAt:
// the bakes are made again when it changes). omega tapers to 0 at the
// reach: outside every reach, the rigid wind alone.
//
// Compiled in only with CLOUD_SWIRL (the march's swirl variants while a
// storm's reach can be in view, the bakes): its code costs every sample
// registers, a storm or none. Without it, the functions below stand still.

// The phase a swirled read takes: 0 or 1, SWIRL_HEAVIER the heavier one now,
// SWIRL_OFF none (a point already turned: swirlTurnAt). Passed, not kept in
// a global: a global stays live across the whole march (its registers).
const int SWIRL_HEAVIER = -1;
const int SWIRL_OFF = -2;

#ifdef CLOUD_SWIRL
const int MAX_SWIRLS = 4;
const int SWIRL_SAMPLES = 16;
// omega fades to 0 from SWIRL_TAPER.x of the reach to its edge (noise.SWIRL_TAPER)
const vec2 SWIRL_TAPER = vec2(0.6, 1.0);
// Each swirl's eye (unit, planet frame) and the cosine of its reach (2: none),
// the swirls first.
uniform vec4 uSwirl[MAX_SWIRLS];
// Their reaches, radians (0: none).
uniform vec4 uSwirlReach;
// The low clouds' angular speeds (rad/s, counterclockwise about the eye
// seen from above), SWIRL_SAMPLES a swirl, four a vec4, sample k at
// (k / (SAMPLES - 1))^2 of the reach. The high layer does not swirl.
uniform vec4 uSwirlOmega[MAX_SWIRLS * SWIRL_SAMPLES / 4];
// (tau_a, tau_b, w_a, w_b): the phases' turning times (seconds) and weights.
uniform vec4 uSwirlPhase;

float swirlOmegaSample(int k) {
    return uSwirlOmega[k / 4][k % 4];
}

// The angular speed at u (the share of the reach) of swirl s, tapered.
float swirlOmega(int s, float u) {
    float x = sqrt(clamp(u, 0.0, 1.0)) * float(SWIRL_SAMPLES - 1);
    int i = min(int(x), SWIRL_SAMPLES - 2);
    float a = swirlOmegaSample(s * SWIRL_SAMPLES + i);
    float b = swirlOmegaSample(s * SWIRL_SAMPLES + i + 1);
    // The table's samples are evenly spaced in sqrt(u): interpolated in u.
    float u0 = float(i) / float(SWIRL_SAMPLES - 1);
    float u1 = float(i + 1) / float(SWIRL_SAMPLES - 1);
    u0 *= u0;
    u1 *= u1;
    float omega = mix(a, b, clamp((u - u0) / (u1 - u0), 0.0, 1.0));
    return omega * (1.0 - smoothstep(SWIRL_TAPER.x, SWIRL_TAPER.y, u));
}

// The share of swirl s's reach at which the unit direction n is (>= 1:
// outside).
float swirlReachOf(int s, vec3 n) {
    vec4 swirl = uSwirl[s];
    float c = dot(n, swirl.xyz);
    if (c <= swirl.w) return 2.0;
    // atan of the cross product's length: acos loses kilometres near the eye
    // in single precision
    return atan(length(cross(n, swirl.xyz)), c) / uSwirlReach[s];
}

// The turning time of a phase (SWIRL_HEAVIER: the heavier's).
float swirlTau(int phase) {
    int k = phase >= 0 ? phase : (uSwirlPhase.z >= 0.5 ? 0 : 1);
    return k == 0 ? uSwirlPhase.x : uSwirlPhase.y;
}

// The turn about the eye e by angle a (Rodrigues), as a matrix.
mat3 swirlAxisTurn(vec3 e, float a) {
    float c = cos(a), s = sin(a), k = 1.0 - c;
    return mat3(c + k * e.x * e.x, k * e.x * e.y + s * e.z, k * e.x * e.z - s * e.y,
                k * e.x * e.y - s * e.z, c + k * e.y * e.y, k * e.y * e.z + s * e.x,
                k * e.x * e.z + s * e.y, k * e.y * e.z - s * e.x, c + k * e.z * e.z);
}

// p turned about every eye whose reach holds it, at the phase's time tau.
vec3 swirlPointAt(vec3 p, float tau) {
    vec3 n = normalize(p);
    for (int s = 0; s < MAX_SWIRLS; s++) {
        if (uSwirlReach[s] <= 0.0) break;
        float u = swirlReachOf(s, n);
        if (u >= 1.0) continue;
        vec3 e = uSwirl[s].xyz;
        float angle = -swirlOmega(s, u) * tau;
        float c = cos(angle), sn = sin(angle);
        p = p * c + cross(e, p) * sn + e * dot(e, p) * (1.0 - c);
    }
    return p;
}

// p as the noise is read at a phase (SWIRL_HEAVIER, 0, 1; SWIRL_OFF: p).
vec3 swirlPoint(vec3 p, int phase) {
    if (phase == SWIRL_OFF || uSwirlReach.x <= 0.0) return p;
    return swirlPointAt(p, swirlTau(phase));
}

// A short march's turn (the sun's, the shadows'): the heavier phase's at
// its start p, the low clouds', for every point of it (turned by it, then
// read with SWIRL_OFF).
mat3 swirlTurnAt(vec3 p) {
    mat3 turn = mat3(1.0);
    if (uSwirlReach.x <= 0.0) return turn;
    vec3 n = normalize(p);
    float tau = swirlTau(SWIRL_HEAVIER);
    for (int s = 0; s < MAX_SWIRLS; s++) {
        if (uSwirlReach[s] <= 0.0) break;
        float u = swirlReachOf(s, n);
        if (u >= 1.0) continue;
        turn = swirlAxisTurn(uSwirl[s].xyz, -swirlOmega(s, u) * tau) * turn;
    }
    return turn;
}

// Whether p's noise is two phases' blend: within a reach, while both weigh.
bool swirlBlends(vec3 p) {
    if (uSwirlReach.x <= 0.0 || uSwirlPhase.z <= 0.0 || uSwirlPhase.w <= 0.0) {
        return false;
    }
    vec3 n = normalize(p);
    for (int s = 0; s < MAX_SWIRLS; s++) {
        if (uSwirlReach[s] <= 0.0) break;
        if (dot(n, uSwirl[s].xyz) > uSwirl[s].w) return true;
    }
    return false;
}

// Two phases' values of one noise blended keeping its spread about its mean
// (Heitz and Neyret's histogram-preserving blend; noise.hp_blend). Rising
// in both: an upper bound of each gives one of the blend.
float swirlBlend(float a, float b, float mean) {
    vec2 w = uSwirlPhase.zw;
    return mean + (w.x * (a - mean) + w.y * (b - mean)) / length(w);
}

// Two phases' values blended linearly (a density).
float swirlMix(float a, float b) {
    return a * uSwirlPhase.z + b * uSwirlPhase.w;
}

// A phase's weight in a blend's loop (k: 0 or 1).
float swirlWeight(int k) {
    return uSwirlPhase[2 + k];
}

#else

// No swirls (see above): every read is the rigid wind's.
vec3 swirlPoint(vec3 p, int phase) {
    return p;
}

mat3 swirlTurnAt(vec3 p) {
    return mat3(1.0);
}

bool swirlBlends(vec3 p) {
    return false;
}

float swirlBlend(float a, float b, float mean) {
    return b;
}

float swirlMix(float a, float b) {
    return b;
}

float swirlWeight(int k) {
    return 1.0;
}

#endif
