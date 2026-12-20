// ── the gas giant's cloud field: the one source of the near volume and of the far tops ────────────
// The field interface every planet's field module provides (surface.glsl and volume.glsl use only it):
//
//   void   fieldFrame()                                    once per pixel, before anything else
//   Column fieldColumn(vec3 n, vec3 p, float fp, bool detail)  the column under unit direction n (p: a
//                                                          point of it, km), seen at footprint fp (km)
//   vec3   fieldDensity(Column c, vec3 p, float h, float fp, int maxOct)  each layer's density (0..1)
//                                                          at p (altitude h); x SIGMA = extinction /km
//   float  fieldTop(Column c, float fp, out vec3 layers)   the height where the light from above reaches
//                                                          optical depth 1 in fieldDensity (the "surface"
//                                                          seen from afar), and which layers make it
//   float  fieldEnvelope(vec3 n, float fp)                 an upper bound of fieldTop near n: cheap
//   vec3   fieldAlbedo(Column c, vec3 layers, float sinLat) the layers' mixed albedo (linear)
//   FIELD_TOP_MIN, FIELD_TOP_MAX, FIELD_SLOPE (the envelope's steepest slope), SIGMA, SLAB_LO, SLAB_HI
//
// Level of detail: every noise octave finer than the footprint fades toward its mean, so the field seen
// at a large footprint is its smooth profile, and fieldTop at that footprint is that profile's: the far
// tops and the near volume are the same clouds at their own resolution.

uniform sampler2DArray uDye;   // 6 cube faces (the bake's layout): the tracers (tracers.py)
uniform sampler2DArray uHeight;  // the same tracers at a coarser size: the envelope's many lookups stay in cache
uniform sampler2D uVel;        // lat-lon, 3D wind in the planet frame, units of Omega a
uniform sampler2D uFlowFx;     // lat-lon: r = vorticity, g, b = strain (normal, shear; Omega units), a = anticyclonicity
uniform float uTexelKm;        // a cube texel, km
uniform float uHeightTexelKm;
uniform float uOmegaA;         // km/s per velocity unit
uniform float uVelW;           // velocity texture width
uniform float FLOW_T;          // game seconds of one flow-map cycle
uniform vec3 uWindLocal;       // km/s: the wind under the camera (the noise's frame drifts with it)

#ifndef RELIEF_GAIN
#define RELIEF_GAIN 2.0
#endif
const float G = RELIEF_GAIN;               // every height variation, exaggerated by this
// the layers, km above 1 bar
const float NH3_BASE = 6.0, NH3_TOP0 = 10.0, NH3_SPAN = 18.0 * G;  // the NH3 deck: base; top 10 + span x ammonia
const float NH3_RELIEF = 3.0 + 3.0 * G;    // the noise lowers its top by up to this: the billows' and hollows' depth
const float SOFT = 1.0;                    // a deck's top thins over this, km
const float DOME = 9.0 * G;                // an anticyclone's dome (a cyclone's hollow), km
const float D2_BASE = -20.0, D2_TOP = -5.0;  // the NH4SH deck
const float TOWER_TOP = NH3_TOP0 + 20.0 * G;  // the convective towers' tops
const float KH_WAVE = 12.0, KH_AMP = 3.0 * G;  // the shear crests: wavelength and height, km
const float FIELD_MARGIN = 0.3 * NH3_SPAN; // how far the sharp tracers' tops may rise over the envelope's
const float FIELD_TOP_MAX = NH3_TOP0 + NH3_SPAN + DOME + KH_AMP + FIELD_MARGIN;
const float SLAB_LO = -22.0, SLAB_HI = FIELD_TOP_MAX + 1.0;  // the volume's slab (the murk below is opaque)
const float FIELD_TOP_MIN = SLAB_LO;
const float FIELD_SLOPE = 1.0;             // the envelope's steepest slope (km per km): the trace's safe step
const vec3 SIGMA = vec3(6.0, 8.0, 8.0);    // per km at density 1: the NH3 deck, the NH4SH deck, towers and anvils
const vec3 MURK = vec3(0.045, 0.032, 0.020);  // below the NH4SH deck, lit from far above
const float MURK_SIGMA = 0.3;              // per km

//PALETTE

vec2 latlonUV(vec3 n) {
    float lon = atan(n.y, n.x);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    return vec2(lon / (2.0 * PI) + 0.5 / uVelW, (lat + 0.5 * PI) / PI);
}
vec3 windAt(vec3 n) { return textureLod(uVel, latlonUV(n), 0.0).xyz * uOmegaA; }  // km/s
vec4 flowFx(vec3 n) { return textureLod(uFlowFx, latlonUV(n), 0.0); }

// the flow map: two layers half a cycle apart, each displaced by the wind, crossfaded
float gD0, gD1, gW0;
void fieldFrame() {
    float p0 = fract(uTime / FLOW_T), p1 = fract(uTime / FLOW_T + 0.5);
    gD0 = (p0 - 0.5) * FLOW_T;
    gD1 = (p1 - 0.5) * FLOW_T;
    gW0 = 1.0 - abs(2.0 * p0 - 1.0);
}
vec3 gQ0, gQ1;  // the last lookup's two flow-displaced directions
void flowPoints(vec3 n, vec3 v) { gQ0 = normalize(n * R - v * gD0); gQ1 = normalize(n * R - v * gD1); }
vec4 tracersAt(sampler2DArray s, float lod) {
    return gW0 * textureLod(s, cubeCoord(gQ0), lod) + (1.0 - gW0) * textureLod(s, cubeCoord(gQ1), lod);
}
vec4 tracersBicubic(sampler2DArray s, float lod) {
    return gW0 * textureBicubic(s, cubeCoord(gQ0), lod) + (1.0 - gW0) * textureBicubic(s, cubeCoord(gQ1), lod);
}

// ── the noise's frame ──
// q = p - camera + uNoiseOrigin: small numbers (precise), drifting with the wind under the camera. Where
// the wind differs (gRes: the column's wind less the local one) the difference moves it by the flow map
// (two phases, crossfaded), so the noise keeps up with the dye everywhere.
vec3 gRes;
vec3 noiseFrame(vec3 p) { return p - uCamPos + uNoiseOrigin; }
float flowNoise(vec3 q, float period) {
    if (dot(gRes, gRes) * FLOW_T * FLOW_T < 1e-4 * period * period) return noiseAt(q, period);
    return mix(noiseAt(q - gRes * gD1, period), noiseAt(q - gRes * gD0, period), gW0);
}

// ── the column ──
struct Column {
    vec3 n;
    vec4 tr;       // tracers: detailed (bicubic, warped below the texel, sharpened) or the envelope's
    vec4 fx;       // flow features
    float top;     // the NH3 deck's profile top (no noise), km
    float shear, fil, anti, cyc;  // the flow features' shares
    vec3 axis;     // the streaks' axis (the wind, or the filament's stretching axis)
};

// the decks from the tracers (tr: stored) and the flow features (fx)
float nh3Top(vec4 tr, vec4 fx) { return NH3_TOP0 + NH3_SPAN * tr.r + DOME * clamp(fx.a, -1.0, 1.0); }
// the NH3 deck's cover: as thick as the ammonia, thinned in a cyclone's core (the hollow)
float nh3Cover(vec4 tr, vec4 fx) { return smoothstep(0.08, 0.6, tr.r) * (1.0 - 0.85 * smoothstep(0.2, 1.0, -fx.a)); }
float towerShare(vec4 tr) { return smoothstep(0.35, 0.8, tr.a); }  // a fresh plume: a tower
float anvilShare(vec4 tr) { return smoothstep(0.06, 0.3, tr.a); }  // an aged one: its anvil, spread downwind

void features(inout Column c) {
    const float STRAIN_REF = 0.15, OW_REF = 0.012;
    vec4 fx = c.fx;
    float strain = length(fx.gb) / STRAIN_REF;
    float ow = (dot(fx.gb, fx.gb) - fx.r * fx.r) / OW_REF;  // Okubo-Weiss: > 0 strain wins, < 0 rotation
    c.shear = smoothstep(0.3, 1.0, strain) * (1.0 - smoothstep(0.3, 1.5, abs(ow)));  // parallel shear: the jets' flanks
    c.fil = smoothstep(0.3, 1.5, ow);
    c.anti = smoothstep(0.1, 0.8, fx.a);
    c.cyc = smoothstep(0.1, 0.8, -fx.a);
    vec3 n = c.n;
    vec3 e = normalize(cross(vec3(0.0, 0.0, 1.0), n) + vec3(1e-6, 0.0, 0.0));
    vec3 no = cross(n, e);
    float th = 0.5 * atan(fx.b, fx.g);  // the strain's stretching axis, from east
    vec3 ext = cos(th) * e + sin(th) * no;
    vec3 w = gRes + uWindLocal;
    w -= n * dot(w, n);
    vec3 wd = dot(w, w) > 1e-12 ? normalize(w) : e;
    if (dot(ext, wd) < 0.0) ext = -ext;
    c.axis = normalize(mix(wd, ext, c.fil));
}

// below the texel, the dye's filaments carry on: the lookup moves across the streaks' axis by noise
// stretched along it (octaves 32 to 8 km, by the footprint), stronger where the flow shears or strains
vec3 subTexelWarp(Column c, vec3 p, float fp) {
    if (fp > 1.5 * uTexelKm) return c.n;
    vec3 q = noiseFrame(p);
    vec3 qa = q - c.axis * (0.75 * dot(q, c.axis));  // features 4x longer along the axis
    vec3 across = normalize(cross(c.n, c.axis));
    float amp = 0.35 + 0.65 * max(c.shear, c.fil);
    float w = 0.0, period = 32.0;
    for (int k = 0; k < 3; k++) {
        float a = octave(period, fp);
        if (a > 0.0) w += a * amp * 0.35 * period * (flowNoise(qa + vec3(19.1, 7.3, 3.7) * float(k + 1), period) - 0.5);
        period *= 0.5;
    }
    return normalize(c.n + across * (w / R));
}

Column fieldColumn(vec3 n, vec3 p, float fp, bool detail) {
    Column c;
    c.n = n;
    vec3 v = windAt(n);
    gRes = v - uWindLocal;
    c.fx = flowFx(n);
    features(c);
    if (detail) {
        // the tracers sharp: bicubic, warped below the texel, their edges steepened as the footprint
        // shrinks under the texel (filaments stay crisp instead of blurring out)
        flowPoints(subTexelWarp(c, p, fp), v);
        float lod = max(log2(max(fp, 0.01) / uTexelKm), 0.0);
        vec4 tr = tracersBicubic(uDye, lod);
        vec4 mean = tracersAt(uDye, lod + 2.5);
        float gain = 1.0 + 1.2 * (1.0 - smoothstep(0.15, 1.0, fp / uTexelKm));
        c.tr = clamp(mean + (tr - mean) * gain, 0.0, 1.0);
    } else {
        flowPoints(n, v);
        c.tr = tracersAt(uHeight, max(log2(max(fp, 0.01) / uHeightTexelKm), 0.6));
    }
    c.top = nh3Top(c.tr, c.fx);
    return c;
}

// an upper bound of fieldTop around n (the envelope's tracers: the coarse copy, plus what sharper ones may add)
float fieldEnvelope(vec3 n, float fp) {
    flowPoints(n, windAt(n));
    vec4 tr = tracersAt(uHeight, max(log2(max(fp, 0.01) / uHeightTexelKm), 0.6));
    vec4 fx = flowFx(n);
    float top = nh3Top(tr, fx) + FIELD_MARGIN + KH_AMP;
    if (tr.a > 0.03) top = max(top, TOWER_TOP + 2.0);
    return max(top, D2_TOP + 2.0);
}

// ── the layers' profiles: (top, thinning ramp, cover, erosion) per layer ──
// the NH3 deck's top at q (the shear crests: across the flow, leaning downstream with height)
float crestTop(Column c, vec3 q, float h, float fp) {
    float top = c.top;
#ifdef NO_KH
    return top;
#endif
    float a = c.shear * octave(KH_WAVE * 3.0, fp);  // (its crests are a third of the noise's features)
    if (a > 0.02) {
        // irregular trains: the phase warped at two scales (crests bend, fork and end), the trains in patches
        float ph = 2.0 * PI * (dot(q, c.axis) - 1.5 * (h - NH3_BASE)) / KH_WAVE
                 + 5.0 * flowNoise(q, 36.0) + 3.0 * flowNoise(q + 31.0, 96.0);
        float patch = smoothstep(0.42, 0.68, flowNoise(q + 17.0, 56.0));
        float crest = 0.5 + 0.5 * sin(ph);
        top += a * KH_AMP * patch * (crest * crest - 0.3);
    }
    return top;
}

// the noise in [0, 1]: 6 octaves, periods 64 down to 2 km, each faded toward its mean by the footprint
// fp (the lower the camera, the finer the turbulence). Octaves 32-8 km are smeared along the axis by
// smear (streaks).
float nearNoise(Column c, vec3 q, float fp, float smear, int maxOct) {
    float sum = 0.0, wsum = 0.0, w = 1.0, period = 64.0;
    for (int k = 0; k < 6; k++) {
        if (k >= maxOct) break;
        float a = octave(period, fp);
        float v = 0.5;
        if (a > 0.0) {
            vec3 qk = q + vec3(0.0, 0.0, uTime * 0.002 * float(k));  // the finer, the more they boil
            if (k >= 1 && k <= 3 && smear > 0.05) {
                vec3 off = c.axis * (0.35 * period * smear);
                v = 0.5 * (flowNoise(qk - off, period) + flowNoise(qk + off, period));
                v = 0.5 + (v - 0.5) * (1.0 + 0.7 * smear);  // the smear's lost contrast back
            } else {
                v = flowNoise(qk, period);
            }
            v = mix(0.5, v, a);
        }
        sum += w * v;
        wsum += w;
        w *= 0.55;  // ~ the period's ratio: about self-similar relief (the same slopes at every scale)
        period *= 0.5;
    }
    float v = 2.0 * (sum / wsum - 0.5);  // the octaves' sum averages out: contrast back,
    return 0.5 + 0.5 * v / sqrt(1.0 + v * v);  // softly limited (no flat-bottomed hollows)
}
float smearOf(Column c) { return clamp(max(c.shear, max(c.fil, 0.8 * c.anti)), 0.0, 1.0); }
// how much of each layer's relief the noise uses: anticyclones smooth, filaments sharp (NH3, NH4SH, towers)
vec3 reliefShares(Column c) { return vec3(mix(mix(0.7, 0.35, c.anti), 0.95, c.fil), 0.6, 0.7); }
float cauliOf(float nz) { return mix(nz, 1.0 - abs(2.0 * nz - 1.0), 0.6); }  // billows: the towers' cauliflower

// each layer's top (km) with the noise nz's relief, and its cover (its density under the soft top):
// x NH3, y NH4SH, z tower, w anvil
struct Tops { vec4 top; vec4 cover; };
Tops layerTops(Column c, vec3 q, float h, float nz, float fp) {
    Tops t;
    vec3 e = reliefShares(c);
    float top = crestTop(c, q, h, fp);
    float tw = towerShare(c.tr);
    t.top = vec4(top - NH3_RELIEF * (1.0 - cauliOf(nz)) * e.x,  // billows: rounded puffs, creased lanes
                 D2_TOP + 1.0 - 4.0 * G * (1.0 - nz) * e.y,
                 mix(top, TOWER_TOP, tw) - 4.0 * G * (1.0 - cauliOf(nz)) * e.z,
                 TOWER_TOP - 1.5 * G * (1.0 - nz));
    t.cover = vec4(nh3Cover(c.tr, c.fx), 1.0 - c.tr.b, tw, anvilShare(c.tr) * (1.0 - tw));
    return t;
}

vec3 fieldDensity(Column c, vec3 p, float h, float fp, int maxOct) {
    if (h > c.top + KH_AMP + 0.5 && h > TOWER_TOP + 0.5) return vec3(0.0);
    vec3 q = noiseFrame(p);
    float nz = nearNoise(c, q, fp, smearOf(c), maxOct);
    Tops t = layerTops(c, q, h, nz, fp);
    float d3 = t.cover.x * smoothstep(NH3_BASE, NH3_BASE + 2.5, h) * (1.0 - smoothstep(t.top.x - SOFT, t.top.x, h));
    float d2 = t.cover.y * smoothstep(D2_BASE, D2_BASE + 4.0, h) * (1.0 - smoothstep(t.top.y - 2.0 * SOFT, t.top.y, h));
    float dT = t.cover.z * smoothstep(D2_TOP, D2_TOP + 3.0, h) * (1.0 - smoothstep(t.top.z - 1.5 * SOFT, t.top.z, h));
    float dA = t.cover.w * smoothstep(TOWER_TOP - 9.0, TOWER_TOP - 6.0, h) * (1.0 - smoothstep(t.top.w - 1.5 * SOFT, t.top.w, h));
    return vec3(d3, d2, max(dT, dA));
}

// where the light from above reaches optical depth 1 in one layer: its extinction grows linearly over
// its soft top (ramp) to sigma x cover, then stays there down to its base. Returns that height, or the
// layer's base when it is thinner than optical depth 1; tauTot: its whole optical depth
float layerTau1(float top, float ramp, float base, float cover, float sigma, out float tauTot) {
    tauTot = 0.0;
    if (top <= base || cover <= 1e-3) return base;
    float sm = sigma * cover, k = sm / ramp;
    float Z = top - base;
    float tp = 0.5 * sm * ramp;
    tauTot = Z < ramp ? 0.5 * k * Z * Z : tp + sm * (Z - ramp);
    if (tauTot < 1.0) return base;
    return top - (tp >= 1.0 ? sqrt(2.0 / k) : ramp + (1.0 - tp) / sm);
}
// one layer over what lies below (height hs, layer weights w): opaque, its optical-depth-1 height (when
// above); thinner, a veil blending toward it by its optical depth
void overlay(inout float hs, inout vec3 w, float hL, float tauTot, vec3 wL) {
    float a = clamp(tauTot, 0.0, 1.0);
    if (hL > hs) hs = mix(hs, hL, a);
    w = mix(w, wL, a);
}

float fieldTop(Column c, float fp, out vec3 layers) {
    float hm = c.top - 0.5 * NH3_RELIEF;  // the noise where the tops are (it varies little over their relief)
    vec3 q = noiseFrame(c.n * (R + hm));
    float nz = nearNoise(c, q, fp, smearOf(c), 6);
    Tops t = layerTops(c, q, hm, nz, fp);
    float hs = SLAB_LO, tau;
    layers = vec3(0.0);  // the murk
    overlay(hs, layers, layerTau1(t.top.y, 2.0 * SOFT, D2_BASE, t.cover.y, SIGMA.y, tau), tau, vec3(0.0, 1.0, 0.0));
    overlay(hs, layers, layerTau1(t.top.x, SOFT, NH3_BASE, t.cover.x, SIGMA.x, tau), tau, vec3(1.0, 0.0, 0.0));
    if (t.cover.z > 0.0)
        overlay(hs, layers, layerTau1(t.top.z, 1.5 * SOFT, D2_TOP, t.cover.z, SIGMA.z, tau), tau, vec3(0.0, 0.0, 1.0));
    if (t.cover.w > 0.0)
        overlay(hs, layers, layerTau1(t.top.w, 1.5 * SOFT, TOWER_TOP - 9.0, t.cover.w, SIGMA.z, tau), tau, vec3(0.0, 0.0, 1.0));
    return hs;
}

// the layers' mixed albedo (linear): the NH3 deck the bake's full palette (as thick as its ammonia, its
// chromophore on top: the far look), the NH4SH deck tan (its clearings dark), towers white; weights:
// the layers' extinctions
vec3 fieldAlbedo(Column c, vec3 w, float sinLat) {
    float s = dot(w, vec3(1.0));
    if (s <= 0.0) return MURK * 4.0;
    vec3 aNH3 = toLinear(paletteColour(vec4(c.tr.rgb, 0.0), sinLat));
    vec3 aD2 = toLinear(paletteColour(vec4(0.0, c.tr.g, c.tr.b, 0.0), sinLat));
    vec3 aT = toLinear(paletteColour(vec4(1.0, c.tr.g * (1.0 - towerShare(c.tr)), 0.0, 0.0), sinLat));
    return (w.x * aNH3 + w.y * aD2 + w.z * aT) / s;
}
