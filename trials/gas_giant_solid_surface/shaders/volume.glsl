// ── the near volume: marches the field's density (field-agnostic) ─────────────────────────────────
// Its own pass (VOLPASS), at a reduced resolution, out to uVolFar.y, fading out from uVolFar.x; the
// main pass draws the field's tops (surface.glsl) behind it.

uniform vec2 uVolFar;          // km: the near volume fades out, the far tops in, from x to y
uniform float uVolSteps;       // the near march's step budget

// the near volume's range along d: (from, to); to <= from: none. It ends at uVolFar.y, the air's top, or
// where the ray sinks below the slab (the murk beyond is opaque)
vec2 volRange(vec3 d) {
#ifdef NO_VOL
    return vec2(0.0);
#else
    vec2 atm = sphere(d, AIR_TOP);
    if (atm.y <= 0.0) return vec2(0.0);
    float tA = max(atm.x, 0.0);
    float tV = min(uVolFar.y, atm.y);
    vec2 fl = sphere(d, SLAB_LO);
    if (fl.y >= fl.x && fl.x > 0.0) tV = min(tV, fl.x);
    return vec2(tA, max(tV, tA));
#endif
}

#ifdef VOLPASS
uniform sampler2D uVolPrev;    // the near volume's last frame (the copy pass)
uniform float uHistory;        // the share of this frame in the result: 1 (camera moved) or less (still)

// the optical depth toward the light from p: three taps (two octaves), then the column's tops still
// above, analytic
float sunDepth(Column c, vec3 p, vec3 n, float h, float fp) {
    float tau = 0.0, s = 0.0;
    const float DS[3] = float[3](0.4, 1.0, 2.6);
    for (int k = 0; k < 3; k++) {
        s += DS[k];
        vec3 p2 = p + uLight * (s - 0.5 * DS[k]);
        tau += dot(fieldDensity(c, p2, length(p2) - R, max(fp, 2.0), 2), SIGMA) * DS[k];
    }
    vec3 layers;
    float top = fieldTop(c, max(fp, 16.0), layers);
    float mu = max(dot(n, uLight), 0.12);
    float above = max(top - (h + s * dot(n, uLight)), 0.0);
    return tau + 0.35 * SIGMA.x * above / mu;
}

void main() {
    fieldFrame();
    vec3 d = viewRay();
    vec2 rng = volRange(d);
    float tA = rng.x, tV = rng.y;
    if (tV <= tA) { oColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    vec3 col = vec3(0.0), Ta = vec3(1.0);  // the colour so far; the air's transmittance
    float Tc = 1.0;                        // the clouds' (grey)
    vec2 outer = sphere(d, SLAB_HI);
    float tIn = max(tA, outer.x), tOut = min(tV, outer.y);
    if (outer.y < outer.x || tOut <= tIn) {  // the slab out of range: the air alone
        vec3 ins, tr;
        air(d, tA, tV, ins, tr);
        oColor = vec4(ins, 1.0);
        return;
    }
    {   vec3 ins, tr;  // the air down to the slab
        air(d, tA, tIn, ins, tr);
        col = ins; Ta = tr;
    }
    float c = dot(d, uLight);
    float phase = cloudPhase(c);
    float pr = 3.0 / (16.0 * PI) * (1.0 + c * c), pm = hg(c, 0.7);
    // below the slab (the camera in the murk): the murk up to the slab's floor
    if (uCamAlt < SLAB_LO) {
        vec2 fl = sphere(d, SLAB_LO);
        float len = (fl.y >= fl.x) ? max(fl.y, 0.0) : 1e9;
        float a = 1.0 - exp(-MURK_SIGMA * len);
        col += Tc * MURK * a;
        Tc *= 1.0 - a;
        tIn = max(tIn, len);
    }
    // steps: MIN_STEP near, a share of the distance farther, all stretched to fit the budget
    const float MIN_STEP = 0.06, GROWTH = 0.015;
    float tm = MIN_STEP / GROWTH;
    float need = max(min(tOut, tm) - tIn, 0.0) / MIN_STEP + log(max(tOut, tm) / max(tIn, tm)) / GROWTH;
    float stretch = max(1.0, need / uVolSteps);
    // each ray's steps offset (white noise: a pattern would show): no banding
    float jit = fract(sin(dot(gl_FragCoord.xy + vec2(37.0, 17.0) * mod(uFrame, 64.0), vec2(12.9898, 78.233))) * 43758.5453);
    float t = tIn + max(MIN_STEP, GROWTH * tIn) * stretch * jit;
    bool exitedUp = false;
    float shRay = -1.0;  // the tops' shadow, once per ray where it enters a cloud (it changes slowly)
    float refine = 1.0;  // 0.25 inside a cloud: entering one, the march steps back and goes on in quarter steps
    int sinceCloud = 99;
#ifdef DEBUG_SEAM
    float tau = 0.0, tTau1 = 1e9;
#endif
    for (int i = 0; i < 512 && t < tOut && Tc > 0.01; i++) {
        if (float(i) > 3.0 * uVolSteps) break;
        float dt = max(MIN_STEP, GROWTH * t) * stretch * refine;
        vec3 p = uCamPos + d * t;
        float r = length(p);
        float h = r - R;
        vec3 n = p / r;
        float mu = dot(n, uLight);
        // above every cloud: out (going up) or down to them
        if (h > SLAB_HI) {
            float tn = nextCross(d, SLAB_HI, t);
            if (dot(d, n) >= 0.0 || tn > tOut) { exitedUp = true; break; }
            vec3 ins, tr;
            air(d, t, tn, ins, tr);
            col += Tc * Ta * ins; Ta *= tr;
            t = tn + max(MIN_STEP, GROWTH * tn) * stretch * jit;
            continue;
        }
        float fp = max(t, 0.05) * uPixel;
        float adv = dt;
        float fade = 1.0 - smoothstep(uVolFar.x, uVolFar.y, t);
        Column cl = fieldColumn(n, p, fp, true);
        vec3 dd = fieldDensity(cl, p, h, fp, 6) * fade;
        float sigma = dot(dd, SIGMA);
        if (sigma > 1e-4 && refine > 0.5) {  // a cloud's edge in a long step: back, and finer
            refine = 0.25;
            sinceCloud = 0;
            t = max(tIn, t - 0.75 * dt);
            continue;
        }
        sinceCloud = sigma > 1e-4 ? 0 : sinceCloud + 1;
        if (sinceCloud > 6) refine = 1.0;  // well out of it: long steps again
        if (sigma > 1e-4) {
            float tauS = sunDepth(cl, p, n, h, fp);
            vec3 layers;
            float top = fieldTop(cl, max(fp, 16.0), layers);
            float powder = 1.0 - 0.5 * exp(-2.0 * sigma);
            vec3 alb = fieldAlbedo(cl, dd * SIGMA, n.z);
            if (shRay < 0.0) shRay = fieldShadow(p, fp);  // (last: it moves the field's lookup state)
            vec3 S = cloudLight(alb, sunThrough(max(h, 0.0), mu), exp(-tauS) * phase * powder * shRay,
                                smoothstep(-0.12, 0.05, mu), max(top - h, 0.0),
                                clamp(exp(-max(top - h, 0.0) / 10.0), 0.06, 1.0));
            float a = 1.0 - exp(-sigma * dt);
            col += Tc * Ta * S * a;
            Tc *= 1.0 - a;
#ifdef DEBUG_SEAM
            tau += sigma / max(fade, 1e-3) * dt;
            if (tau >= 1.0 && tTau1 > 1e8) tTau1 = t;
#endif
        } else if (dd == vec3(0.0)) {
            adv = 2.0 * dt;  // clear air: longer steps
        }
        airStep(p, h, adv, pr, pm, Tc, col, Ta);
        t += adv;
    }
#ifdef DEBUG_SEAM
    oColor = vec4(tTau1, 0.0, 0.0, 1.0);
    return;
#endif
    if (Tc > 0.01) {
        vec2 fl = sphere(d, SLAB_LO);
        bool floorInRange = uCamAlt >= SLAB_LO && fl.y >= fl.x && fl.x > 0.0 && fl.x <= tV + 1e-3;
        if (exitedUp) {  // above the clouds for good: the air to the range's end
            vec3 ins, tr;
            air(d, t, tV, ins, tr);
            col += Tc * Ta * ins;
        } else if (t >= tOut && floorInRange) {  // sunk below the slab: the murk, opaque
            float day = smoothstep(-0.12, 0.05, dot(normalize(uCamPos + d * fl.x), uLight));
            col += Tc * Ta * MURK * (0.15 + 0.85 * day);
            Tc = 0.0;
        } else if (t >= tOut && tOut < tV) {  // out of the slab's top before the range's end
            vec3 ins, tr;
            air(d, tOut, tV, ins, tr);
            col += Tc * Ta * ins;
        }
    }
    // with the last frames' (a still camera: the jitter's noise averages out)
    oColor = mix(texture(uVolPrev, vNdc * 0.5 + 0.5), vec4(col, Tc), uHistory);
}
#endif
