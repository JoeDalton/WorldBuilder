// ── the far tops and the composite (field-agnostic) ──────────────────────────────────────────────
// Traces fieldTop as a height field (the field's own optical-depth-1 tops at each pixel's footprint),
// shades it with the volume's lighting model (lighting.glsl), and lays the near volume over it.

#ifndef VOLPASS
uniform sampler2D uVol;        // the near volume: premultiplied colour, its clouds' transmittance
uniform float uExposure;       // the composite's: brighter below the tops (the eye adapts)

void main() {
    fieldFrame();
    vec3 d = viewRay();
    vec2 atm = sphere(d, AIR_TOP);
#ifndef NO_VOL
    vec4 vol = texture(uVol, vNdc * 0.5 + 0.5);
#ifdef DEBUG_VOL  // the near volume alone (magenta: not a number)
    if (any(isnan(vol)) || any(isinf(vol))) { oColor = vec4(1.0, 0.0, 1.0, 1.0); return; }
    oColor = vec4(pow(1.0 - exp(-vol.rgb * 1.2), vec3(1.0 / 2.2)) + vec3(0.0, 0.0, 0.3 * vol.a), 1.0); return;
#endif
#else
    vec4 vol = vec4(0.0, 0.0, 0.0, 1.0);
#endif
    if (atm.y <= 0.0) { oColor = vec4(pow(1.0 - exp(-vol.rgb * 1.2), vec3(1.0 / 2.2)), 1.0); return; }
    float t = max(atm.x, 0.0);
    float tEnd = atm.y;
    vec2 vr = volRange(d);
    bool volOn = vr.y > vr.x;
#ifndef DEBUG_SEAM
    if (volOn) t = max(t, min(uVolFar.x, vr.y));  // nearer, the volume draws the clouds
#endif

    // the trace: safe steps over the envelope (gap / (descent + slope)); under it, the field's tops
    bool hit = false;
    float tPrev = t;
    vec2 low = sphere(d, FIELD_TOP_MIN);
    if (low.x > 0.0 && low.y >= low.x) tEnd = min(tEnd, low.x + 1.0);
    bool jumped = false;
    bool last = t >= tEnd;  // the last test: at tEnd itself (below every top, unless the ray leaves the air first)
    vec3 layers;
    for (int i = 0; i < 200; i++) {
        vec3 p = uCamPos + d * t;
        float h = length(p) - R;
        if (!jumped && h > FIELD_TOP_MAX) {  // above everything (once): on to the highest tops' sphere
            vec2 s = sphere(d, FIELD_TOP_MAX);
            if (s.y < s.x || s.y < t) break;
            jumped = true;
            if (s.x > t) {
                tPrev = t;
                t = s.x;
                if (t >= tEnd) { t = tEnd; last = true; }
                continue;
            }
        }
        vec3 n = p / (R + h);
        float fp = max(t, 0.05) * uPixel;
        float vz = max(-dot(d, n), 0.0);
        float gap = h - fieldEnvelope(n, fp);
        float step;
        if (gap > 0.0) {
            // over-relaxed (the bisection below repairs an overshoot): a grazing ray closes its gap in a few steps
            step = max(1.6 * gap / (vz + FIELD_SLOPE), max(0.05, 1.5 * fp));
        } else {
            float g2 = h - fieldTop(fieldColumn(n, p, fp, true), fp, layers);
            if (g2 < 0.0) { hit = true; break; }
            step = max(g2 / (vz + 2.0 * FIELD_SLOPE), max(0.03, 0.75 * fp));
        }
        if (last) break;
        tPrev = t;
        // no margin below tEnd: at ~2^18 km a float's spacing (0.03 km) swallows any small one
        float tn = t + step;
        if (tn >= tEnd) { tn = tEnd; last = true; }
        t = tn;
    }

    vec3 surf = vec3(0.0);
    float tHit = tEnd;
    if (hit) {
        float a = tPrev, b = t;  // bisect the crossing
        for (int k = 0; k < 8; k++) {
            float m = 0.5 * (a + b);
            vec3 p = uCamPos + d * m;
            float h = length(p) - R;
            vec3 n = p / (R + h);
            if (h < fieldTop(fieldColumn(n, p, max(m, 0.05) * uPixel, true), max(m, 0.05) * uPixel, layers)) b = m; else a = m;
        }
        tHit = b;
        vec3 p = uCamPos + d * tHit;
        vec3 n = normalize(p);
        float fp = max(tHit, 0.05) * uPixel;
        Column c = fieldColumn(n, p, fp, true);
        float top = fieldTop(c, fp, layers);
        vec3 albedo = fieldAlbedo(c, layers * SIGMA, n.z);
#ifdef DEBUG_FX
        oColor = vec4(c.anti + c.cyc, c.shear, c.fil + c.cyc, 1.0); return;
#endif
        // the normal from the tops' slope (their octaves resolved at this footprint: the detail's too)
        vec3 east = normalize(cross(vec3(0.0, 0.0, 1.0), n) + vec3(1e-6, 0.0, 0.0));
        vec3 north = cross(n, east);
        float e = max(1.5 * fp, 0.6);  // >= the 64 km octave's texel (0.5 km): its trilinear kinks blur out
        vec3 l2;
        vec3 nE = normalize(n + east * (e / R)), nN = normalize(n + north * (e / R));
        float tE = fieldTop(fieldColumn(nE, nE * (R + top), fp, true), fp, l2);
        float tN = fieldTop(fieldColumn(nN, nN * (R + top), fp, true), fp, l2);
        vec3 N = normalize(n - east * ((tE - top) / e) - north * ((tN - top) / e));
        // ambient occlusion: lower than the neighbourhood's smooth tops = darker
        float f2 = max(fp, 30.0);
        float topB = fieldTop(fieldColumn(n, p, f2, false), max(f2, 16.0), l2);
        float ao = clamp(1.0 - (topB - top) / (12.0 * G), 0.3, 1.0);
        float mu = dot(n, uLight);
        float sh = fieldShadow(p, fp);
        float day = smoothstep(-0.12, 0.05, mu);
        float phase = cloudPhase(dot(d, uLight));
        surf = cloudLight(albedo, sunThrough(max(top, 0.0), mu), phase * surfaceSunShare(N, d) * sh, day,
                          0.0, ao * (0.6 + 0.4 * max(dot(N, n), 0.0)));
        if (dot(layers, vec3(1.0)) <= 0.0) surf = MURK * (0.15 + 0.85 * day);  // eaten through: the murk
#ifdef DEBUG_SH
        oColor = vec4(vec3(sh), 1.0); return;
#endif
#ifdef DEBUG_ALB
        oColor = vec4(pow(albedo, vec3(1.0 / 2.2)), 1.0); return;
#endif
#ifdef DEBUG_SUN
        oColor = vec4(vec3(surfaceSunShare(N, d) * 2.0), 1.0); return;
#endif
#ifdef DEBUG_N
        oColor = vec4(vec3(dot(N, east), dot(N, north), dot(N, n)) * 0.5 + 0.5, 1.0); return;
#endif
#ifdef DEBUG_H
        oColor = vec4(vec3((top - FIELD_TOP_MIN) / (FIELD_TOP_MAX - FIELD_TOP_MIN)), 1.0); return;
#endif
    }
#ifdef DEBUG_SEAM  // the volume's optical-depth-1 distance against the tops' (vertical km: red nearer, blue farther)
    {
        float tv = vol.r;
        if (!hit || tv > 1e8 || tHit > uVolFar.y) { oColor = vec4(0.1, 0.1, 0.1, 1.0); return; }
        float dz = (tv - tHit) * max(-dot(d, normalize(uCamPos + d * tHit)), 0.02);
        oColor = vec4(clamp(-dz / 3.0, 0.0, 1.0), clamp(1.0 - abs(dz) / 3.0, 0.0, 1.0), clamp(dz / 3.0, 0.0, 1.0), 1.0);
        return;
    }
#endif
    vec3 ins, tr;
    float tAir0 = max(atm.x, 0.0);
    if (volOn) tAir0 = max(tAir0, vr.y);  // the volume's pass has the air before its end
    air(d, tAir0, max(tHit, tAir0), ins, tr);
    vec3 farCol = surf * tr + ins;
    vec3 col;
#ifndef NO_VOL
    if (volOn) {
        // the tops inside the volume's range fade in with distance (the volume's density fades out alike)
        if (hit && tHit < vr.y) farCol = surf * smoothstep(uVolFar.x, uVolFar.y, tHit);
        vec3 insN, trN;
        air(d, vr.x, vr.y, insN, trN);  // the volume's air, for what lies behind it
        col = vol.rgb + vol.a * trN * farCol;
    } else {
        col = vol.rgb + vol.a * farCol;
    }
#else
    col = farCol;
#endif
    col = 1.0 - exp(-col * 1.2 * uExposure);
    oColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}
#endif
