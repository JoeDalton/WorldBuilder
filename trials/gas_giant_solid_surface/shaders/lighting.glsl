// ── lighting: one cloud lighting model for the near volume and the far tops (field-agnostic) ──────
// The volume sums cloudLight over its samples (each weighted by its opacity); the far tops take the sum
// a semi-infinite slab of the same cloud gives (surfaceSunShare), so both shade the same clouds alike.

float cloudPhase(float c) { return 4.0 * PI * mix(hg(c, 0.5), hg(c, -0.2), 0.3); }

// the light a cloud sample sends toward the eye, per unit of its opacity. sunT: the share of the sun's
// light it scatters toward the eye (its transmittance x the phase x the tops' shadow); day: the
// terminator; depth: km below its column's tops; skyShare: how much of the sky it sees
vec3 cloudLight(vec3 alb, vec3 sun, float sunT, float day, float depth, float skyShare) {
    vec3 amb = SKY * (0.22 * day + 0.006) * skyShare;
    float diffuse = 0.25 * day * exp(-depth / 8.0);  // the light diffused into the deck (multiple scattering)
    return alb * (sun * (sunT + diffuse) + amb);
}

// a semi-infinite slab of normal N lit along L, seen along -d: of its single scattering, the share that
// reaches the eye: the integral over depth of exp(-tau_view) exp(-tau_sun) = mu_s / (mu_s + mu_v)
float surfaceSunShare(vec3 N, vec3 d) {
    float ms = max(dot(N, uLight), 0.0), mv = max(-dot(N, d), 0.05);
    return ms / (ms + mv);
}

// the shadow of the tops farther toward the light (the field's own tops, smooth at large distances):
// 1 lit, 0 shadowed. Moves the field's lookup state: call it after the column's other uses.
float fieldShadow(vec3 p, float fp) {
    float sh = 1.0, s = 3.0;
    vec3 layers;
    for (int k = 0; k < 5; k++) {
        vec3 q = p + uLight * s;
        float hq = length(q) - R;
        if (hq > FIELD_TOP_MAX) break;
        float f = max(max(fp, 0.12 * s), 4.0);
        vec3 nq = q / (R + hq);
        float tq = fieldTop(fieldColumn(nq, q, f, false), f, layers);
        sh = min(sh, smoothstep(-1.0, 1.5, (hq - tq) / (0.1 * s + 1.0)));
        s *= 2.5;
    }
    return sh;
}
