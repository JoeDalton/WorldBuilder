// ── air: the clear atmosphere's scattering (Rayleigh + an upper haze) ────────────────────────────
// A planet tunes it with these constants (#define them before this file to override).

#ifndef AIR_TOP
#define AIR_TOP 160.0
#endif
const vec3 BETA_R = vec3(0.17, 0.40, 1.0) * 0.012;  // Rayleigh at altitude 0, per km (H2: blue)
const float H_R = 27.0;
const vec3 BETA_M = vec3(0.0035);                   // the upper haze, per km at 30 km
const float H_M = 9.0;
const vec3 SKY = vec3(0.55, 0.68, 1.0);
const float AIR_GAIN = 1.6;                         // the air's in-scattered light, brightened

float hazeDensity(float h) { return exp(-max(h - 30.0, 0.0) / H_M) * smoothstep(0.0, 20.0, h); }
// transmittance of the air from altitude h toward the light (a Chapman-like slant column), and the terminator
vec3 sunThrough(float h, float mu) {
    vec3 column = BETA_R * H_R * exp(-h / H_R) + BETA_M * H_M * hazeDensity(h);
    return exp(-column / max(mu + 0.12, 0.06)) * smoothstep(-0.12, 0.02, mu);
}
// the air over one step of length ds at p (altitude h): adds its in-scatter to col, its extinction to Ta
void airStep(vec3 p, float h, float ds, float pr, float pm, float Tc, inout vec3 col, inout vec3 Ta) {
    float rr = exp(-h / H_R), rm = hazeDensity(h);
    vec3 ext = BETA_R * rr + BETA_M * rm;
    vec3 tstep = exp(-ext * ds);
    col += Tc * Ta * AIR_GAIN * (BETA_R * rr * pr + BETA_M * rm * pm) * sunThrough(h, dot(p, uLight) / (R + h))
         * (1.0 - tstep) / max(ext, 1e-6);
    Ta *= tstep;
}
// the air between t0 and t1 along d: (in-scattered light, already brightened by AIR_GAIN; transmittance)
void air(vec3 d, float t0, float t1, out vec3 inscatter, out vec3 trans) {
    inscatter = vec3(0.0);
    trans = vec3(1.0);
    if (t1 <= t0) return;
    float c = dot(d, uLight);
    float pr = 3.0 / (16.0 * PI) * (1.0 + c * c), pm = hg(c, 0.7);
    const int N = 12;
    float ds = (t1 - t0) / float(N);
    for (int i = 0; i < N; i++) {
        vec3 p = uCamPos + d * (t0 + (float(i) + 0.5) * ds);
        airStep(p, length(p) - R, ds, pr, pm, 1.0, inscatter, trans);
    }
}
