// ── common: the camera, geometry and sampling helpers every module uses (planet-agnostic) ─────────
// Units: km; positions in the planet frame (its centre at the origin); R the planet's reference radius
// (altitude 0: for a gas giant the 1 bar level).

uniform vec3 uCamPos;          // km, planet frame
uniform vec3 uCamUp;
uniform float uCamAlt;         // km above altitude 0
uniform vec3 uRight, uFwd, uUp;
uniform vec2 uTan;             // tan of the half field of view, x and y
uniform vec3 uLight;           // toward the light
uniform float uTime;           // game seconds
uniform float uPixel;          // radians per pixel (of the pass that runs)
uniform float uFrame;          // frame count (the jitter)
uniform sampler3D uNoise;      // tileable band-pass noise in [0, 1], mean ~0.5
uniform vec3 uNoiseOrigin;     // km: the noise's anchor (camera - local wind x time, wrapped)

const float PI = 3.14159265;

vec3 viewRay() { return normalize(uFwd + vNdc.x * uTan.x * uRight + vNdc.y * uTan.y * uUp); }

// the cube-map face coordinates of direction d in the bakes' 2D-array layout: (u, v, face)
vec3 cubeCoord(vec3 d) {
    vec3 a = abs(d);
    float f, A, B;
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) { f = 0.0; B = d.y / a.x; A = -d.z / a.x; } else { f = 1.0; B = d.y / a.x; A = d.z / a.x; }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) { f = 2.0; A = d.x / a.y; B = -d.z / a.y; } else { f = 3.0; A = d.x / a.y; B = d.z / a.y; }
    } else {
        if (d.z > 0.0) { f = 4.0; A = d.x / a.z; B = d.y / a.z; } else { f = 5.0; A = -d.x / a.z; B = d.y / a.z; }
    }
    return vec3(B * 0.5 + 0.5, 0.5 - A * 0.5, f);  // the bake's PNG rows run from y = n-1 down
}

// a 2D-array texture read with a cubic B-spline (smooth: no bilinear staircase), from 4 bilinear taps
// (Sigg & Hadwiger), at mip level lod
vec4 textureBicubic(sampler2DArray s, vec3 uvf, float lod) {
    vec2 size = vec2(textureSize(s, int(lod)).xy);
    vec2 st = uvf.xy * size - 0.5;
    vec2 i = floor(st), f = st - i;
    vec2 f2 = f * f, f3 = f2 * f;
    vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    vec2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    vec2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    vec2 w3 = f3 / 6.0;
    vec2 g0 = w0 + w1, g1 = w2 + w3;
    vec2 h0 = (i - 0.5 + w1 / g0) / size, h1 = (i + 1.5 + w3 / g1) / size;
    vec4 a = textureLod(s, vec3(h0.x, h0.y, uvf.z), lod), b = textureLod(s, vec3(h1.x, h0.y, uvf.z), lod);
    vec4 c = textureLod(s, vec3(h0.x, h1.y, uvf.z), lod), d = textureLod(s, vec3(h1.x, h1.y, uvf.z), lod);
    return g0.y * (g0.x * a + g1.x * b) + g1.y * (g0.x * c + g1.x * d);
}

// noise of period `period` km at q (km, the noise's frame)
float noiseAt(vec3 q, float period) { return textureLod(uNoise, q / period, 0.0).r; }
// an octave's weight at footprint fp: 1 well resolved, 0 below the pixel (faded toward its mean)
// (the noise's features are ~period/3: fully in at >= 8 px, gone at 4 px)
float octave(float period, float fp) { return clamp(2.0 - 24.0 * fp / period, 0.0, 1.0); }
float hash(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
vec3 toLinear(vec3 c) { return pow(c, vec3(2.2)); }

// stable ray / sphere of altitude ha from the camera: (near, far), far < near when missed
vec2 sphere(vec3 d, float ha) {
    float b = (R + uCamAlt) * dot(uCamUp, d);
    float c = (uCamAlt - ha) * (2.0 * R + uCamAlt + ha);
    float disc = b * b - c;
    if (disc < 0.0) return vec2(1.0, -1.0);
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}
// the first crossing of the sphere of altitude ha past t (1e9: none)
float nextCross(vec3 d, float ha, float t) {
    vec2 s = sphere(d, ha);
    if (s.y < s.x) return 1e9;
    if (s.x > t + 1e-3) return s.x;
    if (s.y > t + 1e-3) return s.y;
    return 1e9;
}
float hg(float c, float g) { float g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5)); }
