// Shared by every pass. NLON, NLAT (flow grid), DLON, DLAT (dye grid) are #defined by the host.
#define PI 3.14159265358979
#define MAX_VORT 16
#define MAX_PLUMES 64
#define N_STIR 48

vec3 dirOf(float lat, float lon) { return vec3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)); }
float latOf(vec3 p) { return asin(clamp(p.z, -1.0, 1.0)); }
float lonOf(vec3 p) { float l = atan(p.y, p.x); return l < 0.0 ? l + 2.0 * PI : l; }

// grid (i, j) of a w x h lat-lon grid: lon = i * 2pi / w, lat = -pi/2 + (j + .5) pi / h
vec3 cellDir(ivec2 c, int w, int h) {
    return dirOf(-0.5 * PI + (float(c.y) + 0.5) * PI / float(h), float(c.x) * 2.0 * PI / float(w));
}
// fractional cell of a direction
vec2 cellOf(vec3 p, int w, int h) {
    return vec2(lonOf(p) / (2.0 * PI) * float(w), (latOf(p) + 0.5 * PI) / PI * float(h) - 0.5);
}
// rows past a pole are the rows on the other side, half a turn round
ivec2 wrapCell(ivec2 c, int w, int h) {
    if (c.y < 0) { c.y = -1 - c.y; c.x += w / 2; }
    if (c.y >= h) { c.y = 2 * h - 1 - c.y; c.x += w / 2; }
    c.x = ((c.x % w) + w) % w;
    return c;
}
vec3 eastOf(vec3 p) { float l = lonOf(p); return vec3(-sin(l), cos(l), 0.0); }
vec3 northOf(vec3 p) { return cross(p, eastOf(p)); }

// Catmull-Rom weights
vec4 crWeights(float t) {
    float t2 = t * t, t3 = t2 * t;
    return vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2);
}

// Round to the nearest half float (image stores to rgba16f truncate toward zero on this driver: the dye drifts dark)
vec4 roundHalf(vec4 v) {
    vec4 a = max(abs(v), vec4(6.2e-5));
    vec4 q = exp2(floor(log2(a)) - 10.0);
    return sign(v) * round(abs(v) / q) * q;
}
