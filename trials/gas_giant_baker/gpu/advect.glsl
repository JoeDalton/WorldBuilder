// Semi-Lagrangian departure point on the sphere (midpoint rule), velocity from uVel (rgba32f, 3D).
uniform sampler2D uVel;  // NLON x NLAT, linear, wrap u, clamp v
uniform sampler2D uVelPrev;  // the step before: the trajectory uses 1.5 v(n) - 0.5 v(n-1), i.e. v at n + 1/2
uniform float uDt;

vec3 velAt(vec3 p) {
    vec2 c = cellOf(p, NLON, NLAT);
    vec2 uv = vec2((c.x + 0.5) / float(NLON), (c.y + 0.5) / float(NLAT));
    vec3 v = 1.5 * textureLod(uVel, uv, 0.0).xyz - 0.5 * textureLod(uVelPrev, uv, 0.0).xyz;
    return v - dot(v, p) * p;
}
vec3 departure(vec3 p) {
    vec3 mid = normalize(p - 0.5 * uDt * velAt(p));
    return normalize(p - uDt * velAt(mid));
}
