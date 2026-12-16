layout(rgba16f) uniform readonly image2D uDyeIn;
vec4 fetchD(ivec2 c) { return imageLoad(uDyeIn, wrapCell(c, DLON, DLAT)); }
vec4 sampleDye(vec3 p) {
    vec2 f = cellOf(p, DLON, DLAT);
    ivec2 b = ivec2(floor(f));
    vec2 t = f - vec2(b);
    vec4 wx = crWeights(t.x), wy = crWeights(t.y);
    vec4 s = vec4(0.0), lo = vec4(1e30), hi = vec4(-1e30);
    for (int y = 0; y < 4; y++) {
        vec4 row = vec4(0.0);
        for (int x = 0; x < 4; x++) {
            vec4 v = fetchD(b + ivec2(x - 1, y - 1));
            row += wx[x] * v;
            if ((x == 1 || x == 2) && (y == 1 || y == 2)) { lo = min(lo, v); hi = max(hi, v); }
        }
        s += wy[y] * row;
    }
    return clamp(s, lo, hi);
}
