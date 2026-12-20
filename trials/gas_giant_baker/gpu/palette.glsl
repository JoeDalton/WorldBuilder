// The tracers' colour (tracers.py: the same formula; PAL_* #defined by tracers.glsl_defines).
// t: stored tracers (r ammonia, g chromophore / PAL_CHROMO_MAX, b clearing, a plume); sinLat: sin of latitude.
// Returns the bake's display colour (sRGB-ish 0..1).
vec3 paletteColour(vec4 t, float sinLat) {
    vec3 deck = mix(PAL_TAN, PAL_WHITE, t.r);
    vec3 col = deck * exp(-t.g * PAL_CHROMO_MAX * PAL_K);
    col = mix(col, PAL_DEEP, t.b);
    float w = smoothstep(PAL_POLAR.x, PAL_POLAR.y, abs(sinLat));
    return clamp(col * mix(vec3(1.0), PAL_HAZE, w), 0.0, 1.0);
}
