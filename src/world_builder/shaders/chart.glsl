// The azimuthal equidistant chart (utils.chart.AzimuthalEquidistantChart):
// a direction's place on the flat map round a tangent point. Include with
// #pragma include (guarded: once per shader).

#ifndef CHART_GLSL
#define CHART_GLSL

// The unit dir's place, metres east and north of the chart's centre (up,
// east, north: its frame; radius: metres a radian): the angle from the
// centre by atan, precise near it (chart.from_dirs).
vec2 chartPlace(vec3 up, vec3 east, vec3 north, float radius, vec3 dir) {
    vec2 across = vec2(dot(dir, east), dot(dir, north));
    float sine = length(across);
    float angle = atan(sine, dot(dir, up));
    return across * (sine > 1e-9 ? radius * angle / sine : radius);
}

#endif  // CHART_GLSL
