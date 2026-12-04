// Lightning's light on the scene (world_builder.lightning_light): the lit
// bolts as line lights (a channel kilometres long lights the ground under its
// foot most, falling as 1 / distance, as a line does; a point at its middle
// would light a disc under a point in the air) and the storms' internal
// flashes as a brightening of the sky's light. No shadows (a shadow map from
// the bolt, each strike, is not worth a tenth of a second's flash): a surface
// facing away is dark, a ridge between does not hide it.
//
// Its inputs are the shared arrays lightning_light.py writes in place each
// frame (bind_lightning_light on a root: the terrain's, the models'); with
// no bolt lit and no flash it costs one uniform branch. Positions are
// relative to the camera, render frame, metres (the shaders' relPos).
// NumPy twins: lightning_light.segment_irradiance, segment_fluence.
// Include with #pragma include.

#ifndef LIGHTNING_LIGHT_GLSL
#define LIGHTNING_LIGHT_GLSL

const int MAX_BOLT_LIGHTS = 2;  // lightning_light.MAX_BOLT_LIGHTS

uniform int uLightningCount;                     // the bolts lit (0 = none)
uniform vec4 uLightningA[MAX_BOLT_LIGHTS];       // xyz one end; w its core radius, metres
uniform vec4 uLightningB[MAX_BOLT_LIGHTS];       // xyz the other end
uniform vec4 uLightningI[MAX_BOLT_LIGHTS];       // rgb its light per metre, before exposure
uniform vec3 uLightningAmbient;                  // the flashes' sky light, before exposure

// The irradiance at x, on a surface facing n, from a line A-B of intensity 1
// per metre, emitting the same every way: the integral of (n . l) / r^2 along
// it, closed form. The parts of the line behind the surface take off what
// the parts in front add (the sum clamped at 0): exact for a line wholly in
// front, near enough for a flash.
float segmentIrradiance(vec3 x, vec3 n, vec3 a, vec3 b, float radius) {
    vec3 axis = b - a;
    float len = length(axis);
    if (len < 1e-3) {
        return 0.0;
    }
    vec3 u = axis / len;
    vec3 d = a - x;
    float along = dot(d, u);                         // t of A from x's foot
    float h2 = max(dot(d, d) - along * along, max(radius * radius, 1e-6));
    float t0 = along;
    float t1 = along + len;
    float r0 = sqrt(t0 * t0 + h2);
    float r1 = sqrt(t1 * t1 + h2);
    float nu = dot(n, u);
    float k = dot(n, d) - along * nu;                // n . (the perpendicular)
    float e = k * (t1 / r1 - t0 / r0) / h2 - nu * (1.0 / r1 - 1.0 / r0);
    return max(e, 0.0);
}

// The fluence at x (the light a small sphere there catches, over its
// cross-section): the integral of 1 / r^2 along the line. A quarter of it is
// the irradiance averaged over the sphere: leaves, facing every way.
float segmentFluence(vec3 x, vec3 a, vec3 b, float radius) {
    vec3 axis = b - a;
    float len = length(axis);
    if (len < 1e-3) {
        return 0.0;
    }
    vec3 u = axis / len;
    vec3 d = a - x;
    float along = dot(d, u);
    float h = sqrt(max(dot(d, d) - along * along, max(radius * radius, 1e-6)));
    return (atan((along + len) / h) - atan(along / h)) / h;
}

// The diffuse light on a surface at relPos facing n (up: the local
// vertical, which the flashes' sky light comes from), before exposure; the
// caller multiplies by the albedo, as the sunlight.
vec3 lightningDiffuse(vec3 relPos, vec3 n, vec3 up) {
    if (uLightningCount <= 0 && uLightningAmbient == vec3(0.0)) {
        return vec3(0.0);
    }
    vec3 light = uLightningAmbient * (0.5 + 0.5 * dot(n, up));
    for (int i = 0; i < MAX_BOLT_LIGHTS; ++i) {
        if (i >= uLightningCount) {
            break;
        }
        light += uLightningI[i].rgb * segmentIrradiance(
            relPos, n, uLightningA[i].xyz, uLightningB[i].xyz, uLightningA[i].w);
    }
    return light;
}

// The same for leaves (no one facing: a quarter of the fluence) and a
// sky light from every side.
vec3 lightningOmni(vec3 relPos) {
    if (uLightningCount <= 0 && uLightningAmbient == vec3(0.0)) {
        return vec3(0.0);
    }
    vec3 light = 0.5 * uLightningAmbient;
    for (int i = 0; i < MAX_BOLT_LIGHTS; ++i) {
        if (i >= uLightningCount) {
            break;
        }
        light += uLightningI[i].rgb * (0.25 * segmentFluence(
            relPos, uLightningA[i].xyz, uLightningB[i].xyz, uLightningA[i].w));
    }
    return light;
}

// The point of a bolt's line nearest the reflected ray r from relPos: its
// glint's direction (the "representative point" of a tube light), and the
// light from it as if it all came from there, through irradiance (n's).
// Returns the direction toward it; light the irradiance-weighted colour.
vec3 lightningGlint(int i, vec3 relPos, vec3 n, vec3 r, out vec3 light) {
    vec3 a = uLightningA[i].xyz - relPos;
    vec3 b = uLightningB[i].xyz - relPos;
    vec3 ab = b - a;
    // The closest points of the ray (0 + r s) and the line (a + ab t)
    float rab = dot(r, ab);
    float denom = dot(ab, ab) - rab * rab;
    float t = denom > 1e-6 ? clamp((rab * dot(r, a) - dot(a, ab)) / denom, 0.0, 1.0) : 0.5;
    vec3 toward = normalize(a + ab * t);
    light = uLightningI[i].rgb * segmentIrradiance(
        relPos, n, uLightningA[i].xyz, uLightningB[i].xyz, uLightningA[i].w);
    return toward;
}

#endif
