// A body's envelope: an optically thin shell round it (a star's corona; a
// gas giant's haze later), its light summed along a view ray. The frame is
// the body's own, in its radii: o the camera from its centre, d the ray
// (unit), h the ray's impact (closest approach to the centre), tc that
// closest approach's distance ahead of the camera. The ray is walked in the
// angle theta of s = h tan(theta) (s from the closest approach): a light
// falling as r^-k is h^(1-k) cos^(k-2)(theta) dtheta there, smooth however
// near the camera or the body (world_builder.sky.corona's envelope_arc is
// the twin). Include with #pragma include.

#ifndef ENVELOPE_GLSL
#define ENVELOPE_GLSL

// The angles of the ray from the camera to where it leaves the sphere of
// radius top: (theta0, theta1), empty (theta1 <= theta0) where it does not
// reach it ahead. The camera may be inside it.
vec2 envelopeArc(float h, float tc, float top) {
    h = max(h, 1e-4);
    if (h >= top) {
        return vec2(0.0);
    }
    return vec2(atan(-tc, h), atan(sqrt(top * top - h * h), h));
}

// The ray's point at angle theta, body frame.
vec3 envelopePoint(vec3 o, vec3 d, float h, float tc, float theta) {
    return o + d * (tc + h * tan(theta));
}

#endif
