// A surface lit by the sun as a sphere, not a point (world_builder.sun's
// sphere_light_cosine, representative_point, widened_a: the CPU
// twins). Include with #pragma include; sun.glsl (shadows.glsl has it) gives
// the disc's size at the camera, uSunAngularRadius.

#ifndef SUN_LIGHT_GLSL
#define SUN_LIGHT_GLSL

#pragma include "sun.glsl"
#pragma include "constants.glsl"

// The share of the sky's light a surface facing n gets (up: the local
// vertical): a hemisphere's, 1 facing up, 0.1 facing down.
float skyFacing(vec3 n, vec3 up) {
    return 0.55 + 0.45 * dot(n, up);
}


// The sine of the sun's angular radius, as the camera sees it.
float sunSinRadius() {
    return sin(uSunAngularRadius);
}

// A uniform sphere's light on a surface whose normal is NdotL from its
// centre, sinRadius the sine of its angular radius, against a point's at
// normal incidence: max(NdotL, 0) while the whole disc is above the
// surface's horizon (exactly: the same float), and the closed form of the
// part above it as it sets (Snyder 1996; Lagarde and de Rousiers,
// "Moving Frostbite to PBR", the sphere's illuminance over pi sin^2).
float sphereLightCosine(float NdotL, float sinRadius) {
    float s2 = sinRadius * sinRadius;
    if (NdotL * NdotL > s2 || s2 <= 0.0) {
        return max(NdotL, 0.0);
    }
    float sinTheta = sqrt(max(1.0 - NdotL * NdotL, 1e-12));
    float x = sqrt(1.0 / s2 - 1.0);
    float y = -x * (NdotL / sinTheta);
    float sinThetaSqrtY = sinTheta * sqrt(max(1.0 - y * y, 0.0));
    float e = (NdotL * acos(clamp(y, -1.0, 1.0)) - x * sinThetaSqrtY) * s2
              + atan(sinThetaSqrtY / x);
    return max(e, 0.0) / (WB_PI * s2);
}

// The direction to the point of the sun's disc nearest the reflected ray R
// (Karis 2013's representative point), L its centre (unit), sinRadius its
// size: the specular highlight of a sphere, not a point.
vec3 sunRepresentativeL(vec3 R, vec3 L, float sinRadius) {
    // The sphere a unit away, sinRadius wide; its point nearest the ray.
    vec3 toRay = dot(L, R) * R - L;
    float len = length(toRay);
    vec3 p = L + toRay * (len > 0.0 ? clamp(sinRadius / len, 0.0, 1.0) : 0.0);
    return normalize(p);
}

// The roughness (GGX a) a sphere widens a lobe to, and the energy kept,
// (a / a')^2 (Karis 2013).
float sunWidenedA(float a, float sinRadius) {
    return clamp(a + 0.5 * sinRadius, 0.0, 1.0);
}

#endif
