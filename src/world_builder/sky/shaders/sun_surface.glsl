// The sun seen from the camera: its disc as a sphere, its surface's light and
// its glare (world_builder.sky.sun: the inputs, and the CPU twins disc_along
// and limb_darkening). The sky (sky.frag) draws the glare over its pixels,
// the sun impostor (sun.frag) the disc and the sky round it. Include with
// #pragma include.

#ifndef SUN_SURFACE_GLSL
#define SUN_SURFACE_GLSL

uniform vec3  uSunRadiance;     // the disc's linear radiance (before the air)
uniform vec4  uSunDisc;         // toward the sun (unit), its distance in its radii
uniform float uSunGlare;        // the lens glare (SunSurfaceLook.glare; 0: off)
uniform float uSunPixelAngle;   // a pixel's angle, radians

// The low sun (sunLightAlong): how much further its hue saturates at the rim
// and in the glare, how much less at the centre (a power of its hue: > 1
// redder, < 1 paler and brighter), and its glare's radiance (a share of the
// disc's) and width (in disc radii).
const float SUN_REDDEN = 0.6;
const float SUN_CORE = 0.9;
const float SUN_GLARE = 0.004;
const float SUN_GLARE_RADII = 2.0;

// The disc along a view ray dir (unit), the sun toward L (unit) at a distance
// of D of its radii (inside it, D < 1: every ray is its surface), one pixel
// spanning pixelAngle radians: (coverage, mu, impact). coverage: the pixel's
// share of the sphere, antialiased over the pixel's footprint at the sun;
// mu: the cosine between the surface's normal and the ray where it hits (1
// at the centre, 0 at the limb); impact: the ray's closest approach to the
// centre, in radii (h^2 = |oc|^2 - (oc.d)^2, from the cross product: exact
// for a far, small disc).
vec3 sunDiscAlong(vec3 dir, vec3 L, float D, float pixelAngle) {
    if (D <= 1.0) {
        return vec3(1.0, 1.0, 0.0);
    }
    float along = dot(dir, L);
    float h = D * length(cross(dir, L));
    float footprint = max(D * pixelAngle, 1e-6);
    float coverage = along > 0.0 ? clamp((1.0 - h) / footprint + 0.5, 0.0, 1.0) : 0.0;
    float hit = min(h, 1.0);
    return vec3(coverage, sqrt(max(1.0 - hit * hit, 0.0)), h);
}

// Limb darkening, per channel: I = 1 - u (1 - mu) - v (1 - mu)^2 (the limb
// redder: u and v larger in blue).
vec3 limbDarkening(float mu, vec3 u, vec3 v) {
    float x = 1.0 - mu;
    return max(1.0 - u * x - v * x * x, vec3(0.0));
}

// The sun's light reaching the camera along dir through the air in front
// (transmittance: the air's along this very ray): its disc (disc from
// sunDiscAlong, limb its darkening; none: coverage 0) and its glare. Low,
// the sun's light is no brighter than the glow round it on screen (both past
// white), and the disc was lost in it. So a low sun is drawn as an
// overexposed one looks: a hotter core (its own colour, half way to the pale
// one of an overexposed sun), a redder rim, and a glare of its own light
// round it. How low is read off its light (green against red), so it holds
// on any planet and leaves a high sun as it was. A lens's glare is added in
// space too, as the disc's solid angle.
vec3 sunLightAlong(vec3 dir, vec3 transmittance, vec3 disc, vec3 limb) {
    vec3 L = uSunDisc.xyz;
    float alpha = asin(min(1.0 / uSunDisc.w, 1.0));  // the disc's angular radius
    float angle = atan(length(cross(dir, L)), dot(dir, L));
    vec3 sunLight = uSunRadiance * transmittance;
    float sunPeak = max(max(sunLight.r, sunLight.g), max(sunLight.b, 1e-12));
    float low = smoothstep(0.75, 0.45, sunLight.g / sunPeak);
    float glare = SUN_GLARE * low * exp(-pow(angle / (SUN_GLARE_RADII * alpha), 2.0));
    float a2 = alpha * alpha;
    glare += uSunGlare * a2 / (angle * angle + a2);
    float rim = clamp(disc.z, 0.0, 1.0);
    float hue = 1.0 + low * mix(SUN_CORE - 1.0, SUN_REDDEN, rim * rim);
    return sunPeak * pow(sunLight / sunPeak, vec3(hue)) * (disc.x * limb + glare);
}

#endif
