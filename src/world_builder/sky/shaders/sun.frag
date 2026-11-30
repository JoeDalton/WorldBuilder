#version 330

// The sun impostor (world_builder.sky.sun): its disc as a sphere
// (antialiased by the pixel's footprint, limb-darkened per channel, its
// surface: granulation, supergranules, spots, faculae) and the sky round its
// edge (as sky.frag, glare, corona and all), seen through every atmosphere.
// Drawn just after the sky sphere, before the stars, over a cap a few pixels
// wider than the disc. The disc writes its own depth (the ray's
// hit on the sphere), so a nearer body hides it and it hides a farther one;
// the rest of the cap writes the far plane's, as the sky.

#pragma include "../../atmosphere/shaders/atmosphere.glsl"
#pragma include "../../atmosphere/shaders/sky_view.glsl"
#pragma include "sky_common.glsl"
#pragma include "sky_along.glsl"
#pragma include "sun_surface.glsl"
#pragma include "../../shaders/depth_convention.glsl"

in vec3 vDir;
out vec4 fragColor;

uniform mat4  p3d_ModelViewProjectionMatrix;
uniform float uSunModelRadius;   // its radius in this node's units (0: at infinity)
uniform vec3  uLimbU;            // limb darkening (SunSurfaceLook.limb_u, limb_v)
uniform vec3  uLimbV;
uniform vec3  uSunLimbScale;     // 1 / the darkened disc's mean: a uniform one's light
// The surface (sun_surface.glsl's sunSurface; SunSurfaceLook, SunSettings)
uniform int   uSunDetail;        // 1 to 3
uniform vec4  uGranules;         // granules: frequency, contrast; network: the same
uniform vec2  uGranuleTime;      // the first seed of the two, their crossfade
uniform vec4  uSpots;            // threshold, faculae, cover

// The disc's radius on screen (pixels) over which its relief comes in
const float SUN_RELIEF_FROM_PIXELS = 16.0;
const float SUN_RELIEF_TO_PIXELS = 96.0;

void main() {
    vec3 dir = normalize(vDir);
    vec3 L = uSunDisc.xyz;
    float D = uSunDisc.w;
    vec3 disc = sunDiscAlong(dir, L, D, uSunPixelAngle);
    vec3 transmittance;
    vec3 colour = skyAlong(dir, transmittance);
    vec3 relief = vec3(1.0);
    if (!atmoHitsGround(dir)) {
        // The camera from the sun's centre and the ray, in its own frame,
        // its radii; tc: the ray's closest approach to the centre.
        vec3 o = uSunFrame * (-L * D);
        vec3 ds = uSunFrame * dir;
        float tc = D * dot(dir, L);
        uint seed = uint(uSunSeed);
        vec3 limb = limbDarkening(disc.y, uLimbU, uLimbV);
        float surface = 1.0;
        if (disc.x > 0.0 && D > 1.0) {
            float hit = tc - disc.y;  // radii to the surface
            vec3 p = normalize(o + ds * hit);
            surface = sunSurface(p, disc.y, max(hit, 1e-3) * uSunPixelAngle, uSunDetail,
                                 uGranules, uGranuleTime, uSpots, seed);
        }
        // Its light: a uniform disc's on the whole (uSunLimbScale).
        colour += sunLightAlong(dir, transmittance, disc, limb * uSunLimbScale * surface);
        // Shown: at its kept hue (skyDisplay), as bright as white, so its
        // relief (the limb, the surface: 1 at a smooth disc's centre) darkens
        // it, as through a filter: a disc large on screen (from 16 to 96
        // pixels in radius); a small one stays the overexposed white an eye
        // sees.
        float radiusPixels = asin(min(1.0 / D, 1.0)) / max(uSunPixelAngle, 1e-9);
        float strength = smoothstep(SUN_RELIEF_FROM_PIXELS, SUN_RELIEF_TO_PIXELS, radiusPixels);
        relief = mix(vec3(1.0), clamp(limb * surface, 0.0, 1.0), strength);
        colour += uSunRadiance * transmittance * sunAboveAlong(dir, disc);
    }
    vec3 shown = skyDisplay(colour, disc.x);
    fragColor = vec4(mix(shown, shown * relief, disc.x), 1.0);
    // The disc at its own depth (a sun with a position), the rest on the far
    // plane (the camera's clear: its far-plane test passes there).
    float depth = depthClear();
    if (disc.x >= 0.5 && uSunModelRadius > 0.0 && D > 1.0) {
        float t = D * dot(dir, L) - disc.y;  // radii to the hit
        vec4 clip = p3d_ModelViewProjectionMatrix * vec4(dir * (t * uSunModelRadius), 1.0);
        // Off the clear value, but not by depthOffClear's 1e-7: in reversed
        // depth a sun 1e11 m away is near 1e-11, under any body's.
        depth = uDepthMode == DEPTH_STANDARD ? min(depthWindow(clip), 0.99999)
                                             : max(depthWindow(clip), 1e-30);
    }
    gl_FragDepth = depth;
}
