#version 330

// The sun impostor (world_builder.sky.sun): its disc as a sphere
// (antialiased by the pixel's footprint, limb-darkened per channel, its
// surface: its magma's granules and supergranules, spots, faculae) and the sky round its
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
out vec4 fragColour;

uniform mat4  p3d_ModelViewProjectionMatrix;
uniform float uSunModelRadius;   // its radius in this node's units (0: at infinity)
uniform vec3  uLimbU;            // limb darkening (SunSurfaceLook.limb_darkening_linear, limb_darkening_quadratic)
uniform vec3  uLimbV;
uniform vec3  uSunLimbScale;     // 1 / the darkened disc's mean: a uniform one's light
// The surface (sun_surface.glsl's sunSurface; StarSurfaceLook, StarSettings)
uniform int   uSunDetail;        // the magma's scales drawn, 1 to 3
uniform vec4  uSpots;            // threshold, faculae, cover

// The disc's radius on screen (pixels) over which its relief comes in
const float SUN_RELIEF_FROM_PIXELS = 16.0;
const float SUN_RELIEF_TO_PIXELS = 96.0;
// The relief's exposure: its light (1 on average) to the display
const float SUN_RELIEF_EXPOSURE = 1.25;
const vec3 SUN_LUMINANCE = vec3(0.2126, 0.7152, 0.0722);

// The surface's relief as shown (sun_surface.relief): its light (the
// magma's colours and the limb's darkening, 1 at a smooth disc's centre)
// through the tonemap, per channel: the hottest past white (white hot), the
// rest at their own colour (yellow, orange, red) and brightness.
vec3 sunRelief(vec3 light) {
    return aces_tonemap(light * SUN_RELIEF_EXPOSURE);
}

void main() {
    vec3 dir = normalize(vDir);
    vec3 L = uSunDisc.xyz;
    float D = uSunDisc.w;
    vec3 disc = sunDiscAlong(dir, L, D, uSunPixelAngle);
    vec3 transmittance;
    vec3 colour = skyAlong(dir, transmittance);
    vec3 relief = vec3(1.0);
    vec4 prominences = vec4(0.0, 0.0, 0.0, 1.0);  // in front: light, transmittance
    if (!atmoHitsGround(dir)) {
        // The camera from the sun's centre and the ray, in its own frame,
        // its radii; tc: the ray's closest approach to the centre.
        vec3 o = uSunFrame * (-L * D);
        vec3 ds = uSunFrame * dir;
        float tc = D * dot(dir, L);
        uint seed = uint(uSunSeed);
        vec3 limb = limbDarkening(disc.y, uLimbU, uLimbV);
        vec3 surface = vec3(1.0);
        if (disc.x > 0.0 && D > 1.0) {
            float hit = tc - disc.y;  // radii to the surface
            vec3 p = normalize(o + ds * hit);
            surface = sunSurface(p, disc.y, max(hit, 1e-3) * uSunPixelAngle, uSunDetail,
                                 uSpots, seed);
        }
        // Its light: a uniform disc's on the whole (uSunLimbScale), the
        // surface's brightness (its colours are the relief's).
        float bright = dot(surface, SUN_LUMINANCE);
        colour += sunLightAlong(dir, transmittance, disc, limb * uSunLimbScale * bright);
        // Shown: at its kept hue (skyDisplay), as bright as white, through
        // its relief (the limb, the surface's colours: sunRelief), as
        // through a filter: a disc large on screen (from 16 to 96 pixels in
        // radius); a small one stays the overexposed white an eye sees.
        float radiusPixels = asin(min(1.0 / D, 1.0)) / max(uSunPixelAngle, 1e-9);
        float strength = smoothstep(SUN_RELIEF_FROM_PIXELS, SUN_RELIEF_TO_PIXELS, radiusPixels);
        relief = mix(vec3(1.0), sunRelief(limb * surface), strength);
        colour += uSunRadiance * transmittance * sunAboveAlong(dir, disc);
        // The prominences, in front of the disc too (stopped at its surface)
        prominences = sunProminencesAlong(dir, disc);
        prominences.rgb *= transmittance;
    }
    vec3 shown = skyDisplay(colour, disc.x);
    // The prominences shown as the relief is (per channel: bright and dense,
    // yellow to white; thin, deep red), over the disc and the sky dimmed
    // through them (sky.frag's, the same: no seam at the cap's edge).
    fragColour = vec4(mix(shown, shown * relief, disc.x) * prominences.a
                     + aces_tonemap(prominences.rgb), 1.0);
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
