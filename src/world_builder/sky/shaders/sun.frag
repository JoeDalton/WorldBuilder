#version 330

// The sun impostor (world_builder.sky.sun): its disc as a sphere
// (antialiased by the pixel's footprint, limb-darkened per channel) and the
// sky round its edge (as sky.frag, glare and all), seen through every
// atmosphere. Drawn just after the sky sphere, before the stars, over a cap
// a few pixels wider than the disc. The disc writes its own depth (the ray's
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

void main() {
    vec3 dir = normalize(vDir);
    vec3 L = uSunDisc.xyz;
    float D = uSunDisc.w;
    vec3 disc = sunDiscAlong(dir, L, D, uSunPixelAngle);
    vec3 transmittance;
    vec3 colour = skyAlong(dir, transmittance);
    if (!atmoHitsGround(dir)) {
        vec3 limb = limbDarkening(disc.y, uLimbU, uLimbV) * uSunLimbScale;
        colour += sunLightAlong(dir, transmittance, disc, limb);
    }
    fragColor = vec4(skyDisplay(colour, disc.x), 1.0);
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
