#version 330

// The sky: the background (painted, or the procedural glow) seen through
// every atmosphere, the air's light, and the sun's glare, corona,
// chromosphere and prominences (sun_surface.glsl, prominences.glsl).
// Drawn first, behind everything; what is drawn over it applies the
// atmospheres itself. Tonemapped like the terrain. The sun's disc is drawn
// just after it (sun.frag, the sun impostor), then the procedural stars as
// points (stars.vert).

#pragma include "../../atmosphere/shaders/atmosphere.glsl"
#pragma include "../../atmosphere/shaders/sky_view.glsl"
#pragma include "sky_common.glsl"
#pragma include "sky_along.glsl"
#pragma include "sun_surface.glsl"

in vec3 vDir;
out vec4 fragColour;

void main() {
    vec3 dir = normalize(vDir);
    vec3 transmittance;
    vec3 colour = skyAlong(dir, transmittance);
    vec4 prominences = vec4(0.0, 0.0, 0.0, 1.0);
    if (!atmoHitsGround(dir)) {
        // No disc here (the impostor's): its impact for what is above it
        vec3 disc = sunDiscAlong(dir, uSunDisc.xyz, uSunDisc.w, uSunPixelAngle);
        disc.x = 0.0;
        colour += sunLightAlong(dir, transmittance, vec3(0.0, 1.0, 1.0), vec3(0.0));
        colour += uSunRadiance * transmittance * sunAboveAlong(dir, disc);
        prominences = sunProminencesAlong(dir, disc);
        prominences.rgb *= transmittance;
    }
    // The prominences shown as the disc's relief is (per channel: bright
    // and dense, yellow to white; thin, deep red), over what is behind them,
    // dimmed through them.
    fragColour = vec4(skyDisplay(colour, 0.0) * prominences.a + aces_tonemap(prominences.rgb),
                     1.0);
}
