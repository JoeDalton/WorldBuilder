#version 330

// The sky: the background (painted, or the procedural glow) seen through
// every atmosphere, the air's light, and the sun's glare (sun_surface.glsl).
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
out vec4 fragColor;

void main() {
    vec3 dir = normalize(vDir);
    vec3 transmittance;
    vec3 colour = skyAlong(dir, transmittance);
    if (!atmoHitsGround(dir)) {
        colour += sunLightAlong(dir, transmittance, vec3(0.0, 1.0, 1.0), vec3(0.0));
    }
    fragColor = vec4(skyDisplay(colour, 0.0), 1.0);
}
