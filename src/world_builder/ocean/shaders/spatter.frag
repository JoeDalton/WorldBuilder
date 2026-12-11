#version 330
// A lava bomb (world_builder.ocean.spatter): a round-ended streak, its light
// the magma's blackbody at its heat (over the lava's near mean, times the
// gains), through the exposure and the tonemap, over the view by the
// brighter of the two (the blend's max). A cloud in front fades it
// (cloud_cover.glsl).

#pragma include "../../shaders/display.glsl"
#pragma include "cloud_cover.glsl"
#pragma include "../../shaders/blackbody.glsl"

uniform float uSpatterLight;    // the light's scale: the gains over the lava's near mean
uniform float uExposure[1];     // the view's pre-tonemap exposure

in vec2 vAt;
in float vHalfLength;
in float vHeat;
in float vLight;
in float vDistance;

out vec4 fragColour;

void main() {
    // The distance from the streak's axis segment, in half-widths: a capsule
    vec2 q = vec2(max(abs(vAt.x) - vHalfLength, 0.0), vAt.y);
    float r = length(q);
    if (r >= 1.0 || vLight <= 0.0) {
        discard;
    }
    float core = 1.0 - smoothstep(0.35, 1.0, r);
    vec3 light = blackbodyColour(vHeat) * (uSpatterLight * vLight * core);
    vec3 colour = displayColour(light * uExposure[0]);
    colour *= 1.0 - cloudCoverBefore(gl_FragCoord.xy, vDistance);
    fragColour = vec4(colour, 0.0);
}
