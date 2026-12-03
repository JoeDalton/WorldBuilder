#version 330
// A plasma bolt's ribbon (world_builder.plasma.PlasmaBolts): the channel's
// white core and its tinted glow at the fragment's distance from the axis
// (plasma_bolt.glsl), up to where the strike has reached (uProgress), its
// light through the exposure and the tonemap, over the view (the brighter). A cloud in
// front fades it (cloud_cover.glsl: World.track_translucent; without a world
// tracking it, clouds.cover.no_cover gives it none).

#pragma include "../atmosphere/shaders/display.glsl"
#pragma include "plasma_bolt.glsl"
#pragma include "cloud_cover.glsl"

uniform float uProgress;    // how far down its length the strike has reached, 0-1
uniform float uRadius;      // the channel's radius, metres (a flare widens it)
uniform float uBrightness;  // the timeline's brightness now, 0 = dark
uniform float uIntensity;   // the bolt's light at its core, before exposure
uniform float uGlowPower;   // the glow's falloff (the reference's 0.8)
uniform vec3 uTint;         // the glow's colour
uniform float uExposure;    // the view's pre-tonemap exposure

in float vAcross;
in float vReach;
in float vPixel;
in float vArc;
in float vWidth;
in float vBright;
in float vDistance;

out vec4 fragColour;

void main() {
    // Nothing past the leader's tip, nothing while dark.
    if (vArc > uProgress || uBrightness <= 0.0) {
        discard;
    }
    float d = abs(vAcross);
    // A channel thinner than a pixel and a half is drawn that wide, as
    // bright: a far bolt stays a soft line, not a flicker of sub-pixel
    // samples.
    float radius = max(uRadius * vWidth, 1.5 * vPixel);
    vec3 light = plasmaColour(d, radius, uGlowPower, vReach, uTint)
               * (uIntensity * uBrightness * vBright);
    vec3 colour = displayColour(light * uExposure);
    colour *= 1.0 - cloudCoverBefore(gl_FragCoord.xy, vDistance);
    // Over the view by the brighter of the two (the blend's max): light,
    // no coverage.
    fragColour = vec4(colour, 0.0);
}
