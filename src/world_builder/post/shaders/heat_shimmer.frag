#version 140
#pragma include "../../shaders/noise_2d.glsl"
// Heat shimmer over lava: the view's pixels pushed about by hot air.
//
// The heat is in the view's alpha, as 1 - heat: the lava shader writes it
// (terrain_lava.frag, fading with distance), every other opaque surface
// writes 1, and the clouds' "over" blend keeps 1 - heat * (1 - cloud), so a
// cloud in front hides the heat it covers. Hot air rises: a pixel shimmers
// as much as the hottest of the pixels under it, up to uHeat.z pixels down,
// fading with that rise. The offset is two octaves of value noise drifting
// up with time, times that heat, at most uHeat.x pixels. Where there is no
// heat the pixel is copied as it is.
//
// The view may be padded to a power of two (texScale, as blit.frag).

uniform sampler2D sceneTex;
uniform vec2 texScale;
uniform vec2 rcpFrame;      // texScale / the view's size: a pixel, in UV
// x: strength, pixels; y: the noise's speed, its cells a second;
// z: the rise, pixels; w: the time, seconds
uniform vec4 uHeat;
in vec2 texcoord;
out vec4 p3d_FragColour;

const int RISE_TAPS = 6;
// The noise's cell, pixels (scaled with uHeat.x: the size of the eddies)
const float CELL_PER_STRENGTH = 6.0;

float heatAt(vec2 uv) {
    return 1.0 - texture(sceneTex, uv * texScale).a;
}

// The air's push along one axis: value noise in [-1, 1).
float eddy(vec2 p) {
    return valueNoise2D(p) * 2.0 - 1.0;
}

void main() {
    float heat = heatAt(texcoord);
    float step_ = uHeat.z / float(RISE_TAPS);
    for (int k = 1; k <= RISE_TAPS; ++k) {
        float below = float(k) * step_;
        float fade = 1.0 - float(k) / float(RISE_TAPS + 1);
        heat = max(heat, fade * heatAt(texcoord - vec2(0.0, below * rcpFrame.y / texScale.y)));
    }
    vec2 uv = texcoord;
    if (heat > 0.004) {
        vec2 pixel = texcoord * texScale / rcpFrame;   // the pixel's position
        float cell = max(CELL_PER_STRENGTH * uHeat.x, 1.0);
        vec2 p = pixel / cell - vec2(0.0, uHeat.w * uHeat.y);
        vec2 n = vec2(eddy(p), eddy(p + vec2(17.3, 5.1)))
               + 0.5 * vec2(eddy(2.03 * p + 31.7), eddy(2.03 * p + 7.9));
        uv += n * (uHeat.x / 1.5) * heat * rcpFrame / texScale;
    }
    p3d_FragColour = vec4(texture(sceneTex, uv * texScale).rgb, 1.0);
}
