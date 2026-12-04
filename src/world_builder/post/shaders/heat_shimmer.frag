#version 140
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

float hash(vec2 p) {
    p = fract(p * vec2(0.1031, 0.1030));
    p += dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * p.x);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y) * 2.0 - 1.0;
}

float heatAt(vec2 uv) {
    return 1.0 - texture(sceneTex, uv * texScale).a;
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
        vec2 n = vec2(valueNoise(p), valueNoise(p + vec2(17.3, 5.1)))
               + 0.5 * vec2(valueNoise(2.03 * p + 31.7), valueNoise(2.03 * p + 7.9));
        uv += n * (uHeat.x / 1.5) * heat * rcpFrame / texScale;
    }
    p3d_FragColour = vec4(texture(sceneTex, uv * texScale).rgb, 1.0);
}
