// Magma: an animated, flowing emissive surface (world_builder.magma: its
// look, what it is given, and the NumPy twins of these functions). Inspired
// by al-ro's "Magma elemental" (https://www.shadertoy.com/view/sdBGWh): a
// height field whose copies slide along its own slope and crossfade, each
// patch switching at its own moment, coloured by a blackbody table. Here in
// 3D (a tiling volume read at the surface's point, no triplanar), at several
// scales of one noise. Include with #pragma include.

#ifndef MAGMA_GLSL
#define MAGMA_GLSL

#pragma include "hash_noise.glsl"

uniform sampler3D uMagmaVolume;     // RGB the slope (signed, 0.5 = 0), A the height
uniform sampler2D uBlackbody;       // the colour from t_min (0) to t_max (1)
uniform sampler2D uMagmaMean;       // by footprint (u), scales drawn (v): RGB the light's divisor, A its blue (magma.MagmaInputs)
uniform mat3  uMagmaRotation[4];    // each scale's frame
uniform vec4  uMagmaScale[4];       // texels a surface unit, weight, 1 / period_s, mean height
uniform vec3  uMagmaOrigin[4];      // each scale's read origin, texels
uniform vec4  uMagmaPhase;          // each scale's flow phase: fract(time / period_s)
uniform vec4  uMagma;               // flow, steering_noise_scale, the heat's range (lo, hi)
uniform vec2  uMagmaFootprint;      // the mean table's log footprints (first, last)
uniform int   uMagmaCount;          // the look's scales
uniform int   uMagmaBreaker;        // the scale the repeat breakers are on
uniform int   uMagmaSeed;

const float MAGMA_VOLUME_SIZE = 128.0;
const float MAGMA_FEATURE_TEXELS = 4.0;   // half the main band's 8-texel wavelength
const float MAGMA_SLOPE = 0.5;
const float MAGMA_BLEND_TEXELS = 128.0;
const float MAGMA_WARP_TEXELS = 4.0;
const float MAGMA_PAIR_OFFSET = 37.0;
const float MAGMA_SECOND_OFFSET = 61.0;
const float MAGMA_MEAN_SIZE = 32.0;
const float MAGMA_MEAN_ROWS = 4.0;
const float MAGMA_STAGGER = 8.0;
// A quarter turn about (1, 1, 1) (magma.MAGMA_TURN), column-major
const mat3 MAGMA_TURN = mat3(
    1.0 / 3.0, 0.9106836025229591, -0.24401693585629247,
    -0.24401693585629247, 1.0 / 3.0, 0.9106836025229591,
    0.9106836025229591, -0.24401693585629247, 1.0 / 3.0);

float magmaRead(vec3 q) {
    return textureLod(uMagmaVolume, q / MAGMA_VOLUME_SIZE, 0.0).a;
}

// Two reads slid along the tangent slope (and drift, texels a cycle in the
// scale's frame, before the turn), each restarting in turn, crossfaded so
// neither jump shows; steep patches lower.
float magmaFlowed(vec3 q, vec4 slow, vec3 normal, float phase, mat3 turn, vec3 drift) {
    vec3 g = slow.rgb * 2.0 - 1.0;
    vec3 tangent = g - dot(g, normal) * normal;
    vec3 v = turn * (uMagma.x * tangent + drift);
    float a = magmaRead(q + phase * v);
    float b = magmaRead(q + MAGMA_PAIR_OFFSET + fract(phase + 0.5) * v);
    float h = a + (b - a) * abs(1.0 - 2.0 * phase);
    return h * (1.0 - MAGMA_SLOPE * length(tangent));
}

// The heat at point p (surface units) of a surface of normal (unit), a
// pixel footprint wide there, the first scales of the look drawn, at the
// node's clock (uMagmaPhase): (heat in [0, 1], 1 the hottest; the mean
// table's column for the footprint). A scale under its pixels (sunFadeIn's
// rule) is its mean. Each scale's features slide along drift too (texels a
// flow cycle, the surface's axes: a river's current).
vec2 magmaHeatDrifting(vec3 p, vec3 normal, float footprint, int scales, vec3 drift) {
    int drawn = clamp(scales, 1, uMagmaCount);
    uint seed = uint(uMagmaSeed);
    float wide = max(footprint, 1e-9);
    float s = 0.0;
    for (int i = 0; i < uMagmaCount; ++i) {
        vec4 scale = uMagmaScale[i];
        float fade = 0.0;
        if (i < drawn) {
            float cell = MAGMA_FEATURE_TEXELS / scale.x;  // a feature, surface units
            fade = smoothstep(1.5, 4.0, cell / wide);
        }
        float h = scale.w;
        if (fade > 0.0) {
            mat3 rotation = uMagmaRotation[i];
            vec3 local = p * scale.x;
            vec3 warp = vec3(0.0);
            vec3 cell = local / MAGMA_BLEND_TEXELS;
            if (i == uMagmaBreaker) {
                warp = MAGMA_WARP_TEXELS * (2.0 * vec3(valueNoise(cell, seed),
                                                       valueNoise(cell + 17.0, seed),
                                                       valueNoise(cell + 31.0, seed)) - 1.0);
            }
            vec3 q = uMagmaOrigin[i] + rotation * local + warp;
            vec4 slow = textureLod(uMagmaVolume, q / uMagma.y / MAGMA_VOLUME_SIZE, 0.0);
            vec3 nr = rotation * normal;
            float phase = fract(uMagmaPhase[i] + MAGMA_STAGGER * slow.a);
            vec3 bias = rotation * drift;
            float flowed = magmaFlowed(q, slow, nr, phase, mat3(1.0), bias);
            if (i == uMagmaBreaker) {
                vec3 q2 = uMagmaOrigin[i] + (MAGMA_TURN * rotation) * local
                          + MAGMA_SECOND_OFFSET + warp;
                float second = magmaFlowed(q2, slow, nr, phase, MAGMA_TURN, bias);
                float blend = smoothstep(0.3, 0.7, valueNoise(cell + 53.0, seed));
                flowed += (second - flowed) * blend;
            }
            h = fade * flowed + (1.0 - fade) * scale.w;
        }
        s += scale.y * h;
    }
    float heat = 1.0 - clamp((s - uMagma.z) / (uMagma.w - uMagma.z), 0.0, 1.0);
    float column = clamp((log(wide) - uMagmaFootprint.x)
                         / (uMagmaFootprint.y - uMagmaFootprint.x), 0.0, 1.0);
    return vec2(heat, column);
}

vec2 magmaHeat(vec3 p, vec3 normal, float footprint, int scales) {
    return magmaHeatDrifting(p, normal, footprint, scales, vec3(0.0));
}

// The blackbody table at heat h (linear, relative radiance).
vec3 magmaColour(float h) {
    float x = (clamp(h, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
    return texture(uBlackbody, vec2(x, 0.5)).rgb;
}

// The colour at heatColumn.x against the mean colour with the first scales
// drawn at the footprint's column heatColumn.y (magmaHeat's), per channel: 1
// on average (luminance) and the near field's mean hue, near and far (a
// faded field shows the colour of its mean heat, not the mean of its
// colours: the table puts it back); a lava's table keeps what the screen
// shows instead, the blue its hot cracks' white gave added by luminance (the
// crust stays black); its colours (white hot, red cool) are the look's.
vec3 magmaLight(vec2 heatColumn, int scales) {
    float u = (clamp(heatColumn.y, 0.0, 1.0) * (MAGMA_MEAN_SIZE - 1.0) + 0.5) / MAGMA_MEAN_SIZE;
    float v = (float(clamp(scales, 1, uMagmaCount)) - 0.5) / MAGMA_MEAN_ROWS;
    vec4 mean = texture(uMagmaMean, vec2(u, v));
    vec3 light = magmaColour(heatColumn.x) / mean.rgb;
    light.b += mean.a * dot(light, vec3(0.2126, 0.7152, 0.0722));
    return light;
}

#endif
