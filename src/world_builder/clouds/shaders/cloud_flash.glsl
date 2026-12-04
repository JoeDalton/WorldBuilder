// Lightning's flashes inside the clouds (world_builder.clouds.lightning):
// the flash pass's light (cloud_flash_pass.glsl: each flash shaded through
// the clouds' density, at the march's resolution, every frame as it is)
// added by the composite (cloud_composite.frag) to the resolved cloud, after
// the history (the march's resolve would smear a flash over its 30-odd
// frames and reach a 4 x 4 block's pixels one a frame).
//
// Include after display.glsl. Their count 0 (no flash lit, the pass not
// drawn), no cost but a branch.

#ifndef CLOUD_FLASH_GLSL
#define CLOUD_FLASH_GLSL

uniform int uFlashCount;
uniform sampler2D uFlash;     // the flash pass's light, linear, before exposure; a its km
uniform ivec2 uFlashBlock;    // view pixels per texel of it
uniform float uFlashExposure; // the clouds' exposure

const float FLASH_SPREAD = 0.9;  // the upsampling's Gaussian, texels

// The flash pass's light at this pixel, whose cloud is km away: the 4 x 4
// texels about it, by a Gaussian (a flash's light through a cloud is soft;
// sampled every 8 pixels, a path toward it crossing a dense lobe or not
// from one texel to the next, it read as steps along the texels), each by
// how near its cloud is to this one (a dark cloud in front of a lit one
// keeps its own along their edge).
vec3 flashUpsampled(float km) {
    vec2 f = gl_FragCoord.xy / vec2(uFlashBlock) - 0.5;
    ivec2 base = ivec2(floor(f)) - 1;
    ivec2 last = textureSize(uFlash, 0) - 1;
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int k = 0; k < 16; ++k) {
        ivec2 at = base + ivec2(k & 3, k >> 2);
        vec4 texel = texelFetch(uFlash, clamp(at, ivec2(0), last), 0);
        vec2 off = vec2(at) - f;
        float near = exp(-dot(off, off) / (2.0 * FLASH_SPREAD * FLASH_SPREAD));
        // A texel of a cloud as far counts fully, any other a little (a
        // cloud smaller than a texel, none of them its)
        float match = 0.1 + exp(-abs(texel.a - km) / (0.25 * km + 0.1));
        float weight = near * match;
        sum += texel.rgb * weight;
        total += weight;
    }
    return sum / max(total, 1e-6);
}

// A resolved cloud pixel (premultiplied display colour and its coverage),
// km away, lit by the flashes: its colour decoded, the light it scatters
// added (by its coverage: a thin wisp catches little), encoded again.
vec4 cloudFlashed(vec4 cloud, float km) {
    if (uFlashCount <= 0 || cloud.a <= 0.0) {
        return cloud;
    }
    vec3 light = flashUpsampled(km) * uFlashExposure;
    if (max(max(light.r, light.g), light.b) <= 0.0) {
        return cloud;
    }
    vec3 display = cloud.rgb / max(cloud.a, 1e-4);
    return vec4(displayAddLight(display, light * cloud.a) * cloud.a, cloud.a);
}

#endif
