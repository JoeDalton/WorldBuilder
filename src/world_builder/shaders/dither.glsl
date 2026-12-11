// A stable dither per pixel. Include with #pragma include (guarded: once
// per shader).

#ifndef DITHER_GLSL
#define DITHER_GLSL

// Interleaved gradient noise (Jimenez 2014): in [0, 1), from a pixel's
// coordinates (gl_FragCoord.xy).
float interleavedGradient(vec2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

#endif  // DITHER_GLSL
