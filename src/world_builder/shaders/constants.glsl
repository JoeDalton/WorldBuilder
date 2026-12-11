// Constants the features' shaders share. Include with #pragma include
// (guarded: once per shader).

#ifndef CONSTANTS_GLSL
#define CONSTANTS_GLSL

const float WB_PI = 3.141592653589793;

// Rec. 709 luminance weights (linear light).
const vec3 LUMINANCE_709 = vec3(0.2126, 0.7152, 0.0722);

#endif  // CONSTANTS_GLSL
