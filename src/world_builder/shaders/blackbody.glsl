// The blackbody table (world_builder.magma.make_blackbody_texture): linear,
// relative radiance by heat, from t_min (0) to t_max (1). The magma and the
// lava bombs read it. Include with #pragma include (guarded: once per shader).

#ifndef BLACKBODY_GLSL
#define BLACKBODY_GLSL

uniform sampler2D uBlackbody;       // the colour from t_min (0) to t_max (1)

// The table at heat h, at its texel's centre.
vec3 blackbodyColour(float h) {
    float x = (clamp(h, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
    return texture(uBlackbody, vec2(x, 0.5)).rgb;
}

#endif  // BLACKBODY_GLSL
