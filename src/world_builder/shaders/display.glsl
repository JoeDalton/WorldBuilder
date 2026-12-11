// Linear radiance to display colour: the tonemap the terrain, the sky, the
// stars and the clouds share. Include with #pragma include (guarded: once per shader).

#ifndef DISPLAY_GLSL
#define DISPLAY_GLSL

// The ACES fit's toe (Hill's RRT + ODT) crushes everything under v = 0.00325
// to black, and the 1/2.2 gamma makes the curve all but vertical just above:
// a dim gradient (a glare's edge, a nebula's) showed a hard edge where it
// crossed it. Under ACES_TOE the curve is a power of v instead, of the same
// value and slope there: from 0, with no step (utils/display.py's twin; aces_inverse,
// below, undoes it).
const float ACES_TOE = 0.01;
const float ACES_TOE_VALUE = 0.0010525346409898456;  // the fit's a / b at ACES_TOE
const float ACES_TOE_POWER = 1.7278107219872314;     // its slope there, matched

vec3 aces_tonemap(vec3 colour) {
    mat3 m1 = mat3(
        0.59719, 0.07600, 0.02840,
        0.35458, 0.90834, 0.13383,
        0.04823, 0.01566, 0.83777
    );
    mat3 m2 = mat3(
         1.60475, -0.10208, -0.00327,
        -0.53108,  1.10813, -0.07276,
        -0.07367, -0.00605,  1.07602
    );
    vec3 v = m1 * colour;
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    vec3 toe = ACES_TOE_VALUE * pow(max(v, vec3(0.0)) / ACES_TOE, vec3(ACES_TOE_POWER));
    vec3 f = mix(a / b, toe, lessThan(v, vec3(ACES_TOE)));
    return pow(clamp(m2 * f, 0.0, 1.0), vec3(1.0 / 2.2));
}

// The brightest channel of a linear colour (never 0: it divides).
float displayPeak(vec3 colour) {
    return max(max(colour.r, colour.g), max(colour.b, 1e-6));
}

// A linear colour's hue at its brightest channel's tonemapped level. Per
// channel, the tonemap flattens whatever is brighter than white toward
// white: an orange light far past white maps to white. Scaled by its peak
// instead, it keeps its hue.
vec3 keptHue(vec3 colour, float peak) {
    return pow(colour / peak, vec3(1.0 / 2.2)) * aces_tonemap(vec3(peak)).g;
}

// Where displayColour starts keeping the hue (brightest channel, after
// exposure), and where it keeps it fully.
const float KEEP_HUE_FROM = 0.4;
const float KEEP_HUE_TO = 5.0;

// The tonemap per channel up to KEEP_HUE_FROM, fading to the kept hue by
// KEEP_HUE_TO: below white, a light tint desaturates as it does on everything
// else; far above, a coloured light keeps its colour.
vec3 displayColour(vec3 colour) {
    float peak = displayPeak(colour);
    float keep = smoothstep(KEEP_HUE_FROM, KEEP_HUE_TO, peak);
    vec3 display = aces_tonemap(colour);
    return keep > 0.0 ? mix(display, keptHue(colour, peak), keep) : display;
}

// Linear light (after the exposure) to the display: the tonemap
// (tonemap == 1: the world's uTonemap), or the plain gamma encoding.
vec3 displayEncode(vec3 colour, int tonemap) {
    return tonemap == 1 ? aces_tonemap(colour) : pow(clamp(colour, 0.0, 1.0), vec3(1.0 / 2.2));
}

// The exact inverse of aces_tonemap (before its exposure): display colour back to
// the linear light it came from. A display of 1 decodes to ~25, so the
// clamped highlights stay bright.
vec3 aces_inverse(vec3 display) {
    mat3 m1i = mat3(
         1.764741, -0.147028, -0.036337,
        -0.675778,  1.160252, -0.162436,
        -0.088963, -0.013224,  1.198773
    );
    mat3 m2i = mat3(
        0.643038, 0.059269, 0.005962,
        0.311187, 0.931436, 0.063929,
        0.045775, 0.009295, 0.930118
    );
    vec3 w = min(m2i * pow(clamp(display, 0.0, 1.0), vec3(2.2)), vec3(1.0));
    vec3 qa = 1.0 - 0.983729 * w;
    vec3 qb = 0.0245786 - 0.4329510 * w;
    vec3 qc = -(0.000090537 + 0.238081 * w);
    vec3 v = (-qb + sqrt(max(qb * qb - 4.0 * qa * qc, 0.0))) / (2.0 * qa);
    // Under the toe (display.glsl's ACES_TOE): its power undone
    vec3 toe = ACES_TOE * pow(max(w, vec3(0.0)) / ACES_TOE_VALUE, vec3(1.0 / ACES_TOE_POWER));
    v = mix(v, toe, lessThan(w, vec3(ACES_TOE_VALUE)));
    return max(m1i * v, vec3(0.0));
}

// Light added to a display colour, as if it had been in the linear light the
// colour was encoded from: decoded per channel (aces_inverse), the light
// added, encoded again (displayColour). For a light that comes and goes over
// what is already drawn (a flash in a cloud). light is after exposure.
vec3 displayAddLight(vec3 display, vec3 light) {
    return displayColour(aces_inverse(display) + light);
}

// The inverse of displayColour, which the reflection's clouds
// and sky are written by (the sky's keeps its hue the same way): display
// colour back to linear light (after exposure). Per channel (aces_inverse)
// where the brightest channel decodes below KEEP_HUE_FROM; above, the hue
// kept, the colour's peak from its brightest channel (grey maps to grey) and
// its ratios from the display's; between, mixed as the encoder mixes, then
// one correction by the colour encoded again. Per channel throughout, a lit
// cloud's slight warmth (display red 0.95 against blue 0.85) came back as a
// red twice its blue, near 1 where that curve is steep: the clouds'
// reflection orange at noon. Worst error a few percent (utils/display.py's
// display_inverse on the CPU).
vec3 displayInverse(vec3 display) {
    vec3 linear = aces_inverse(display);
    float top = max(max(display.r, display.g), display.b);
    if (top <= 0.0) {
        return linear;
    }
    float peak = aces_inverse(vec3(top)).g;
    float keep = smoothstep(KEEP_HUE_FROM, KEEP_HUE_TO, peak);
    if (keep <= 0.0) {
        return linear;
    }
    linear = mix(linear, peak * pow(display / top, vec3(2.2)), keep);
    vec3 again = displayColour(linear);
    return linear * pow(max(display, vec3(1e-4)) / max(again, vec3(1e-4)), vec3(2.2));
}

#endif  // DISPLAY_GLSL
