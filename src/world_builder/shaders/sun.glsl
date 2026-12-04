// The sun seen from a point: its direction, its disc's angular radius and its
// brightness gain (world_builder.sun.SunGeometry is the CPU twin; the inputs
// are bound with Shadows.bind and shadows.bind_defaults, and rewritten in
// place each frame by Shadows.update). shadows.glsl includes it, so every
// shader that sees air has it. Positions are relative to the camera, render
// frame (its axes are the world's), metres.
//
// Without a world (uSunCentre.w == 0: a part alone, its tests) the sun is a
// direction: one angular radius, gain 1, whatever the point. The world's star
// is a sphere:
// the direction to its centre, asin(R / d), and
//     gain = (d_ref / d)^2 * artist(d / R)
// where artist is the look's brightness_curve_points (SunGeometry.gain_lut: texel i at
// u = i / (n - 1) over [log lo, log hi] of d / R, clamped).

#ifndef SUN_GLSL
#define SUN_GLSL

uniform vec4  uSunCentre;        // (centre - camera, metres; 1), or (toward it; 0)
uniform float uSunRadius;        // its radius, metres (with a position)
uniform float uSunAngularRadius; // at the camera (at infinity: everywhere), radians
uniform sampler1D uSunGain;      // the artist's curve (SunGeometry.gain_lut)
uniform vec4  uSunGainRange;     // (log lo, log hi, reference distance m, texels)

struct SunAt {
    vec3 L;               // toward the sun's centre, unit
    float angularRadius;  // its disc's angular radius, radians
    float gain;           // its brightness against the reference distance's
};

// The gain at distance d (metres) from the centre of a sun with a position.
float sunGainAt(float d) {
    float span = uSunGainRange.y - uSunGainRange.x;
    float u = clamp((log(d / uSunRadius) - uSunGainRange.x) / span, 0.0, 1.0);
    float n = uSunGainRange.w;
    float artist = texture(uSunGain, (u * (n - 1.0) + 0.5) / n).r;
    float k = uSunGainRange.z / d;
    return k * k * artist;
}

SunAt sunAt(vec3 rel) {
    SunAt s;
    if (uSunCentre.w == 0.0) {
        s.L = normalize(uSunCentre.xyz);
        s.angularRadius = uSunAngularRadius;
        s.gain = 1.0;
        return s;
    }
    vec3 c = uSunCentre.xyz - rel;
    float d = length(c);
    s.L = d > 0.0 ? c / d : vec3(0.0, 0.0, 1.0);
    s.angularRadius = asin(min(uSunRadius / d, 1.0));
    s.gain = sunGainAt(d);
    return s;
}

// The disc's angular radius at rel alone (the shadows' penumbrae).
float sunAngularRadiusAt(vec3 rel) {
    if (uSunCentre.w == 0.0) {
        return uSunAngularRadius;
    }
    return asin(min(uSunRadius / length(uSunCentre.xyz - rel), 1.0));
}

#endif
