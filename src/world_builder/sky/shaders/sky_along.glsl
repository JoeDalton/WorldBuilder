// The sky along a ray, for the shaders that draw it (sky.frag, sun.frag):
// include after atmosphere.glsl, sky_view.glsl and sky_common.glsl.

// The sky's linear colour along dir, the air's light along it, and how much
// light from the sun's direction reaches the camera through it
// (transmittance): what sky.frag draws, and the sun impostor (sun.frag)
// under its disc.
vec3 skyAlong(vec3 dir, out vec3 transmittance) {
    vec3 background = skyBackground(texture(uStars, uStarRotation * dir).rgb);
    vec3 inscatter;
    // From the sky-view table inside an atmosphere, marched from space.
    if (!skyViewAlong(dir, uSunDir, transmittance, inscatter)) {
        atmosphereAlong(dir, 1e30, uSunDir, transmittance, inscatter);
    }
    background *= starAdaptation(inscatter);
    if (atmoHitsGround(dir)) {
        background = vec3(0.0);  // the ground is in front (when not drawn yet)
    }
    return background * transmittance + inscatter;
}
