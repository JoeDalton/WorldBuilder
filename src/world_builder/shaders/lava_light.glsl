// The lava's light round a point (world_builder.ocean.lava_light): the share
// of the ground that is lava within a radius of the point under it, from
// the bake's four levels (its channels: its texel, then twice, four and
// eight times as wide), blended by the radius's octave. A glowing plane
// lights a point at height z above it mostly from within about z: the
// callers pass their height above the lava as the radius. Shared by the
// clouds (cloud_shading.glsl) and the lava planet's ground (terrain_frag.glsl).
uniform samplerCube uLavaLightMap;  // the shares (ocean.lava_light.lava_share_cube)

// The share at direction dir (planet axes, any length) within radius
// metres, texel the bake's level 0 texel (metres).
float lavaShare(vec3 dir, float radius, float texel) {
    vec4 s = texture(uLavaLightMap, dir);
    float x = clamp(log2(max(radius, texel) / texel), 0.0, 3.0);
    if (x < 1.0) return mix(s.x, s.y, x);
    if (x < 2.0) return mix(s.y, s.z, x - 1.0);
    return mix(s.z, s.w, x - 2.0);
}
