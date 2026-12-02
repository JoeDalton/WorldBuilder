#version 330

// The sun impostor (world_builder.sky.sun): a spherical cap of the sky
// sphere around the sun's direction, a few pixels wider than its disc.
// Its vertices are (share of the cap's angular radius, azimuth); the cap is
// turned toward the sun here and drawn on the far plane, as the sky sphere
// (sky.vert): the fragment shader writes the disc's own depth.

#pragma include "../../shaders/depth_convention.glsl"

in vec4 p3d_Vertex;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec4 uSunDisc;   // toward the sun (unit), its distance in its radii
uniform float uSunCap;   // the cap's angular radius, radians

out vec3 vDir;

void main() {
    vec3 L = uSunDisc.xyz;
    vec3 T = normalize(cross(L, abs(L.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
    vec3 B = cross(L, T);
    float theta = p3d_Vertex.x * uSunCap;
    float phi = p3d_Vertex.y;
    vec3 dir = L * cos(theta) + (T * cos(phi) + B * sin(phi)) * sin(theta);
    vDir = dir;
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(dir, 1.0);
    gl_Position.z = depthFarZ(gl_Position.w);
    // Never under the water: the reflection pass's clip plane passes it.
    gl_ClipDistance[0] = 1.0;
}
