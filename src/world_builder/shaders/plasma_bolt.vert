#version 330
// A plasma bolt's ribbon (world_builder.plasma.PlasmaBolts): its channel's
// points, each twice (one per side), turned to face the camera about the
// channel and widened to the glow's reach, at least uMinPixels pixels.
//   p3d_Vertex    a point of the channel (the bolt's frame)
//   bolt_along    the channel's direction there (the bolt's frame)
//   bolt_ribbon   x: the side (-1, 1); y: the point's share of the trunk's
//                 length from where the strike starts (its progress)
//   bolt_branch   x: its width (a branch's share of the trunk's), y: its
//                 brightness (a branch's share)

uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
uniform float uReach;       // the glow's reach about the axis, metres
uniform float uPixelAngle;  // the view's angle per pixel, radians
uniform float uMinPixels;   // the ribbon's least half-width, pixels

in vec4 p3d_Vertex;
in vec3 bolt_along;
in vec2 bolt_ribbon;
in vec2 bolt_branch;

out float vAcross;    // the fragment's distance from the axis, metres (signed)
out float vReach;     // the ribbon's half-width there, metres
out float vPixel;     // one pixel there, metres
out float vArc;       // its share of the bolt's length
out float vWidth;     // the branch's width
out float vBright;    // the branch's brightness
out float vDistance;  // from the camera, metres

void main() {
    vec4 view = p3d_ModelViewMatrix * p3d_Vertex;
    vec3 along = normalize(mat3(p3d_ModelViewMatrix) * bolt_along);
    float distance = length(view.xyz);
    // Across the channel, as seen: the side perpendicular to it and the eye.
    vec3 side = cross(along, view.xyz / max(distance, 1e-6));
    float sideLength = length(side);
    // End-on, any side will do.
    side = sideLength > 1e-4 ? side / sideLength : normalize(cross(along, vec3(0.0, 0.0, 1.0) + along.yzx));
    float pixel = distance * uPixelAngle;
    float reach = max(uReach * bolt_branch.x, uMinPixels * pixel);
    view.xyz += side * (bolt_ribbon.x * reach);
    vAcross = bolt_ribbon.x * reach;
    vReach = reach;
    vPixel = pixel;
    vArc = bolt_ribbon.y;
    vWidth = bolt_branch.x;
    vBright = bolt_branch.y;
    vDistance = distance;
    gl_Position = p3d_ProjectionMatrix * view;
}
