#version 330

#pragma include "../../shaders/depth_convention.glsl"
#pragma include "../../shaders/display.glsl"
#pragma include "cloud_flash.glsl"
// Lays the raymarch (clouds.march) over the view, premultiplied "over", at
// the cloud's own depth: the scene's depth test then hides it behind anything
// nearer, pixel by pixel, at the view's resolution (a game's model inside a
// cloud keeps the cloud in front of it, which the march put there, and loses
// any the history left behind it). In the clouds' slot among the view's bins:
// after the sky, before the cirrus. Lightning's flashes light it here, as it
// is this frame (cloud_flash.glsl).
uniform sampler2D uClouds;     // premultiplied
uniform sampler2D uDistance;   // the cloud's distance from the camera, km, 0 none
uniform vec2 uDownscale;       // the view's pixels per pixel of theirs, across and up
uniform int uDepthScale;       // view pixels per texel of the scene's depth (1)
// The scene's depth (the view's own, last frame's: the same depth space as
// gl_FragDepth here), the cloud's depth cut at it.
uniform sampler2D uSceneDepth;
// In motion that depth is behind this frame's scene (see main): the camera's
// move since (metres), this frame's clip space to the camera's surroundings
// (render axes), and those to last frame's clip space and back by the
// camera's move alone; the view's size, pixels (the depth's texels).
uniform float uCameraMoved;
uniform mat4 uClipToRel;
uniform mat4 uPrevSceneRelToClip;
uniform mat4 uPrevClipToSceneRel;
uniform vec2 uViewSize;
uniform mat4 p3d_ProjectionMatrix;
uniform mat4 p3d_ProjectionMatrixInverse;

in vec2 vNdc;
out vec4 fragColour;

// In motion the cloud is kept this share of the scene's distance in front of
// this frame's scene as reckoned from last frame's: what the reckoning misses
// (the relief within a texel of the depth: from orbit kilometres, ±0.3 % of the
// distance) would otherwise put a cloud at the ground behind it. Only the
// clouds that reach the ground move: their pixels, in front of the scene they
// lie on, the same.
const float MOVING_MARGIN = 5e-3;
// Last frame's depth is looked at this far (in camera moves) in front of the
// pixel's own: a cloud farther from it than that is in front of the scene now.
const float MOVING_REACH = 4.0;

// This frame's scene along the pixel's ray, metres from the camera, as last
// frame's depth tells it: the point *guess* along the ray was where last
// frame's view put a pixel; the scene there, moved by the camera's move, is
// the scene here (Karis' reprojection, the other way). At least as near as
// *guess*; *least* where last frame's view did not hold it (out of the view,
// or on the sky: a limb or a silhouette that was nearer the middle of the
// view a frame ago, the ground there aslant).
float sceneNow(vec3 dir, float guess, float least) {
    vec4 previous = uPrevSceneRelToClip * vec4(dir * guess, 1.0);
    if (previous.w <= 0.0) {
        return least;
    }
    vec2 ndc = previous.xy / previous.w;
    if (any(greaterThan(abs(ndc), vec2(1.0)))) {
        return least;
    }
    ivec2 texel = ivec2((ndc * 0.5 + 0.5) * uViewSize) / uDepthScale;
    float depth = texelFetch(uSceneDepth, texel, 0).r;
    if (!depthDrawn(depth)) {
        return least;
    }
    return min(guess, length(depthUnproject(uPrevClipToSceneRel, vec3(ndc, depthNdc(depth)))));
}

void main() {
    // Upsampled bilinearly (exactly the texel at full resolution); the
    // textures may be padded to powers of two.
    vec2 uv = gl_FragCoord.xy / uDownscale / vec2(textureSize(uClouds, 0));
    vec4 cloud = texture(uClouds, uv);
    float distance = texture(uDistance, uv).r * 1000.0;
    if (cloud.a <= 0.0 || distance <= 0.0) {
        discard;
    }
    // (p3d_ProjectionMatrix holds the GSG's 0-1 remap under clip control:
    // its near plane is the convention's too, but at 0 in standard 0-1 depth,
    // which no camera uses.)
    vec3 dir = depthViewRay(p3d_ProjectionMatrixInverse, vNdc);
    // A point at distance t along the ray is t * rayClip + eyeClip in clip
    // space: linear in t, so the scene's distance below is solved from its
    // depth with scalars, no matrix again.
    vec4 rayClip = p3d_ProjectionMatrix * vec4(dir, 0.0);
    vec4 eyeClip = p3d_ProjectionMatrix[3];
    vec4 clip = distance * rayClip + eyeClip;
    // Just off the cleared depth, or a cloud at the far plane fails the test.
    float depth = depthOffClear(clamp(depthWindow(clip), 0.0, 1.0));
    // No farther than the scene the march stopped at: everything it returned
    // lies in front of it. The resolved distance lags the fresh samples (the
    // history's mix): flying forward the clouds come nearer each frame, the
    // lagged distance put them behind the ground they hang over, and the
    // depth test cut them (90 % of a stratus lost; the edge against the
    // mountains sliding). The scene's depth does not lag.
    float scene = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy) / uDepthScale, 0).r;
    // That depth is last frame's, and the view's depth test this frame's.
    // Flying toward the ground, this frame's is nearer: by the camera's move
    // straight ahead, by more where the ground is seen aslant (from orbit
    // toward the limb, up to three moves). A cloud pinned at last frame's
    // failed the test where it reaches the ground: from orbit 5 % of the
    // clouds in dotted stripes, low down their edge against a mountain,
    // blinking as their distance jittered. So the cloud is kept in front of
    // this frame's scene as last frame's depth tells it (none when still).
    if (uCameraMoved > 0.0 && depthDrawn(scene)) {
        // (t rayClip.z + eyeClip.z) / (t rayClip.w + eyeClip.w) = s, for t
        float s = depthNdc(scene);
        float last = (eyeClip.z - s * eyeClip.w) / (s * rayClip.w - rayClip.z);
        if (distance > last - MOVING_REACH * uCameraMoved - MOVING_MARGIN * last) {
            vec3 rel = depthUnproject(uClipToRel, vec3(vNdc, s));
            float least = 0.5 * last;
            float guess = max(last - uCameraMoved, least);
            float pinned = sceneNow(normalize(rel), guess, least) * (1.0 - MOVING_MARGIN);
            if (distance > pinned) {
                depth = depthOffClear(clamp(depthWindow(pinned * rayClip + eyeClip), 0.0, 1.0));
            }
        }
    }
    depth = depthNoFartherThan(depth, scene);
    gl_FragDepth = depth;
    fragColour = cloudFlashed(cloud, distance / 1000.0);
}
