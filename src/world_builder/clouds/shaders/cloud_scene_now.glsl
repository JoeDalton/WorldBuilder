// This frame's scene from last frame's depth (clouds.march): the clouds read
// the view's depth a frame late (performance.md §40), and in motion the scene
// it holds is where the camera saw it then. Flying toward the ground this
// frame's is nearer, away from it farther: by the camera's move along the
// ray straight ahead, by up to three moves where the ground is seen aslant
// (from orbit toward the limb). The march stops at this frame's scene (moving
// away it stopped short of the clouds that lie on the ground: 60 % of them
// lost from orbit), and the composite keeps the cloud in front of it (moving
// toward it the cloud failed the view's depth test where it reaches the
// ground: a mountain's edge blinking, from orbit dotted stripes).
//
// Included after depth_convention.glsl, with uSceneDepth, uDepthScale and
// uViewSize (the depth's view, pixels) declared.
#ifndef CLOUD_SCENE_NOW_GLSL
#define CLOUD_SCENE_NOW_GLSL

// The camera's move since last frame (metres; its length, 0 still), the
// camera's surroundings (render axes, relative to it now) to last frame's
// clip space and back, by the camera's move alone (the ground does not move
// with the clouds' wind): march.py, _MarchLayer.update.
uniform float uCameraMoved;
uniform vec3 uCameraMove;
uniform mat4 uPrevSceneRelToClip;
uniform mat4 uPrevClipToSceneRel;

// Where along a ray (*dir*, unit, render axes) last frame's scene at
// *last* metres is now, straight ahead: the move along the ray, at least
// half of *last*.
float sceneGuess(vec3 dir, float last) {
    return max(last - dot(uCameraMove, dir), 0.5 * last);
}

// This frame's scene along the ray, metres from the camera, as last frame's
// depth tells it: the point *guess* along the ray was where last frame's view
// put a pixel; the scene there, moved by the camera's move, is the scene here
// (a reprojection, the other way); *unseen* where last frame's view did not
// hold it (out of the view, or the sky: a limb or a silhouette nearer the
// middle a frame ago). Off by the relief within a depth texel (from orbit
// about ±0.3 % of the distance).
float sceneNow(vec3 dir, float guess, float unseen) {
    vec4 previous = uPrevSceneRelToClip * vec4(dir * guess, 1.0);
    if (previous.w <= 0.0) {
        return unseen;
    }
    vec2 ndc = previous.xy / previous.w;
    if (any(greaterThan(abs(ndc), vec2(1.0)))) {
        return unseen;
    }
    ivec2 texel = ivec2((ndc * 0.5 + 0.5) * uViewSize) / uDepthScale;
    float depth = texelFetch(uSceneDepth, texel, 0).r;
    if (!depthDrawn(depth)) {
        return unseen;
    }
    return length(depthUnproject(uPrevClipToSceneRel, vec3(ndc, depthNdc(depth))));
}

#endif  // CLOUD_SCENE_NOW_GLSL
