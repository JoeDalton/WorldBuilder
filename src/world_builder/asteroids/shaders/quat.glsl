// Unit quaternions (w, x, y, z) as vec4(w, xyz): the rocks' turns (the
// field's motion, world_builder.asteroids.motion). Include with #pragma
// include (guarded: once per shader).

#ifndef QUAT_GLSL
#define QUAT_GLSL

// v turned by q.
vec3 qrot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
}

#endif  // QUAT_GLSL
