#version 330
// A lava bomb's quad (world_builder.ocean.spatter): where its ballistic arc
// is at the clock's time (spatter.bomb_position, its twin), drawn as a streak
// along its motion over the last uSpatter.w seconds, at least uMinPixels
// pixels wide; nothing out of flight (launched and not yet back down to the
// lake's level).
//   p3d_Vertex.xy  the corner: -1 or 1 along the streak, -1 or 1 across
//   bomb           azimuth, angle from the vertical (radians), speed (m/s), size (m)
//   bomb_time      launch phase in the cycle (s), vent offset east, north (m)

uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
uniform vec3 uOrigin[1];     // the crater's centre at the lake's level, render frame
uniform vec3 uBasis[3];      // east, north, up there, render frame
uniform vec4 uSpatter;       // gravity, cycle (s), cooling (s), the streak's exposure (s)
uniform vec4 uSpatterHeat;   // the heat at launch and once cooled
uniform float uSpatterTime[1];
uniform float uPixelAngle[1];
uniform float uMinPixels;

in vec4 p3d_Vertex;
in vec4 bomb;
in vec4 bomb_time;

out vec2 vAt;         // the fragment from the streak's middle, its half-widths (x along)
out float vHalfLength;// the streak's half-length past its round ends, in half-widths
out float vHeat;      // the blackbody table's heat
out float vLight;     // its light spread over the drawn width (a small bomb)
out float vDistance;  // from the camera, metres

void main() {
    float g = uSpatter.x;
    float t = mod(uSpatterTime[0] - bomb_time.x, uSpatter.y);
    float s = sin(bomb.y);
    vec3 v0 = bomb.z * vec3(s * cos(bomb.x), s * sin(bomb.x), cos(bomb.y));
    float flight = 2.0 * v0.z / g;
    if (t >= flight) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // out of the view: no area
        vAt = vec2(0.0);
        vHalfLength = 0.0;
        vHeat = 0.0;
        vLight = 0.0;
        vDistance = 0.0;
        return;
    }
    vec3 local = vec3(bomb_time.y, bomb_time.z, 0.0) + v0 * t;
    local.z -= 0.5 * g * t * t;
    vec3 velocity = v0 - vec3(0.0, 0.0, g * t);
    mat3 basis = mat3(uBasis[0], uBasis[1], uBasis[2]);
    vec3 render = uOrigin[0] + basis * local;
    vec4 view = p3d_ModelViewMatrix * vec4(render, 1.0);
    vec3 motion = mat3(p3d_ModelViewMatrix) * (basis * velocity) * uSpatter.w;
    float distance = length(view.xyz);
    vec3 eye = view.xyz / max(distance, 1e-6);
    // The streak's axis as seen: the motion across the line of sight
    vec3 across_sight = motion - dot(motion, eye) * eye;
    float streak = length(across_sight);
    vec3 axis = streak > 1e-6 ? across_sight / streak : normalize(cross(eye, vec3(0.0, 1.0, 0.0)) + 1e-6);
    vec3 side = normalize(cross(axis, eye));
    float pixel = distance * uPixelAngle[0];
    float width = max(bomb.w, uMinPixels * pixel);
    float half_ = 0.5 * width;
    // Centred on the middle of the path it covered in the exposure
    vec3 centre = view.xyz - 0.5 * across_sight;
    float along = 0.5 * streak + half_;
    view.xyz = centre + axis * (p3d_Vertex.x * along) + side * (p3d_Vertex.y * half_);
    vAt = vec2(p3d_Vertex.x * along / half_, p3d_Vertex.y);
    vHalfLength = 0.5 * streak / half_;
    float cooled = clamp(t / uSpatter.z, 0.0, 1.0);
    vHeat = mix(uSpatterHeat.x, uSpatterHeat.y, cooled);
    // A bomb smaller than its drawn width, or smeared along its streak,
    // spreads its light over them: gently (a long exposure's streaks stay
    // bright, a far bomb a spark)
    vLight = (bomb.w / width) * sqrt(width / (width + streak));
    vDistance = distance;
    gl_Position = p3d_ProjectionMatrix * view;
}
