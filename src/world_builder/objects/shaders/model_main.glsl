// A game's model lit and displayed as the world is (world_builder.objects,
// docs/source/object_lighting.md): its colour in linear light, lit by the
// sunlight at the pixel in every world shadow (model_light.glsl) and the
// sky light at the model (its own Panda3D ambient light, World.track_light),
// then the air in front, the exposure and the tonemap.
//
// The body of every shading tier (ModelSettings.shading): an entry file
// (model_<tier>.frag) defines the tier's features and includes it.
//   (none)                as the terrain lights its ground (objectLight)
//   MODEL_PBR             metal and roughness (terrain/shaders/pbr_light.glsl), emission
//   MODEL_NORMAL_MAP      the models' normal maps
//   MODEL_SKY_REFLECTION  the sky reflected from the sky-view table
//   MODEL_FULL            glTF's occlusion maps, the sky's reflection
//                         blurred by the roughness, the ground's bounce

#pragma include "../../atmosphere/shaders/atmosphere.glsl"
#pragma include "../../atmosphere/shaders/display.glsl"
#pragma include "../../clouds/shaders/cloud_field.glsl"
#pragma include "../../terrain/shaders/object_light.glsl"
#pragma include "model_light.glsl"
#pragma include "../../shaders/lightning_light.glsl"
#ifdef MODEL_PBR
#pragma include "../../terrain/shaders/pbr_light.glsl"
#endif
#ifdef MODEL_SKY_REFLECTION
#pragma include "../../atmosphere/shaders/sky_view.glsl"
#endif

// The base colour's texture stage (white without one).
uniform sampler2D p3d_TextureModulate;
uniform vec4 p3d_ColorScale;
// Without a material: baseColor 0 and diffuse 1, roughness 1 (matte),
// metallic 0, emission 0. A PBR material's diffuse is its baseColor times
// (1 - metallic), an older one's baseColor its diffuse: the larger of the
// two is the base colour in every case.
uniform struct {
    vec4 baseColor;
    vec4 diffuse;
    vec4 emission;
    float roughness;
    float metallic;
} p3d_Material;
// The sum of the node's ambient lights: the sky light where it is.
uniform struct {
    vec4 ambient;
} p3d_LightModel;
uniform vec3  uSunDir;      // toward the sun at infinity, render frame
uniform float uExposure;
uniform float uLightScale;  // World.light_scale, taken back off the ambient
// 1: the model is authored in linear light (glTF: its colour textures are
// sRGB, decoded by the GPU; its factors linear); 0: as displayed (decoded
// here). Set per part by world_builder.objects (its authored-linear test).
uniform int   uBaseLinear;

#ifdef MODEL_PBR
// glTF's metal-roughness texture: G roughness, B metal (white without).
uniform sampler2D p3d_TextureSelector;
uniform sampler2D p3d_TextureEmission;   // white without
#endif
#ifdef MODEL_NORMAL_MAP
uniform sampler2D p3d_TextureNormal;     // flat without
in vec4 vTangent;                         // render frame, w its handedness
#endif

#ifdef MODEL_FULL
// The part's glTF occlusion (world_builder.objects.mark_model): 0 none, 1
// the metal-roughness texture's red (glTF's ORM), 2 uOcclusion's red.
uniform int uOcclusionMode;
uniform sampler2D uOcclusion;
uniform float uOcclusionStrength;
uniform float uGroundAlbedo;  // the ground under the model (its bounce)
// The node's own sun (TrackedLights): the sunlight where the model is, in
// every world shadow, times uLightScale.
uniform struct p3d_LightSourceParameters {
    vec4 color;  // Panda's name: must be spelled "color"
} p3d_LightSource[1];
// The sky-view table's mip levels a fully rough reflection reads: a 256
// texel table blurred to 8 texels (level 5); further, its two halves (the
// in-scatter, the transmittance) would meet.
const float SKY_VIEW_BLUR_LEVELS = 5.0;
#endif

in vec3 vRelPos;
in vec3 vNormal;
in vec2 vUv;
in vec4 vColour;

out vec4 fragColour;

#ifdef MODEL_SKY_REFLECTION
// The sky along the reflected ray R from the sky-view table, inside an
// air (else the even sky, hemi): sharp on a smooth surface, the even sky
// on a rough one (the table has no blurred levels) and below the horizon
// (the table holds the air there, not the ground).
vec3 skyReflection(vec3 R, vec3 up, vec3 L, float roughness, vec3 hemi) {
    float above = smoothstep(-0.02, 0.05, dot(R, up));
#ifdef MODEL_FULL
    // Blurred by the roughness, through the table's mipmaps: the sky's
    // gradient stays in rough metal, the even sky only at the roughest.
    if (uSkyViewOn == 0) {
        return hemi;
    }
    int a = skyViewAtmosphere();
    if (a < 0) {
        return hemi;
    }
    vec2 uv = skyViewUv(a, R, L);
    float v = 0.5 * clamp(uv.y, 0.5 / SKY_VIEW_SIZE.y, 1.0 - 0.5 / SKY_VIEW_SIZE.y);
    vec3 inscatter = textureLod(uSkyView, vec2(uv.x, v), roughness * SKY_VIEW_BLUR_LEVELS).rgb;
    float sharp = (1.0 - smoothstep(0.75, 1.0, roughness)) * above;
#else
    vec3 transmittance, inscatter;
    if (!skyViewAlong(R, L, transmittance, inscatter)) {
        return hemi;
    }
    float sharp = (1.0 - smoothstep(0.15, 0.75, roughness)) * above;
#endif
    return mix(hemi, inscatter, sharp);
}
#endif

#ifdef MODEL_FULL
// The light the ground under the model sends up (Lambert, uGroundAlbedo):
// lit by the sun where the model is and by the sky; none in open space.
vec3 groundLight(vec3 up, vec3 L, vec3 skylight) {
    if (uShadowSelf < 0) {
        return vec3(0.0);
    }
    vec3 sun = p3d_LightSource[0].color.rgb / uLightScale;
    return uGroundAlbedo * (sun * max(dot(L, up), 0.0) + skylight);
}
#endif

void main() {
    vec4 texel = texture(p3d_TextureModulate, vUv);
    vec4 factor = vColour * p3d_ColorScale * max(p3d_Material.baseColor, p3d_Material.diffuse);
    vec4 base = texel * factor;
    vec3 albedo = uBaseLinear != 0 ? clamp(base.rgb, 0.0, 1.0)
                                   : pow(clamp(base.rgb, 0.0, 1.0), vec3(2.2));
    float dist = max(length(vRelPos), 1e-3);
    vec3 V = -vRelPos / dist;
    vec3 Ng = length(vNormal) > 1e-12 ? normalize(vNormal) : V;  // the geometry's
    vec3 N = Ng;
#ifdef MODEL_NORMAL_MAP
    // Out of any branch (derivatives): the frame from the screen, for a
    // model without tangents (they read 0).
    mat3 tbn = pbrCotangentFrame(Ng, vRelPos, vUv);
    vec3 T = vTangent.xyz - Ng * dot(Ng, vTangent.xyz);
    if (dot(T, T) > 1e-12) {
        T = normalize(T);
        tbn = mat3(T, cross(Ng, T) * (vTangent.w < 0.0 ? -1.0 : 1.0), Ng);
    }
    N = normalize(tbn * pbrNormalTexel(texture(p3d_TextureNormal, vUv).rgb));
#endif
    if (!gl_FrontFacing) {
        N = -N;  // a two-sided model's back
        Ng = -Ng;
    }
    // The sun at this pixel (sun.glsl: a near sun's direction and brightness
    // change across a ship); without a world's sun, the model's own (set_sun).
    SunAt sunHere = sunAt(vRelPos);
    vec3 L = uSunCentre.w == 0.0 ? normalize(uSunDir) : sunHere.L;
    // Taken out of any branch.
    float footprint = max(length(dFdx(vRelPos)), length(dFdy(vRelPos)));
    // The shadows only where the sun can light the pixel at all (the
    // terms go as N.L): the world's, and the objects' (its own parts' too).
    vec3 sunlight = vec3(0.0);
    if (dot(N, L) > -sunSinRadius()) {  // the sun's disc partly up
        sunlight = modelSunlight(vRelPos, L, footprint)
                   * (casterShadow(vRelPos, Ng, L) * sunHere.gain);
    }
    vec3 skylight = p3d_LightModel.ambient.rgb / uLightScale;
    vec3 up = modelUp(vRelPos, N);
#ifdef MODEL_PBR
    vec4 metalRough = texture(p3d_TextureSelector, vUv);
    float ao = 1.0;
#ifdef MODEL_FULL
    if (uOcclusionMode == 1) {
        ao = metalRough.r;
    } else if (uOcclusionMode == 2) {
        ao = texture(uOcclusion, vUv).r;
    }
    ao = mix(1.0, ao, uOcclusionStrength);
#endif
    PbrSurface s = pbrSurface(albedo, clamp(p3d_Material.metallic * metalRough.b, 0.0, 1.0),
                              p3d_Material.roughness * metalRough.g, ao);
    vec3 R = reflect(-V, N);
    // The environment: the sky light, as on a surface facing the ray.
    vec3 env = skylight * (0.55 + 0.45 * dot(R, up));
#ifdef MODEL_FULL
    // And the ground's, below.
    vec3 ground = groundLight(up, L, skylight);
    env += ground * (0.5 - 0.5 * dot(R, up));
#endif
#ifdef MODEL_SKY_REFLECTION
    env = skyReflection(R, up, L, s.roughness, env);
#endif
    vec3 C = pbrSun(s, N, L, V, sunlight) + pbrAmbient(s, N, V, up, skylight, env);
    // Lightning's (lightning_light.glsl): its bolts' diffuse light and glint,
    // its flashes' sky light.
    C += s.diffuse * lightningDiffuse(vRelPos, N, up);
    for (int i = 0; i < MAX_BOLT_LIGHTS; ++i) {
        if (i >= uLightningCount) {
            break;
        }
        vec3 boltLight;
        vec3 toward = lightningGlint(i, vRelPos, N, R, boltLight);
        // (its irradiance already holds the N . L the glint applies again)
        C += pbrSunSpecular(s, N, toward, V, boltLight / max(dot(N, toward), 0.1));
    }
#ifdef MODEL_FULL
    C += s.diffuse * ground * (0.5 - 0.5 * dot(N, up)) * ao;
#endif
    // A glowing part: its emission as linear light, before the air.
    C += p3d_Material.emission.rgb * texture(p3d_TextureEmission, vUv).rgb;
#else
    vec3 C = objectLight(albedo, N, p3d_Material.roughness, 1.0, up, L, V, sunlight, 1.0,
                         skylight);
    C += albedo * lightningDiffuse(vRelPos, N, up);  // lightning_light.glsl
#endif
    // The air between the camera and the model, as over the ground.
    C = applyAtmospheres(C, vRelPos / dist, dist, L);
    fragColour = vec4(aces_tonemap(C * uExposure), base.a);
}
