// The terrain's fragment shader, shared by terrain.frag (land, and the sea's
// far look) and terrain_sea.frag (SEA_NEAR: the sea's near look too, for
// the chunks with water while a Sea shows it).

#pragma include "terrain_light.glsl"
#pragma include "pbr_light.glsl"  // fragment only (derivatives)
#pragma include "../../ocean/shaders/water.glsl"
#pragma include "terrain_material.glsl"
#pragma include "vegetation_far.glsl"
#ifdef LAVA
#pragma include "../../shaders/magma.glsl"
#pragma include "../../shaders/lava_light.glsl"
#endif

// Terrain fragment shader: biome texture blending, lighting (sunlight through
// the planet's own air: terrain_light.glsl), the sea (seabed lifted to the
// water by terrain.vert), the far forest (vegetation_far.glsl: Bruneton and
// Neyret's shader-map) and the forest floor under it, aerial perspective through every atmosphere, and
// the ACES tonemap. "Up" is the local vertical of the sphere (vUp), never the
// render frame's +Z.
//
// The sea has two looks: near the camera the full one of sea.glsl (waves,
// the planar reflection, foam), from high up a flat water lit per pixel,
// crossfaded by uSeaNear (world_builder.ocean.Sea sets it by altitude; 0
// without a Sea).

in vec3 vRelPos;
in vec3 vPlanetPos;  // from the planet's centre, its own axes (its shadow map's)
in vec2 vUv;
in float vHeight;
in float vSeabed;   // < 0 under a liquid (sea, river, lake): its depth there
in vec3 vFlow;      // a river's flow, planet axes (0 still)
in float vRiver;    // 1 under a river or lake
in vec3 vNormal;
in vec3 vUp;
in vec4 vBiomeA;   // snow, rock, grass, forest
in vec4 vBiomeB;   // desert, strata mask, the chunk's slot; skirt flag (a >= 0.5)
in vec4 vForest;   // the trees' cover / 2, the far groups' densities
in vec4 vForestK;  // the far forest's shares (terrain.vert)
in vec4 vForestA;
in vec2 vForestH;
in vec4 vSwell;    // the swell: gradient per metre (planet axes), field
flat in int vFace;
flat in vec3 vFaceU;   // the face's texture axes, render frame
flat in vec3 vFaceV;
flat in int vLevel;    // the chunk's level
flat in float vStep;   // its vertex spacing (uv metres per step), metres
flat in int vMirror;   // 1 in the sea's reflection pass (terrain.vert)

uniform sampler2D uNoise;         // four tiling noises, breaks up biome edges
uniform vec3  uMeanAlbedo[6];     // linear; drawn instead of textures far away
uniform vec3  uFlatAlbedo[6];     // linear; untextured mode and the biome view
uniform vec3  uBiomeTint[6];      // the planet's per-biome albedo multipliers
uniform int   uTextured;
uniform int   uPbrGround;         // 1: pbr_light.glsl's BRDF (TerrainSettings.pbr)
uniform float uDetailFar;         // textures fade to the mean colour by here

uniform int   uSeaSurface;       // 1: the planet has a sea
uniform int   uLiquid;           // its liquid (sea, rivers, lakes): 1 water, 2 lava
                                 // (terrain_lava.frag)
#ifdef LAVA
uniform vec4  uLava;              // emission gain, crust roughness, scales drawn, glow height (m)
uniform vec3  uLavaCrust;         // the cooled crust's albedo, linear
uniform vec3  uLavaGlow;          // the shore's red uplight at the lava's level, linear
uniform vec4  uLavaLight;         // the lava's mean radiance times the ground's gain (rgb),
                                  // the light bake's level 0 texel, m (0: none;
                                  // ocean.lava_light, lava_light.glsl)
uniform float uRiverFlow;         // a river's current at its fastest, texels a flow cycle
// Lava seeping down the lava_river volcanoes' upper flanks (ocean.lava.LavaSeep)
#define MAX_SEEPING 8
uniform int   uSeepCount;                  // the volcanoes it runs on (0: none)
uniform vec4  uSeepVolcano[MAX_SEEPING];   // centre (unit, planet axes), base radius m
uniform vec4  uSeepCrater[MAX_SEEPING];    // crater radius m, the volcano's index
uniform vec4  uSeep;          // lanes, active share, reach (share of the flank), gain
uniform vec4  uSeepRun;       // width m (low, high), pulses' speed m/s, their spacing m
uniform float uSeepTime;      // the clock, seconds (wrapped)
uniform float uHeatDistance;      // the heat shimmer's reach, m (0: none): the
                                  // heat goes in the alpha, as 1 - heat
#endif
uniform vec3  uShallowWater;      // the sea surface's shallow tint, linear
uniform float uShallowDepth;      // and its e-folding depth, metres

uniform sampler2D uStrata;        // the rock strata's tints by altitude (one row)
uniform vec2  uStrataRange;       // the altitudes its first and last texels span
uniform int   uDebugMode;  // 0 shaded, 1 LOD, 2 biomes, 3 slope, 4 normals, 5 skirts,
                           // 6 the clouds' shadow
uniform int   uMaxLevel;

out vec4 fragColour;

#ifdef LAVA
const float SEEP_TAU = 6.283185307179586;

// The seeping lava's heat at a point of the ground (planet axes, metres from
// the centre), a pixel footprint wide: 0 off every rivulet, up to 1 on one,
// its pulses running down it. Each lane round a cone holds a rivulet or none
// (uSeep.y of them), of its own width and length, meandering (the lane's
// position wanders with value noise along the flank); narrower than a pixel,
// its light is spread over the pixel (its coverage), not lost.
float volcanoSeep(vec3 planetPos, float footprint) {
    vec3 d = normalize(planetPos);
    float radius = length(planetPos);
    float heat = 0.0;
    for (int i = 0; i < uSeepCount; ++i) {
        vec4 v = uSeepVolcano[i];
        // The arc to the centre: atan of the sine and the cosine (acos of a
        // cosine near 1 loses metres in float32 on a planet)
        float r = atan(length(cross(d, v.xyz)), dot(d, v.xyz)) * radius;
        float crater = uSeepCrater[i].x;
        float flank = (r - crater) / (v.w - crater);   // 0 at the rim, 1 at the base
        if (flank < -0.03 || flank > uSeep.z) continue;
        vec3 east = cross(vec3(0.0, 0.0, 1.0), v.xyz);
        east = length(east) > 1e-6 ? normalize(east) : vec3(1.0, 0.0, 0.0);
        vec3 north = cross(v.xyz, east);
        float theta = atan(dot(d, north), dot(d, east));
        float lanes = uSeep.x;
        float a = (theta / SEEP_TAU + 0.5) * lanes;
        uint seed = uint(uSeepCrater[i].y) * 7919u + 17u;
        // Meanders: the lane's position wanders down the flank
        a += 0.9 * (valueNoise(vec3(a * 0.5, flank * 9.0, 3.0), seed) - 0.5)
           + 0.35 * (valueNoise(vec3(a * 1.3, flank * 31.0, 5.0), seed) - 0.5);
        float lane = floor(a);
        vec3 h = hash01(vec3(mod(lane, lanes), float(i), 1.0), seed);
        if (h.x > uSeep.y) continue;
        float spacing = SEEP_TAU * max(r, crater) / lanes;   // metres between lanes
        float across = abs(fract(a) - 0.5) * spacing;
        float width = mix(uSeepRun.x, uSeepRun.y, h.y);
        float wide = max(width, footprint);
        float line = (1.0 - smoothstep(0.35 * wide, 0.5 * wide + 0.5 * footprint, across))
                   * (width / wide);
        float reach = uSeep.z * mix(0.35, 1.0, h.z);
        float along = smoothstep(-0.03, 0.0, flank) * (1.0 - smoothstep(0.6 * reach, reach, flank));
        // Broken into runs: it seeps out of the cracks and sinks back
        float breaks = valueNoise(vec3(lane, flank * 18.0, 7.0), seed);
        along *= smoothstep(0.3, 0.45, breaks + 0.25 * (1.0 - flank / max(reach, 1e-3)));
        // Brightest at the vent, cooling down the run
        along *= mix(1.0, 0.45, clamp(flank / max(reach, 1e-3), 0.0, 1.0));
        float down = flank * (v.w - crater);   // metres down the flank
        float pulse = 0.6 + 0.4 * sin(SEEP_TAU * (down - uSeepTime * uSeepRun.z) / uSeepRun.w
                                      + 40.0 * h.x);
        heat = max(heat, line * along * pulse);
    }
    return heat;
}
#endif

#ifdef SEA_NEAR
#pragma include "../../ocean/shaders/swell.glsl"
#pragma include "../../ocean/shaders/sea.glsl"
#endif

const vec3 WATER_SHALLOW = vec3(0.03, 0.09, 0.16);  // linear; ocean.py water_colour is deep
const vec3 WATER_DEEP = vec3(0.02, 0.06, 0.14);


vec3 hue(float t) {
    return clamp(abs(fract(t + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

float cloudShade(vec3 L, float footprint) {
    return cloudShade(L, footprint, vRelPos, vMirror != 0);
}

// The land's light, under the sun and under the sky apart (the forest
// weighs them apart): objectLight, or pbr_light.glsl's BRDF for a
// dielectric (uPbrGround), in the same units. The sky the ground reflects
// is the sky light, as on a surface facing the reflected ray.
void groundLight(vec3 albedo, vec3 N, float roughness, float ao, vec3 up, vec3 L, vec3 V,
                 vec3 sunlight, float sunDay, vec3 skylight,
                 out vec3 sun, out vec3 sky) {
    if (uPbrGround == 1) {
        PbrSurface s = pbrSurface(albedo, 0.0, roughness, ao);
        sun = pbrSun(s, N, L, V, sunlight * sunDay);
        vec3 R = reflect(-V, N);
        sky = pbrAmbient(s, N, V, up, skylight, skylight * (0.55 + 0.45 * dot(R, up)));
    } else {
        sun = objectLight(albedo, N, roughness, ao, up, L, V, sunlight, sunDay, vec3(0.0));
        sky = objectLight(albedo, N, roughness, ao, up, L, V, vec3(0.0), sunDay, skylight);
    }
}

void main() {
    float dist = length(vRelPos);
    vec3 N = normalize(vNormal);
    vec3 up = normalize(vUp);
    float upN = dot(N, up);
    vec3 L = normalize(uSunDir);
    // The ground a pixel spans, metres (taken here, out of any branch).
    float footprint = max(length(dFdx(vRelPos)), length(dFdy(vRelPos)));
#ifdef LAVA
    // The lava's footprint (out of its branch: derivatives need uniform flow)
    float footprintArea = sqrt(length(dFdx(vRelPos)) * length(dFdy(vRelPos)));
#endif
    if (uDebugMode == 6) {
        fragColour = vec4(vec3(cloudShade(L, footprint)), 1.0);
        return;
    }

#ifdef SEA_NEAR
    // Water wholly in its near look: none of the land's or the far water's
    // work below.
    if (uSeaSurface == 1 && uLiquid == 1 && vSeabed < 0.0 && vRiver < 0.5
        && uSeaNear >= 1.0 && uDebugMode == 0) {
        bool raw;
        float sunShade = cloudShade(L, footprint)
                       * terrainShadow(normalize(vPlanetPos), vHeight)
                       * casterShadow(vRelPos, up, L)
                       * ringVisibility(vRelPos, L);
        vec3 near = seaShade(uCamPos + vRelPos, vSwell,
                             vRelPos / max(dist, 1e-3), dist,
                             -vSeabed, vStep, sunShade, raw);
        if (!raw) {
            near = aces_tonemap(applyAtmospheres(near, vRelPos / max(dist, 1e-3), dist, L)
                                * uExposure);
        }
        fragColour = vec4(near, 1.0);
        return;
    }
#endif

    // Five weights travel; beach is the rest. The sixth byte is where the
    // rock strata tint the ground (terrain.strata, the tablelands).
    float beach = max(0.0, 1.0 - vBiomeA.r - vBiomeA.g - vBiomeA.b - vBiomeA.a - vBiomeB.r);
    float w[6] = float[6](vBiomeA.r, vBiomeA.g, vBiomeA.b, vBiomeA.a, vBiomeB.r, beach);
    float strata = vBiomeB.g;

    // World-anchored noise wobbles the weights, so biome edges are ragged
    // rather than following the vertex grid. Multiplicative: a pure biome
    // stays pure. Mipmapping averages it out far away, where it would alias.
    vec4 nearNoise = texture(uNoise, vUv / 64.0);
    vec4 farNoise = texture(uNoise, vUv / 512.0 + vec2(0.37, 0.71));
    float noise[6] = float[6](
        nearNoise.r + farNoise.b, nearNoise.g + farNoise.a, nearNoise.b + farNoise.r,
        nearNoise.a + farNoise.g, nearNoise.r + farNoise.a, nearNoise.g + farNoise.b);
    float total = 0.0;
    for (int i = 0; i < 6; ++i) {
        w[i] *= max(0.0, 1.0 + 0.9 * (noise[i] - 1.0));
        total += w[i];
    }
    for (int i = 0; i < 6; ++i) {
        w[i] /= max(total, 1e-4);
    }
    if (uDebugMode == 0 && uVegOn == 1 && uForestGroups > 0) {
        // The forest floor lies under the trees [SS4 s.21]: the forest
        // biome's ground where its trees stand (their expected cover),
        // grass in its clearings.
        float floorShare = smoothstep(0.02, 0.2, vForestH.y);
        w[2] += w[3] * (1.0 - floorShare);
        w[3] *= floorShare;
    }

    if (uDebugMode == 1) {
        fragColour = vec4(hue(float(vLevel) / float(uMaxLevel + 1)) * (0.55 + 0.45 * upN), 1.0);
        return;
    }
    if (uDebugMode == 3) {
        float slope = degrees(acos(clamp(upN, 0.0, 1.0)));
        // biomes.ROCK_SLOPE: rock from 35 degrees, all rock by 48
        vec3 ramp = slope < 35.0 ? mix(vec3(0.1, 0.5, 0.1), vec3(0.9, 0.9, 0.1), slope / 35.0)
                                 : mix(vec3(0.9, 0.5, 0.1), vec3(0.8, 0.0, 0.0), clamp((slope - 35.0) / 13.0, 0.0, 1.0));
        fragColour = vec4(ramp, 1.0);
        return;
    }
    if (uDebugMode == 4) {
        fragColour = vec4(0.5 + 0.5 * N, 1.0);
        return;
    }
    if (uDebugMode == 5 && vBiomeB.a > 0.5) {
        fragColour = vec4(1.0, 0.0, 1.0, 1.0);
        return;
    }

    vec3 albedo = vec3(0.0);
    vec3 meanAlbedo = vec3(0.0);
    for (int i = 0; i < 6; ++i) {
        meanAlbedo += w[i] * (uTextured == 1 ? uMeanAlbedo[i] : uFlatAlbedo[i]);
    }
    vec3 surfaceN = N;
    float roughness = 0.85;
    float ao = 1.0;
    float far = smoothstep(0.6 * uDetailFar, uDetailFar, dist);
    vec3 Tu = normalize(vFaceU - up * dot(up, vFaceU));
    vec3 Tv = normalize(vFaceV - up * dot(up, vFaceV));
    bool water = uLiquid == 1 && vSeabed < 0.0;
    bool lava = uLiquid == 2 && vSeabed < 0.0;

    if (lava) {
        // The crust: lit like rock; the magma's light is added below.
        surfaceN = up;
#ifdef LAVA
        albedo = uLavaCrust;
        roughness = uLava.y;
#endif
    } else if (water) {
        // The far look: flat water, tinted by depth, lit below.
        albedo = mix(WATER_SHALLOW, WATER_DEEP, clamp(-vSeabed / 3000.0, 0.0, 1.0));
        albedo = mix(uShallowWater, albedo,
                     deepWaterShare(-vSeabed, abs(dot(normalize(vRelPos), up)), uShallowDepth));
        surfaceN = up;
        roughness = 0.08;
    } else if (uDebugMode == 2) {
        albedo = vec3(0.0);
        for (int i = 0; i < 6; ++i) albedo += w[i] * uFlatAlbedo[i];
    } else if (uTextured == 0 || far >= 1.0) {
        albedo = meanAlbedo;
    } else {
        layeredMaterial(w, vUv, vHeight, N, Tu, Tv, upN, dist, meanAlbedo, far,
                        albedo, surfaceN, roughness, ao);
    }
    if (!water && !lava && strata > 0.0) {
        // The same bands at the same altitude on every wall (mipmapped, so
        // they blur rather than shimmer far away); on the flat floors and
        // tops, sand and debris hide the rock: a faint tint only.
        float t = (vHeight - uStrataRange.x) / (uStrataRange.y - uStrataRange.x);
        float exposed = mix(0.35, 1.0, smoothstep(0.95, 0.75, upN));
        albedo *= mix(vec3(1.0), texture(uStrata, vec2(t, 0.5)).rgb, strata * exposed);
    }
    if (!water && !lava && uDebugMode != 2) {
        // The planet's recolouring (PlanetSpec.biome_tints: basalt, ash)
        vec3 tint = vec3(0.0);
        for (int i = 0; i < 6; ++i) tint += w[i] * uBiomeTint[i];
        albedo *= tint;
    }

    vec3 V = normalize(-vRelPos);
    vec3 sunlight, skylight;
    float sunDay, shade;
    surfaceLight(vRelPos, vPlanetPos, vHeight, N, surfaceN, up, L, footprint,
                 vMirror != 0, sunlight, skylight, sunDay, shade);
    vec3 lightUp = uRadialLight == 1 ? up : surfaceN;
    vec3 C;
    if (!water && !lava && uDebugMode == 0) {
        // The forest: the ground between its trees, and its far look.
        vec3 groundSun, groundSky;
        groundLight(albedo, surfaceN, roughness, ao, lightUp, L, V, sunlight, sunDay,
                    skylight, groundSun, groundSky);
        float variation = 0.7 + 0.35 * (nearNoise.b + farNoise.g);
        C = forestLight(vForest, vForestK, vForestA, vForestH, dist, groundSun, groundSky,
                        sunlight * sunDay, skylight, variation);
    } else {
        C = objectLight(albedo, surfaceN, roughness, ao, lightUp, L, V, sunlight, sunDay,
                        skylight);
    }
    // Lightning's (lightning_light.glsl): its bolts, its flashes' sky light
    C += albedo * lightningDiffuse(vRelPos, surfaceN, lightUp) * ao;
    if (water) {
        // Sky reflected at grazing angles (Schlick).
        float fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(surfaceN, V), 0.0), 5.0);
        C += fresnel * skylight * 0.8;
#ifdef SEA_NEAR
        if (uSeaNear > 0.0 && vRiver < 0.5) {
            // The near look, crossfaded in below the sea's altitude band.
            bool raw;
            vec3 near = seaShade(uCamPos + vRelPos, vSwell,
                                 vRelPos / max(dist, 1e-3), dist,
                                 -vSeabed, vStep, shade, raw);
            if (raw) {
                fragColour = vec4(near, 1.0);
                return;
            }
            C = mix(C, near, uSeaNear);
        }
#endif
    }

#ifdef LAVA
    if (lava && uDebugMode == 0) {
        // The magma's own light over the lit crust: a blackbody, 1 on
        // average, times the look's gain (its cool parts black: the crust
        // shows there). Planet axes: the lava stays put as the planet turns.
        // Its footprint the pixel's area's side, not its longer axis: at a
        // grazing angle the longer one is many times the other, and the
        // features faded to their mean (flat) a few times too near
        int scales = int(uLava.z);
        // A river's current: its crust slides down its path too
        vec2 heat = magmaHeatDrifting(vPlanetPos, normalize(vPlanetPos), footprintArea,
                                      scales, vFlow * uRiverFlow);
        C += magmaLight(heat, scales) * uLava.x;
    } else if (!lava && uLiquid == 2 && uDebugMode == 0) {
        // The shore lit from below by the lava's glow, fading with the height
        // over the lava (a river's or lake's on their banks, else the sea's:
        // vSeabed, smooth from one to the other).
        float above = vSeabed;
        C += albedo * uLavaGlow * exp(-max(above, 0.0) / max(uLava.w, 1.0));
        // The lava round about lighting the ground (and the air and the
        // clouds over it, lit by it): its share within the height over it
        if (uLavaLight.w > 0.0) {
            C += albedo * uLavaLight.rgb
               * lavaShare(vPlanetPos, max(above, 0.0), uLavaLight.w);
        }
        // Lava seeping down a lava_river volcano's flank: the magma's light at
        // the rivulet's heat (its sharp end of the table: column 0)
        float seep = uSeepCount > 0 ? volcanoSeep(vPlanetPos, footprint) : 0.0;
        if (seep > 0.0) {
            int scales = int(uLava.z);
            C += magmaLight(vec2(mix(0.55, 0.92, seep), 0.0), scales)
               * (uLava.x * uSeep.w * seep);
        }
    }
#endif
    if (uDebugMode == 5) {
        C = mix(C, hue(float(vLevel) / float(uMaxLevel + 1)), 0.5);
    }
    fragColour = surfaceColour(C, vRelPos, L);
#ifdef LAVA
    // The heat over the lava for the post chain's shimmer (post/shaders/
    // heat_shimmer.frag): full on the lava, falling up the shore, fading
    // out toward uHeatDistance.
    if (uHeatDistance > 0.0 && uLiquid == 2 && uDebugMode == 0) {
        float above = vSeabed;
        float hot = lava ? 1.0 : exp(-max(above, 0.0) / max(3.0 * uLava.w, 1.0));
        float near = 1.0 - smoothstep(0.25 * uHeatDistance, uHeatDistance, length(vRelPos));
        fragColour.a = 1.0 - hot * near;
    }
#endif
}
