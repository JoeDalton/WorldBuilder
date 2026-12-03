// Lightning's flashes inside the clouds, shaded through the clouds' density
// (world_builder.clouds.lightning; CloudSettings.lightning_flashes): a pass
// of its own at an eighth of the view's resolution (march.FLASH_BLOCK: the
// light is soft), drawn only while a flash is lit, no history (a flash
// changes every frame: the resolve's would smear it). Its
// result is the flashes' mean radiance on the cloud a pixel shows, linear,
// before exposure, and that cloud's distance (km, a; 0 none); the composite
// (cloud_flash.glsl) upsamples it by that distance and adds it to the
// resolved cloud by its coverage.
//
// Two modes (uFlashMode):
//   0  optical depth: the cloud's point the pixel shows (the resolved
//      distance) lit by each flash through the cloud between them, a few
//      density samples along the way: a flash behind a dense lobe comes out
//      dimmer, one near the surface bright, thin parts let it through;
//   1  raymarched: the view ray through the cloud about that point, each
//      sample lit by the flashes through a few steps toward them, the
//      cloud in front dimming what lies behind: self-shadowed flashes, the
//      edges lit from behind.
// Both see the light as a flash's glow (size^2 / (d^2 + size^2): 1 at its
// core) dimmed by the cloud on the way: Beer's law for the direct light,
// the two-stream diffusion's for the light scattered on through it.
//
// Included after cloud_march.glsl (CLOUD_FLASH_PASS: its fields, its
// genera's density, no main).

const int MAX_FLASHES = 4;            // lightning.MAX_FLASHES
const int FLASH_LIGHT_STEPS = 5;      // toward a flash, from a lit point
const int FLASH_MARCH_STEPS = 12;     // along the view ray (mode 1)
const int FLASH_MARCHED_FLASHES = 2;  // the nearest, lit in mode 1's samples
const float FLASH_MARCH_SPAN = 1500.0;  // metres before and after the cloud's point
const float FLASH_RANGE = 12.0;       // sizes past which a flash lights nothing
const float FLASH_DIFFUSION = 0.11;   // 3/4 (1 - g), the clouds' g ~0.85
const float LN2 = 0.6931472;

uniform int uFlashCount;
uniform vec4 uFlashPlanet[MAX_FLASHES];  // xyz planet frame, metres; w size, metres
uniform vec4 uFlashLight[MAX_FLASHES];   // rgb its light at its core, before exposure
uniform int uFlashMode;                  // 0 optical depth, 1 raymarched
uniform sampler2D uResolveDistance0;     // the resolves' distances, km (r)
uniform sampler2D uResolveDistance1;
uniform int uResolveIndex;               // which was written this frame
uniform ivec2 uResolveScale;             // view pixels per resolve texel

// The clouds' extinction at p (exp2 units a metre), every genus's, at the
// detail level of a sample t metres from the camera.
float flashExtinction(vec3 p, float t) {
    int level = layerAt(t);
    float sum = 0.0;
    for (int g = 0; g < MAX_GENERA; ++g) {
        if (g >= uCloudGenera) {
            break;
        }
        vec4 weather = genusWeatherAt(g, p);
        if (weather.r <= 0.0) {
            continue;
        }
        Field f = getField(g * DETAIL_LEVELS + level);
        float shading, farCoverage;
        sum += f.extinction * genusDensity(g, f, p, weather, t, shading, farCoverage);
    }
    return sum;
}

// The light of flash i reaching p through the cloud (FLASH_LIGHT_STEPS
// samples of it, jittered by j), t p's distance from the camera.
vec3 flashReaching(int i, vec3 p, float t, float j) {
    vec3 toward = uFlashPlanet[i].xyz - p;
    float d = length(toward);
    float size = uFlashPlanet[i].w;
    if (d > FLASH_RANGE * size) {
        return vec3(0.0);
    }
    float dt = d / float(FLASH_LIGHT_STEPS);
    float depth = 0.0;  // exp2 units
    for (int k = 0; k < FLASH_LIGHT_STEPS; ++k) {
        vec3 x = p + toward * ((float(k) + j) / float(FLASH_LIGHT_STEPS));
        depth += flashExtinction(x, t) * dt;
    }
    // Beer's law for the direct light, and the light diffused on through
    // the cloud (two-stream: 1 / (1 + 3/4 tau (1 - g)), g ~0.85): a power
    // of the depth, not an exponential, so a thick tower glows through.
    float tau = depth * LN2;
    float through = max(exp2(-depth), 1.0 / (1.0 + FLASH_DIFFUSION * tau));
    return uFlashLight[i].rgb * (size * size / (d * d + size * size)) * through;
}

void main() {
    fragDistance = vec4(0.0);
    fragColour = vec4(0.0);
    // This texel's block of view pixels (FLASH_BLOCK), its middle
    ivec2 pixel = ivec2(gl_FragCoord.xy) * uBlock + uBlock / 2;
    if (uFlashCount <= 0 || any(greaterThanEqual(vec2(pixel), uViewSize))) {
        return;
    }
    ivec2 at = pixel / uResolveScale;
    float km = uResolveIndex == 0 ? texelFetch(uResolveDistance0, at, 0).r
                                  : texelFetch(uResolveDistance1, at, 0).r;
    if (km <= 0.0) {
        return;  // no cloud
    }
    vec2 ndc = (vec2(pixel) + 0.5) / uViewSize * 2.0 - 1.0;
    vec3 nearPoint = unproject(vec3(ndc, depthNearZ()));
    vec3 farPoint = unproject(vec3(ndc, depthFarNdc()));
    vec3 dir = normalize(farPoint - nearPoint);
    float tCloud = km * KM;
    float j = interleavedGradient(gl_FragCoord.xy);
    recipeWiden = (uCloudDebug & 4096) == 0;  // as the march's

    // Only the flashes this pixel's cloud can see
    int nearby[MAX_FLASHES];
    int count = 0;
    vec3 point = camPos + dir * tCloud;
    for (int i = 0; i < MAX_FLASHES; ++i) {
        if (i >= uFlashCount) {
            break;
        }
        if (distance(point, uFlashPlanet[i].xyz) < FLASH_RANGE * uFlashPlanet[i].w
                                                  + FLASH_MARCH_SPAN) {
            nearby[count] = i;
            ++count;
        }
    }
    if (count == 0) {
        return;
    }

    vec3 radiance = vec3(0.0);
    if (uFlashMode == 0) {
        for (int n = 0; n < MAX_FLASHES; ++n) {
            if (n >= count) {
                break;
            }
            radiance += flashReaching(nearby[n], point, tCloud, j);
        }
    } else {
        // Through the cloud about its point: the light each sample takes,
        // weighted by what the cloud in front lets through.
        float t0 = max(tCloud - FLASH_MARCH_SPAN, 0.0);
        float dt = (tCloud + FLASH_MARCH_SPAN - t0) / float(FLASH_MARCH_STEPS);
        float transmittance = 1.0;
        vec3 light = vec3(0.0);
        for (int s = 0; s < FLASH_MARCH_STEPS; ++s) {
            float t = t0 + (float(s) + j) * dt;
            vec3 p = camPos + dir * t;
            float sigma = flashExtinction(p, t);
            if (sigma <= 0.0) {
                continue;
            }
            float alpha = 1.0 - exp2(-sigma * dt);
            vec3 lit = vec3(0.0);
            for (int n = 0; n < FLASH_MARCHED_FLASHES; ++n) {
                if (n >= count) {
                    break;
                }
                lit += flashReaching(nearby[n], p, t, fract(j + 0.618 * float(s)));
            }
            light += transmittance * alpha * lit;
            transmittance *= 1.0 - alpha;
            if (transmittance < 0.02) {
                break;
            }
        }
        float covered = 1.0 - transmittance;
        radiance = covered > 1e-3 ? light / covered : vec3(0.0);
    }
    // Its distance with it: the composite upsamples by it (cloud_flash.glsl)
    fragColour = vec4(radiance, km);
}
