#version 460

// Set 0: Global camera & directional/fallback lights
layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 view;
    mat4 proj;
    mat4 viewProj;
    mat4 invViewProj;
    vec4 cameraPos;
    float exposure;
    int debugView;
    int shadowsEnabled;
    int encodeSrgb;
    int toneMapper;
} camera;

struct LightData {
    vec4 position;
    vec4 direction;
    vec4 color;
    mat4 lightSpaceMatrix;
};

layout(set = 0, binding = 1) uniform LightsUBO {
    LightData lights[4];
    int numLights;
} lightsUBO;

// Set 1: Vulkan 1.4 dynamicRenderingLocalRead G-Buffer input attachments
layout(input_attachment_index = 0, set = 1, binding = 0) uniform subpassInput inAlbedoAO;
layout(input_attachment_index = 1, set = 1, binding = 1) uniform subpassInput inNormalRough;
layout(input_attachment_index = 2, set = 1, binding = 2) uniform subpassInput inMetalEmissive;
layout(input_attachment_index = 3, set = 1, binding = 3) uniform subpassInput inDepth;

// Set 2: 4-Cascade CSM + IBL
layout(set = 2, binding = 0) uniform sampler2DArrayShadow shadowMapCompare;
layout(set = 2, binding = 1) uniform samplerCube irradianceMap;
layout(set = 2, binding = 2) uniform samplerCube reflectionMap;
layout(set = 2, binding = 3) uniform sampler2D brdfTable;
layout(set = 2, binding = 5) uniform sampler2DArray shadowMapDepth;

layout(set = 2, binding = 6) uniform CsmUBO {
    mat4 cascadeViewProj[4];
    vec4 cascadeSplits;
    vec4 cascadeTexelSizes;
    float lightSize;
    float shadowBias;
    int pcssEnabled;
    int showCascades;
} csm;

// Set 3: Clustered point lights (16 x 9 x 24 froxel grid)
struct ClusterLight {
    vec4 positionRadius;
    vec4 colorIntensity;
};

layout(set = 3, binding = 0) uniform ClusterUBO {
    mat4 invProj;
    mat4 view;
    uvec4 gridDims;
    vec4 screenAndPlanes;
    uint lightCount;
    uint showHeatmap;
    uint maxLightsPerCluster;
    uint _pad;
} cluster;

layout(std430, set = 3, binding = 1) readonly buffer ClusterLightBuffer {
    ClusterLight clusterLights[];
};

layout(std430, set = 3, binding = 2) readonly buffer LightGridBuffer {
    uvec2 lightGrid[];
};

layout(std430, set = 3, binding = 3) readonly buffer LightIndexBuffer {
    uint lightIndices[];
};

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265358979323846;
const float GOLDEN_ANGLE = 2.399963229728653;

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / (PI * denom * denom);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float interleavedGradientNoise(vec2 pixel) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(pixel, magic.xy)));
}

vec2 vogelDiskSample(int index, int count, float phi) {
    float r = sqrt((float(index) + 0.5) / float(count));
    float theta = float(index) * GOLDEN_ANGLE + phi;
    return vec2(cos(theta), sin(theta)) * r;
}

float sampleCascadeShadow(int cascadeIdx, vec3 worldPos, vec3 N, vec3 L) {
    // Normal-offset bias scaled by cascade world-space texel size prevents peter-panning & acne
    float texelWorld = csm.cascadeTexelSizes[cascadeIdx];
    float NdotL = max(dot(N, L), 0.0);
    vec3 biasedPos = worldPos + N * (texelWorld * (1.2 + 1.5 * (1.0 - NdotL)));

    vec4 lightClip = csm.cascadeViewProj[cascadeIdx] * vec4(biasedPos, 1.0);
    vec3 projCoords = lightClip.xyz / lightClip.w;
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    if (projCoords.z > 1.0 || projCoords.z < 0.0 ||
        projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 0.0;
    }

    float bias = max(csm.shadowBias * (1.0 - NdotL), csm.shadowBias * 0.25);
    float receiverDepth = clamp(projCoords.z - bias, 0.0, 1.0);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMapCompare, 0).xy);
    float phi = interleavedGradientNoise(gl_FragCoord.xy) * 2.0 * PI;

    if (csm.pcssEnabled == 0) {
        // 9-tap rotated Vogel PCF
        float vis = 0.0;
        float radius = 1.8 * texelSize.x;
        for (int i = 0; i < 9; ++i) {
            vec2 offset = vogelDiskSample(i, 9, phi) * radius;
            vis += texture(shadowMapCompare, vec4(projCoords.xy + offset, float(cascadeIdx), receiverDepth));
        }
        return 1.0 - (vis / 9.0);
    }

    // PCSS Step 1: Blocker search (12 taps)
    float searchRadius = csm.lightSize * (1.0 / max(1.0, float(cascadeIdx + 1)));
    float blockerSum = 0.0;
    int blockerCount = 0;
    for (int i = 0; i < 12; ++i) {
        vec2 offset = vogelDiskSample(i, 12, phi) * searchRadius;
        float sampleDepth = texture(shadowMapDepth, vec3(projCoords.xy + offset, float(cascadeIdx))).r;
        if (sampleDepth < receiverDepth) {
            blockerSum += sampleDepth;
            blockerCount++;
        }
    }

    if (blockerCount == 0) {
        return 0.0; // Fully lit early-out
    }

    // PCSS Step 2: Penumbra estimation
    float avgBlocker = blockerSum / float(blockerCount);
    float penumbra = (receiverDepth - avgBlocker) / max(avgBlocker, 1e-4) * csm.lightSize;
    float filterRadius = clamp(penumbra, 1.25 * texelSize.x, 12.0 * texelSize.x);

    // PCSS Step 3: Variable-radius PCF (16 taps)
    float vis = 0.0;
    for (int i = 0; i < 16; ++i) {
        vec2 offset = vogelDiskSample(i, 16, phi) * filterRadius;
        vis += texture(shadowMapCompare, vec4(projCoords.xy + offset, float(cascadeIdx), receiverDepth));
    }
    return 1.0 - (vis / 16.0);
}

int selectCascade(float viewDepth) {
    if (viewDepth <= csm.cascadeSplits.x) return 0;
    if (viewDepth <= csm.cascadeSplits.y) return 1;
    if (viewDepth <= csm.cascadeSplits.z) return 2;
    return 3;
}

float computeCsmShadow(vec3 worldPos, float viewDepth, vec3 N, vec3 L, out int outCascade) {
    int c = selectCascade(viewDepth);
    outCascade = c;
    float shadow = sampleCascadeShadow(c, worldPos, N, L);

    // Smooth 12% cascade-border blend to eliminate visible split seams
    if (c < 3) {
        float splitFar = csm.cascadeSplits[c];
        float blendZone = splitFar * 0.12;
        float distToEdge = splitFar - viewDepth;
        if (distToEdge < blendZone && distToEdge > 0.0) {
            float nextShadow = sampleCascadeShadow(c + 1, worldPos, N, L);
            float t = 1.0 - (distToEdge / blendZone);
            shadow = mix(shadow, nextShadow, t);
        }
    }
    return shadow;
}

vec3 evaluatePBR(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

void main() {
    float depth = subpassLoad(inDepth).r;
    if (depth >= 1.0) {
        discard; // Background pixel: preserve clear color / skybox
    }

    vec4 albedoAO = subpassLoad(inAlbedoAO);
    vec4 normalRough = subpassLoad(inNormalRough);
    vec4 metalEmissive = subpassLoad(inMetalEmissive);

    vec3 albedo = albedoAO.rgb;
    float ao = albedoAO.a;
    vec3 N = normalize(normalRough.rgb);
    float roughness = clamp(normalRough.a, 0.04, 1.0);
    vec3 emissive = metalEmissive.rgb;
    float metallic = clamp(metalEmissive.a, 0.0, 1.0);

    // Reconstruct world position from depth + invViewProj
    vec2 uv = gl_FragCoord.xy / cluster.screenAndPlanes.xy;
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 worldH = camera.invViewProj * vec4(ndc, depth, 1.0);
    vec3 worldPos = worldH.xyz / worldH.w;

    vec3 viewPos = (camera.view * vec4(worldPos, 1.0)).xyz;
    float viewDepth = max(-viewPos.z, cluster.screenAndPlanes.z);

    vec3 V = normalize(camera.cameraPos.xyz - worldPos);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // 1. Directional lights (with 4-cascade CSM/PCSS on primary directional light 0)
    vec3 Lo = vec3(0.0);
    float primaryShadow = 0.0;
    int primaryCascade = 0;

    int dirCount = clamp(lightsUBO.numLights, 0, 4);
    for (int i = 0; i < dirCount; ++i) {
        if (lightsUBO.lights[i].position.w == 0.0) {
            vec3 L = normalize(-lightsUBO.lights[i].direction.xyz);
            vec3 radiance = lightsUBO.lights[i].color.rgb * lightsUBO.lights[i].color.a;
            float shadow = 0.0;
            if (i == 0 && camera.shadowsEnabled != 0) {
                shadow = computeCsmShadow(worldPos, viewDepth, N, L, primaryCascade);
                primaryShadow = shadow;
            }
            Lo += evaluatePBR(N, V, L, radiance, albedo, metallic, roughness, F0) * (1.0 - shadow);
        }
    }

    // 2. O(1) Clustered Local Lights (16 x 9 x 24 froxel grid)
    float zNear = cluster.screenAndPlanes.z;
    float zFar = cluster.screenAndPlanes.w;
    uint tileX = uint(clamp(uv.x * float(cluster.gridDims.x), 0.0, float(cluster.gridDims.x - 1u)));
    uint tileY = uint(clamp(uv.y * float(cluster.gridDims.y), 0.0, float(cluster.gridDims.y - 1u)));
    float logRatio = log(max(viewDepth, zNear) / zNear) / log(zFar / zNear);
    uint sliceZ = uint(clamp(logRatio * float(cluster.gridDims.z), 0.0, float(cluster.gridDims.z - 1u)));
    uint clusterIdx = tileX + tileY * cluster.gridDims.x + sliceZ * cluster.gridDims.x * cluster.gridDims.y;

    uvec2 gridEntry = lightGrid[clusterIdx];
    uint lightOffset = gridEntry.x;
    uint localCount = gridEntry.y;

    for (uint i = 0u; i < localCount; ++i) {
        uint lightIdx = lightIndices[lightOffset + i];
        ClusterLight cl = clusterLights[lightIdx];
        vec3 toLight = cl.positionRadius.xyz - worldPos;
        float distSq = dot(toLight, toLight);
        float radius = cl.positionRadius.w;
        if (distSq >= radius * radius) continue;

        float dist = sqrt(max(distSq, 1e-6));
        vec3 L = toLight / dist;
        // Smooth windowed inverse-square falloff (Karis / UE4)
        float ratio = dist / radius;
        float window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        float attenuation = (window * window) / (distSq + 1.0);
        vec3 radiance = cl.colorIntensity.rgb * cl.colorIntensity.w * attenuation;

        Lo += evaluatePBR(N, V, L, radiance, albedo, metallic, roughness, F0);
    }

    // 3. Image-Based Lighting (IBL)
    vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 5.0);
    vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
    vec3 irradiance = texture(irradianceMap, N).rgb;
    vec3 diffuseIBL = irradiance * albedo;
    float maxLod = float(max(textureQueryLevels(reflectionMap) - 1, 0));
    vec3 prefiltered = textureLod(reflectionMap, reflect(-V, N), roughness * maxLod).rgb;
    vec2 brdf = texture(brdfTable, vec2(max(dot(N, V), 0.0), roughness)).rg;
    vec3 ambient = (kD_ibl * diffuseIBL + prefiltered * (F_ibl * brdf.x + brdf.y)) * ao;

    vec3 color = ambient + Lo + emissive;

    // Optional Phase 3 diagnostic overlays
    if (camera.debugView == 0) {
        if (csm.showCascades != 0) {
            const vec3 cascadeColors[4] = vec3[4](
                vec3(0.2, 0.9, 0.3),
                vec3(0.95, 0.85, 0.2),
                vec3(0.95, 0.45, 0.15),
                vec3(0.9, 0.2, 0.25)
            );
            color = mix(color, cascadeColors[primaryCascade], 0.35);
        }
        if (cluster.showHeatmap != 0u) {
            float heat = clamp(float(localCount) / 16.0, 0.0, 1.0);
            vec3 heatColor = mix(vec3(0.05, 0.15, 0.6), vec3(1.0, 0.15, 0.05), heat);
            color = mix(color, heatColor, 0.45);
        }
    }

    // Standard debug views (100% compatible with render_scenes.py)
    if (camera.debugView == 1) color = albedo;
    else if (camera.debugView == 2) color = N * 0.5 + 0.5;
    else if (camera.debugView == 3) color = vec3(metallic);
    else if (camera.debugView == 4) color = vec3(roughness);
    else if (camera.debugView == 5) color = vec3(ao);
    else if (camera.debugView == 6) color = vec3(1.0 - primaryShadow);

    outColor = vec4(color, 1.0);
}
