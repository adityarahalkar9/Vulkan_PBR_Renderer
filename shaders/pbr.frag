#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragTangent;
layout(location = 4) in vec4 fragLightSpacePos;
layout(location = 5) in vec4 vertexColor;
layout(location = 6) flat in uint fragMaterialIndex;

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

// Set 1: Global bindless texture array
layout(set = 1, binding = 0) uniform sampler2D bindlessTextures[];

// Set 2: Lighting & IBL
layout(set = 2, binding = 0) uniform sampler2DShadow shadowMap;
layout(set = 2, binding = 1) uniform samplerCube irradianceMap;
layout(set = 2, binding = 2) uniform samplerCube reflectionMap;
layout(set = 2, binding = 3) uniform sampler2D brdfTable;

// Set 3: GPU-resident materials
struct GpuMaterial {
    vec4 baseColorFactor;
    vec4 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    float alphaCutoff;
    int doubleSided;
    uint baseColorTex;
    uint metallicRoughnessTex;
    uint normalTex;
    uint occlusionTex;
    uint emissiveTex;
    uint _pad;
};

layout(std430, set = 3, binding = 1) readonly buffer MaterialBuffer {
    GpuMaterial materials[];
};

layout(constant_id = 0) const uint ALPHA_MASK = 0u;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265358979323846;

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

float shadowCalculation(vec4 fragPosLightSpace, vec3 N, vec3 L) {
    vec3 projCoords = fragPosLightSpace.xyz / fragPosLightSpace.w;
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    if (projCoords.z > 1.0 || projCoords.z < 0.0 ||
        projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 0.0;
    }

    float bias = max(0.004 * (1.0 - dot(N, L)), 0.0004);
    float compareDepth = clamp(projCoords.z - bias, 0.0, 1.0);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));
    float visibility = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            visibility += texture(shadowMap, vec3(projCoords.xy + vec2(x, y) * texelSize, compareDepth));
        }
    }
    return 1.0 - (visibility / 9.0);
}

void main() {
    GpuMaterial material = materials[fragMaterialIndex];

    vec4 baseColor = texture(bindlessTextures[nonuniformEXT(material.baseColorTex)], fragTexCoord) *
                     material.baseColorFactor * vertexColor;
    if (ALPHA_MASK != 0u && baseColor.a < material.alphaCutoff) discard;
    vec3 albedo = baseColor.rgb;

    vec4 mrSample = texture(bindlessTextures[nonuniformEXT(material.metallicRoughnessTex)], fragTexCoord);
    float metallic = clamp(mrSample.b * material.metallicFactor, 0.0, 1.0);
    float roughness = clamp(mrSample.g * material.roughnessFactor, 0.04, 1.0);

    float rawAo = texture(bindlessTextures[nonuniformEXT(material.occlusionTex)], fragTexCoord).r;
    float ao = mix(1.0, rawAo, material.occlusionStrength);

    vec3 emissive = texture(bindlessTextures[nonuniformEXT(material.emissiveTex)], fragTexCoord).rgb *
                    material.emissiveFactor.rgb;

    vec3 N = normalize(fragNormal);
    if (!gl_FrontFacing) N = -N;
    vec3 T = fragTangent.xyz;
    float handedness = fragTangent.w;
    if (abs(handedness) < 0.5) {
        vec3 dx = dFdx(fragWorldPos), dy = dFdy(fragWorldPos);
        vec2 ux = dFdx(fragTexCoord), uy = dFdy(fragTexCoord);
        float det = ux.x * uy.y - ux.y * uy.x;
        T = (dx * uy.y - dy * ux.y) * sign(det);
        vec3 bitangent = (dy * ux.x - dx * uy.x) * sign(det);
        handedness = dot(cross(N, T), bitangent) < 0.0 ? -1.0 : 1.0;
    }
    T -= dot(T, N) * N;
    if (dot(T, T) < 1e-12) T = cross(abs(N.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0), N);
    T = normalize(T - dot(T, N) * N);
    vec3 B = cross(N, T) * handedness;
    mat3 TBN = mat3(T, B, N);

    vec3 normalSample = texture(bindlessTextures[nonuniformEXT(material.normalTex)], fragTexCoord).rgb * 2.0 - 1.0;
    normalSample.xy *= material.normalScale;
    N = normalize(TBN * normalSample);

    vec3 V = normalize(camera.cameraPos.xyz - fragWorldPos);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 Lo = vec3(0.0);

    int count = clamp(lightsUBO.numLights, 0, 4);
    for (int i = 0; i < count; ++i) {
        vec3 L;
        vec3 radiance;

        if (lightsUBO.lights[i].position.w == 0.0) {
            L = normalize(-lightsUBO.lights[i].direction.xyz);
            radiance = lightsUBO.lights[i].color.rgb * lightsUBO.lights[i].color.a;
        } else {
            vec3 lightToPos = lightsUBO.lights[i].position.xyz - fragWorldPos;
            float distance = length(lightToPos);
            L = normalize(lightToPos);
            float attenuation = 1.0 / max(distance * distance, 0.0001);
            radiance = lightsUBO.lights[i].color.rgb * lightsUBO.lights[i].color.a * attenuation;
        }

        vec3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NdotV = max(dot(N, V), 0.0);

        if (NdotL > 0.0) {
            float NDF = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);
            vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

            vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotL + 0.0001);
            vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);

            float shadow = 0.0;
            if (i == 0 && camera.shadowsEnabled != 0 && lightsUBO.lights[i].position.w == 0.0) {
                shadow = shadowCalculation(fragLightSpacePos, N, L);
            }

            Lo += (1.0 - shadow) * (kD * albedo / PI + specular) * radiance * NdotL;
        }
    }

    float nv = max(dot(N, V), 0.0);
    vec2 brdf = texture(brdfTable, vec2(nv, roughness)).rg;
    vec3 FssEss = F0 * brdf.x + brdf.y;
    float Ess = brdf.x + brdf.y;
    float Ems = 1.0 - Ess;
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    vec3 Fms = FssEss * Favg / max(vec3(1.0) - Ems * Favg, vec3(0.0001));
    vec3 kD_ibl = (1.0 - FssEss - Fms * Ems) * (1.0 - metallic);

    vec3 diffuse = texture(irradianceMap, N).rgb * albedo;
    float lod = roughness * float(textureQueryLevels(reflectionMap) - 1);
    vec3 reflected = textureLod(reflectionMap, reflect(-V, N), lod).rgb;

    float specAO = clamp(pow(nv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    vec3 ambient = kD_ibl * diffuse * ao + reflected * (FssEss + Fms * Ems) * specAO;
    vec3 color = ambient + Lo + emissive;

    switch (camera.debugView) {
        case 1: color = albedo; break;
        case 2: color = N * 0.5 + 0.5; break;
        case 3: color = vec3(metallic); break;
        case 4: color = vec3(roughness); break;
        case 5: color = vec3(ao); break;
        case 6: color = vec3(1.0);
                if (camera.shadowsEnabled != 0 && count > 0)
                    color -= vec3(shadowCalculation(fragLightSpacePos, N, normalize(-lightsUBO.lights[0].direction.xyz)));
                break;
    }

    outColor = vec4(color, baseColor.a);
}
