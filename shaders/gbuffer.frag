#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(constant_id = 0) const uint ALPHA_MASK = 0u;

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragTangent;
layout(location = 4) in vec4 vertexColor;
layout(location = 5) flat in uint fragMaterialIndex;

layout(set = 1, binding = 0) uniform sampler2D bindlessTextures[];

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

// Attachment 0 (HDR) is write-masked off during G-Buffer pass
layout(location = 1) out vec4 outAlbedoAO;
layout(location = 2) out vec4 outNormalRough;
layout(location = 3) out vec4 outMetalEmissive;

void main() {
    GpuMaterial material = materials[fragMaterialIndex];

    vec4 baseColor = texture(bindlessTextures[nonuniformEXT(material.baseColorTex)], fragTexCoord) *
                     material.baseColorFactor * vertexColor;
    if (ALPHA_MASK != 0u && baseColor.a < material.alphaCutoff) discard;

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

    outAlbedoAO = vec4(baseColor.rgb, ao);
    outNormalRough = vec4(N, roughness);
    outMetalEmissive = vec4(emissive, metallic);
}
