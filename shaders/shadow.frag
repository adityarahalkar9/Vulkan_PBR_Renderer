#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec2 uv;
layout(location = 1) in float alpha;
layout(location = 2) flat in uint fragMaterialIndex;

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

void main() {
    GpuMaterial material = materials[fragMaterialIndex];
    float a = texture(bindlessTextures[nonuniformEXT(material.baseColorTex)], uv).a *
              material.baseColorFactor.a * alpha;
    if (a < material.alphaCutoff) discard;
}
