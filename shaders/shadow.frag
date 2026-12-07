#version 460

layout(location = 0) in vec2 uv;
layout(location = 1) in float alpha;
layout(set = 1, binding = 0) uniform sampler2D baseColorMap;
layout(set = 1, binding = 5) uniform MaterialUBO {
    vec4 baseColorFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    vec4 emissiveFactor;
    float alphaCutoff;
    int doubleSided;
} material;

void main() {
    if (!gl_FrontFacing && material.doubleSided == 0) discard;
    if (material.alphaCutoff >= 0.0 &&
        texture(baseColorMap, uv).a * material.baseColorFactor.a * alpha < material.alphaCutoff) discard;
}
