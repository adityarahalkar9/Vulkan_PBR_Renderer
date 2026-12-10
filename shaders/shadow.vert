#version 460

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;
layout(location = 3) in vec4 inTangent;
layout(location = 4) in vec4 inColor;

layout(set = 2, binding = 6) uniform CsmUBO {
    mat4 cascadeViewProj[4];
    vec4 cascadeSplits;
    vec4 cascadeTexelSizes;
    float lightSize;
    float shadowBias;
    int pcssEnabled;
    int showCascades;
} csm;

struct GpuInstance {
    mat4 model;
    mat4 normalMatrix;
    vec4 boundingSphere;
    uint firstIndex;
    uint indexCount;
    int vertexOffset;
    uint materialIndex;
    uint bucket;
    uint flags;
    uint _pad0;
    uint _pad1;
};

layout(std430, set = 3, binding = 0) readonly buffer InstanceBuffer {
    GpuInstance instances[];
};

layout(push_constant) uniform DrawPushConstants {
    int instanceOverride;
    uint bucket; // cascade index [0..3]
    uint _pad0;
    uint _pad1;
} push;

layout(location = 0) out vec2 uv;
layout(location = 1) out float alpha;
layout(location = 2) flat out uint fragMaterialIndex;

void main() {
    GpuInstance inst = instances[uint(push.instanceOverride)];
    uint cascadeIdx = min(push.bucket, 3u);
    gl_Position = csm.cascadeViewProj[cascadeIdx] * inst.model * vec4(inPosition, 1.0);
    uv = inTexCoord;
    alpha = inColor.a;
    fragMaterialIndex = inst.materialIndex;
}
