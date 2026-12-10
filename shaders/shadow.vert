#version 460

layout(location = 0) in vec3 inPosition;
layout(location = 2) in vec2 inUV;
layout(location = 4) in vec4 inColor;

layout(location = 0) out vec2 uv;
layout(location = 1) out float alpha;
layout(location = 2) flat out uint fragMaterialIndex;

layout(set = 0, binding = 1) uniform FirstLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    mat4 lightSpaceMatrix;
} ubo;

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
    uint bucket;
    uint _pad0;
    uint _pad1;
} push;

void main() {
    uint instIdx = uint(max(push.instanceOverride, 0));
    GpuInstance inst = instances[instIdx];

    uv = inUV;
    alpha = inColor.a;
    fragMaterialIndex = inst.materialIndex;
    gl_Position = ubo.lightSpaceMatrix * inst.model * vec4(inPosition, 1.0);
}
