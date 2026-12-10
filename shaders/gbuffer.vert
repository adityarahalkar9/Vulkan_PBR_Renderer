#version 460

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;
layout(location = 3) in vec4 inTangent;
layout(location = 4) in vec4 inColor;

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

layout(std430, set = 3, binding = 2) readonly buffer VisibleOpaqueBuffer {
    uint visibleOpaqueIds[];
};

layout(std430, set = 3, binding = 3) readonly buffer VisibleMaskBuffer {
    uint visibleMaskIds[];
};

layout(push_constant) uniform DrawPushConstants {
    int instanceOverride;
    uint bucket;
    uint _pad0;
    uint _pad1;
} push;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out vec4 fragTangent;
layout(location = 4) out vec4 vertexColor;
layout(location = 5) flat out uint fragMaterialIndex;

void main() {
    uint instIdx = (push.instanceOverride >= 0)
        ? uint(push.instanceOverride)
        : (push.bucket == 0u ? visibleOpaqueIds[gl_InstanceIndex] : visibleMaskIds[gl_InstanceIndex]);

    GpuInstance inst = instances[instIdx];

    vec4 worldPos = inst.model * vec4(inPosition, 1.0);
    gl_Position = camera.viewProj * worldPos;

    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(inst.normalMatrix) * inNormal);
    fragTangent = vec4(mat3(inst.model) * inTangent.xyz, inTangent.w * inst.normalMatrix[3][3]);
    fragTexCoord = inTexCoord;
    vertexColor = inColor;
    fragMaterialIndex = inst.materialIndex;
}
