#version 460

layout(location = 0) in vec3 inPosition;

layout(location = 2) in vec2 inUV;
layout(location = 4) in vec4 inColor;
layout(location = 0) out vec2 uv;
layout(location = 1) out float alpha;

layout(set = 0, binding = 1) uniform FirstLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    mat4 lightSpaceMatrix;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 model;
} push;

void main() {
    uv = inUV;
    alpha = inColor.a;
    gl_Position = ubo.lightSpaceMatrix * push.model * vec4(inPosition, 1.0);
}
