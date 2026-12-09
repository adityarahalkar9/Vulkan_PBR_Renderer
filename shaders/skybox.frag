#version 460

layout(location = 0) in vec2 ndc;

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

layout(set = 2, binding = 4) uniform samplerCube envMap;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 world = camera.invViewProj * vec4(ndc, 1.0, 1.0);
    vec3 dir = normalize(world.xyz / world.w - camera.cameraPos.xyz);
    outColor = vec4(textureLod(envMap, dir, 0.0).rgb, 1.0);
}
