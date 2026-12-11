#version 460

layout(location = 0) in vec2 fragUV;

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

layout(set = 1, binding = 0) uniform sampler2D hdrInput;
layout(set = 1, binding = 1) uniform sampler2D bloomInput;
layout(set = 1, binding = 2) uniform sampler2D gtaoInput;
layout(std430, set = 1, binding = 3) readonly buffer ExposureBuffer {
    float adaptedExposure;
    float avgLuminance;
    float _pad0;
    float _pad1;
} exposureData;

layout(push_constant) uniform PostCompositePush {
    float bloomIntensity;
    float gtaoStrength;
    uint useAutoExposure;
    uint gtaoPreview;
    uint bloomEnabled;
    uint gtaoEnabled;
    uint _pad0;
    uint _pad1;
} postPC;

layout(location = 0) out vec4 outColor;

// Khronos PBR Neutral tone mapper (https://github.com/KhronosGroup/ToneMapping)
vec3 pbrNeutralToneMapping(vec3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;

    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;

    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3(newPeak), g);
}

// ACES Filmic approximation (Narkowicz)
vec3 acesToneMapping(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = 12.92 * c;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

void main() {
    if (postPC.gtaoPreview != 0u) {
        float ao = clamp(texture(gtaoInput, fragUV).r, 0.0, 1.0);
        vec3 color = vec3(ao);
        if (camera.encodeSrgb != 0) color = linearToSrgb(color);
        outColor = vec4(color, 1.0);
        return;
    }

    vec3 color = texture(hdrInput, fragUV).rgb;

    if (camera.debugView == 0) {
        if (postPC.gtaoEnabled != 0u) {
            float ao = clamp(texture(gtaoInput, fragUV).r, 0.0, 1.0);
            float aoFactor = mix(1.0, ao, clamp(postPC.gtaoStrength, 0.0, 2.0));
            color *= aoFactor;
        }
        if (postPC.bloomEnabled != 0u && postPC.bloomIntensity > 0.0) {
            vec3 bloom = texture(bloomInput, fragUV).rgb;
            color += bloom * postPC.bloomIntensity;
        }

        float expMul = camera.exposure;
        if (postPC.useAutoExposure != 0u) {
            expMul *= clamp(exposureData.adaptedExposure, 0.125, 8.0);
        }
        color *= expMul;

        if (camera.toneMapper == 0) {
            color = pbrNeutralToneMapping(color);
        } else if (camera.toneMapper == 1) {
            color = acesToneMapping(color);
        } else {
            color = color / (color + vec3(1.0));
        }
    }

    if (camera.encodeSrgb != 0) {
        color = linearToSrgb(color);
    }

    outColor = vec4(color, 1.0);
}
