#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <string>

#include "common/types.h"
#include "memory/buffer.h"
#include "memory/image.h"
#include "scene/transform.h"
#include "scene/visibility.h"
#include "renderer/vulkancontext.h"

namespace vpbr {

    enum class AlphaMode { Opaque, Mask, Blend };

    struct Material {
        std::array<int, 5> textureIds{-1, -1, -1, -1, -1};
        AlphaMode alphaMode = AlphaMode::Opaque;

        PBRMaterialParams params;
        Buffer paramsUBO;

        VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
        std::string name;
    };

    struct MeshAsset {
        uint32_t firstIndex = 0;
        uint32_t indexCount = 0;
        int32_t vertexOffset = 0;
        uint32_t vertexCount = 0;
        Bounds bounds;
    };

    struct MeshInstance {
        size_t assetIndex = 0;
        int materialIndex = -1;
        glm::mat4 model{1.0f};
        glm::mat4 normalMatrix{1.0f};
        bool mirrored = false;
        std::string name;

        void setModel(const glm::mat4& m) {
            model = m;
            const glm::mat3 linear(m);
            const float det = glm::determinant(linear);
            mirrored = det < 0.0f;
            normalMatrix = glm::mat4(glm::transpose(glm::inverse(linear)));
            normalMatrix[3][3] = mirrored ? -1.0f : 1.0f;
        }
    };

    struct Camera {
        glm::vec3 position = glm::vec3(0.0f, 1.8f, 5.0f);
        glm::vec3 front = glm::vec3(0.0f, 0.0f, -1.0f);
        glm::vec3 up = glm::vec3(0.0f, 1.0f, 0.0f);
        glm::vec3 right = glm::vec3(1.0f, 0.0f, 0.0f);
        glm::vec3 worldUp = glm::vec3(0.0f, 1.0f, 0.0f);

        // Orbit mode (default: Blender-style turntable)
        bool orbitMode = true;
        glm::vec3 orbitTarget = glm::vec3(0.0f, 1.5f, 0.0f);
        float orbitDistance = 5.0f;

        float yaw = -90.0f;
        float pitch = 0.0f;
        float movementSpeed = 3.0f;
        float mouseSensitivity = 0.28f;

        float fov = 60.0f;
        float nearPlane = 0.1f;
        float farPlane = 100.0f;

        // Smooth damping targets
        bool targetsInitialized = false;
        float targetYaw = -90.0f;
        float targetPitch = 0.0f;
        float targetDistance = 5.0f;
        glm::vec3 targetOrbit = glm::vec3(0.0f, 1.5f, 0.0f);
        glm::vec3 targetPosition = glm::vec3(0.0f, 1.8f, 5.0f);

        // Saved home view for F / Home reset
        float homeYaw = -90.0f;
        float homePitch = 0.0f;
        float homeDistance = 5.0f;
        glm::vec3 homeOrbit = glm::vec3(0.0f, 1.5f, 0.0f);

        glm::mat4 getViewMatrix() const {
            return glm::lookAt(position, position + front, up);
        }

        glm::mat4 getProjectionMatrix(float aspect) const {
            glm::mat4 proj = glm::perspective(
                glm::radians(fov), aspect, nearPlane, farPlane);
            proj[1][1] *= -1.0f;
            return proj;
        }

        void computeBasis() {
            glm::vec3 f;
            f.x = std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            f.y = std::sin(glm::radians(pitch));
            f.z = std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            front = glm::normalize(f);
            right = glm::normalize(glm::cross(front, worldUp));
            up = glm::normalize(glm::cross(right, front));
        }

        void ensureTargets() {
            if(targetsInitialized) return;
            computeBasis();
            orbitDistance = std::max(0.5f, glm::length(orbitTarget - position));
            // Keep exact initial framing while placing pivot directly along front ray
            orbitTarget = position + front * orbitDistance;
            targetYaw = homeYaw = yaw;
            targetPitch = homePitch = pitch;
            targetDistance = homeDistance = orbitDistance;
            targetOrbit = homeOrbit = orbitTarget;
            targetPosition = position;
            targetsInitialized = true;
        }

        void updateCameraVectors() {
            computeBasis();
            if(orbitMode && targetsInitialized) {
                position = orbitTarget - front * orbitDistance;
            }
        }

        void orbit(float dx, float dy) {
            ensureTargets();
            targetYaw += dx * mouseSensitivity;
            targetPitch = std::clamp(targetPitch - dy * mouseSensitivity, -89.0f, 89.0f);
        }

        void pan(float dx, float dy, float viewportHeight) {
            ensureTargets();
            const float dist = orbitMode
                ? targetDistance
                : std::max(1.0f, glm::length(targetOrbit - targetPosition));
            const float worldH = 2.0f * dist * std::tan(glm::radians(fov) * 0.5f);
            const float scale = worldH / std::max(1.0f, viewportHeight);
            const glm::vec3 delta = -right * (dx * scale) + up * (dy * scale);
            targetOrbit += delta;
            if(!orbitMode) targetPosition += delta;
        }

        void zoom(float wheelY) {
            ensureTargets();
            if(orbitMode) {
                targetDistance = std::clamp(targetDistance * std::pow(0.84f, wheelY), 0.15f, 150.0f);
            }
            else {
                const float step = std::max(0.25f, glm::length(targetOrbit - targetPosition) * 0.14f);
                targetPosition += front * (wheelY * step);
            }
        }

        void move(const glm::vec3& delta) {
            ensureTargets();
            if(orbitMode) {
                targetOrbit += delta;
            }
            else {
                targetPosition += delta;
                targetOrbit += delta;
            }
        }

        void resetView() {
            ensureTargets();
            targetYaw = homeYaw;
            targetPitch = homePitch;
            targetDistance = homeDistance;
            targetOrbit = homeOrbit;
            if(!orbitMode) {
                const glm::vec3 f = glm::normalize(glm::vec3(
                    std::cos(glm::radians(homeYaw)) * std::cos(glm::radians(homePitch)),
                    std::sin(glm::radians(homePitch)),
                    std::sin(glm::radians(homeYaw)) * std::cos(glm::radians(homePitch))));
                targetPosition = homeOrbit - f * homeDistance;
            }
        }

        void setOrbitMode(bool enable) {
            ensureTargets();
            if(enable == orbitMode) return;
            orbitMode = enable;
            if(orbitMode) {
                orbitDistance = targetDistance = std::max(0.5f, glm::length(targetOrbit - position));
                orbitTarget = targetOrbit = position + front * orbitDistance;
            }
            else {
                targetPosition = position;
            }
        }

        void tick(float dt) {
            ensureTargets();
            const float alpha = 1.0f - std::exp(-18.0f * std::clamp(dt, 0.0f, 0.1f));
            yaw += (targetYaw - yaw) * alpha;
            pitch += (targetPitch - pitch) * alpha;
            orbitDistance += (targetDistance - orbitDistance) * alpha;
            orbitTarget += (targetOrbit - orbitTarget) * alpha;
            computeBasis();
            if(orbitMode) {
                position = orbitTarget - front * orbitDistance;
                targetPosition = position;
            }
            else {
                position += (targetPosition - position) * alpha;
            }
        }
    };

    struct Light {
        glm::vec4 position;
        glm::vec4 direction;
        glm::vec4 color;
        glm::mat4 lightSpaceMatrix = glm::mat4(1.0f);
    };

    class Scene {
    public:
        void loadDefaultScene(VulkanContext& ctx);
        void uploadGeometry(VulkanContext& ctx,
                            const std::vector<Vertex>& vertices,
                            const std::vector<uint32_t>& indices);
        void cleanup(VulkanContext& ctx);

        void addStudioLights();

        Buffer vertexBuffer;
        Buffer indexBuffer;
        std::vector<Image> textures;
        std::vector<MeshAsset> meshAssets;
        std::vector<MeshInstance> meshes;
        std::vector<Material> materials;
        std::vector<Light> lights;
        Camera camera;

        glm::mat4 computeLightSpaceMatrix(uint32_t lightIndex) const;
    };

}
