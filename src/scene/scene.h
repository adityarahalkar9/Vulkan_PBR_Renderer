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

        // Orbit mode state
        bool orbitMode = false;
        glm::vec3 orbitTarget = glm::vec3(0.0f, 1.5f, 0.0f);
        float orbitDistance = 5.0f;

        float yaw = -90.0f;
        float pitch = 0.0f;
        float movementSpeed = 3.0f;
        float mouseSensitivity = 0.1f;

        float fov = 60.0f;
        float nearPlane = 0.1f;
        float farPlane = 100.0f;

        glm::mat4 getViewMatrix() const {
            return glm::lookAt(position, position + front, up);
        }

        glm::mat4 getProjectionMatrix(float aspect) const {
            glm::mat4 proj = glm::perspective(
                glm::radians(fov), aspect, nearPlane, farPlane);
            proj[1][1] *= -1.0f;
            return proj;
        }

        void updateCameraVectors() {
            glm::vec3 f;
            f.x = std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            f.y = std::sin(glm::radians(pitch));
            f.z = std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch));
            front = glm::normalize(f);
            right = glm::normalize(glm::cross(front, worldUp));
            up = glm::normalize(glm::cross(right, front));
            if(orbitMode) {
                position = orbitTarget - front * orbitDistance;
            }
        }

        void setOrbitMode(bool enable) {
            if(enable == orbitMode) return;
            orbitMode = enable;
            if(orbitMode) {
                orbitDistance = std::max(0.5f, glm::length(orbitTarget - position));
                const glm::vec3 dir = glm::normalize(orbitTarget - position);
                pitch = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
                yaw = glm::degrees(std::atan2(dir.z, dir.x));
                updateCameraVectors();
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
