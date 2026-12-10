#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <filesystem>

#include "common/types.h"
#include "memory/buffer.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"

namespace vpbr {

    inline constexpr uint32_t CLUSTER_GRID_X = 16;
    inline constexpr uint32_t CLUSTER_GRID_Y = 9;
    inline constexpr uint32_t CLUSTER_GRID_Z = 24;
    inline constexpr uint32_t CLUSTER_COUNT = CLUSTER_GRID_X * CLUSTER_GRID_Y * CLUSTER_GRID_Z;
    inline constexpr uint32_t MAX_CLUSTER_LIGHTS = 256;
    inline constexpr uint32_t MAX_LIGHTS_PER_CLUSTER = 64;

    struct alignas(16) ClusterLight {
        glm::vec4 positionRadius{0.0f, 0.0f, 0.0f, 5.0f}; // xyz = world pos, w = radius
        glm::vec4 colorIntensity{1.0f, 1.0f, 1.0f, 1.0f}; // rgb = linear color, w = intensity
    };
    static_assert(sizeof(ClusterLight) == 32);

    struct alignas(16) ClusterAABB {
        glm::vec4 minPoint{0.0f};
        glm::vec4 maxPoint{0.0f};
    };
    static_assert(sizeof(ClusterAABB) == 32);

    struct alignas(16) ClusterUBO {
        glm::mat4 invProj{1.0f};
        glm::mat4 view{1.0f};
        glm::uvec4 gridDims{CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, CLUSTER_COUNT};
        glm::vec4 screenAndPlanes{1600.0f, 900.0f, 0.1f, 100.0f};
        uint32_t lightCount = 0;
        uint32_t showHeatmap = 0;
        uint32_t maxLightsPerCluster = MAX_LIGHTS_PER_CLUSTER;
        uint32_t _pad = 0;
    };
    static_assert(sizeof(ClusterUBO) == 176);

    class ClusteredLighting {
    public:
        void init(VulkanContext& ctx, const std::filesystem::path& shaderDir);
        void cleanup(VulkanContext& ctx);

        void updateLights(VulkanContext& ctx, uint32_t frameIdx,
                          const Scene& scene, uint32_t dynamicStressLights, float timeSec);

        void recordBuildAndCull(VkCommandBuffer cmd, uint32_t frameIdx,
                                const glm::mat4& view, const glm::mat4& invProj,
                                VkExtent2D extent, float nearPlane, float farPlane,
                                bool showHeatmap);

        VkDescriptorSetLayout shadingSetLayout() const { return shadingLayout; }
        VkDescriptorSet shadingSet(uint32_t frameIdx) const { return frames[frameIdx].shadingSet; }

        VkBuffer lightGridBuffer(uint32_t frameIdx) const { return frames[frameIdx].lightGrid.buffer; }
        VkBuffer lightIndexBuffer(uint32_t frameIdx) const { return frames[frameIdx].lightIndices.buffer; }
        uint32_t activeLightCount() const { return currentLightCount; }

    private:
        struct FrameData {
            Buffer ubo;
            Buffer lights;
            Buffer aabbs;
            Buffer lightGrid;     // uvec2[CLUSTER_COUNT] = {offset, count}
            Buffer lightIndices;  // uint[CLUSTER_COUNT * MAX_LIGHTS_PER_CLUSTER]
            Buffer atomicCounter; // uint[1]
            VkDescriptorSet computeSet = VK_NULL_HANDLE;
            VkDescriptorSet shadingSet = VK_NULL_HANDLE;
        };

        VkDescriptorPool descPool = VK_NULL_HANDLE;
        VkDescriptorSetLayout computeLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout shadingLayout = VK_NULL_HANDLE;
        VkPipelineLayout computePipelineLayout = VK_NULL_HANDLE;
        VkPipeline buildPipeline = VK_NULL_HANDLE;
        VkPipeline cullPipeline = VK_NULL_HANDLE;

        std::array<FrameData, MAX_FRAMES_IN_FLIGHT> frames{};
        uint32_t currentLightCount = 0;
    };

} // namespace vpbr
