#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "memory/buffer.h"
#include "memory/image.h"
#include "renderer/environment.h"
#include "renderer/gpu_scene.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"

namespace vpbr {

    struct RayTracingSettings {
        bool enabled = true;
        bool rtShadows = true;
        bool rtReflections = true;
        bool rtAO = false;
        int rtShadowSamples = 2;      // 1..4 spp (temporally denoised by TAA)
        float rtSunAngularRadius = 0.025f;
        float rtMaxRoughness = 0.65f;
        float rtReflectionStrength = 1.0f;
        float rtAoRadius = 1.5f;
        int debugMode = 0;            // 0=Composite, 1=RT Reflections, 2=RT Shadows, 3=RTAO
    };

    struct RtPushConstants {
        glm::vec4 screenParams;       // xy = size, zw = 1/size
        uint32_t frameIndex = 0;
        uint32_t flags = 0;           // bit 0=rtShadows, bit 1=rtReflections, bit 2=rtAO
        uint32_t shadowSamples = 2;
        uint32_t debugMode = 0;
        float sunAngularRadius = 0.025f;
        float maxRoughness = 0.65f;
        float reflectionStrength = 1.0f;
        float aoRadius = 1.5f;
    };
    static_assert(sizeof(RtPushConstants) == 48);

    inline VkTransformMatrixKHR toVkTransformMatrix(const glm::mat4& m) {
        VkTransformMatrixKHR out{};
        // glm::mat4 is column-major (m[col][row]); VkTransformMatrixKHR is 3x4 row-major
        for(int r = 0; r < 3; ++r) {
            for(int c = 0; c < 4; ++c) {
                out.matrix[r][c] = m[c][r];
            }
        }
        return out;
    }

    inline VkDeviceAddress alignDeviceAddress(VkDeviceAddress addr, VkDeviceAddress align) {
        if(align <= 1) return addr;
        return (addr + align - 1) & ~(align - 1);
    }

    struct AccelerationStructure {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        Buffer buffer;
        VkDeviceAddress address = 0;

        void destroy(VulkanContext& ctx) {
            if(handle != VK_NULL_HANDLE && ctx.vkDestroyAccelerationStructureKHR) {
                ctx.vkDestroyAccelerationStructureKHR(ctx.device, handle, nullptr);
                handle = VK_NULL_HANDLE;
            }
            buffer.destroy(ctx.allocator);
            address = 0;
        }
    };

    class RayTracingContext {
    public:
        void init(VulkanContext& ctx, VkExtent2D extent, const std::filesystem::path& shaderDir);
        void resize(VulkanContext& ctx, VkExtent2D extent);
        void buildSceneAS(VulkanContext& ctx, const Scene& scene);
        void cleanup(VulkanContext& ctx);

        void execute(VkCommandBuffer cmd,
                     VkImageView hdrView, VkSampler hdrSampler,
                     VkImageView gbAlbedoView, VkImageView gbNormalView,
                     VkImageView gbMetalView, VkImageView depthView,
                     const Environment& env,
                     VkBuffer cameraUBO, VkBuffer lightsUBO,
                     const Scene& scene, const GpuScene& gpuScene,
                     uint32_t frameIndex,
                     const RayTracingSettings& settings);

        bool isReady() const { return supported && tlasReady && rtPipeline != VK_NULL_HANDLE; }
        VkImage outputImage() const { return rtHdrImage.image; }
        VkImageView outputView() const { return rtHdrImage.view; }
        uint32_t blasCount() const { return static_cast<uint32_t>(blases.size()); }
        uint32_t tlasInstanceCount() const { return tlasInstances; }

    private:
        void createSizeDependentResources(VulkanContext& ctx, VkExtent2D extent);
        void destroySizeDependentResources(VulkanContext& ctx);
        void destroyAccelerationStructures(VulkanContext& ctx);
        void createPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir);

        bool supported = false;
        bool tlasReady = false;
        uint32_t tlasInstances = 0;
        VkExtent2D extent{1, 1};

        std::vector<AccelerationStructure> blases;
        AccelerationStructure tlas;
        Buffer tlasInstanceBuffer;

        Image rtHdrImage;
        VkSampler clampNearestSampler = VK_NULL_HANDLE;

        VkDescriptorSetLayout rtSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout rtPipeLayout = VK_NULL_HANDLE;
        VkPipeline rtPipeline = VK_NULL_HANDLE;
    };

} // namespace vpbr
