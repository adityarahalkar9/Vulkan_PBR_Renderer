#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "common/types.h"
#include "memory/buffer.h"
#include "memory/image.h"
#include "renderer/bindless.h"
#include "renderer/hiz.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"

namespace vpbr {

    struct alignas(16) GpuMaterial {
        glm::vec4 baseColorFactor{1.0f};
        glm::vec4 emissiveFactor{0.0f};
        float metallicFactor = 1.0f;
        float roughnessFactor = 1.0f;
        float normalScale = 1.0f;
        float occlusionStrength = 1.0f;
        float alphaCutoff = -1.0f;
        int32_t doubleSided = 0;
        uint32_t baseColorTex = 0;
        uint32_t metallicRoughnessTex = 0;
        uint32_t normalTex = 1;
        uint32_t occlusionTex = 0;
        uint32_t emissiveTex = 0;
        uint32_t _pad = 0;
    };
    static_assert(sizeof(GpuMaterial) == 80);

    struct alignas(16) GpuInstance {
        glm::mat4 model{1.0f};
        glm::mat4 normalMatrix{1.0f};
        glm::vec4 boundingSphere{0.0f, 0.0f, 0.0f, 1.0f};
        uint32_t firstIndex = 0;
        uint32_t indexCount = 0;
        int32_t vertexOffset = 0;
        uint32_t materialIndex = 0;
        uint32_t bucket = 0; // 0 = opaque, 1 = mask, 2 = blend
        uint32_t flags = 0;  // bit 0 = mirrored
        uint32_t _pad0 = 0;
        uint32_t _pad1 = 0;
    };
    static_assert(sizeof(GpuInstance) == 176);

    struct DrawPushConstant {
        int32_t instanceOverride = -1; // < 0: indirect visibleIds[gl_InstanceIndex]; >= 0: direct instance index
        uint32_t bucket = 0;           // 0 = opaque, 1 = mask
        uint32_t _pad0 = 0;
        uint32_t _pad1 = 0;
    };
    static_assert(sizeof(DrawPushConstant) == 16);

    struct alignas(16) CullUniforms {
        glm::vec4 frustumPlanes[6];
        glm::mat4 prevView{1.0f};
        glm::mat4 prevProj{1.0f};
        glm::mat4 prevViewProj{1.0f};
        uint32_t instanceCount = 0;
        uint32_t enableFrustum = 1;
        uint32_t enableHiZ = 1;
        uint32_t hizWidth = 1;
        uint32_t hizHeight = 1;
        uint32_t hizMips = 1;
        float nearPlane = 0.1f;
        float _pad = 0.0f;
    };

    struct GpuCullStats {
        uint32_t opaqueDrawn = 0;
        uint32_t maskDrawn = 0;
        uint32_t frustumCulled = 0;
        uint32_t hizCulled = 0;
    };

    // Gribb-Hartmann frustum plane extraction for Vulkan [0, 1] Z clip space (inward-pointing unit normals)
    inline void extractFrustumPlanes(const glm::mat4& vp, glm::vec4 planes[6]) {
        const glm::vec4 row0(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
        const glm::vec4 row1(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
        const glm::vec4 row2(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
        const glm::vec4 row3(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

        planes[0] = row3 + row0; // Left:   x >= -w
        planes[1] = row3 - row0; // Right:  x <=  w
        planes[2] = row3 + row1; // Bottom: y >= -w
        planes[3] = row3 - row1; // Top:    y <=  w
        planes[4] = row2;        // Near:   z >=  0 (Vulkan)
        planes[5] = row3 - row2; // Far:    z <=  w

        for(int i = 0; i < 6; ++i) {
            const float len = glm::length(glm::vec3(planes[i]));
            if(len > 1e-6f) planes[i] /= len;
        }
    }

    inline glm::vec4 computeWorldBoundingSphere(const Bounds& localBounds, const glm::mat4& model) {
        const glm::vec3 localCenter = 0.5f * (localBounds.low + localBounds.high);
        const float localRadius = 0.5f * glm::length(localBounds.high - localBounds.low);
        const glm::vec3 worldCenter = glm::vec3(model * glm::vec4(localCenter, 1.0f));
        const float sx = glm::length(glm::vec3(model[0]));
        const float sy = glm::length(glm::vec3(model[1]));
        const float sz = glm::length(glm::vec3(model[2]));
        const float maxScale = std::max({sx, sy, sz});
        return glm::vec4(worldCenter, std::max(0.001f, localRadius * maxScale));
    }

    class GpuScene {
    public:
        void init(VulkanContext& ctx, const std::filesystem::path& shaderDir);
        void cleanup(VulkanContext& ctx);

        void uploadScene(VulkanContext& ctx, const Scene& scene,
                         BindlessHeap& bindless,
                         const Image& defaultWhite, const Image& defaultNormal);

        void recordCullPass(VkCommandBuffer cmd, uint32_t frameSlot,
                            const glm::mat4& viewProj,
                            const glm::mat4& prevView,
                            const glm::mat4& prevProj,
                            const glm::mat4& prevViewProj,
                            float nearPlane,
                            const HiZPyramid& hiz,
                            bool enableFrustum, bool enableHiZ);

        GpuCullStats readStats(VmaAllocator allocator, uint32_t frameSlot) const;

        VkDescriptorSetLayout sceneSetLayout() const { return graphicsSetLayout; }
        VkDescriptorSet sceneSet(uint32_t frameSlot) const { return frameData[frameSlot].sceneSet; }

        VkBuffer indirectOpaqueBuffer(uint32_t slot) const { return frameData[slot].indirectOpaque.buffer; }
        VkBuffer indirectMaskBuffer(uint32_t slot) const { return frameData[slot].indirectMask.buffer; }
        VkBuffer visibleOpaqueBuffer(uint32_t slot) const { return frameData[slot].visibleOpaqueIds.buffer; }
        VkBuffer visibleMaskBuffer(uint32_t slot) const { return frameData[slot].visibleMaskIds.buffer; }
        VkBuffer drawCountBuffer(uint32_t slot) const { return frameData[slot].drawCounts.buffer; }

        uint32_t totalInstances() const { return instanceCount; }
        uint32_t maxDraws() const { return maxDrawCount; }
        VkDeviceAddress instanceBufferAddress() const { return instanceBDA; }
        VkDeviceAddress materialBufferAddress() const { return materialBDA; }
        VkBuffer instanceBufferHandle() const { return instanceBuffer.buffer; }
        VkBuffer materialBufferHandle() const { return materialBuffer.buffer; }

    private:
        struct FrameBuffers {
            Buffer indirectOpaque;
            Buffer indirectMask;
            Buffer visibleOpaqueIds;
            Buffer visibleMaskIds;
            Buffer drawCounts;
            Buffer readbackCounts;
            Buffer cullUBO;
            VkDescriptorSet sceneSet = VK_NULL_HANDLE;
            bool statsReady = false;
        };

        void createSceneResources(VulkanContext& ctx);
        void createCullPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir);
        void destroySceneBuffers(VulkanContext& ctx);

        VkDescriptorSetLayout graphicsSetLayout = VK_NULL_HANDLE;
        VkDescriptorPool graphicsPool = VK_NULL_HANDLE;

        VkDescriptorSetLayout cullSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout cullPipelineLayout = VK_NULL_HANDLE;
        VkPipeline cullPipeline = VK_NULL_HANDLE;

        Buffer materialBuffer;
        Buffer instanceBuffer;
        VkDeviceAddress materialBDA = 0;
        VkDeviceAddress instanceBDA = 0;
        uint32_t instanceCount = 0;
        uint32_t maxDrawCount = 1;

        std::array<FrameBuffers, MAX_FRAMES_IN_FLIGHT> frameData{};
    };

} // namespace vpbr
