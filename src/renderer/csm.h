#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>

#include "common/types.h"
#include "memory/buffer.h"
#include "memory/image.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"

namespace vpbr {

    inline constexpr uint32_t CSM_CASCADE_COUNT = 4;

    struct alignas(16) CsmUBO {
        glm::mat4 cascadeViewProj[CSM_CASCADE_COUNT]{};
        glm::vec4 cascadeSplits{2.5f, 8.0f, 22.0f, 60.0f};
        glm::vec4 cascadeTexelSizes{0.01f, 0.02f, 0.05f, 0.12f};
        float lightSize = 0.035f;
        float shadowBias = 0.0012f;
        int32_t pcssEnabled = 1;
        int32_t showCascades = 0;
    };
    static_assert(sizeof(CsmUBO) == 304);

    // Practical split scheme (blends logarithmic and uniform splits)
    inline std::array<float, CSM_CASCADE_COUNT> computeCascadeSplits(
        float nearPlane, float maxShadowDist, float lambda)
    {
        const float n = std::max(0.01f, nearPlane);
        const float f = std::max(n + 0.1f, maxShadowDist);
        const float l = std::clamp(lambda, 0.0f, 1.0f);
        std::array<float, CSM_CASCADE_COUNT> splits{};
        for(uint32_t i = 0; i < CSM_CASCADE_COUNT; ++i) {
            const float p = static_cast<float>(i + 1) / static_cast<float>(CSM_CASCADE_COUNT);
            const float logSplit = n * std::pow(f / n, p);
            const float uniSplit = n + (f - n) * p;
            splits[i] = l * logSplit + (1.0f - l) * uniSplit;
        }
        return splits;
    }

    class CascadeShadowMap {
    public:
        void create(VulkanContext& ctx, uint32_t resolution, VkFormat format);
        void cleanup(VulkanContext& ctx);

        void update(VulkanContext& ctx, uint32_t frameIdx,
                    const Camera& camera, float aspect,
                    const glm::vec3& lightDir,
                    float splitLambda, float maxShadowDist,
                    float lightSize, float shadowBias,
                    bool pcssEnabled, bool showCascades);

        VkImage image() const { return shadowArray.image; }
        VkImageView arrayView() const { return shadowArray.view; }
        VkImageView cascadeView(uint32_t c) const { return cascadeViews[c]; }
        VkSampler compareSampler() const { return cmpSampler; }
        VkSampler depthSampler() const { return rawSampler; }
        VkBuffer uboBuffer(uint32_t frameIdx) const { return ubos[frameIdx].buffer; }
        uint32_t resolution() const { return size; }
        VkFormat format() const { return depthFormat; }
        const CsmUBO& lastData() const { return cachedUbo; }

    private:
        Image shadowArray;
        std::array<VkImageView, CSM_CASCADE_COUNT> cascadeViews{};
        VkSampler cmpSampler = VK_NULL_HANDLE;
        VkSampler rawSampler = VK_NULL_HANDLE;
        std::array<Buffer, MAX_FRAMES_IN_FLIGHT> ubos{};
        CsmUBO cachedUbo{};
        uint32_t size = 2048;
        VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    };

} // namespace vpbr
