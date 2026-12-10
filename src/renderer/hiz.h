#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>
#include "renderer/vulkancontext.h"

namespace vpbr {

    inline uint32_t computeHiZMipCount(uint32_t width, uint32_t height) {
        const uint32_t maxDim = std::max(1u, std::max(width, height));
        return static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(maxDim)))) + 1u;
    }

    class HiZPyramid {
    public:
        void init(VulkanContext& ctx, VkExtent2D depthExtent, const std::filesystem::path& shaderDir);
        void resize(VulkanContext& ctx, VkExtent2D depthExtent);
        void cleanup(VulkanContext& ctx);

        void build(VkCommandBuffer cmd, VkImageView depthView, VkExtent2D depthExtent);

        VkImage image() const { return hizImage; }
        VkImageView fullView() const { return hizFullView; }
        VkSampler sampler() const { return hizSampler; }
        uint32_t width() const { return hizWidth; }
        uint32_t height() const { return hizHeight; }
        uint32_t mipCount() const { return mips; }
        bool isValid() const { return valid; }
        void invalidate() { valid = false; }

    private:
        void createImage(VulkanContext& ctx, VkExtent2D depthExtent);
        void destroyImage(VulkanContext& ctx);
        void createPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir);

        VkImage hizImage = VK_NULL_HANDLE;
        VmaAllocation hizAllocation = VK_NULL_HANDLE;
        VkImageView hizFullView = VK_NULL_HANDLE;
        std::vector<VkImageView> mipViews;
        VkSampler hizSampler = VK_NULL_HANDLE;

        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;

        uint32_t hizWidth = 0;
        uint32_t hizHeight = 0;
        uint32_t mips = 0;
        bool valid = false;
    };

} // namespace vpbr
