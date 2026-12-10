#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include "renderer/vulkancontext.h"

namespace vpbr {

    class BindlessHeap {
    public:
        void init(VulkanContext& ctx);
        void cleanup(VkDevice device);

        void reset();
        uint32_t registerTexture(VkDevice device, VkImageView view, VkSampler sampler);

        VkDescriptorSetLayout layout() const { return setLayout; }
        VkDescriptorSet descriptorSet() const { return set; }
        uint32_t textureCount() const { return nextSlot; }
        uint32_t capacity() const { return maxSlots; }

    private:
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint32_t maxSlots = 0;
        uint32_t nextSlot = 0;
    };

} // namespace vpbr
