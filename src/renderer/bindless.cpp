#include "renderer/bindless.h"
#include "utils/vulkanutils.h"
#include "utils/logger.h"

#include <stdexcept>

namespace vpbr {

    void BindlessHeap::init(VulkanContext& ctx) {
        maxSlots = ctx.maxBindlessTextures > 0 ? ctx.maxBindlessTextures : 1024;
        nextSlot = 0;

        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = maxSlots;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        const VkDescriptorBindingFlags bindingFlags =
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

        VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        flagsInfo.bindingCount = 1;
        flagsInfo.pBindingFlags = &bindingFlags;

        VkDescriptorSetLayoutCreateInfo layoutInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.pNext = &flagsInfo;
        layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &binding;

        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr, &setLayout),
                 "Failed to create bindless descriptor set layout");

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        poolSize.descriptorCount = maxSlots;

        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;

        VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &pool),
                 "Failed to create bindless descriptor pool");

        VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocInfo.descriptorPool = pool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &setLayout;

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocInfo, &set),
                 "Failed to allocate bindless descriptor set");

        LOG_INFO("Bindless texture heap initialized (%u slots).", maxSlots);
    }

    void BindlessHeap::cleanup(VkDevice device) {
        if(pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, pool, nullptr);
            pool = VK_NULL_HANDLE;
            set = VK_NULL_HANDLE;
        }
        if(setLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
            setLayout = VK_NULL_HANDLE;
        }
        maxSlots = 0;
        nextSlot = 0;
    }

    void BindlessHeap::reset() {
        nextSlot = 0;
    }

    uint32_t BindlessHeap::registerTexture(VkDevice device, VkImageView view, VkSampler sampler) {
        if(nextSlot >= maxSlots)
            throw std::runtime_error("BindlessHeap capacity exceeded");

        const uint32_t slot = nextSlot++;

        VkDescriptorImageInfo imgInfo{};
        imgInfo.sampler = sampler;
        imgInfo.imageView = view;
        imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.dstBinding = 0;
        write.dstArrayElement = slot;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &imgInfo;

        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        return slot;
    }

} // namespace vpbr
