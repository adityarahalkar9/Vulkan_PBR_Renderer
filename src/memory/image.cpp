#include "memory/image.h"
#include "utils/vulkanutils.h"
#include <utility>

namespace vpbr {
    Image::Image(Image&& other) noexcept { *this = std::move(other); }

    Image& Image::operator=(Image&& other) noexcept {
        if(this != &other) {
            destroy(owner, deviceOwner);
            image = std::exchange(other.image, {});
            allocation = std::exchange(other.allocation, {});
            view = std::exchange(other.view, {});
            sampler = std::exchange(other.sampler, {});
            width = std::exchange(other.width, 0);
            height = std::exchange(other.height, 0);
            mipLevels = std::exchange(other.mipLevels, 1);
            arrayLayers = std::exchange(other.arrayLayers, 1);
            format = other.format;
            owner = std::exchange(other.owner, {});
            deviceOwner = std::exchange(other.deviceOwner, {});
        }
        return *this;
    }

    void Image::create(VmaAllocator allocator, uint32_t w, uint32_t h,
                       VkFormat fmt, VkImageUsageFlags usage, uint32_t mips,
                       uint32_t layers, VkImageCreateFlags flags) {
        if(image || !w || !h || !mips || !layers)
            throw std::logic_error("Invalid image destination or dimensions");
        owner = allocator;
        width = w;
        height = h;
        format = fmt;
        mipLevels = mips;
        arrayLayers = layers;

        VkImageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.flags = flags;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent.width = w;
        info.extent.height = h;
        info.extent.depth = 1;
        info.mipLevels = mips;
        info.arrayLayers = layers;
        info.format = fmt;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        info.usage = usage;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

        VK_CHECK(vmaCreateImage(allocator, &info, &allocInfo, &image, &allocation, nullptr), "Failed to create image");
    }

    void Image::createView(VkDevice device, VkFormat fmt, VkImageAspectFlags aspect,
                           uint32_t mips, VkImageViewType viewType, uint32_t layers) {
        format = fmt;
        mipLevels = mips;

        if(!image || view) throw std::logic_error("Invalid image view destination");
        deviceOwner = device;
        view = createSubresourceView(device, fmt, aspect, viewType, 0, mips, 0, layers);
    }

    VkImageView Image::createSubresourceView(VkDevice device, VkFormat fmt,
                                             VkImageAspectFlags aspect,
                                             VkImageViewType viewType,
                                             uint32_t baseMip, uint32_t levelCount,
                                             uint32_t baseLayer, uint32_t layerCount) const {
        VkImageViewCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        info.image = image;
        info.viewType = viewType;
        info.format = fmt;
        info.subresourceRange.aspectMask = aspect;
        info.subresourceRange.baseMipLevel = baseMip;
        info.subresourceRange.levelCount = levelCount;
        info.subresourceRange.baseArrayLayer = baseLayer;
        info.subresourceRange.layerCount = layerCount;

        VkImageView out = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(device, &info, nullptr, &out), "Failed to create image view");
        return out;
    }

    void Image::createSampler(VkDevice device, const Sampling& sampling) {
        if(!image || sampler) throw std::logic_error("Invalid sampler destination");
        deviceOwner = device;
        VkSamplerCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        info.magFilter = sampling.mag;
        info.minFilter = sampling.min;
        info.addressModeU = sampling.u;
        info.addressModeV = sampling.v;
        info.addressModeW = sampling.w;
        info.anisotropyEnable = sampling.maxAnisotropy > 1.0f ? VK_TRUE : VK_FALSE;
        info.maxAnisotropy = sampling.maxAnisotropy;
        info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        info.unnormalizedCoordinates = VK_FALSE;
        info.compareEnable = VK_FALSE;
        info.compareOp = VK_COMPARE_OP_ALWAYS;
        info.mipmapMode = sampling.mip;
        info.mipLodBias = 0.0f;
        info.minLod = 0.0f;
        info.maxLod = static_cast<float>(mipLevels - 1);

        VK_CHECK(vkCreateSampler(device, &info, nullptr, &sampler),
                 "Failed to create sampler");
    }

    void Image::destroy(VmaAllocator allocator, VkDevice device) noexcept {
        if(sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, sampler, nullptr);
            sampler = VK_NULL_HANDLE;
        }
        if(view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
            view = VK_NULL_HANDLE;
        }
        if(image != VK_NULL_HANDLE) {
            vmaDestroyImage(allocator, image, allocation);
            image = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
        }
        owner = VK_NULL_HANDLE;
        deviceOwner = VK_NULL_HANDLE;
        width = 0;
        height = 0;
        mipLevels = 1;
        arrayLayers = 1;
    }

    void Image::transitionLayout(VkCommandBuffer cmd, VkImage img,
                                 VkImageLayout oldLayout, VkImageLayout newLayout,
                                 uint32_t mips, uint32_t layers,
                                 VkImageAspectFlags aspect,
                                 uint32_t baseMip, uint32_t baseLayer) {
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.oldLayout = oldLayout;
        barrier.newLayout = newLayout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = img;
        barrier.subresourceRange = {aspect, baseMip, mips, baseLayer, layers};

        auto stageAccess = [](VkImageLayout layout, VkPipelineStageFlags2& stage, VkAccessFlags2& access) {
            switch(layout) {
                case VK_IMAGE_LAYOUT_UNDEFINED:
                    stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    access = VK_ACCESS_2_NONE;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
                    stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
                    stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    access = VK_ACCESS_2_TRANSFER_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                    stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
                    stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                    access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
                case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
                    stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_GENERAL:
                    stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
                    stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                    access = VK_ACCESS_2_NONE;
                    break;
                default:
                    stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                    break;
            }
        };

        stageAccess(oldLayout, barrier.srcStageMask, barrier.srcAccessMask);
        stageAccess(newLayout, barrier.dstStageMask, barrier.dstAccessMask);

        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace vpbr
