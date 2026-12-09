#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <cstdint>

namespace vpbr {

    struct Sampling {
        VkFilter min = VK_FILTER_LINEAR;
        VkFilter mag = VK_FILTER_LINEAR;
        VkSamplerMipmapMode mip = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        VkSamplerAddressMode u = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        VkSamplerAddressMode v = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        VkSamplerAddressMode w = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        bool mipmaps = true;
        float maxAnisotropy = 1.0f;
    };

    class Image {
    public:
        Image() = default;
        ~Image() { destroy(owner, deviceOwner); }
        Image(const Image&) = delete;
        Image& operator=(const Image&) = delete;
        Image(Image&& other) noexcept;
        Image& operator=(Image&& other) noexcept;

        void create(VmaAllocator allocator, uint32_t width, uint32_t height,
                    VkFormat format, VkImageUsageFlags usage,
                    uint32_t mipLevels = 1, uint32_t arrayLayers = 1,
                    VkImageCreateFlags flags = 0);
        void createView(VkDevice device, VkFormat format,
                        VkImageAspectFlags aspect, uint32_t mipLevels = 1,
                        VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D,
                        uint32_t layerCount = 1);
        VkImageView createSubresourceView(VkDevice device, VkFormat format,
                                          VkImageAspectFlags aspect,
                                          VkImageViewType viewType,
                                          uint32_t baseMip, uint32_t levelCount,
                                          uint32_t baseLayer, uint32_t layerCount) const;
        void createSampler(VkDevice device, const Sampling& sampling);
        void destroy(VmaAllocator allocator, VkDevice device) noexcept;

        static void transitionLayout(VkCommandBuffer cmd, VkImage image,
                                     VkImageLayout oldLayout, VkImageLayout newLayout,
                                     uint32_t mipLevels = 1, uint32_t layerCount = 1,
                                     VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                                     uint32_t baseMip = 0, uint32_t baseLayer = 0);

        VkImage       image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView   view = VK_NULL_HANDLE;
        VkSampler     sampler = VK_NULL_HANDLE;
        uint32_t      width = 0;
        uint32_t      height = 0;
        uint32_t      mipLevels = 1;
        uint32_t      arrayLayers = 1;
        VkFormat      format = VK_FORMAT_R8G8B8A8_UNORM;
    private:
        VmaAllocator owner = VK_NULL_HANDLE;
        VkDevice deviceOwner = VK_NULL_HANDLE;
    };

} // namespace vpbr
