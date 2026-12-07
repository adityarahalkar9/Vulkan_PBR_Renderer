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
        bool mipmaps = true;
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
                    uint32_t mipLevels = 1);
        void createView(VkDevice device, VkFormat format,
                        VkImageAspectFlags aspect, uint32_t mipLevels = 1);
        void createSampler(VkDevice device, const Sampling& sampling);
        void destroy(VmaAllocator allocator, VkDevice device) noexcept;

        static void transitionLayout(VkCommandBuffer cmd, VkImage image,
                                     VkImageLayout oldLayout, VkImageLayout newLayout,
                                     uint32_t mipLevels = 1);

        VkImage       image = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkImageView   view = VK_NULL_HANDLE;
        VkSampler     sampler = VK_NULL_HANDLE;
        uint32_t      width = 0;
        uint32_t      height = 0;
        uint32_t      mipLevels = 1;
        VkFormat      format = VK_FORMAT_R8G8B8A8_UNORM;
    private:
        VmaAllocator owner = VK_NULL_HANDLE;
        VkDevice deviceOwner = VK_NULL_HANDLE;
    };

} // namespace vpbr
