#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "renderer/texture_loader.h"
#include "memory/buffer.h"
#include "utils/logger.h"

#include <algorithm>
#include <bit>
#include <climits>
#include <memory>
#include <stdexcept>
#include "utils/scope_exit.h"

namespace vpbr {

    static void uploadPixels(VulkanContext& ctx, Image& image,
                             const unsigned char* pixels,
                             uint32_t width, uint32_t height, VkFormat format, const Sampling& sampling = {})
    {
        const VkDeviceSize imageSize = VkDeviceSize(width) * height * 4;
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(ctx.physicalDevice, format, &properties);
        constexpr VkFormatFeatureFlags blit = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        const uint32_t levels = sampling.mipmaps && (properties.optimalTilingFeatures & blit) == blit
            ? std::bit_width(std::max(width, height)) : 1;

        Buffer staging;
        staging.create(ctx.allocator, imageSize,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VMA_MEMORY_USAGE_CPU_ONLY);
        staging.upload(ctx.allocator, pixels, imageSize);

        image.create(ctx.allocator, width, height, format,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT, levels);
        image.createView(ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, levels);
        image.createSampler(ctx.device, sampling);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();

        Image::transitionLayout(cmd, image.image,
                                VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {width, height, 1};

        vkCmdCopyBufferToImage(cmd, staging.buffer, image.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.image = image.image;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        int w = static_cast<int>(width), h = static_cast<int>(height);
        for(uint32_t level = 1; level < levels; ++level) {
            barrier.subresourceRange.baseMipLevel = level - 1;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            VkImageBlit region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
            region.srcOffsets[1] = {w, h, 1};
            w = std::max(w / 2, 1);
            h = std::max(h / 2, 1);
            region.dstOffsets[1] = {w, h, 1};
            vkCmdBlitImage(cmd, image.image, barrier.newLayout, image.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);
        }
        auto finish = [&](uint32_t first, uint32_t count, VkImageLayout oldLayout) {
            barrier.subresourceRange.baseMipLevel = first;
            barrier.subresourceRange.levelCount = count;
            barrier.oldLayout = oldLayout;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);
            };
        if(levels > 1) finish(0, levels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        finish(levels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        ctx.endSingleTimeCommands(cmd);
    }

    bool TextureLoader::createSolidColor(const glm::vec4& color, Image& image,
                                         VulkanContext& ctx, VkFormat format)
    {
        unsigned char pixel[4];
        pixel[0] = static_cast<unsigned char>(color.r * 255.0f);
        pixel[1] = static_cast<unsigned char>(color.g * 255.0f);
        pixel[2] = static_cast<unsigned char>(color.b * 255.0f);
        pixel[3] = static_cast<unsigned char>(color.a * 255.0f);

        uploadPixels(ctx, image, pixel, 1, 1, format);
        return true;
    }

    void TextureLoader::loadEncoded(std::span<const unsigned char> bytes, Image& image,
                                    VulkanContext& ctx, VkFormat format, const Sampling& sampling) {
        int w{}, h{}, channels{};
        if(bytes.size() > INT_MAX || !stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels))
            throw std::runtime_error("Invalid encoded texture");
        const auto limit = std::min(ctx.deviceProperties.limits.maxImageDimension2D, 8192u);
        if(w <= 0 || h <= 0 || static_cast<unsigned>(w) > limit || static_cast<unsigned>(h) > limit)
            throw std::runtime_error("Texture exceeds device or import dimension limit");
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, STBI_rgb_alpha),
            stbi_image_free);
        if(!pixels) throw std::runtime_error("Texture decode failed");
        uploadPixels(ctx, image, pixels.get(), w, h, format, sampling);
    }

    bool TextureLoader::loadFromFile(const std::string& path, Image& image,
                                     VulkanContext& ctx, VkFormat format)
    {
        int width, height, channels;
        stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
        if(!pixels) {
            LOG_ERROR("Failed to load: %s", path.c_str());
            return false;
        }

        ScopeExit release([&] { stbi_image_free(pixels); });
        uploadPixels(ctx, image, pixels, width, height, format);
        return true;
    }

} // namespace vpbr
