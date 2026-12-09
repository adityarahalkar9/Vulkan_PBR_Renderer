#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "renderer/texture_loader.h"
#include "memory/buffer.h"
#include "utils/logger.h"
#include "utils/scope_exit.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace vpbr {

    namespace {
        void recordTextureUploadAndMips(VkCommandBuffer cmd, VkBuffer stagingBuffer,
                                        VkDeviceSize stagingOffset, Image& image,
                                        uint32_t width, uint32_t height, uint32_t levels) {
            Image::transitionLayout(cmd, image.image,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels);

            VkBufferImageCopy region{};
            region.bufferOffset = stagingOffset;
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {width, height, 1};

            vkCmdCopyBufferToImage(cmd, stagingBuffer, image.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            int w = static_cast<int>(width), h = static_cast<int>(height);
            for(uint32_t level = 1; level < levels; ++level) {
                Image::transitionLayout(cmd, image.image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        1, 1, VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0);

                VkImageBlit blitRegion{};
                blitRegion.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
                blitRegion.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                blitRegion.srcOffsets[1] = {w, h, 1};
                w = std::max(w / 2, 1);
                h = std::max(h / 2, 1);
                blitRegion.dstOffsets[1] = {w, h, 1};
                vkCmdBlitImage(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &blitRegion, VK_FILTER_LINEAR);
            }

            if(levels > 1) {
                Image::transitionLayout(cmd, image.image,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        levels - 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
            }
            Image::transitionLayout(cmd, image.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    1, 1, VK_IMAGE_ASPECT_COLOR_BIT, levels - 1, 0);
        }

        uint32_t mipLevelsFor(VulkanContext& ctx, uint32_t width, uint32_t height,
                              VkFormat format, bool mipmaps) {
            if(!mipmaps) return 1;
            VkFormatProperties properties{};
            vkGetPhysicalDeviceFormatProperties(ctx.physicalDevice, format, &properties);
            constexpr VkFormatFeatureFlags blit = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            return (properties.optimalTilingFeatures & blit) == blit
                ? std::bit_width(std::max(width, height)) : 1;
        }

        bool supportsHostImageCopy(VulkanContext& ctx, VkFormat format) {
            if(!ctx.hostImageCopyEnabled) return false;
            VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
            VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
            fp2.pNext = &fp3;
            vkGetPhysicalDeviceFormatProperties2(ctx.physicalDevice, format, &fp2);
            return (fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT) != 0;
        }
    }

    DecodedTexture TextureLoader::decodeEncoded(std::span<const unsigned char> bytes,
                                                uint32_t maxDim, VkFormat format,
                                                const Sampling& sampling) {
        int w{}, h{}, channels{};
        if(bytes.size() > INT_MAX ||
           !stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels))
            throw std::runtime_error("Invalid encoded texture");
        const auto limit = std::min(maxDim, 8192u);
        if(w <= 0 || h <= 0 || static_cast<unsigned>(w) > limit || static_cast<unsigned>(h) > limit)
            throw std::runtime_error("Texture exceeds device or import dimension limit");
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
            stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, STBI_rgb_alpha),
            stbi_image_free);
        if(!pixels) throw std::runtime_error("Texture decode failed");

        DecodedTexture out;
        out.width = static_cast<uint32_t>(w);
        out.height = static_cast<uint32_t>(h);
        out.format = format;
        out.sampling = sampling;
        const size_t byteCount = size_t(out.width) * out.height * 4;
        out.pixels.assign(pixels.get(), pixels.get() + byteCount);
        return out;
    }

    void TextureLoader::uploadBatch(VulkanContext& ctx,
                                    const std::vector<DecodedTexture>& decoded,
                                    std::vector<Image>& outImages) {
        if(decoded.empty()) return;

        const size_t baseIndex = outImages.size();
        outImages.resize(baseIndex + decoded.size());

        std::vector<uint32_t> mipCounts(decoded.size());
        std::vector<size_t> gpuIndices;
        gpuIndices.reserve(decoded.size());

        for(size_t i = 0; i < decoded.size(); ++i) {
            const auto& tex = decoded[i];
            auto& image = outImages[baseIndex + i];
            mipCounts[i] = mipLevelsFor(ctx, tex.width, tex.height, tex.format, tex.sampling.mipmaps);

            // Vulkan 1.4 Host Image Copy fast path for single-mip textures (zero staging buffer, zero GPU submit)
            if(mipCounts[i] == 1 && supportsHostImageCopy(ctx, tex.format)) {
                image.create(ctx.allocator, tex.width, tex.height, tex.format,
                             VK_IMAGE_USAGE_HOST_TRANSFER_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
                image.createView(ctx.device, tex.format, VK_IMAGE_ASPECT_COLOR_BIT, 1);
                Sampling configured = tex.sampling;
                configured.maxAnisotropy = ctx.maxAnisotropy;
                image.createSampler(ctx.device, configured);

                VkHostImageLayoutTransitionInfo transition{VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO};
                transition.image = image.image;
                transition.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                transition.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                transition.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VK_CHECK(vkTransitionImageLayout(ctx.device, 1, &transition), "Host image layout transition");

                VkMemoryToImageCopy region{VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY};
                region.pHostPointer = tex.pixels.data();
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {tex.width, tex.height, 1};

                VkCopyMemoryToImageInfo copyInfo{VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO};
                copyInfo.dstImage = image.image;
                copyInfo.dstImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                copyInfo.regionCount = 1;
                copyInfo.pRegions = &region;
                VK_CHECK(vkCopyMemoryToImage(ctx.device, &copyInfo), "Host memory-to-image copy");
                continue;
            }

            image.create(ctx.allocator, tex.width, tex.height, tex.format,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT, mipCounts[i]);
            image.createView(ctx.device, tex.format, VK_IMAGE_ASPECT_COLOR_BIT, mipCounts[i]);
            Sampling configured = tex.sampling;
            configured.maxAnisotropy = ctx.maxAnisotropy;
            image.createSampler(ctx.device, configured);
            gpuIndices.push_back(i);
        }

        if(gpuIndices.empty()) return;

        VkDeviceSize totalBytes = 0;
        std::vector<VkDeviceSize> offsets;
        offsets.reserve(gpuIndices.size());
        for(size_t idx : gpuIndices) {
            totalBytes = (totalBytes + 3) & ~VkDeviceSize(3);
            offsets.push_back(totalBytes);
            totalBytes += VkDeviceSize(decoded[idx].width) * decoded[idx].height * 4;
        }

        Buffer staging;
        staging.createHostVisible(ctx.allocator, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto* dst = static_cast<unsigned char*>(staging.mappedData);
        for(size_t k = 0; k < gpuIndices.size(); ++k) {
            const auto& tex = decoded[gpuIndices[k]];
            std::memcpy(dst + offsets[k], tex.pixels.data(), tex.pixels.size());
        }
        vmaFlushAllocation(ctx.allocator, staging.allocation, 0, totalBytes);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        for(size_t k = 0; k < gpuIndices.size(); ++k) {
            const size_t idx = gpuIndices[k];
            recordTextureUploadAndMips(cmd, staging.buffer, offsets[k], outImages[baseIndex + idx],
                                       decoded[idx].width, decoded[idx].height, mipCounts[idx]);
        }
        ctx.endSingleTimeCommands(cmd);
    }

    bool TextureLoader::createSolidColor(const glm::vec4& color, Image& image,
                                         VulkanContext& ctx, VkFormat format) {
        DecodedTexture tex;
        tex.width = 1;
        tex.height = 1;
        tex.format = format;
        tex.sampling.mipmaps = false;
        tex.pixels = {
            static_cast<unsigned char>(color.r * 255.0f),
            static_cast<unsigned char>(color.g * 255.0f),
            static_cast<unsigned char>(color.b * 255.0f),
            static_cast<unsigned char>(color.a * 255.0f)
        };
        std::vector<Image> tmp;
        uploadBatch(ctx, {tex}, tmp);
        image = std::move(tmp.front());
        return true;
    }

    void TextureLoader::loadEncoded(std::span<const unsigned char> bytes, Image& image,
                                    VulkanContext& ctx, VkFormat format, const Sampling& sampling) {
        DecodedTexture tex = decodeEncoded(bytes, ctx.deviceProperties.limits.maxImageDimension2D, format, sampling);
        std::vector<Image> tmp;
        uploadBatch(ctx, {std::move(tex)}, tmp);
        image = std::move(tmp.front());
    }

    bool TextureLoader::loadFromFile(const std::string& path, Image& image,
                                     VulkanContext& ctx, VkFormat format) {
        int width{}, height{}, channels{};
        stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
        if(!pixels) {
            LOG_ERROR("Failed to load: %s", path.c_str());
            return false;
        }
        ScopeExit release([&] { stbi_image_free(pixels); });
        DecodedTexture tex;
        tex.width = static_cast<uint32_t>(width);
        tex.height = static_cast<uint32_t>(height);
        tex.format = format;
        tex.pixels.assign(pixels, pixels + size_t(width) * height * 4);
        std::vector<Image> tmp;
        uploadBatch(ctx, {std::move(tex)}, tmp);
        image = std::move(tmp.front());
        return true;
    }

} // namespace vpbr
