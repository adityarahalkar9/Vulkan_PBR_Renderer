#pragma once

#include <string>
#include <span>
#include <vector>
#include <cstdint>

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>

#include "memory/image.h"
#include "renderer/vulkancontext.h"

namespace vpbr {

    struct DecodedTexture {
        std::vector<unsigned char> pixels;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        Sampling sampling{};
    };

    class TextureLoader {
    public:
        static DecodedTexture decodeEncoded(std::span<const unsigned char> bytes,
                                            uint32_t maxDim, VkFormat format,
                                            const Sampling& sampling);

        static void uploadBatch(VulkanContext& ctx,
                                const std::vector<DecodedTexture>& decoded,
                                std::vector<Image>& outImages);

        static bool createSolidColor(const glm::vec4& color, Image& image,
                                     VulkanContext& ctx,
                                     VkFormat format = VK_FORMAT_R8G8B8A8_SRGB);

        static void loadEncoded(std::span<const unsigned char> bytes, Image& image,
                                VulkanContext& ctx, VkFormat format, const Sampling& sampling);
        static bool loadFromFile(const std::string& path, Image& image,
                                 VulkanContext& ctx,
                                 VkFormat format = VK_FORMAT_R8G8B8A8_SRGB);
    };

} // namespace vpbr
