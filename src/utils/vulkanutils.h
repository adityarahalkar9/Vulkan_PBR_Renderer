#pragma once

#include "utils/utf8_path.h"
#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include <fstream>
#include <filesystem>
#include <SDL3/SDL_filesystem.h>
#include <stdexcept>
#include <cstdint>
#include <cstring>

namespace vpbr {

#define VK_CHECK(result, msg) \
    do { \
        VkResult _res = (result); \
        if (_res != VK_SUCCESS) { \
            throw std::runtime_error( \
                std::string(#result) + " " + msg + " (VkResult: " + \
                std::to_string(static_cast<int>(_res)) + ")"); \
        } \
    } while (0)

    inline std::vector<uint32_t> readShaderFile(const std::string& filename) {
        const char* directory = SDL_GetBasePath();
        if(!directory) throw std::runtime_error("Cannot locate executable directory");
        const auto path = utf8Path(directory) / filename;
        std::ifstream file(path, std::ios::ate | std::ios::binary);
        const auto bytes = file.tellg();
        if(bytes < 20 || bytes > 16 * 1024 * 1024 || bytes % 4 != 0)
            throw std::runtime_error("Missing or invalid shader: " + path.string());
        std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
        file.seekg(0);
        if(!file.read(reinterpret_cast<char*>(words.data()), bytes) || words[0] != 0x07230203)
            throw std::runtime_error("Invalid SPIR-V: " + path.string());
        return words;
    }

    inline VkShaderModule createShaderModule(VkDevice device,
                                             const std::vector<uint32_t>& code)
    {
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = code.size() * sizeof(uint32_t);
        ci.pCode = code.data();

        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(device, &ci, nullptr, &module), "");
        return module;
    }

    inline VkFormat findSupportedFormat(
        VkPhysicalDevice physicalDevice,
        const std::vector<VkFormat>& candidates,
        VkImageTiling tiling,
        VkFormatFeatureFlags features)
    {
        for(VkFormat fmt : candidates) {
            VkFormatProperties props;
            vkGetPhysicalDeviceFormatProperties(physicalDevice, fmt, &props);

            if(tiling == VK_IMAGE_TILING_LINEAR &&
               (props.linearTilingFeatures & features) == features) {
                return fmt;
            }
            if(tiling == VK_IMAGE_TILING_OPTIMAL &&
               (props.optimalTilingFeatures & features) == features) {
                return fmt;
            }
        }
        throw std::runtime_error("Failed to find supported format");
    }

    inline VkFormat findDepthFormat(VkPhysicalDevice physicalDevice, VkFormatFeatureFlags extra = 0) {
        return findSupportedFormat(
            physicalDevice,
            {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM, VK_FORMAT_D24_UNORM_S8_UINT},
            VK_IMAGE_TILING_OPTIMAL,
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | extra);
    }

} // namespace vpbr
