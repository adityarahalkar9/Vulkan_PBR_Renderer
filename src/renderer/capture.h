#pragma once
#include "memory/buffer.h"
#include <filesystem>

namespace vpbr {
    void recordCapture(VkCommandBuffer cmd, VkImage image, VkExtent2D extent, VkBuffer target);
    void saveCapture(const std::filesystem::path& path, VmaAllocator allocator,
                     const Buffer& buffer, VkExtent2D extent, VkFormat format);
}
