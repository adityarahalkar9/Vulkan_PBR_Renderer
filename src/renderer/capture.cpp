#include "renderer/capture.h"
#include "utils/vulkanutils.h"
#include <fstream>

namespace vpbr {
    void recordCapture(VkCommandBuffer cmd, VkImage image, VkExtent2D extent, VkBuffer target) {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.image = image;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, image, barrier.newLayout, target, 1, &copy);
        std::swap(barrier.oldLayout, barrier.newLayout);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = 0;
        VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 1, &host, 0, nullptr, 1, &barrier);
    }

    void saveCapture(const std::filesystem::path& path, VmaAllocator allocator,
                     const Buffer& buffer, VkExtent2D extent, VkFormat format) {
        std::vector<uint8_t> pixels(static_cast<size_t>(buffer.size));
        VK_CHECK(vmaCopyAllocationToMemory(allocator, buffer.allocation, 0, pixels.data(), buffer.size), "Frame readback");
        bool bgra = format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_B8G8R8A8_UNORM;
        size_t dst = 0;
        for(size_t src = 0; src < pixels.size(); src += 4) {
            const auto r = pixels[src + (bgra ? 2 : 0)], g = pixels[src + 1], b = pixels[src + (bgra ? 0 : 2)];
            pixels[dst++] = r; pixels[dst++] = g; pixels[dst++] = b;
        }
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "P6\n" << extent.width << ' ' << extent.height << "\n255\n";
        out.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(dst));
        out.close();
    }
}
