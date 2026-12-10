#pragma once
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

namespace vpbr {
    class Buffer {
    public:
        Buffer() = default;
        ~Buffer() { destroy(owner); }
        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;
        Buffer(Buffer&& other) noexcept;
        Buffer& operator=(Buffer&& other) noexcept;

        void create(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, VmaMemoryUsage memUsage);
        void createHostVisible(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage);
        void createHostReadback(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage);
        void destroy(VmaAllocator allocator) noexcept;
        void upload(VmaAllocator allocator, const void* data, VkDeviceSize size);
        void* map(VmaAllocator allocator);
        void unmap(VmaAllocator allocator);
        VkDeviceAddress deviceAddress(VkDevice device) const;

        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mappedData = nullptr;
    private:
        VmaAllocator owner = VK_NULL_HANDLE;
    };
}
