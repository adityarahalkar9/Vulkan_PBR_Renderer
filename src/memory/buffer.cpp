#include "memory/buffer.h"
#include "utils/vulkanutils.h"
#include <cstring>
#include <utility>

namespace vpbr {
    Buffer::Buffer(Buffer&& other) noexcept { *this = std::move(other); }

    Buffer& Buffer::operator=(Buffer&& other) noexcept {
        if(this != &other) {
            destroy(owner);
            buffer = std::exchange(other.buffer, {});
            allocation = std::exchange(other.allocation, {});
            size = std::exchange(other.size, 0);
            mappedData = std::exchange(other.mappedData, nullptr);
            owner = std::exchange(other.owner, {});
        }
        return *this;
    }

    void Buffer::create(VmaAllocator allocator, VkDeviceSize size,
                        VkBufferUsageFlags usage, VmaMemoryUsage memUsage) {
        if(buffer || !size) throw std::logic_error("Buffer requires an empty destination and nonzero size");
        owner = allocator;
        this->size = size;
        mappedData = nullptr;

        VkBufferCreateInfo bufInfo{};
        bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufInfo.size = size;
        bufInfo.usage = usage;
        bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = memUsage;

        VK_CHECK(vmaCreateBuffer(allocator, &bufInfo, &allocInfo, &buffer, &allocation, nullptr), "Failed to create buffer");
    }

    void Buffer::createHostVisible(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage) {
        if(buffer || !size) throw std::logic_error("Buffer requires an empty destination and nonzero size");
        owner = allocator;
        this->size = size;

        VkBufferCreateInfo bufInfo{};
        bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufInfo.size = size;
        bufInfo.usage = usage;
        bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo info{};
        VK_CHECK(vmaCreateBuffer(allocator, &bufInfo, &allocInfo, &buffer, &allocation, &info), "Failed to create host-visible buffer");
        mappedData = info.pMappedData;
    }

    void Buffer::createHostReadback(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage) {
        if(buffer || !size) throw std::logic_error("Buffer requires an empty destination and nonzero size");
        owner = allocator;
        this->size = size;

        VkBufferCreateInfo bufInfo{};
        bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufInfo.size = size;
        bufInfo.usage = usage;
        bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo info{};
        VK_CHECK(vmaCreateBuffer(allocator, &bufInfo, &allocInfo, &buffer, &allocation, &info), "Failed to create readback buffer");
        mappedData = info.pMappedData;
    }

    void Buffer::destroy(VmaAllocator allocator) noexcept {
        if(buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, buffer, allocation);
            buffer = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
            size = 0;
            mappedData = nullptr;
            owner = VK_NULL_HANDLE;
        }
    }

    void Buffer::upload(VmaAllocator allocator, const void* data, VkDeviceSize uploadSize) {
        if(!data || uploadSize == 0 || uploadSize > size)
            throw std::invalid_argument("Invalid upload range");
        if(mappedData) {
            std::memcpy(mappedData, data, static_cast<size_t>(uploadSize));
            VK_CHECK(vmaFlushAllocation(allocator, allocation, 0, uploadSize), "Buffer flush failed");
            return;
        }
        VK_CHECK(vmaCopyMemoryToAllocation(allocator, data, allocation, 0, uploadSize),
                 "Buffer upload failed");
    }

    void* Buffer::map(VmaAllocator allocator) {
        if(mappedData) return mappedData;
        void* mapped = nullptr;
        VK_CHECK(vmaMapMemory(allocator, allocation, &mapped), "Failed to map memory");
        return mapped;
    }

    void Buffer::unmap(VmaAllocator allocator) {
        if(mappedData) return;
        vmaUnmapMemory(allocator, allocation);
    }

    VkDeviceAddress Buffer::deviceAddress(VkDevice device) const {
        if(buffer == VK_NULL_HANDLE) return 0;
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = buffer;
        return vkGetBufferDeviceAddress(device, &info);
    }

}
