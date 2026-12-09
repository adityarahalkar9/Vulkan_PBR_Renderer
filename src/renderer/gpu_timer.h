#pragma once

#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>

#include "common/types.h"
#include "renderer/vulkancontext.h"

namespace vpbr {

    struct GpuTimer {
        void create(VulkanContext& ctx);
        void collect(VkDevice device, uint32_t slot);
        void start(VkCommandBuffer cmd, uint32_t slot);
        void endShadow(VkCommandBuffer cmd, uint32_t slot);
        void finish(VkCommandBuffer cmd, uint32_t slot);
        void destroy(VkDevice device);

        double shadowMs = 0.0;
        double mainMs = 0.0;
        bool hasResult = false;

    private:
        VkQueryPool pool = VK_NULL_HANDLE;
        uint64_t mask = 0;
        double millisecondsPerTick = 0.0;
        std::array<bool, MAX_FRAMES_IN_FLIGHT> recorded{};
    };

} // namespace vpbr
