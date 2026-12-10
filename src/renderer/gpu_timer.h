#pragma once

#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.h"
#include "renderer/vulkancontext.h"

namespace vpbr {

    struct PassTiming {
        std::string name;
        double ms = 0.0;
    };

    struct GpuTimer {
        static constexpr uint32_t MAX_PASSES = 16;
        static constexpr uint32_t QUERIES_PER_SLOT = MAX_PASSES * 2;

        void create(VulkanContext& ctx);
        void collect(VkDevice device, uint32_t slot);
        void beginFrame(VkCommandBuffer cmd, uint32_t slot);
        uint32_t beginPass(VkCommandBuffer cmd, uint32_t slot, std::string_view name);
        void endPass(VkCommandBuffer cmd, uint32_t slot, uint32_t passIdx);
        void finishFrame(uint32_t slot);
        void destroy(VkDevice device);

        const std::vector<PassTiming>& passes() const { return lastPasses; }
        double totalMs() const { return lastTotalMs; }

        double shadowMs = 0.0;
        double mainMs = 0.0;
        bool hasResult = false;

    private:
        VkQueryPool pool = VK_NULL_HANDLE;
        uint64_t mask = 0;
        double millisecondsPerTick = 0.0;

        struct SlotState {
            bool recorded = false;
            std::vector<std::string> names;
        };
        std::array<SlotState, MAX_FRAMES_IN_FLIGHT> slots{};
        std::vector<PassTiming> lastPasses;
        double lastTotalMs = 0.0;
    };

} // namespace vpbr
