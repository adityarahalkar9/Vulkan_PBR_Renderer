#include "renderer/gpu_timer.h"
#include "utils/vulkanutils.h"

#include <vector>

namespace vpbr {

    void GpuTimer::create(VulkanContext& ctx) {
        uint32_t count{};
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &count, families.data());
        const unsigned bits = families.at(ctx.graphicsQueueFamily).timestampValidBits;
        if(!bits) return;
        mask = (bits == 64) ? UINT64_MAX : ((1ULL << bits) - 1ULL);
        millisecondsPerTick = ctx.deviceProperties.limits.timestampPeriod * 1e-6;

        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = QUERIES_PER_SLOT * MAX_FRAMES_IN_FLIGHT;
        VK_CHECK(vkCreateQueryPool(ctx.device, &info, nullptr, &pool), "GPU timestamps");
    }

    void GpuTimer::collect(VkDevice device, uint32_t slot) {
        auto& s = slots[slot];
        if(!pool || !s.recorded || s.names.empty()) return;

        const uint32_t queryCount = static_cast<uint32_t>(s.names.size()) * 2;
        std::vector<uint64_t> ticks(queryCount, 0);
        auto status = vkGetQueryPoolResults(device, pool,
                                            slot * QUERIES_PER_SLOT, queryCount,
                                            ticks.size() * sizeof(uint64_t), ticks.data(),
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if(status == VK_NOT_READY) return;
        VK_CHECK(status, "GPU timestamp read");

        lastPasses.clear();
        lastPasses.reserve(s.names.size());
        lastTotalMs = 0.0;
        shadowMs = 0.0;
        mainMs = 0.0;

        for(size_t i = 0; i < s.names.size(); ++i) {
            const double ms = ((ticks[i * 2 + 1] - ticks[i * 2]) & mask) * millisecondsPerTick;
            lastPasses.push_back({s.names[i], ms});
            lastTotalMs += ms;
            if(s.names[i] == "Shadow") shadowMs = ms;
            else if(s.names[i] == "MainHDR") mainMs = ms;
        }
        hasResult = true;
    }

    void GpuTimer::beginFrame(VkCommandBuffer cmd, uint32_t slot) {
        slots[slot].names.clear();
        slots[slot].recorded = false;
        if(!pool) return;
        vkCmdResetQueryPool(cmd, pool, slot * QUERIES_PER_SLOT, QUERIES_PER_SLOT);
    }

    uint32_t GpuTimer::beginPass(VkCommandBuffer cmd, uint32_t slot, std::string_view name) {
        auto& s = slots[slot];
        if(!pool || s.names.size() >= MAX_PASSES) return UINT32_MAX;
        const uint32_t idx = static_cast<uint32_t>(s.names.size());
        s.names.emplace_back(name);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, pool,
                             slot * QUERIES_PER_SLOT + idx * 2);
        return idx;
    }

    void GpuTimer::endPass(VkCommandBuffer cmd, uint32_t slot, uint32_t passIdx) {
        if(!pool || passIdx == UINT32_MAX) return;
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, pool,
                             slot * QUERIES_PER_SLOT + passIdx * 2 + 1);
    }

    void GpuTimer::finishFrame(uint32_t slot) {
        if(!pool) return;
        slots[slot].recorded = true;
    }

    void GpuTimer::destroy(VkDevice device) {
        if(pool) vkDestroyQueryPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
    }

} // namespace vpbr
