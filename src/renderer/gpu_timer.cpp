#include "renderer/gpu_timer.h"
#include "utils/vulkanutils.h"

namespace vpbr {
    void GpuTimer::create(VulkanContext& ctx) {
        uint32_t count{};
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &count, families.data());
        const unsigned bits = families.at(ctx.graphicsQueueFamily).timestampValidBits;
        if(!bits) return;
        mask = UINT64_MAX >> (64 - bits);
        millisecondsPerTick = ctx.deviceProperties.limits.timestampPeriod * 1e-6;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 3 * MAX_FRAMES_IN_FLIGHT;
        VK_CHECK(vkCreateQueryPool(ctx.device, &info, nullptr, &pool), "GPU timestamps");
    }

    void GpuTimer::collect(VkDevice device, uint32_t slot) {
        if(!pool || !recorded[slot]) return;
        std::array<uint64_t, 3> ticks{};
        auto status = vkGetQueryPoolResults(device, pool, slot * 3, 3, sizeof(ticks), ticks.data(),
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if(status == VK_NOT_READY) return;
        VK_CHECK(status, "GPU timestamp read");
        shadowMs = ((ticks[1] - ticks[0]) & mask) * millisecondsPerTick;
        mainMs = ((ticks[2] - ticks[1]) & mask) * millisecondsPerTick;
        hasResult = true;
    }

    void GpuTimer::start(VkCommandBuffer cmd, uint32_t slot) {
        if(!pool) return;
        vkCmdResetQueryPool(cmd, pool, slot * 3, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, slot * 3);
    }
    void GpuTimer::endShadow(VkCommandBuffer cmd, uint32_t slot) {
        if(pool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, slot * 3 + 1);
    }
    void GpuTimer::finish(VkCommandBuffer cmd, uint32_t slot) {
        if(!pool) return;
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, slot * 3 + 2);
        recorded[slot] = true;
    }
    void GpuTimer::destroy(VkDevice device) {
        if(pool) vkDestroyQueryPool(device, pool, nullptr);
        pool = VK_NULL_HANDLE;
    }
}
