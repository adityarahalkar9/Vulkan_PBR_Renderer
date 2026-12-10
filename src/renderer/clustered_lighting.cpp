#include "renderer/clustered_lighting.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vpbr {

    void ClusteredLighting::init(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        cleanup(ctx);

        // Compute descriptor set layout:
        // 0: ClusterUBO (uniform)
        // 1: ClusterAABB[] (storage)
        // 2: ClusterLight[] (storage)
        // 3: LightGrid uvec2[] (storage)
        // 4: LightIndices uint[] (storage)
        // 5: AtomicCounter uint (storage)
        std::array<VkDescriptorSetLayoutBinding, 6> compBindings{};
        compBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for(uint32_t i = 1; i < 6; ++i) {
            compBindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo compSetInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        compSetInfo.bindingCount = static_cast<uint32_t>(compBindings.size());
        compSetInfo.pBindings = compBindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &compSetInfo, nullptr, &computeLayout),
                 "Cluster compute set layout");

        // Shading descriptor set layout (Set 3 in deferred lighting pass):
        // 0: ClusterUBO (uniform)
        // 1: ClusterLight[] (storage)
        // 2: LightGrid uvec2[] (storage)
        // 3: LightIndices uint[] (storage)
        std::array<VkDescriptorSetLayoutBinding, 4> shadeBindings{};
        shadeBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        for(uint32_t i = 1; i < 4; ++i) {
            shadeBindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo shadeSetInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        shadeSetInfo.bindingCount = static_cast<uint32_t>(shadeBindings.size());
        shadeSetInfo.pBindings = shadeBindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &shadeSetInfo, nullptr, &shadingLayout),
                 "Cluster shading set layout");

        VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &computeLayout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plInfo, nullptr, &computePipelineLayout),
                 "Cluster compute pipeline layout");

        auto makeCompute = [&](const char* filename) -> VkPipeline {
            const auto code = readShaderFile((shaderDir / filename).string());
            VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mod.codeSize = code.size() * sizeof(uint32_t);
            mod.pCode = code.data();

            VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pi.layout = computePipelineLayout;
            pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pi.stage.pNext = &mod;
            pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pi.stage.pName = "main";

            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe),
                     "Cluster compute pipeline");
            return pipe;
        };

        buildPipeline = makeCompute("cluster_build.comp.spv");
        cullPipeline = makeCompute("cluster_cull.comp.spv");

        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT * 2};
        poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_FRAMES_IN_FLIGHT * 8};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT * 2;
        poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &descPool), "Cluster descriptor pool");

        const VkDeviceSize lightBytes = MAX_CLUSTER_LIGHTS * sizeof(ClusterLight);
        const VkDeviceSize aabbBytes = CLUSTER_COUNT * sizeof(ClusterAABB);
        const VkDeviceSize gridBytes = CLUSTER_COUNT * sizeof(uint32_t) * 2;
        const VkDeviceSize indexBytes = CLUSTER_COUNT * MAX_LIGHTS_PER_CLUSTER * sizeof(uint32_t);

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            auto& f = frames[i];
            f.ubo.createHostVisible(ctx.allocator, sizeof(ClusterUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            f.lights.createHostVisible(ctx.allocator, lightBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            f.aabbs.create(ctx.allocator, aabbBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
            f.lightGrid.create(ctx.allocator, gridBytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VMA_MEMORY_USAGE_GPU_ONLY);
            f.lightIndices.create(ctx.allocator, indexBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
            f.atomicCounter.create(ctx.allocator, sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VMA_MEMORY_USAGE_GPU_ONLY);

            ClusterUBO initUbo{};
            f.ubo.upload(ctx.allocator, &initUbo, sizeof(initUbo));

            VkDescriptorSetAllocateInfo allocC{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocC.descriptorPool = descPool;
            allocC.descriptorSetCount = 1;
            allocC.pSetLayouts = &computeLayout;
            VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocC, &f.computeSet), "Cluster compute set");

            VkDescriptorSetAllocateInfo allocS{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocS.descriptorPool = descPool;
            allocS.descriptorSetCount = 1;
            allocS.pSetLayouts = &shadingLayout;
            VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocS, &f.shadingSet), "Cluster shading set");

            VkDescriptorBufferInfo bUbo{f.ubo.buffer, 0, sizeof(ClusterUBO)};
            VkDescriptorBufferInfo bAabb{f.aabbs.buffer, 0, aabbBytes};
            VkDescriptorBufferInfo bLights{f.lights.buffer, 0, lightBytes};
            VkDescriptorBufferInfo bGrid{f.lightGrid.buffer, 0, gridBytes};
            VkDescriptorBufferInfo bIndices{f.lightIndices.buffer, 0, indexBytes};
            VkDescriptorBufferInfo bCounter{f.atomicCounter.buffer, 0, sizeof(uint32_t)};

            std::array<VkWriteDescriptorSet, 10> writes{};
            auto setBuf = [&](uint32_t wIdx, VkDescriptorSet set, uint32_t binding,
                              VkDescriptorType type, const VkDescriptorBufferInfo* info) {
                writes[wIdx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[wIdx].dstSet = set;
                writes[wIdx].dstBinding = binding;
                writes[wIdx].descriptorCount = 1;
                writes[wIdx].descriptorType = type;
                writes[wIdx].pBufferInfo = info;
            };

            setBuf(0, f.computeSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bUbo);
            setBuf(1, f.computeSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bAabb);
            setBuf(2, f.computeSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bLights);
            setBuf(3, f.computeSet, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bGrid);
            setBuf(4, f.computeSet, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bIndices);
            setBuf(5, f.computeSet, 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bCounter);

            setBuf(6, f.shadingSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bUbo);
            setBuf(7, f.shadingSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bLights);
            setBuf(8, f.shadingSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bGrid);
            setBuf(9, f.shadingSet, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bIndices);

            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void ClusteredLighting::cleanup(VulkanContext& ctx) {
        for(auto& f : frames) {
            f.ubo.destroy(ctx.allocator);
            f.lights.destroy(ctx.allocator);
            f.aabbs.destroy(ctx.allocator);
            f.lightGrid.destroy(ctx.allocator);
            f.lightIndices.destroy(ctx.allocator);
            f.atomicCounter.destroy(ctx.allocator);
            f.computeSet = VK_NULL_HANDLE;
            f.shadingSet = VK_NULL_HANDLE;
        }
        if(buildPipeline) { vkDestroyPipeline(ctx.device, buildPipeline, nullptr); buildPipeline = VK_NULL_HANDLE; }
        if(cullPipeline) { vkDestroyPipeline(ctx.device, cullPipeline, nullptr); cullPipeline = VK_NULL_HANDLE; }
        if(computePipelineLayout) { vkDestroyPipelineLayout(ctx.device, computePipelineLayout, nullptr); computePipelineLayout = VK_NULL_HANDLE; }
        if(computeLayout) { vkDestroyDescriptorSetLayout(ctx.device, computeLayout, nullptr); computeLayout = VK_NULL_HANDLE; }
        if(shadingLayout) { vkDestroyDescriptorSetLayout(ctx.device, shadingLayout, nullptr); shadingLayout = VK_NULL_HANDLE; }
        if(descPool) { vkDestroyDescriptorPool(ctx.device, descPool, nullptr); descPool = VK_NULL_HANDLE; }
    }

    void ClusteredLighting::updateLights(VulkanContext& ctx, uint32_t frameIdx,
                                         const Scene& scene, uint32_t dynamicStressLights, float timeSec)
    {
        std::vector<ClusterLight> list;
        list.reserve(MAX_CLUSTER_LIGHTS);

        // 1. Pack scene point lights (directional lights are evaluated globally with CSM)
        for(const auto& l : scene.lights) {
            if(l.position.w != 0.0f && list.size() < MAX_CLUSTER_LIGHTS) {
                ClusterLight cl{};
                const float intensity = std::max(0.01f, l.color.a);
                // Conservative physical falloff radius where attenuation drops below ~1%
                const float radius = std::clamp(std::sqrt(intensity * 100.0f), 4.0f, 60.0f);
                cl.positionRadius = glm::vec4(glm::vec3(l.position), radius);
                cl.colorIntensity = l.color;
                list.push_back(cl);
            }
        }

        // 2. Optional dynamic orbiting point lights for clustered shading stress testing
        const uint32_t extra = std::min(dynamicStressLights,
                                        static_cast<uint32_t>(MAX_CLUSTER_LIGHTS - list.size()));
        for(uint32_t i = 0; i < extra; ++i) {
            const float fi = static_cast<float>(i);
            const float angle = timeSec * (0.45f + 0.02f * std::fmod(fi, 7.0f)) + fi * 2.3999632f;
            const float ring = 1.6f + 4.5f * std::fmod(fi * 0.6180339f, 1.0f);
            const float height = 0.6f + 2.6f * (0.5f + 0.5f * std::sin(timeSec * 0.8f + fi * 1.13f));

            // Golden-ratio hue distribution in linear RGB
            const float hue = std::fmod(fi * 0.6180339f, 1.0f) * 6.0f;
            const float x = 1.0f - std::abs(std::fmod(hue, 2.0f) - 1.0f);
            glm::vec3 col(1.0f);
            if(hue < 1.0f) col = {1.0f, x, 0.1f};
            else if(hue < 2.0f) col = {x, 1.0f, 0.1f};
            else if(hue < 3.0f) col = {0.1f, 1.0f, x};
            else if(hue < 4.0f) col = {0.1f, x, 1.0f};
            else if(hue < 5.0f) col = {x, 0.1f, 1.0f};
            else col = {1.0f, 0.1f, x};

            ClusterLight cl{};
            cl.positionRadius = glm::vec4(std::cos(angle) * ring, height, std::sin(angle) * ring, 3.2f);
            cl.colorIntensity = glm::vec4(col, 2.8f);
            list.push_back(cl);
        }

        currentLightCount = static_cast<uint32_t>(list.size());
        if(!list.empty()) {
            frames[frameIdx].lights.upload(ctx.allocator, list.data(), list.size() * sizeof(ClusterLight));
        }
    }

    void ClusteredLighting::recordBuildAndCull(VkCommandBuffer cmd, uint32_t frameIdx,
                                               const glm::mat4& view, const glm::mat4& invProj,
                                               VkExtent2D extent, float nearPlane, float farPlane,
                                               bool showHeatmap)
    {
        auto& f = frames[frameIdx];

        ClusterUBO ubo{};
        ubo.invProj = invProj;
        ubo.view = view;
        ubo.gridDims = {CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, CLUSTER_COUNT};
        ubo.screenAndPlanes = {
            static_cast<float>(std::max(1u, extent.width)),
            static_cast<float>(std::max(1u, extent.height)),
            std::max(0.01f, nearPlane),
            std::max(nearPlane + 1.0f, farPlane)
        };
        ubo.lightCount = currentLightCount;
        ubo.showHeatmap = showHeatmap ? 1u : 0u;
        ubo.maxLightsPerCluster = MAX_LIGHTS_PER_CLUSTER;
        // Upload directly via vkCmdUpdateBuffer for race-free per-frame synchronization
        vkCmdUpdateBuffer(cmd, f.ubo.buffer, 0, sizeof(ClusterUBO), &ubo);

        // Zero atomic light-list counter
        vkCmdFillBuffer(cmd, f.atomicCounter.buffer, 0, sizeof(uint32_t), 0u);

        VkMemoryBarrier2 prep{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        prep.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        prep.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        prep.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        prep.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo prepDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        prepDep.memoryBarrierCount = 1;
        prepDep.pMemoryBarriers = &prep;
        vkCmdPipelineBarrier2(cmd, &prepDep);

        // Pass 1: Build view-space cluster AABBs (16 x 9 x 24)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, buildPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout,
                                0, 1, &f.computeSet, 0, nullptr);
        vkCmdDispatch(cmd, CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z);

        // Barrier: AABB write -> Cull read
        VkMemoryBarrier2 mid{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mid.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mid.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mid.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mid.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo midDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        midDep.memoryBarrierCount = 1;
        midDep.pMemoryBarriers = &mid;
        vkCmdPipelineBarrier2(cmd, &midDep);

        // Pass 2: Cull point lights into clusters (64 threads/group)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipeline);
        vkCmdDispatch(cmd, (CLUSTER_COUNT + 63u) / 64u, 1u, 1u);
    }

} // namespace vpbr
