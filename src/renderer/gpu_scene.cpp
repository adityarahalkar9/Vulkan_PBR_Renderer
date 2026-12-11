#include "renderer/gpu_scene.h"
#include "utils/vulkanutils.h"
#include "utils/logger.h"

#include <cstring>

namespace vpbr {

    void GpuScene::init(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        createSceneResources(ctx);
        createCullPipeline(ctx, shaderDir);
    }

    void GpuScene::cleanup(VulkanContext& ctx) {
        destroySceneBuffers(ctx);
        if(cullPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx.device, cullPipeline, nullptr);
            cullPipeline = VK_NULL_HANDLE;
        }
        if(cullPipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx.device, cullPipelineLayout, nullptr);
            cullPipelineLayout = VK_NULL_HANDLE;
        }
        if(cullSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, cullSetLayout, nullptr);
            cullSetLayout = VK_NULL_HANDLE;
        }
        if(graphicsPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(ctx.device, graphicsPool, nullptr);
            graphicsPool = VK_NULL_HANDLE;
        }
        if(graphicsSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, graphicsSetLayout, nullptr);
            graphicsSetLayout = VK_NULL_HANDLE;
        }
    }

    void GpuScene::createSceneResources(VulkanContext& ctx) {
        std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
        for(uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                (ctx.meshShaderEnabled ? (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT) : 0u);
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &layoutInfo, nullptr, &graphicsSetLayout),
                 "Failed to create GPU scene descriptor set layout");

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = MAX_FRAMES_IN_FLIGHT * 4;

        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &graphicsPool),
                 "Failed to create GPU scene descriptor pool");

        std::array<VkDescriptorSetLayout, MAX_FRAMES_IN_FLIGHT> layouts{};
        layouts.fill(graphicsSetLayout);
        std::array<VkDescriptorSet, MAX_FRAMES_IN_FLIGHT> sets{};

        VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocInfo.descriptorPool = graphicsPool;
        allocInfo.descriptorSetCount = MAX_FRAMES_IN_FLIGHT;
        allocInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocInfo, sets.data()),
                 "Failed to allocate GPU scene descriptor sets");

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            frameData[i].sceneSet = sets[i];
        }
    }

    void GpuScene::createCullPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        // Push-descriptor bindings for cull_instances.comp:
        // 0: CullUniforms UBO, 1: GpuInstance[] SSBO, 2: indirectOpaque SSBO,
        // 3: indirectMask SSBO, 4: visibleOpaqueIds SSBO, 5: visibleMaskIds SSBO,
        // 6: drawCounts SSBO, 7: Hi-Z sampler2D
        std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for(uint32_t i = 1; i <= 6; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        bindings[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
        setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        setInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &cullSetLayout),
                 "Failed to create cull descriptor set layout");

        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &cullSetLayout;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &cullPipelineLayout),
                 "Failed to create cull pipeline layout");

        const auto code = readShaderFile((shaderDir / "cull_instances.comp.spv").string());
        VkShaderModuleCreateInfo modInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        modInfo.codeSize = code.size() * sizeof(uint32_t);
        modInfo.pCode = code.data();

        VkComputePipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeInfo.layout = cullPipelineLayout;
        pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeInfo.stage.pNext = &modInfo;
        pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeInfo.stage.pName = "main";

        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &cullPipeline),
                 "Failed to create GPU cull compute pipeline");
    }

    void GpuScene::destroySceneBuffers(VulkanContext& ctx) {
        materialBuffer.destroy(ctx.allocator);
        instanceBuffer.destroy(ctx.allocator);
        materialBDA = 0;
        instanceBDA = 0;
        for(auto& f : frameData) {
            f.indirectOpaque.destroy(ctx.allocator);
            f.indirectMask.destroy(ctx.allocator);
            f.visibleOpaqueIds.destroy(ctx.allocator);
            f.visibleMaskIds.destroy(ctx.allocator);
            f.drawCounts.destroy(ctx.allocator);
            f.readbackCounts.destroy(ctx.allocator);
            f.cullUBO.destroy(ctx.allocator);
            f.statsReady = false;
        }
    }

    void GpuScene::uploadScene(VulkanContext& ctx, const Scene& scene,
                               BindlessHeap& bindless,
                               const Image& defaultWhite, const Image& defaultNormal)
    {
        destroySceneBuffers(ctx);
        bindless.reset();

        // Slot 0 = default white, Slot 1 = default flat normal
        const uint32_t whiteSlot = bindless.registerTexture(ctx.device, defaultWhite.view, defaultWhite.sampler);
        const uint32_t normalSlot = bindless.registerTexture(ctx.device, defaultNormal.view, defaultNormal.sampler);

        std::vector<uint32_t> sceneTexSlots(scene.textures.size(), whiteSlot);
        for(size_t i = 0; i < scene.textures.size(); ++i) {
            if(scene.textures[i].view != VK_NULL_HANDLE && scene.textures[i].sampler != VK_NULL_HANDLE) {
                sceneTexSlots[i] = bindless.registerTexture(ctx.device, scene.textures[i].view, scene.textures[i].sampler);
            }
        }

        auto resolveTex = [&](int idx, uint32_t fallback) -> uint32_t {
            if(idx >= 0 && static_cast<size_t>(idx) < sceneTexSlots.size()) return sceneTexSlots[idx];
            return fallback;
        };

        std::vector<GpuMaterial> gpuMaterials;
        gpuMaterials.reserve(std::max<size_t>(1, scene.materials.size()));
        if(scene.materials.empty()) {
            GpuMaterial def{};
            def.baseColorTex = whiteSlot;
            def.metallicRoughnessTex = whiteSlot;
            def.normalTex = normalSlot;
            def.occlusionTex = whiteSlot;
            def.emissiveTex = whiteSlot;
            gpuMaterials.push_back(def);
        } else {
            for(const auto& m : scene.materials) {
                GpuMaterial gm{};
                gm.baseColorFactor = m.params.baseColorFactor;
                gm.emissiveFactor = m.params.emissiveFactor;
                gm.metallicFactor = m.params.metallicFactor;
                gm.roughnessFactor = m.params.roughnessFactor;
                gm.normalScale = m.params.normalScale;
                gm.occlusionStrength = m.params.occlusionStrength;
                gm.alphaCutoff = (m.alphaMode == AlphaMode::Mask) ? m.params.alphaCutoff : -1.0f;
                gm.doubleSided = m.params.doubleSided;
                gm.baseColorTex = resolveTex(m.textureIds[0], whiteSlot);
                gm.metallicRoughnessTex = resolveTex(m.textureIds[1], whiteSlot);
                gm.normalTex = resolveTex(m.textureIds[2], normalSlot);
                gm.occlusionTex = resolveTex(m.textureIds[3], whiteSlot);
                gm.emissiveTex = resolveTex(m.textureIds[4], whiteSlot);
                gpuMaterials.push_back(gm);
            }
        }

        instanceCount = static_cast<uint32_t>(scene.meshes.size());
        maxDrawCount = std::max(1u, instanceCount);

        std::vector<GpuInstance> gpuInstances;
        gpuInstances.reserve(maxDrawCount);
        if(scene.meshes.empty()) {
            gpuInstances.push_back(GpuInstance{});
        } else {
            for(const auto& inst : scene.meshes) {
                const auto& asset = scene.meshAssets[inst.assetIndex];
                GpuInstance gi{};
                gi.model = inst.model;
                gi.normalMatrix = inst.normalMatrix;
                gi.boundingSphere = computeWorldBoundingSphere(asset.bounds, inst.model);
                gi.firstIndex = asset.firstIndex;
                gi.indexCount = asset.indexCount;
                gi.vertexOffset = asset.vertexOffset;
                gi.materialIndex = (inst.materialIndex >= 0 &&
                                    static_cast<size_t>(inst.materialIndex) < gpuMaterials.size())
                    ? static_cast<uint32_t>(inst.materialIndex)
                    : 0u;

                AlphaMode mode = AlphaMode::Opaque;
                if(inst.materialIndex >= 0 && static_cast<size_t>(inst.materialIndex) < scene.materials.size())
                    mode = scene.materials[inst.materialIndex].alphaMode;
                gi.bucket = (mode == AlphaMode::Opaque) ? 0u : ((mode == AlphaMode::Mask) ? 1u : 2u);
                gi.flags = inst.mirrored ? 1u : 0u;
                gpuInstances.push_back(gi);
            }
        }

        const VkDeviceSize matBytes = gpuMaterials.size() * sizeof(GpuMaterial);
        const VkDeviceSize instBytes = gpuInstances.size() * sizeof(GpuInstance);

        materialBuffer.create(ctx.allocator, matBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_GPU_ONLY);
        instanceBuffer.create(ctx.allocator, instBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_GPU_ONLY);

        materialBDA = materialBuffer.deviceAddress(ctx.device);
        instanceBDA = instanceBuffer.deviceAddress(ctx.device);

        Buffer stagingMat, stagingInst;
        stagingMat.createHostVisible(ctx.allocator, matBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        stagingInst.createHostVisible(ctx.allocator, instBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        stagingMat.upload(ctx.allocator, gpuMaterials.data(), matBytes);
        stagingInst.upload(ctx.allocator, gpuInstances.data(), instBytes);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkBufferCopy copyMat{0, 0, matBytes};
        vkCmdCopyBuffer(cmd, stagingMat.buffer, materialBuffer.buffer, 1, &copyMat);
        VkBufferCopy copyInst{0, 0, instBytes};
        vkCmdCopyBuffer(cmd, stagingInst.buffer, instanceBuffer.buffer, 1, &copyInst);
        ctx.endSingleTimeCommands(cmd);

        stagingMat.destroy(ctx.allocator);
        stagingInst.destroy(ctx.allocator);

        const VkDeviceSize indirectBytes = maxDrawCount * sizeof(VkDrawIndexedIndirectCommand);
        const VkDeviceSize visibleBytes = maxDrawCount * sizeof(uint32_t);
        const VkDeviceSize countBytes = sizeof(uint32_t) * 4;

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            auto& f = frameData[i];
            f.indirectOpaque.create(ctx.allocator, indirectBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_GPU_ONLY);
            f.indirectMask.create(ctx.allocator, indirectBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_GPU_ONLY);
            f.visibleOpaqueIds.create(ctx.allocator, visibleBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_GPU_ONLY);
            f.visibleMaskIds.create(ctx.allocator, visibleBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_GPU_ONLY);
            f.drawCounts.create(ctx.allocator, countBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_GPU_ONLY);
            f.readbackCounts.createHostReadback(ctx.allocator, countBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            std::memset(f.readbackCounts.mappedData, 0, countBytes);
            f.cullUBO.createHostVisible(ctx.allocator, sizeof(CullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            f.statsReady = false;

            std::array<VkDescriptorBufferInfo, 4> bufInfos{};
            bufInfos[0] = {instanceBuffer.buffer, 0, instBytes};
            bufInfos[1] = {materialBuffer.buffer, 0, matBytes};
            bufInfos[2] = {f.visibleOpaqueIds.buffer, 0, visibleBytes};
            bufInfos[3] = {f.visibleMaskIds.buffer, 0, visibleBytes};

            std::array<VkWriteDescriptorSet, 4> writes{};
            for(uint32_t b = 0; b < 4; ++b) {
                writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[b].dstSet = f.sceneSet;
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[b].pBufferInfo = &bufInfos[b];
            }
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }

        LOG_INFO("GPU Scene uploaded (%u instances, %zu materials, %u bindless textures).",
                 instanceCount, gpuMaterials.size(), bindless.textureCount());
    }

    void GpuScene::recordCullPass(VkCommandBuffer cmd, uint32_t frameSlot,
                                  const glm::mat4& viewProj,
                                  const glm::mat4& prevView,
                                  const glm::mat4& prevProj,
                                  const glm::mat4& prevViewProj,
                                  float nearPlane,
                                  const HiZPyramid& hiz,
                                  bool enableFrustum, bool enableHiZ)
    {
        auto& f = frameData[frameSlot];

        CullUniforms ubo{};
        extractFrustumPlanes(viewProj, ubo.frustumPlanes);
        ubo.prevView = prevView;
        ubo.prevProj = prevProj;
        ubo.prevViewProj = prevViewProj;
        ubo.instanceCount = instanceCount;
        ubo.enableFrustum = enableFrustum ? 1u : 0u;
        ubo.enableHiZ = (enableHiZ && hiz.isValid()) ? 1u : 0u;
        ubo.hizWidth = hiz.width();
        ubo.hizHeight = hiz.height();
        ubo.hizMips = hiz.mipCount();
        ubo.nearPlane = nearPlane;
        std::memcpy(f.cullUBO.mappedData, &ubo, sizeof(ubo));

        // Reset atomic counters [opaque, mask, frustumCulled, hizCulled]
        vkCmdFillBuffer(cmd, f.drawCounts.buffer, 0, sizeof(uint32_t) * 4, 0u);

        VkBufferMemoryBarrier2 fillBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        fillBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        fillBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        fillBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        fillBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        fillBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fillBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fillBarrier.buffer = f.drawCounts.buffer;
        fillBarrier.offset = 0;
        fillBarrier.size = sizeof(uint32_t) * 4;

        VkDependencyInfo fillDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        fillDep.bufferMemoryBarrierCount = 1;
        fillDep.pBufferMemoryBarriers = &fillBarrier;
        vkCmdPipelineBarrier2(cmd, &fillDep);

        if(instanceCount > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipeline);

            VkDescriptorBufferInfo b0{f.cullUBO.buffer, 0, sizeof(CullUniforms)};
            VkDescriptorBufferInfo b1{instanceBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b2{f.indirectOpaque.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b3{f.indirectMask.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b4{f.visibleOpaqueIds.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b5{f.visibleMaskIds.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b6{f.drawCounts.buffer, 0, sizeof(uint32_t) * 4};
            VkDescriptorImageInfo hizInfo{hiz.sampler(), hiz.fullView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            std::array<VkWriteDescriptorSet, 8> writes{};
            writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &b0, nullptr};
            writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b1, nullptr};
            writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b2, nullptr};
            writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b3, nullptr};
            writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b4, nullptr};
            writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b5, nullptr};
            writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b6, nullptr};
            writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hizInfo, nullptr, nullptr};

            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cullPipelineLayout,
                                   0, static_cast<uint32_t>(writes.size()), writes.data());

            vkCmdDispatch(cmd, (instanceCount + 63u) / 64u, 1u, 1u);
        }

        // Copy counters to host readback buffer for non-stalling HUD telemetry
        VkBufferMemoryBarrier2 copyBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        copyBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        copyBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        copyBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        copyBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        copyBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        copyBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        copyBarrier.buffer = f.drawCounts.buffer;
        copyBarrier.offset = 0;
        copyBarrier.size = sizeof(uint32_t) * 4;

        VkDependencyInfo copyDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        copyDep.bufferMemoryBarrierCount = 1;
        copyDep.pBufferMemoryBarriers = &copyBarrier;
        vkCmdPipelineBarrier2(cmd, &copyDep);

        VkBufferCopy copyRegion{0, 0, sizeof(uint32_t) * 4};
        vkCmdCopyBuffer(cmd, f.drawCounts.buffer, f.readbackCounts.buffer, 1, &copyRegion);
        f.statsReady = true;
    }

    GpuCullStats GpuScene::readStats(VmaAllocator allocator, uint32_t frameSlot) const {
        GpuCullStats stats{};
        const auto& f = frameData[frameSlot];
        if(!f.statsReady || !f.readbackCounts.mappedData) return stats;
        vmaInvalidateAllocation(allocator, f.readbackCounts.allocation, 0, sizeof(uint32_t) * 4);
        const auto* raw = static_cast<const uint32_t*>(f.readbackCounts.mappedData);
        stats.opaqueDrawn = raw[0];
        stats.maskDrawn = raw[1];
        stats.frustumCulled = raw[2];
        stats.hizCulled = raw[3];
        return stats;
    }

} // namespace vpbr
