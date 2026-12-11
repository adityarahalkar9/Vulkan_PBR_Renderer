#include "renderer/meshlet.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace vpbr {

    void MeshletPipeline::init(VulkanContext& ctx,
                               VkDescriptorSetLayout globalSetLayout,
                               VkDescriptorSetLayout bindlessSetLayout,
                               VkDescriptorSetLayout sceneSetLayout,
                               VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                               const std::filesystem::path& shaderDir)
    {
        cleanup(ctx);
        supported = ctx.meshShaderEnabled && ctx.vkCmdDrawMeshTasksEXT != nullptr;
        if(!supported) {
            LOG_INFO("Mesh Shaders (VK_EXT_mesh_shader) not available; using indirect vertex-shader G-Buffer.");
            return;
        }

        const VkShaderStageFlags tmStages = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
        std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, tmStages, nullptr}; // MeshletCullUBO
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // VertexBuffer
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // MeshletBuffer
        bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // MeshletVertexBuffer
        bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // MeshletTriangleBuffer
        bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // MeshletDrawBuffer
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, tmStages, nullptr}; // MeshletStatsBuffer

        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        setInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &meshletSetLayout),
                 "Meshlet descriptor set layout");

        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_FRAMES_IN_FLIGHT};
        poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_FRAMES_IN_FLIGHT * 6u};

        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT;
        poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &descriptorPool),
                 "Meshlet descriptor pool");

        std::array<VkDescriptorSetLayout, MAX_FRAMES_IN_FLIGHT> allocLayouts{};
        allocLayouts.fill(meshletSetLayout);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool;
        alloc.descriptorSetCount = MAX_FRAMES_IN_FLIGHT;
        alloc.pSetLayouts = allocLayouts.data();
        std::array<VkDescriptorSet, MAX_FRAMES_IN_FLIGHT> sets{};
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, sets.data()), "Meshlet descriptor sets");

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            frameData[i].descriptorSet = sets[i];
            frameData[i].cullUBO.createHostVisible(ctx.allocator, sizeof(MeshletCullUBO),
                                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            frameData[i].statsBuffer.createHostVisible(ctx.allocator, sizeof(MeshletStats),
                                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            const MeshletStats zero{};
            frameData[i].statsBuffer.upload(ctx.allocator, &zero, sizeof(zero));
            frameData[i].statsValid = false;
        }

        createPipelines(ctx, globalSetLayout, bindlessSetLayout, sceneSetLayout,
                        hdrFormat, gbufFormat, depthFormat, shaderDir);
    }

    void MeshletPipeline::recreatePipelines(VulkanContext& ctx,
                                            VkDescriptorSetLayout globalSetLayout,
                                            VkDescriptorSetLayout bindlessSetLayout,
                                            VkDescriptorSetLayout sceneSetLayout,
                                            VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                                            const std::filesystem::path& shaderDir)
    {
        if(!supported) return;
        destroyPipelines(ctx.device);
        createPipelines(ctx, globalSetLayout, bindlessSetLayout, sceneSetLayout,
                        hdrFormat, gbufFormat, depthFormat, shaderDir);
    }

    void MeshletPipeline::destroyPipelines(VkDevice device) {
        if(opaquePipeline) { vkDestroyPipeline(device, opaquePipeline, nullptr); opaquePipeline = VK_NULL_HANDLE; }
        if(maskPipeline) { vkDestroyPipeline(device, maskPipeline, nullptr); maskPipeline = VK_NULL_HANDLE; }
        if(pipelineLayout) { vkDestroyPipelineLayout(device, pipelineLayout, nullptr); pipelineLayout = VK_NULL_HANDLE; }
    }

    void MeshletPipeline::destroySceneBuffers(VulkanContext& ctx) {
        meshletBuffer.destroy(ctx.allocator);
        meshletVertexBuffer.destroy(ctx.allocator);
        meshletTriangleBuffer.destroy(ctx.allocator);
        meshletDrawBuffer.destroy(ctx.allocator);
        totalUniqueMeshlets = 0;
        totalDraws = 0;
    }

    void MeshletPipeline::cleanup(VulkanContext& ctx) {
        destroySceneBuffers(ctx);
        for(auto& fd : frameData) {
            fd.cullUBO.destroy(ctx.allocator);
            fd.statsBuffer.destroy(ctx.allocator);
            fd.descriptorSet = VK_NULL_HANDLE;
            fd.statsValid = false;
        }
        destroyPipelines(ctx.device);
        if(descriptorPool) { vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr); descriptorPool = VK_NULL_HANDLE; }
        if(meshletSetLayout) { vkDestroyDescriptorSetLayout(ctx.device, meshletSetLayout, nullptr); meshletSetLayout = VK_NULL_HANDLE; }
        supported = false;
    }

    void MeshletPipeline::createPipelines(VulkanContext& ctx,
                                          VkDescriptorSetLayout globalSetLayout,
                                          VkDescriptorSetLayout bindlessSetLayout,
                                          VkDescriptorSetLayout sceneSetLayout,
                                          VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                                          const std::filesystem::path& shaderDir)
    {
        const auto taskCode = readShaderFile((shaderDir / "gbuffer.task.spv").string());
        const auto meshCode = readShaderFile((shaderDir / "gbuffer.mesh.spv").string());
        const auto fragCode = readShaderFile((shaderDir / "gbuffer_mesh.frag.spv").string());

        VkShaderModuleCreateInfo taskMod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        taskMod.codeSize = taskCode.size() * sizeof(uint32_t);
        taskMod.pCode = taskCode.data();

        VkShaderModuleCreateInfo meshMod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        meshMod.codeSize = meshCode.size() * sizeof(uint32_t);
        meshMod.pCode = meshCode.data();

        VkShaderModuleCreateInfo fragMod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        fragMod.codeSize = fragCode.size() * sizeof(uint32_t);
        fragMod.pCode = fragCode.data();

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT |
                               VK_SHADER_STAGE_MESH_BIT_EXT |
                               VK_SHADER_STAGE_FRAGMENT_BIT;
        pushRange.size = sizeof(MeshletPushConstant);

        std::array<VkDescriptorSetLayout, 4> setLayouts = {
            globalSetLayout,
            bindlessSetLayout,
            meshletSetLayout,
            sceneSetLayout
        };

        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
        pli.pSetLayouts = setLayouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pipelineLayout), "Meshlet pipeline layout");

        std::array<VkFormat, 4> colorFormats = {hdrFormat, gbufFormat, gbufFormat, gbufFormat};
        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size());
        renderingInfo.pColorAttachmentFormats = colorFormats.data();
        renderingInfo.depthAttachmentFormat = depthFormat;

        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = 1;
        vs.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        constexpr VkColorComponentFlags kRGBA =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        std::array<VkPipelineColorBlendAttachmentState, 4> gbBlends{};
        gbBlends[0].colorWriteMask = 0;
        gbBlends[1].colorWriteMask = kRGBA;
        gbBlends[2].colorWriteMask = kRGBA;
        gbBlends[3].colorWriteMask = kRGBA;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = static_cast<uint32_t>(gbBlends.size());
        cb.pAttachments = gbBlends.data();

        std::array<VkDynamicState, 2> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dy.pDynamicStates = dyn.data();

        std::array<VkPipelineShaderStageCreateInfo, 3> stages{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].pNext = &taskMod;
        stages[0].stage = VK_SHADER_STAGE_TASK_BIT_EXT;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = &meshMod;
        stages[1].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
        stages[1].pName = "main";
        stages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[2].pNext = &fragMod;
        stages[2].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[2].pName = "main";

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = static_cast<uint32_t>(stages.size());
        pi.pStages = stages.data();
        pi.pVertexInputState = nullptr;   // Ignored/omitted for mesh shader pipelines
        pi.pInputAssemblyState = nullptr; // Ignored/omitted for mesh shader pipelines
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = pipelineLayout;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &opaquePipeline),
                 "Meshlet opaque pipeline");

        const uint32_t alphaMaskOn = 1u;
        VkSpecializationMapEntry maskEntry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo maskSpec{1, &maskEntry, sizeof(uint32_t), &alphaMaskOn};
        stages[2].pSpecializationInfo = &maskSpec;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &maskPipeline),
                 "Meshlet mask pipeline");
    }

    void MeshletPipeline::buildFromScene(VulkanContext& ctx, const Scene& scene) {
        if(!supported) return;
        destroySceneBuffers(ctx);

        if(scene.vertexBuffer.buffer == VK_NULL_HANDLE ||
           scene.indexBuffer.buffer == VK_NULL_HANDLE ||
           scene.meshAssets.empty() || scene.meshes.empty())
        {
            return;
        }

        // Read back vertex & index buffers once at load time to generate meshlets without modifying Scene
        const VkDeviceSize vbSize = scene.vertexBuffer.size;
        const VkDeviceSize ibSize = scene.indexBuffer.size;
        Buffer readback;
        readback.createHostReadback(ctx.allocator, vbSize + ibSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkBufferCopy vbCopy{0, 0, vbSize};
        VkBufferCopy ibCopy{0, vbSize, ibSize};
        vkCmdCopyBuffer(cmd, scene.vertexBuffer.buffer, readback.buffer, 1, &vbCopy);
        vkCmdCopyBuffer(cmd, scene.indexBuffer.buffer, readback.buffer, 1, &ibCopy);
        ctx.endSingleTimeCommands(cmd);

        VK_CHECK(vmaInvalidateAllocation(ctx.allocator, readback.allocation, 0, readback.size), "Meshlet readback");
        const auto* raw = static_cast<const std::byte*>(readback.mappedData);
        std::vector<Vertex> vertices(vbSize / sizeof(Vertex));
        std::vector<uint32_t> indices(ibSize / sizeof(uint32_t));
        std::memcpy(vertices.data(), raw, static_cast<size_t>(vbSize));
        std::memcpy(indices.data(), raw + vbSize, static_cast<size_t>(ibSize));

        const MeshletBuildOutput built = buildMeshlets(vertices, indices, scene.meshAssets);
        if(built.meshlets.empty()) return;

        // Build per-(instance, meshlet) draw list for opaque and alpha-mask instances
        std::vector<GpuMeshletDraw> draws;
        for(size_t i = 0; i < scene.meshes.size(); ++i) {
            const auto& inst = scene.meshes[i];
            if(inst.assetIndex >= built.assetMeshletCount.size()) continue;

            AlphaMode mode = AlphaMode::Opaque;
            bool doubleSided = false;
            if(inst.materialIndex >= 0 && static_cast<size_t>(inst.materialIndex) < scene.materials.size()) {
                const auto& mat = scene.materials[inst.materialIndex];
                mode = mat.alphaMode;
                doubleSided = mat.params.doubleSided != 0;
            }
            if(mode == AlphaMode::Blend) continue;

            const uint32_t bucket = (mode == AlphaMode::Mask) ? 1u : 0u;
            const uint32_t flags = (doubleSided ? 1u : 0u) | (inst.mirrored ? 2u : 0u);
            const uint32_t firstM = built.assetFirstMeshlet[inst.assetIndex];
            const uint32_t countM = built.assetMeshletCount[inst.assetIndex];
            for(uint32_t m = 0; m < countM; ++m) {
                draws.push_back({static_cast<uint32_t>(i), firstM + m, bucket, flags});
            }
        }

        if(draws.empty()) return;

        totalUniqueMeshlets = static_cast<uint32_t>(built.meshlets.size());
        totalDraws = static_cast<uint32_t>(draws.size());

        auto uploadGpuBuffer = [&](Buffer& dst, const void* data, VkDeviceSize bytes) {
            dst.create(ctx.allocator, bytes,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VMA_MEMORY_USAGE_GPU_ONLY);
            Buffer stg;
            stg.createHostVisible(ctx.allocator, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            stg.upload(ctx.allocator, data, bytes);
            VkCommandBuffer c = ctx.beginSingleTimeCommands();
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(c, stg.buffer, dst.buffer, 1, &cp);
            VkMemoryBarrier2 bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            bar.dstStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
            bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &bar;
            vkCmdPipelineBarrier2(c, &dep);
            ctx.endSingleTimeCommands(c);
        };

        uploadGpuBuffer(meshletBuffer, built.meshlets.data(), built.meshlets.size() * sizeof(GpuMeshlet));
        uploadGpuBuffer(meshletVertexBuffer, built.meshletVertices.data(), built.meshletVertices.size() * sizeof(uint32_t));
        uploadGpuBuffer(meshletTriangleBuffer, built.meshletTriangles.data(), built.meshletTriangles.size() * sizeof(uint32_t));
        uploadGpuBuffer(meshletDrawBuffer, draws.data(), draws.size() * sizeof(GpuMeshletDraw));

        for(uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            VkDescriptorBufferInfo b0{frameData[f].cullUBO.buffer, 0, sizeof(MeshletCullUBO)};
            VkDescriptorBufferInfo b1{scene.vertexBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b2{meshletBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b3{meshletVertexBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b4{meshletTriangleBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b5{meshletDrawBuffer.buffer, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo b6{frameData[f].statsBuffer.buffer, 0, sizeof(MeshletStats)};

            std::array<VkWriteDescriptorSet, 7> w{};
            auto setB = [&](uint32_t bind, VkDescriptorType type, VkDescriptorBufferInfo* info) {
                w[bind] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frameData[f].descriptorSet,
                           bind, 0, 1, type, nullptr, info, nullptr};
            };
            setB(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &b0);
            setB(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b1);
            setB(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b2);
            setB(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b3);
            setB(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b4);
            setB(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b5);
            setB(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &b6);
            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
        }

        LOG_INFO("Meshlets built: %u unique meshlets (%u instance meshlet draws, max 64v/124t).",
                 totalUniqueMeshlets, totalDraws);
    }

    MeshletStats MeshletPipeline::readAndResetStats(VmaAllocator allocator, uint32_t frameSlot) {
        MeshletStats stats{};
        if(!supported) return stats;
        auto& fd = frameData[frameSlot];
        if(fd.statsValid && fd.statsBuffer.mappedData) {
            vmaInvalidateAllocation(allocator, fd.statsBuffer.allocation, 0, sizeof(MeshletStats));
            std::memcpy(&stats, fd.statsBuffer.mappedData, sizeof(MeshletStats));
        }
        const MeshletStats zero{};
        fd.statsBuffer.upload(allocator, &zero, sizeof(zero));
        fd.statsValid = true;
        return stats;
    }

    void MeshletPipeline::updateCullUBO(VmaAllocator allocator, uint32_t frameSlot, const glm::mat4& viewProj) {
        if(!supported) return;
        MeshletCullUBO ubo{};
        extractFrustumPlanes(viewProj, ubo.frustumPlanes);
        frameData[frameSlot].cullUBO.upload(allocator, &ubo, sizeof(ubo));
    }

    void MeshletPipeline::recordDraw(VkCommandBuffer cmd, uint32_t frameSlot,
                                     VkDescriptorSet globalSet, VkDescriptorSet bindlessSet, VkDescriptorSet sceneSet,
                                     const VulkanContext& ctx, const MeshletSettings& settings)
    {
        if(!isReady()) return;

        std::array<VkDescriptorSet, 4> sets = {
            globalSet,
            bindlessSet,
            frameData[frameSlot].descriptorSet,
            sceneSet
        };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);

        const uint32_t groups = (totalDraws + 31u) / 32u;
        const uint32_t cullFlags = (settings.frustumCull ? 1u : 0u) | (settings.coneCull ? 2u : 0u);
        const VkShaderStageFlags pcStages =
            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;

        // Opaque bucket (0)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipeline);
        MeshletPushConstant pcOpaque{totalDraws, 0u, settings.visualizeMeshlets ? 1u : 0u, cullFlags};
        vkCmdPushConstants(cmd, pipelineLayout, pcStages, 0, sizeof(pcOpaque), &pcOpaque);
        ctx.vkCmdDrawMeshTasksEXT(cmd, groups, 1u, 1u);

        // Alpha-Mask bucket (1)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, maskPipeline);
        MeshletPushConstant pcMask{totalDraws, 1u, settings.visualizeMeshlets ? 1u : 0u, cullFlags};
        vkCmdPushConstants(cmd, pipelineLayout, pcStages, 0, sizeof(pcMask), &pcMask);
        ctx.vkCmdDrawMeshTasksEXT(cmd, groups, 1u, 1u);
    }

} // namespace vpbr
