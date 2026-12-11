#include "renderer/ray_tracing.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <array>

namespace vpbr {

    void RayTracingContext::init(VulkanContext& ctx, VkExtent2D ext, const std::filesystem::path& shaderDir) {
        cleanup(ctx);
        supported = ctx.rayTracingEnabled;
        if(!supported) {
            LOG_INFO("Hardware Ray Tracing not available on this GPU; using CSM/IBL fallback.");
            return;
        }

        VkSamplerCreateInfo nearInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        nearInfo.magFilter = VK_FILTER_NEAREST;
        nearInfo.minFilter = VK_FILTER_NEAREST;
        nearInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        nearInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        nearInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        nearInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx.device, &nearInfo, nullptr, &clampNearestSampler), "RT nearest sampler");

        createPipeline(ctx, shaderDir);
        createSizeDependentResources(ctx, ext);
    }

    void RayTracingContext::resize(VulkanContext& ctx, VkExtent2D ext) {
        if(!supported) return;
        destroySizeDependentResources(ctx);
        createSizeDependentResources(ctx, ext);
    }

    void RayTracingContext::cleanup(VulkanContext& ctx) {
        destroyAccelerationStructures(ctx);
        destroySizeDependentResources(ctx);

        if(rtPipeline) { vkDestroyPipeline(ctx.device, rtPipeline, nullptr); rtPipeline = VK_NULL_HANDLE; }
        if(rtPipeLayout) { vkDestroyPipelineLayout(ctx.device, rtPipeLayout, nullptr); rtPipeLayout = VK_NULL_HANDLE; }
        if(rtSetLayout) { vkDestroyDescriptorSetLayout(ctx.device, rtSetLayout, nullptr); rtSetLayout = VK_NULL_HANDLE; }
        if(clampNearestSampler) { vkDestroySampler(ctx.device, clampNearestSampler, nullptr); clampNearestSampler = VK_NULL_HANDLE; }
        supported = false;
    }

    void RayTracingContext::destroyAccelerationStructures(VulkanContext& ctx) {
        tlas.destroy(ctx);
        tlasInstanceBuffer.destroy(ctx.allocator);
        for(auto& blas : blases) blas.destroy(ctx);
        blases.clear();
        tlasReady = false;
        tlasInstances = 0;
    }

    void RayTracingContext::createSizeDependentResources(VulkanContext& ctx, VkExtent2D ext) {
        extent = {std::max(1u, ext.width), std::max(1u, ext.height)};
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        rtHdrImage.create(ctx.allocator, extent.width, extent.height,
                          VK_FORMAT_R16G16B16A16_SFLOAT, usage, 1);
        rtHdrImage.createView(ctx.device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.srcAccessMask = VK_ACCESS_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = rtHdrImage.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);

        const VkClearColorValue zeroClear = {{0.0f, 0.0f, 0.0f, 1.0f}};
        vkCmdClearColorImage(cmd, rtHdrImage.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zeroClear, 1, &b.subresourceRange);

        b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier2(cmd, &dep);
        ctx.endSingleTimeCommands(cmd);
    }

    void RayTracingContext::destroySizeDependentResources(VulkanContext& ctx) {
        rtHdrImage.destroy(ctx.allocator, ctx.device);
    }

    void RayTracingContext::createPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        std::array<VkDescriptorSetLayoutBinding, 16> bindings{};
        for(uint32_t i = 0; i < 8; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        bindings[8]  = {8,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[9]  = {9,  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[10] = {10, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[11] = {11, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[13] = {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[14] = {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[15] = {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
        setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        setInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &rtSetLayout), "RT set layout");

        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RtPushConstants)};
        VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &rtSetLayout;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &plInfo, nullptr, &rtPipeLayout), "RT pipeline layout");

        const auto code = readShaderFile((shaderDir / "rt_effects.comp.spv").string());
        VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mod.codeSize = code.size() * sizeof(uint32_t);
        mod.pCode = code.data();

        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.layout = rtPipeLayout;
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pi.stage.pNext = &mod;
        pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.pName = "main";
        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &rtPipeline), "RT compute pipeline");
    }

    void RayTracingContext::buildSceneAS(VulkanContext& ctx, const Scene& scene) {
        if(!supported) return;
        destroyAccelerationStructures(ctx);

        if(scene.vertexBuffer.buffer == VK_NULL_HANDLE ||
           scene.indexBuffer.buffer == VK_NULL_HANDLE ||
           scene.meshAssets.empty() || scene.meshes.empty())
        {
            return;
        }

        const VkDeviceAddress vbAddr = scene.vertexBuffer.deviceAddress(ctx.device);
        const VkDeviceAddress ibAddr = scene.indexBuffer.deviceAddress(ctx.device);
        const VkDeviceAddress align = std::max<VkDeviceAddress>(256u, ctx.asScratchAlignment);

        // 1. Build 1 BLAS per unique MeshAsset
        blases.resize(scene.meshAssets.size());
        VkDeviceSize maxScratchSize = 0;

        std::vector<VkAccelerationStructureGeometryKHR> geoms(scene.meshAssets.size());
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos(scene.meshAssets.size());
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges(scene.meshAssets.size());
        std::vector<bool> assetValid(scene.meshAssets.size(), false);

        for(size_t i = 0; i < scene.meshAssets.size(); ++i) {
            const auto& asset = scene.meshAssets[i];
            if(asset.indexCount < 3 || asset.vertexCount == 0) continue;

            const uint32_t primCount = asset.indexCount / 3u;
            VkAccelerationStructureGeometryTrianglesDataKHR tris{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR
            };
            tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tris.vertexData.deviceAddress = vbAddr + static_cast<VkDeviceAddress>(asset.vertexOffset) * sizeof(Vertex);
            tris.vertexStride = sizeof(Vertex);
            tris.maxVertex = asset.vertexCount - 1u;
            tris.indexType = VK_INDEX_TYPE_UINT32;
            tris.indexData.deviceAddress = ibAddr + static_cast<VkDeviceAddress>(asset.firstIndex) * sizeof(uint32_t);

            geoms[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geoms[i].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geoms[i].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
            geoms[i].geometry.triangles = tris;

            buildInfos[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            buildInfos[i].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            buildInfos[i].flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            buildInfos[i].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            buildInfos[i].geometryCount = 1;
            buildInfos[i].pGeometries = &geoms[i];

            VkAccelerationStructureBuildSizesInfoKHR sizes{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
            };
            ctx.vkGetAccelerationStructureBuildSizesKHR(
                ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                &buildInfos[i], &primCount, &sizes);

            blases[i].buffer.create(ctx.allocator, sizes.accelerationStructureSize,
                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VMA_MEMORY_USAGE_GPU_ONLY);

            VkAccelerationStructureCreateInfoKHR createInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR
            };
            createInfo.buffer = blases[i].buffer.buffer;
            createInfo.size = sizes.accelerationStructureSize;
            createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            VK_CHECK(ctx.vkCreateAccelerationStructureKHR(ctx.device, &createInfo, nullptr, &blases[i].handle),
                     "Create BLAS");

            VkAccelerationStructureDeviceAddressInfoKHR addrInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR
            };
            addrInfo.accelerationStructure = blases[i].handle;
            blases[i].address = ctx.vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &addrInfo);

            buildInfos[i].dstAccelerationStructure = blases[i].handle;
            ranges[i] = {primCount, 0u, 0u, 0u};
            maxScratchSize = std::max(maxScratchSize, sizes.buildScratchSize);
            assetValid[i] = true;
        }

        // 2. Gather TLAS instances (opaque + mask; skip AlphaMode::Blend so glass doesn't cast hard shadows)
        std::vector<VkAccelerationStructureInstanceKHR> instances;
        instances.reserve(scene.meshes.size());
        for(size_t i = 0; i < scene.meshes.size(); ++i) {
            const auto& inst = scene.meshes[i];
            if(inst.assetIndex >= blases.size() || !assetValid[inst.assetIndex]) continue;

            if(inst.materialIndex >= 0 && static_cast<size_t>(inst.materialIndex) < scene.materials.size()) {
                if(scene.materials[inst.materialIndex].alphaMode == AlphaMode::Blend) continue;
            }

            VkAccelerationStructureInstanceKHR asInst{};
            asInst.transform = toVkTransformMatrix(inst.model);
            asInst.instanceCustomIndex = static_cast<uint32_t>(i) & 0x00FFFFFFu;
            asInst.mask = 0xFFu;
            asInst.instanceShaderBindingTableRecordOffset = 0u;
            asInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            asInst.accelerationStructureReference = blases[inst.assetIndex].address;
            instances.push_back(asInst);
        }

        if(instances.empty()) {
            destroyAccelerationStructures(ctx);
            return;
        }

        tlasInstances = static_cast<uint32_t>(instances.size());
        tlasInstanceBuffer.createHostVisible(
            ctx.allocator, instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        tlasInstanceBuffer.upload(ctx.allocator, instances.data(),
                                  instances.size() * sizeof(VkAccelerationStructureInstanceKHR));

        VkAccelerationStructureGeometryInstancesDataKHR instData{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR
        };
        instData.arrayOfPointers = VK_FALSE;
        instData.data.deviceAddress = tlasInstanceBuffer.deviceAddress(ctx.device);

        VkAccelerationStructureGeometryKHR tlasGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeom.geometry.instances = instData;

        VkAccelerationStructureBuildGeometryInfoKHR tlasBuildInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
        };
        tlasBuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlasBuildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlasBuildInfo.geometryCount = 1;
        tlasBuildInfo.pGeometries = &tlasGeom;

        VkAccelerationStructureBuildSizesInfoKHR tlasSizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
        };
        ctx.vkGetAccelerationStructureBuildSizesKHR(
            ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &tlasBuildInfo, &tlasInstances, &tlasSizes);

        tlas.buffer.create(ctx.allocator, tlasSizes.accelerationStructureSize,
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VMA_MEMORY_USAGE_GPU_ONLY);

        VkAccelerationStructureCreateInfoKHR tlasCreate{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR
        };
        tlasCreate.buffer = tlas.buffer.buffer;
        tlasCreate.size = tlasSizes.accelerationStructureSize;
        tlasCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        VK_CHECK(ctx.vkCreateAccelerationStructureKHR(ctx.device, &tlasCreate, nullptr, &tlas.handle),
                 "Create TLAS");

        VkAccelerationStructureDeviceAddressInfoKHR tlasAddrInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR
        };
        tlasAddrInfo.accelerationStructure = tlas.handle;
        tlas.address = ctx.vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &tlasAddrInfo);
        tlasBuildInfo.dstAccelerationStructure = tlas.handle;

        maxScratchSize = std::max(maxScratchSize, tlasSizes.buildScratchSize);

        // Shared aligned scratch buffer (reused sequentially with barriers)
        Buffer scratch;
        scratch.create(ctx.allocator, maxScratchSize + align,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                       VMA_MEMORY_USAGE_GPU_ONLY);
        const VkDeviceAddress scratchAddr = alignDeviceAddress(scratch.deviceAddress(ctx.device), align);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();

        // Build each BLAS sequentially reusing aligned scratch buffer
        VkMemoryBarrier2 asBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        asBar.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        asBar.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        asBar.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        asBar.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                              VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        VkDependencyInfo asDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        asDep.memoryBarrierCount = 1;
        asDep.pMemoryBarriers = &asBar;

        for(size_t i = 0; i < scene.meshAssets.size(); ++i) {
            if(!assetValid[i]) continue;
            buildInfos[i].scratchData.deviceAddress = scratchAddr;
            const VkAccelerationStructureBuildRangeInfoKHR* pRange = &ranges[i];
            ctx.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfos[i], &pRange);
            vkCmdPipelineBarrier2(cmd, &asDep);
        }

        // Build TLAS
        tlasBuildInfo.scratchData.deviceAddress = scratchAddr;
        VkAccelerationStructureBuildRangeInfoKHR tlasRange{tlasInstances, 0u, 0u, 0u};
        const VkAccelerationStructureBuildRangeInfoKHR* pTlasRange = &tlasRange;
        ctx.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlasBuildInfo, &pTlasRange);

        asBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        asBar.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier2(cmd, &asDep);

        ctx.endSingleTimeCommands(cmd);
        tlasReady = true;
        LOG_INFO("Hardware RT Acceleration Structures built (%u BLAS, %u TLAS instances).",
                 static_cast<uint32_t>(blases.size()), tlasInstances);
    }

    void RayTracingContext::execute(VkCommandBuffer cmd,
                                    VkImageView hdrView, VkSampler hdrSampler,
                                    VkImageView gbAlbedoView, VkImageView gbNormalView,
                                    VkImageView gbMetalView, VkImageView depthView,
                                    const Environment& env,
                                    VkBuffer cameraUBO, VkBuffer lightsUBO,
                                    const Scene& scene, const GpuScene& gpuScene,
                                    uint32_t frameIndex,
                                    const RayTracingSettings& settings)
    {
        if(!isReady()) return;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeline);

        VkDescriptorImageInfo img0{hdrSampler, hdrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img1{clampNearestSampler, gbAlbedoView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img2{clampNearestSampler, gbNormalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img3{clampNearestSampler, gbMetalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img4{clampNearestSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img5{env.irradiance.sampler, env.irradiance.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img6{env.reflection.sampler, env.reflection.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img7{env.brdf.sampler, env.brdf.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo outImg{VK_NULL_HANDLE, rtHdrImage.view, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
        };
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas.handle;

        VkDescriptorBufferInfo camBuf{cameraUBO, 0, sizeof(CameraUBO)};
        VkDescriptorBufferInfo lightBuf{lightsUBO, 0, sizeof(LightsUBO)};
        VkDescriptorBufferInfo vertBuf{scene.vertexBuffer.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo idxBuf{scene.indexBuffer.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo instBuf{gpuScene.instanceBufferHandle(), 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo matBuf{gpuScene.materialBufferHandle(), 0, VK_WHOLE_SIZE};

        std::array<VkWriteDescriptorSet, 16> w{};
        auto setImg = [&](uint32_t b, VkDescriptorImageInfo* info, VkDescriptorType type) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, b, 0, 1,
                    type, info, nullptr, nullptr};
        };
        auto setBuf = [&](uint32_t b, VkDescriptorBufferInfo* info, VkDescriptorType type) {
            w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, b, 0, 1,
                    type, nullptr, info, nullptr};
        };

        setImg(0, &img0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(1, &img1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(2, &img2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(3, &img3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(4, &img4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(5, &img5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(6, &img6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(7, &img7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        setImg(8, &outImg, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, VK_NULL_HANDLE, 9, 0, 1,
                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};

        setBuf(10, &camBuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        setBuf(11, &lightBuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        setBuf(12, &vertBuf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        setBuf(13, &idxBuf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        setBuf(14, &instBuf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        setBuf(15, &matBuf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipeLayout,
                               0, static_cast<uint32_t>(w.size()), w.data());

        RtPushConstants pc{};
        pc.screenParams = {
            static_cast<float>(extent.width),
            static_cast<float>(extent.height),
            1.0f / static_cast<float>(extent.width),
            1.0f / static_cast<float>(extent.height)
        };
        pc.frameIndex = frameIndex;
        pc.flags = (settings.rtShadows ? 1u : 0u) |
                   (settings.rtReflections ? 2u : 0u) |
                   (settings.rtAO ? 4u : 0u);
        pc.shadowSamples = static_cast<uint32_t>(std::clamp(settings.rtShadowSamples, 1, 4));
        pc.debugMode = static_cast<uint32_t>(std::clamp(settings.debugMode, 0, 3));
        pc.sunAngularRadius = settings.rtSunAngularRadius;
        pc.maxRoughness = settings.rtMaxRoughness;
        pc.reflectionStrength = settings.rtReflectionStrength;
        pc.aoRadius = settings.rtAoRadius;

        vkCmdPushConstants(cmd, rtPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (extent.width + 7u) / 8u, (extent.height + 7u) / 8u, 1u);
    }

} // namespace vpbr
