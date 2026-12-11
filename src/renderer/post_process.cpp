#include "renderer/post_process.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace vpbr {

    namespace {
        struct GtaoPush {
            glm::mat4 view;
            glm::mat4 invProj;
            glm::vec4 screenParams; // xy = size, zw = 1/size
            float radius;
            float strength;
            float nearPlane;
            float farPlane;
        };

        struct GtaoBlurPush {
            glm::vec4 screenParams;
            float nearPlane;
            float farPlane;
            uint32_t _pad0;
            uint32_t _pad1;
        };

        struct TaaPush {
            glm::mat4 invViewProj;
            glm::mat4 prevViewProj;
            glm::vec4 screenParams; // xy = size, zw = 1/size
            float blendFactor;
            uint32_t resetHistory;
            uint32_t _pad0;
            uint32_t _pad1;
        };

        struct BloomPush {
            glm::vec4 texelSize; // xy = 1/dstSize, zw = dstSize
            float threshold;
            float knee;
            float filterRadius;
            uint32_t mipLevel;
        };

        struct HistPush {
            glm::uvec2 size;
            float minLogLum;
            float invLogLumRange;
        };

        struct AdaptPush {
            uint32_t pixelCount;
            float minLogLum;
            float logLumRange;
            float timeCoeff;
            float keyValue;
            float minExposure;
            float maxExposure;
            uint32_t _pad;
        };

        VkPipeline createPushComputePipeline(VulkanContext& ctx,
                                             const std::filesystem::path& spvPath,
                                             const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                             uint32_t pushSize,
                                             VkDescriptorSetLayout& outSetLayout,
                                             VkPipelineLayout& outPipeLayout)
        {
            VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
            setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
            setInfo.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &outSetLayout),
                     "PostProcess set layout");

            VkPushConstantRange range{};
            range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            range.offset = 0;
            range.size = pushSize;

            VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plInfo.setLayoutCount = 1;
            plInfo.pSetLayouts = &outSetLayout;
            plInfo.pushConstantRangeCount = pushSize > 0 ? 1u : 0u;
            plInfo.pPushConstantRanges = pushSize > 0 ? &range : nullptr;
            VK_CHECK(vkCreatePipelineLayout(ctx.device, &plInfo, nullptr, &outPipeLayout),
                     "PostProcess pipeline layout");

            const auto code = readShaderFile(spvPath.string());
            VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mod.codeSize = code.size() * sizeof(uint32_t);
            mod.pCode = code.data();

            VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pi.layout = outPipeLayout;
            pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pi.stage.pNext = &mod;
            pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pi.stage.pName = "main";

            VkPipeline pipe = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipe),
                     "PostProcess compute pipeline");
            return pipe;
        }
    } // namespace

    void PostProcessStack::init(VulkanContext& ctx, VkExtent2D ext, const std::filesystem::path& shaderDir) {
        cleanup(ctx);

        VkSamplerCreateInfo linInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        linInfo.magFilter = VK_FILTER_LINEAR;
        linInfo.minFilter = VK_FILTER_LINEAR;
        linInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        linInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        linInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(ctx.device, &linInfo, nullptr, &clampLinearSampler), "Post linear sampler");

        VkSamplerCreateInfo nearInfo = linInfo;
        nearInfo.magFilter = VK_FILTER_NEAREST;
        nearInfo.minFilter = VK_FILTER_NEAREST;
        VK_CHECK(vkCreateSampler(ctx.device, &nearInfo, nullptr, &clampNearestSampler), "Post nearest sampler");

        histogramBuffer.create(ctx.allocator, EXPOSURE_HIST_BINS * sizeof(uint32_t),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VMA_MEMORY_USAGE_GPU_ONLY);
        exposureBuffer.createHostVisible(ctx.allocator, sizeof(float) * 4,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const float initExp[4] = {1.0f, 0.18f, 0.0f, 0.0f};
        exposureBuffer.upload(ctx.allocator, initExp, sizeof(initExp));

        createPipelines(ctx, shaderDir);
        createSizeDependentResources(ctx, ext);
    }

    void PostProcessStack::resize(VulkanContext& ctx, VkExtent2D ext) {
        destroySizeDependentResources(ctx);
        createSizeDependentResources(ctx, ext);
        historyValid = false;
    }

    void PostProcessStack::cleanup(VulkanContext& ctx) {
        destroySizeDependentResources(ctx);

        histogramBuffer.destroy(ctx.allocator);
        exposureBuffer.destroy(ctx.allocator);

        auto destroyP = [&](VkPipeline& p) { if(p) { vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; } };
        auto destroyL = [&](VkPipelineLayout& l) { if(l) { vkDestroyPipelineLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; } };
        auto destroyS = [&](VkDescriptorSetLayout& s) { if(s) { vkDestroyDescriptorSetLayout(ctx.device, s, nullptr); s = VK_NULL_HANDLE; } };

        destroyP(gtaoPipeline); destroyL(gtaoPipeLayout); destroyS(gtaoSetLayout);
        destroyP(gtaoBlurPipeline); destroyL(gtaoBlurPipeLayout); destroyS(gtaoBlurSetLayout);
        destroyP(taaPipeline); destroyL(taaPipeLayout); destroyS(taaSetLayout);
        destroyP(bloomDownPipeline); destroyP(bloomUpPipeline); destroyL(bloomPipeLayout); destroyS(bloomSetLayout);
        destroyP(histPipeline); destroyL(histPipeLayout); destroyS(histSetLayout);
        destroyP(adaptPipeline); destroyL(adaptPipeLayout); destroyS(adaptSetLayout);

        if(clampLinearSampler) { vkDestroySampler(ctx.device, clampLinearSampler, nullptr); clampLinearSampler = VK_NULL_HANDLE; }
        if(clampNearestSampler) { vkDestroySampler(ctx.device, clampNearestSampler, nullptr); clampNearestSampler = VK_NULL_HANDLE; }
    }

    void PostProcessStack::createSizeDependentResources(VulkanContext& ctx, VkExtent2D ext) {
        extent = {std::max(1u, ext.width), std::max(1u, ext.height)};

        const VkImageUsageFlags storageSampled =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        // GTAO raw & blurred
        gtaoRaw.create(ctx.allocator, extent.width, extent.height, VK_FORMAT_R16_SFLOAT, storageSampled, 1);
        gtaoRaw.createView(ctx.device, VK_FORMAT_R16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        gtaoBlur.create(ctx.allocator, extent.width, extent.height, VK_FORMAT_R16_SFLOAT, storageSampled, 1);
        gtaoBlur.createView(ctx.device, VK_FORMAT_R16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);

        // TAA ping-pong history buffers
        for(auto& h : taaHistory) {
            h.create(ctx.allocator, extent.width, extent.height, VK_FORMAT_R16G16B16A16_SFLOAT, storageSampled, 1);
            h.createView(ctx.device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        }

        // Bloom mip chain (half-res down to BLOOM_MAX_MIPS)
        const uint32_t bw = std::max(1u, extent.width / 2u);
        const uint32_t bh = std::max(1u, extent.height / 2u);
        const uint32_t maxPossible = 1u + static_cast<uint32_t>(std::floor(std::log2(std::max(bw, bh))));
        bloomMips = std::clamp(maxPossible, 1u, BLOOM_MAX_MIPS);

        bloomImage.create(ctx.allocator, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, storageSampled, bloomMips);
        bloomImage.createView(ctx.device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, bloomMips);

        bloomMipViews.resize(bloomMips);
        bloomMipExtents.resize(bloomMips);
        uint32_t mw = bw, mh = bh;
        for(uint32_t m = 0; m < bloomMips; ++m) {
            bloomMipExtents[m] = {mw, mh};
            bloomMipViews[m] = bloomImage.createSubresourceView(
                ctx.device, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_VIEW_TYPE_2D, m, 1, 0, 1);
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }

        // Initialize all post-process images to known layouts and clear values
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        std::array<VkImageMemoryBarrier2, 5> toClear{};
        auto fillBar = [&](uint32_t idx, VkImage img, uint32_t mips) {
            toClear[idx].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            toClear[idx].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            toClear[idx].srcAccessMask = VK_ACCESS_2_NONE;
            toClear[idx].dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            toClear[idx].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            toClear[idx].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toClear[idx].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toClear[idx].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toClear[idx].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toClear[idx].image = img;
            toClear[idx].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        };
        fillBar(0, gtaoRaw.image, 1);
        fillBar(1, gtaoBlur.image, 1);
        fillBar(2, taaHistory[0].image, 1);
        fillBar(3, taaHistory[1].image, 1);
        fillBar(4, bloomImage.image, bloomMips);

        VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep1.imageMemoryBarrierCount = static_cast<uint32_t>(toClear.size());
        dep1.pImageMemoryBarriers = toClear.data();
        vkCmdPipelineBarrier2(cmd, &dep1);

        const VkClearColorValue whiteClear = {{1.0f, 1.0f, 1.0f, 1.0f}};
        const VkClearColorValue zeroClear = {{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange singleRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkImageSubresourceRange bloomRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, bloomMips, 0, 1};

        vkCmdClearColorImage(cmd, gtaoRaw.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &whiteClear, 1, &singleRange);
        vkCmdClearColorImage(cmd, gtaoBlur.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &whiteClear, 1, &singleRange);
        vkCmdClearColorImage(cmd, taaHistory[0].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &singleRange);
        vkCmdClearColorImage(cmd, taaHistory[1].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &singleRange);
        vkCmdClearColorImage(cmd, bloomImage.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &bloomRange);

        for(auto& b : toClear) {
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        vkCmdPipelineBarrier2(cmd, &dep1);
        ctx.endSingleTimeCommands(cmd);
    }

    void PostProcessStack::destroySizeDependentResources(VulkanContext& ctx) {
        for(auto v : bloomMipViews) {
            if(v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        bloomMipViews.clear();
        bloomMipExtents.clear();
        bloomImage.destroy(ctx.allocator, ctx.device);
        for(auto& h : taaHistory) h.destroy(ctx.allocator, ctx.device);
        gtaoRaw.destroy(ctx.allocator, ctx.device);
        gtaoBlur.destroy(ctx.allocator, ctx.device);
    }

    void PostProcessStack::createPipelines(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        // 1. GTAO: 0=depth(sampler), 1=normal(sampler), 2=outAO(storage)
        gtaoPipeline = createPushComputePipeline(
            ctx, shaderDir / "gtao.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(GtaoPush), gtaoSetLayout, gtaoPipeLayout);

        // 2. GTAO Blur: 0=rawAO(sampler), 1=depth(sampler), 2=outBlur(storage)
        gtaoBlurPipeline = createPushComputePipeline(
            ctx, shaderDir / "gtao_blur.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(GtaoBlurPush), gtaoBlurSetLayout, gtaoBlurPipeLayout);

        // 3. TAA: 0=hdrCurr(sampler), 1=historyPrev(sampler), 2=depth(sampler), 3=historyOut(storage)
        taaPipeline = createPushComputePipeline(
            ctx, shaderDir / "taa.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(TaaPush), taaSetLayout, taaPipeLayout);

        // 4. Bloom Downsample & Upsample share layout: 0=src(sampler), 1=dst(storage)
        bloomDownPipeline = createPushComputePipeline(
            ctx, shaderDir / "bloom_downsample.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(BloomPush), bloomSetLayout, bloomPipeLayout);

        {
            const auto code = readShaderFile((shaderDir / "bloom_upsample.comp.spv").string());
            VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mod.codeSize = code.size() * sizeof(uint32_t);
            mod.pCode = code.data();
            VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pi.layout = bloomPipeLayout;
            pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pi.stage.pNext = &mod;
            pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pi.stage.pName = "main";
            VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &bloomUpPipeline),
                     "Bloom upsample pipeline");
        }

        // 5. Auto-Exposure Histogram: 0=hdr(sampler), 1=histogram(storage buffer)
        histPipeline = createPushComputePipeline(
            ctx, shaderDir / "auto_exposure_hist.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(HistPush), histSetLayout, histPipeLayout);

        // 6. Auto-Exposure Adapt: 0=histogram(storage), 1=exposure(storage)
        adaptPipeline = createPushComputePipeline(
            ctx, shaderDir / "auto_exposure_adapt.comp.spv",
            {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            },
            sizeof(AdaptPush), adaptSetLayout, adaptPipeLayout);
    }

    void PostProcessStack::execute(VkCommandBuffer cmd,
                                   VkImageView hdrView, VkSampler hdrSampler,
                                   VkImageView depthView, VkImageView normalView,
                                   const glm::mat4& view, const glm::mat4& proj,
                                   const glm::mat4& invViewProj, const glm::mat4& prevViewProj,
                                   float nearPlane, float farPlane, float dt,
                                   const PostProcessSettings& settings,
                                   bool captureMode, int debugView)
    {
        const uint32_t gx = (extent.width + 7u) / 8u;
        const uint32_t gy = (extent.height + 7u) / 8u;
        const glm::vec4 screenParams{
            static_cast<float>(extent.width),
            static_cast<float>(extent.height),
            1.0f / static_cast<float>(extent.width),
            1.0f / static_cast<float>(extent.height)
        };

        auto memBarrier = [&](VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                              VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = srcStage;
            b.srcAccessMask = srcAccess;
            b.dstStageMask = dstStage;
            b.dstAccessMask = dstAccess;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        };

        // ─── 1. GTAO + Bilateral Spatial Blur ───
        if(settings.gtaoEnabled && (debugView == 0 || settings.gtaoPreview)) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gtaoPipeline);
            VkDescriptorImageInfo depthInfo{clampNearestSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo normInfo{clampNearestSampler, normalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo rawOut{VK_NULL_HANDLE, gtaoRaw.view, VK_IMAGE_LAYOUT_GENERAL};

            std::array<VkWriteDescriptorSet, 3> w{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rawOut, nullptr, nullptr};
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gtaoPipeLayout,
                                   0, static_cast<uint32_t>(w.size()), w.data());

            GtaoPush gp{view, glm::inverse(proj), screenParams,
                        settings.gtaoRadius, settings.gtaoStrength, nearPlane, farPlane};
            vkCmdPushConstants(cmd, gtaoPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            vkCmdDispatch(cmd, gx, gy, 1u);

            memBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            // Bilateral blur reads gtaoRaw in GENERAL layout -> writes gtaoBlur in GENERAL layout
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gtaoBlurPipeline);
            VkDescriptorImageInfo rawIn{clampLinearSampler, gtaoRaw.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo blurOut{VK_NULL_HANDLE, gtaoBlur.view, VK_IMAGE_LAYOUT_GENERAL};
            w[0].pImageInfo = &rawIn;
            w[1].pImageInfo = &depthInfo;
            w[2].pImageInfo = &blurOut;
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gtaoBlurPipeLayout,
                                   0, static_cast<uint32_t>(w.size()), w.data());

            GtaoBlurPush bp{screenParams, nearPlane, farPlane, 0u, 0u};
            vkCmdPushConstants(cmd, gtaoBlurPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
            vkCmdDispatch(cmd, gx, gy, 1u);
        }

        // ─── 2. Temporal Anti-Aliasing (TAA) ───
        const bool runTaa = settings.taaEnabled && !captureMode && debugView == 0;
        lastRanTaa = runTaa;
        VkImageView postInputView = hdrView;
        VkImageLayout postInputLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        if(runTaa) {
            const uint32_t prevIdx = 1u - taaWriteIdx;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaPipeline);

            VkDescriptorImageInfo currInfo{hdrSampler, hdrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo prevInfo{clampLinearSampler, taaHistory[prevIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo depthInfo{clampNearestSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo outInfo{VK_NULL_HANDLE, taaHistory[taaWriteIdx].view, VK_IMAGE_LAYOUT_GENERAL};

            std::array<VkWriteDescriptorSet, 4> w{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &currInfo, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevInfo, nullptr, nullptr};
            w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
            w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &outInfo, nullptr, nullptr};
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaPipeLayout,
                                   0, static_cast<uint32_t>(w.size()), w.data());

            TaaPush tp{invViewProj, prevViewProj, screenParams,
                       settings.taaBlend, historyValid ? 0u : 1u, 0u, 0u};
            vkCmdPushConstants(cmd, taaPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tp), &tp);
            vkCmdDispatch(cmd, gx, gy, 1u);

            memBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            postInputView = taaHistory[taaWriteIdx].view;
            postInputLayout = VK_IMAGE_LAYOUT_GENERAL;
            historyValid = true;
        } else {
            historyValid = false;
        }

        // ─── 3. Physical Dual-Filter HDR Bloom (Downsample + Tent Upsample) ───
        if(settings.bloomEnabled && debugView == 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomDownPipeline);
            for(uint32_t m = 0; m < bloomMips; ++m) {
                VkDescriptorImageInfo srcInfo{
                    clampLinearSampler,
                    (m == 0) ? postInputView : bloomMipViews[m - 1],
                    (m == 0) ? postInputLayout : VK_IMAGE_LAYOUT_GENERAL
                };
                VkDescriptorImageInfo dstInfo{VK_NULL_HANDLE, bloomMipViews[m], VK_IMAGE_LAYOUT_GENERAL};

                std::array<VkWriteDescriptorSet, 2> w{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &srcInfo, nullptr, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dstInfo, nullptr, nullptr};
                vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipeLayout,
                                       0, static_cast<uint32_t>(w.size()), w.data());

                const auto& me = bloomMipExtents[m];
                BloomPush bp{
                    {1.0f / static_cast<float>(me.width), 1.0f / static_cast<float>(me.height),
                     static_cast<float>(me.width), static_cast<float>(me.height)},
                    settings.bloomThreshold, settings.bloomKnee, settings.bloomRadius, m
                };
                vkCmdPushConstants(cmd, bloomPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
                vkCmdDispatch(cmd, (me.width + 7u) / 8u, (me.height + 7u) / 8u, 1u);

                memBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomUpPipeline);
            for(int m = static_cast<int>(bloomMips) - 2; m >= 0; --m) {
                VkDescriptorImageInfo srcInfo{clampLinearSampler, bloomMipViews[m + 1], VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo dstInfo{VK_NULL_HANDLE, bloomMipViews[m], VK_IMAGE_LAYOUT_GENERAL};

                std::array<VkWriteDescriptorSet, 2> w{};
                w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &srcInfo, nullptr, nullptr};
                w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dstInfo, nullptr, nullptr};
                vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipeLayout,
                                       0, static_cast<uint32_t>(w.size()), w.data());

                const auto& me = bloomMipExtents[m];
                BloomPush bp{
                    {1.0f / static_cast<float>(me.width), 1.0f / static_cast<float>(me.height),
                     static_cast<float>(me.width), static_cast<float>(me.height)},
                    settings.bloomThreshold, settings.bloomKnee, settings.bloomRadius, static_cast<uint32_t>(m)
                };
                vkCmdPushConstants(cmd, bloomPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp), &bp);
                vkCmdDispatch(cmd, (me.width + 7u) / 8u, (me.height + 7u) / 8u, 1u);

                if(m > 0) {
                    memBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
                }
            }
        }

        // ─── 4. Compute Log-Luminance Histogram Auto-Exposure ───
        if(settings.autoExposureEnabled && !captureMode && debugView == 0) {
            vkCmdFillBuffer(cmd, histogramBuffer.buffer, 0, EXPOSURE_HIST_BINS * sizeof(uint32_t), 0u);
            memBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, histPipeline);
            VkDescriptorImageInfo hdrIn{clampLinearSampler, postInputView, postInputLayout};
            VkDescriptorBufferInfo histBuf{histogramBuffer.buffer, 0, EXPOSURE_HIST_BINS * sizeof(uint32_t)};
            std::array<VkWriteDescriptorSet, 2> hw{};
            hw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdrIn, nullptr, nullptr};
            hw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &histBuf, nullptr};
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, histPipeLayout,
                                   0, static_cast<uint32_t>(hw.size()), hw.data());

            HistPush hp{{extent.width, extent.height}, -8.0f, 1.0f / 14.0f};
            vkCmdPushConstants(cmd, histPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp), &hp);
            vkCmdDispatch(cmd, (extent.width + 15u) / 16u, (extent.height + 15u) / 16u, 1u);

            memBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, adaptPipeline);
            VkDescriptorBufferInfo expBuf{exposureBuffer.buffer, 0, sizeof(float) * 4};
            std::array<VkWriteDescriptorSet, 2> aw{};
            aw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &histBuf, nullptr};
            aw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &expBuf, nullptr};
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, adaptPipeLayout,
                                   0, static_cast<uint32_t>(aw.size()), aw.data());

            const float coeff = 1.0f - std::exp(-std::clamp(dt, 0.001f, 0.1f) * settings.autoExposureSpeed);
            AdaptPush ap{extent.width * extent.height, -8.0f, 14.0f, coeff,
                         settings.autoExposureKey, 0.125f, 8.0f, 0u};
            vkCmdPushConstants(cmd, adaptPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
        }

        // TAA ping-pong index is flipped at start of next frame via flipTaaHistory()
    }

} // namespace vpbr
