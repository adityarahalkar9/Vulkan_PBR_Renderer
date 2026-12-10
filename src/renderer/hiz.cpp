#include "renderer/hiz.h"
#include "utils/vulkanutils.h"
#include "utils/logger.h"

#include <algorithm>
#include <array>

namespace vpbr {

    namespace {
        struct HiZPushConstants {
            int32_t srcWidth;
            int32_t srcHeight;
            int32_t dstWidth;
            int32_t dstHeight;
        };
    } // namespace

    void HiZPyramid::init(VulkanContext& ctx, VkExtent2D depthExtent, const std::filesystem::path& shaderDir) {
        VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = VK_LOD_CLAMP_NONE;
        VK_CHECK(vkCreateSampler(ctx.device, &samplerInfo, nullptr, &hizSampler),
                 "Failed to create Hi-Z sampler");

        createPipeline(ctx, shaderDir);
        createImage(ctx, depthExtent);
    }

    void HiZPyramid::resize(VulkanContext& ctx, VkExtent2D depthExtent) {
        destroyImage(ctx);
        createImage(ctx, depthExtent);
    }

    void HiZPyramid::cleanup(VulkanContext& ctx) {
        destroyImage(ctx);
        if(pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx.device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if(pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if(setLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, setLayout, nullptr);
            setLayout = VK_NULL_HANDLE;
        }
        if(hizSampler != VK_NULL_HANDLE) {
            vkDestroySampler(ctx.device, hizSampler, nullptr);
            hizSampler = VK_NULL_HANDLE;
        }
    }

    void HiZPyramid::destroyImage(VulkanContext& ctx) {
        for(auto view : mipViews) {
            if(view != VK_NULL_HANDLE) vkDestroyImageView(ctx.device, view, nullptr);
        }
        mipViews.clear();
        if(hizFullView != VK_NULL_HANDLE) {
            vkDestroyImageView(ctx.device, hizFullView, nullptr);
            hizFullView = VK_NULL_HANDLE;
        }
        if(hizImage != VK_NULL_HANDLE) {
            vmaDestroyImage(ctx.allocator, hizImage, hizAllocation);
            hizImage = VK_NULL_HANDLE;
            hizAllocation = VK_NULL_HANDLE;
        }
        hizWidth = 0;
        hizHeight = 0;
        mips = 0;
        valid = false;
    }

    void HiZPyramid::createImage(VulkanContext& ctx, VkExtent2D depthExtent) {
        hizWidth = std::max(1u, depthExtent.width / 2u);
        hizHeight = std::max(1u, depthExtent.height / 2u);
        mips = computeHiZMipCount(hizWidth, hizHeight);
        valid = false;

        VkImageCreateInfo imgInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        imgInfo.imageType = VK_IMAGE_TYPE_2D;
        imgInfo.format = VK_FORMAT_R32_SFLOAT;
        imgInfo.extent = {hizWidth, hizHeight, 1};
        imgInfo.mipLevels = mips;
        imgInfo.arrayLayers = 1;
        imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imgInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

        VK_CHECK(vmaCreateImage(ctx.allocator, &imgInfo, &allocInfo, &hizImage, &hizAllocation, nullptr),
                 "Failed to create Hi-Z pyramid image");

        VkImageViewCreateInfo fullInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        fullInfo.image = hizImage;
        fullInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        fullInfo.format = VK_FORMAT_R32_SFLOAT;
        fullInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        VK_CHECK(vkCreateImageView(ctx.device, &fullInfo, nullptr, &hizFullView),
                 "Failed to create Hi-Z full view");

        mipViews.resize(mips, VK_NULL_HANDLE);
        for(uint32_t m = 0; m < mips; ++m) {
            VkImageViewCreateInfo mipInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            mipInfo.image = hizImage;
            mipInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            mipInfo.format = VK_FORMAT_R32_SFLOAT;
            mipInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
            VK_CHECK(vkCreateImageView(ctx.device, &mipInfo, nullptr, &mipViews[m]),
                     "Failed to create Hi-Z mip view");
        }

        // Transition all mips to SHADER_READ_ONLY_OPTIMAL so RenderGraph imports cleanly on frame 0
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = hizImage;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};

        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
        ctx.endSingleTimeCommands(cmd);
    }

    void HiZPyramid::createPipeline(VulkanContext& ctx, const std::filesystem::path& shaderDir) {
        std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
        setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        setInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &setLayout),
                 "Failed to create Hi-Z descriptor set layout");

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = sizeof(HiZPushConstants);

        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &pipelineLayout),
                 "Failed to create Hi-Z pipeline layout");

        const auto code = readShaderFile((shaderDir / "hiz_reduce.comp.spv").string());
        VkShaderModuleCreateInfo modInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        modInfo.codeSize = code.size() * sizeof(uint32_t);
        modInfo.pCode = code.data();

        VkComputePipelineCreateInfo pipeInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeInfo.layout = pipelineLayout;
        pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeInfo.stage.pNext = &modInfo;
        pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeInfo.stage.pName = "main";

        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline),
                 "Failed to create Hi-Z compute pipeline");
    }

    void HiZPyramid::build(VkCommandBuffer cmd, VkImageView depthView, VkExtent2D depthExtent) {
        if(pipeline == VK_NULL_HANDLE || hizImage == VK_NULL_HANDLE) return;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

        uint32_t srcW = depthExtent.width;
        uint32_t srcH = depthExtent.height;
        uint32_t dstW = hizWidth;
        uint32_t dstH = hizHeight;

        for(uint32_t m = 0; m < mips; ++m) {
            VkDescriptorImageInfo srcInfo{};
            srcInfo.sampler = hizSampler;
            srcInfo.imageView = (m == 0) ? depthView : mipViews[m - 1];
            srcInfo.imageLayout = (m == 0) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;

            VkDescriptorImageInfo dstInfo{};
            dstInfo.imageView = mipViews[m];
            dstInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            std::array<VkWriteDescriptorSet, 2> writes{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[0].pImageInfo = &srcInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[1].pImageInfo = &dstInfo;

            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout,
                                   0, static_cast<uint32_t>(writes.size()), writes.data());

            HiZPushConstants pc{
                static_cast<int32_t>(srcW), static_cast<int32_t>(srcH),
                static_cast<int32_t>(dstW), static_cast<int32_t>(dstH)
            };
            vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

            vkCmdDispatch(cmd, (dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u);

            if(m + 1 < mips) {
                VkImageMemoryBarrier2 mipBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                mipBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mipBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mipBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mipBarrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                mipBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                mipBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                mipBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                mipBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                mipBarrier.image = hizImage;
                mipBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};

                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &mipBarrier;
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            srcW = dstW;
            srcH = dstH;
            dstW = std::max(1u, dstW / 2u);
            dstH = std::max(1u, dstH / 2u);
        }

        valid = true;
    }

} // namespace vpbr
