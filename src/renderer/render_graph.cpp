#include "renderer/render_graph.h"
#include "renderer/gpu_timer.h"

#include <stdexcept>

namespace vpbr {

    namespace {
        struct ImageSyncState {
            VkImageLayout layout;
            VkPipelineStageFlags2 stage;
            VkAccessFlags2 access;
        };

        ImageSyncState stateForImageUsage(RGImageUsage usage) {
            switch(usage) {
                case RGImageUsage::ColorAttachmentWrite:
                    return {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT};
                case RGImageUsage::DepthAttachmentWrite:
                    return {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT};
                case RGImageUsage::LocalReadAttachment:
                    return {VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT};
                case RGImageUsage::DepthLocalReadAttachment:
                    return {VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT};
                case RGImageUsage::FragmentShaderRead:
                    return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
                case RGImageUsage::DepthShaderRead:
                    return {VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
                case RGImageUsage::ComputeShaderRead:
                    return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
                case RGImageUsage::ComputeStorageWrite:
                    return {VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
                case RGImageUsage::TransferSrc:
                    return {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_READ_BIT};
                case RGImageUsage::TransferDst:
                    return {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT};
                case RGImageUsage::Present:
                    return {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_ACCESS_2_NONE};
                case RGImageUsage::Undefined:
                default:
                    return {VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_PIPELINE_STAGE_2_NONE,
                            VK_ACCESS_2_NONE};
            }
        }

        struct BufferSyncState {
            VkPipelineStageFlags2 stage;
            VkAccessFlags2 access;
        };

        BufferSyncState stateForBufferUsage(RGBufferUsage usage) {
            switch(usage) {
                case RGBufferUsage::IndirectRead:
                    return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
                case RGBufferUsage::StorageRead:
                    return {VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
                case RGBufferUsage::StorageWrite:
                    return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
                case RGBufferUsage::VertexIndexRead:
                    return {VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
                            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT};
                case RGBufferUsage::TransferSrc:
                    return {VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
                case RGBufferUsage::TransferDst:
                    return {VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
                case RGBufferUsage::Undefined:
                default:
                    return {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
            }
        }

        bool isWriteAccess(VkAccessFlags2 access) {
            constexpr VkAccessFlags2 kWriteMask =
                VK_ACCESS_2_SHADER_WRITE_BIT |
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_WRITE_BIT |
                VK_ACCESS_2_MEMORY_WRITE_BIT;
            return (access & kWriteMask) != 0;
        }
    } // namespace

    void RGPassBuilder::read(RGImageHandle image, RGImageUsage usage) {
        imageAccesses.push_back({image, usage, false});
    }

    void RGPassBuilder::write(RGImageHandle image, RGImageUsage usage) {
        imageAccesses.push_back({image, usage, true});
    }

    void RGPassBuilder::read(RGBufferHandle buffer, RGBufferUsage usage) {
        bufferAccesses.push_back({buffer, usage, false});
    }

    void RGPassBuilder::write(RGBufferHandle buffer, RGBufferUsage usage) {
        bufferAccesses.push_back({buffer, usage, true});
    }

    void RenderGraph::reset() {
        images.clear();
        buffers.clear();
        passes.clear();
        finalImageBarriers.clear();
        compiled = false;
    }

    RGImageHandle RenderGraph::importImage(const RGImageImport& info) {
        ImageNode node{};
        node.info = info;
        node.currentLayout = info.initialLayout;
        node.currentStage = info.initialStage;
        node.currentAccess = info.initialAccess;
        const uint32_t idx = static_cast<uint32_t>(images.size());
        images.push_back(node);
        return {idx};
    }

    RGBufferHandle RenderGraph::importBuffer(const RGBufferImport& info) {
        BufferNode node{};
        node.info = info;
        node.currentStage = info.initialStage;
        node.currentAccess = info.initialAccess;
        const uint32_t idx = static_cast<uint32_t>(buffers.size());
        buffers.push_back(node);
        return {idx};
    }

    void RenderGraph::addPass(std::string_view name, SetupFn setup, ExecuteFn execute) {
        CompiledPass pass{};
        pass.name = std::string(name);
        pass.execute = std::move(execute);
        if(setup) setup(pass.builder);
        passes.push_back(std::move(pass));
        compiled = false;
    }

    void RenderGraph::compile() {
        finalImageBarriers.clear();
        for(auto& img : images) {
            img.currentLayout = img.info.initialLayout;
            img.currentStage = img.info.initialStage;
            img.currentAccess = img.info.initialAccess;
        }
        for(auto& buf : buffers) {
            buf.currentStage = buf.info.initialStage;
            buf.currentAccess = buf.info.initialAccess;
        }

        for(auto& pass : passes) {
            pass.imageBarriers.clear();
            pass.bufferBarriers.clear();

            for(const auto& acc : pass.builder.imageAccesses) {
                if(!acc.handle.valid() || acc.handle.index >= images.size()) continue;
                auto& node = images[acc.handle.index];
                const auto target = stateForImageUsage(acc.usage);

                const bool layoutChanged = (node.currentLayout != target.layout);
                const bool hazard = isWriteAccess(node.currentAccess) || acc.isWrite;
                const bool stageUncovered = ((node.currentStage & target.stage) != target.stage) ||
                                            ((node.currentAccess & target.access) != target.access);

                if(layoutChanged || hazard || stageUncovered) {
                    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    b.srcStageMask = node.currentStage != VK_PIPELINE_STAGE_2_NONE
                        ? node.currentStage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    b.srcAccessMask = node.currentAccess;
                    b.dstStageMask = target.stage;
                    b.dstAccessMask = target.access;
                    b.oldLayout = node.currentLayout;
                    b.newLayout = target.layout;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = node.info.image;
                    b.subresourceRange = {node.info.aspect, 0, node.info.mipLevels, 0, node.info.layerCount};
                    pass.imageBarriers.push_back(b);

                    node.currentLayout = target.layout;
                    node.currentStage = target.stage;
                    node.currentAccess = target.access;
                } else {
                    node.currentStage |= target.stage;
                    node.currentAccess |= target.access;
                }
            }

            for(const auto& acc : pass.builder.bufferAccesses) {
                if(!acc.handle.valid() || acc.handle.index >= buffers.size()) continue;
                auto& node = buffers[acc.handle.index];
                const auto target = stateForBufferUsage(acc.usage);

                const bool hazard = isWriteAccess(node.currentAccess) || acc.isWrite;
                if(hazard) {
                    VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
                    b.srcStageMask = node.currentStage != VK_PIPELINE_STAGE_2_NONE
                        ? node.currentStage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                    b.srcAccessMask = node.currentAccess;
                    b.dstStageMask = target.stage;
                    b.dstAccessMask = target.access;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.buffer = node.info.buffer;
                    b.offset = 0;
                    b.size = node.info.size > 0 ? node.info.size : VK_WHOLE_SIZE;
                    pass.bufferBarriers.push_back(b);

                    node.currentStage = target.stage;
                    node.currentAccess = target.access;
                } else {
                    node.currentStage |= target.stage;
                    node.currentAccess |= target.access;
                }
            }
        }

        for(auto& node : images) {
            if(node.info.finalLayout != VK_IMAGE_LAYOUT_UNDEFINED &&
               node.currentLayout != node.info.finalLayout)
            {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = node.currentStage != VK_PIPELINE_STAGE_2_NONE
                    ? node.currentStage : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                b.srcAccessMask = node.currentAccess;
                b.dstStageMask = node.info.finalStage != VK_PIPELINE_STAGE_2_NONE
                    ? node.info.finalStage : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                b.dstAccessMask = node.info.finalAccess;
                b.oldLayout = node.currentLayout;
                b.newLayout = node.info.finalLayout;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = node.info.image;
                b.subresourceRange = {node.info.aspect, 0, node.info.mipLevels, 0, node.info.layerCount};
                finalImageBarriers.push_back(b);
            }
        }

        compiled = true;
    }

    void RenderGraph::execute(VkCommandBuffer cmd, GpuTimer* timer, uint32_t frameSlot) {
        if(!compiled) compile();

        for(const auto& pass : passes) {
            if(!pass.imageBarriers.empty() || !pass.bufferBarriers.empty()) {
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = static_cast<uint32_t>(pass.imageBarriers.size());
                dep.pImageMemoryBarriers = pass.imageBarriers.data();
                dep.bufferMemoryBarrierCount = static_cast<uint32_t>(pass.bufferBarriers.size());
                dep.pBufferMemoryBarriers = pass.bufferBarriers.data();
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            uint32_t timerIdx = UINT32_MAX;
            if(timer) timerIdx = timer->beginPass(cmd, frameSlot, pass.name);
            if(pass.execute) pass.execute(cmd);
            if(timer && timerIdx != UINT32_MAX) timer->endPass(cmd, frameSlot, timerIdx);
        }

        if(!finalImageBarriers.empty()) {
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(finalImageBarriers.size());
            dep.pImageMemoryBarriers = finalImageBarriers.data();
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

} // namespace vpbr
