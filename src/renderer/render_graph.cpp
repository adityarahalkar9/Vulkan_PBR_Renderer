#include "renderer/render_graph.h"
#include "renderer/gpu_timer.h"

#include <stdexcept>

namespace vpbr {

    namespace {
        struct ImageState {
            VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
            VkAccessFlags2 access = VK_ACCESS_2_NONE;
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
            bool isWrite = false;
        };

        struct BufferState {
            VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
            VkAccessFlags2 access = VK_ACCESS_2_NONE;
            bool isWrite = false;
        };

        ImageState mapImageUsage(RGImageUsage usage) {
            switch(usage) {
                case RGImageUsage::Undefined:
                    return {};
                case RGImageUsage::ColorAttachmentWrite:
                    return {
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        true
                    };
                case RGImageUsage::DepthAttachmentWrite:
                    return {
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        true
                    };
                case RGImageUsage::FragmentShaderRead:
                    return {
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        false
                    };
                case RGImageUsage::DepthShaderRead:
                    return {
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        false
                    };
                case RGImageUsage::ComputeShaderRead:
                    return {
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        false
                    };
                case RGImageUsage::ComputeStorageWrite:
                    return {
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL,
                        true
                    };
                case RGImageUsage::TransferSrc:
                    return {
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        false
                    };
                case RGImageUsage::TransferDst:
                    return {
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        true
                    };
                case RGImageUsage::Present:
                    return {
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_NONE,
                        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                        false
                    };
            }
            return {};
        }

        BufferState mapBufferUsage(RGBufferUsage usage) {
            switch(usage) {
                case RGBufferUsage::Undefined:
                    return {};
                case RGBufferUsage::IndirectRead:
                    return {
                        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                        false
                    };
                case RGBufferUsage::StorageRead:
                    return {
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                        false
                    };
                case RGBufferUsage::StorageWrite:
                    return {
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        true
                    };
                case RGBufferUsage::VertexIndexRead:
                    return {
                        VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,
                        VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT,
                        false
                    };
                case RGBufferUsage::TransferSrc:
                    return {
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                        false
                    };
                case RGBufferUsage::TransferDst:
                    return {
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        true
                    };
            }
            return {};
        }

        bool isWriteAccessMask(VkAccessFlags2 access) {
            constexpr VkAccessFlags2 writeMask =
                VK_ACCESS_2_SHADER_WRITE_BIT |
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_WRITE_BIT |
                VK_ACCESS_2_HOST_WRITE_BIT |
                VK_ACCESS_2_MEMORY_WRITE_BIT;
            return (access & writeMask) != 0;
        }
    } // namespace

    void RGPassBuilder::read(RGImageHandle image, RGImageUsage usage) {
        if(image.valid()) imageAccesses.push_back({image, usage, false});
    }

    void RGPassBuilder::write(RGImageHandle image, RGImageUsage usage) {
        if(image.valid()) imageAccesses.push_back({image, usage, true});
    }

    void RGPassBuilder::read(RGBufferHandle buffer, RGBufferUsage usage) {
        if(buffer.valid()) bufferAccesses.push_back({buffer, usage, false});
    }

    void RGPassBuilder::write(RGBufferHandle buffer, RGBufferUsage usage) {
        if(buffer.valid()) bufferAccesses.push_back({buffer, usage, true});
    }

    void RenderGraph::reset() {
        images.clear();
        buffers.clear();
        passes.clear();
        finalImageBarriers.clear();
        compiled = false;
    }

    RGImageHandle RenderGraph::importImage(const RGImageImport& info) {
        RGImageHandle handle{static_cast<uint32_t>(images.size())};
        ImageNode node{};
        node.info = info;
        node.currentLayout = info.initialLayout;
        node.currentStage = info.initialStage;
        node.currentAccess = info.initialAccess;
        images.push_back(node);
        return handle;
    }

    RGBufferHandle RenderGraph::importBuffer(const RGBufferImport& info) {
        RGBufferHandle handle{static_cast<uint32_t>(buffers.size())};
        BufferNode node{};
        node.info = info;
        node.currentStage = info.initialStage;
        node.currentAccess = info.initialAccess;
        buffers.push_back(node);
        return handle;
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

        for(auto& pass : passes) {
            pass.imageBarriers.clear();
            pass.bufferBarriers.clear();

            for(const auto& req : pass.builder.imageAccesses) {
                if(req.handle.index >= images.size())
                    throw std::out_of_range("RenderGraph: invalid image handle");
                auto& node = images[req.handle.index];
                const ImageState dst = mapImageUsage(req.usage);

                const bool layoutChanged = node.currentLayout != dst.layout;
                const bool prevWasWrite = isWriteAccessMask(node.currentAccess);
                const bool writeAfterRead = (req.isWrite || dst.isWrite) && (node.currentStage != VK_PIPELINE_STAGE_2_NONE);

                if(layoutChanged || prevWasWrite || writeAfterRead) {
                    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    barrier.srcStageMask = node.currentStage;
                    barrier.srcAccessMask = node.currentAccess;
                    barrier.dstStageMask = dst.stage;
                    barrier.dstAccessMask = dst.access;
                    barrier.oldLayout = node.currentLayout;
                    barrier.newLayout = dst.layout;
                    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.image = node.info.image;
                    barrier.subresourceRange = {
                        node.info.aspect, 0, node.info.mipLevels, 0, node.info.layerCount
                    };
                    pass.imageBarriers.push_back(barrier);
                }

                node.currentLayout = dst.layout;
                node.currentStage = dst.stage;
                node.currentAccess = dst.access;
            }

            for(const auto& req : pass.builder.bufferAccesses) {
                if(req.handle.index >= buffers.size())
                    throw std::out_of_range("RenderGraph: invalid buffer handle");
                auto& node = buffers[req.handle.index];
                const BufferState dst = mapBufferUsage(req.usage);

                const bool prevWasWrite = isWriteAccessMask(node.currentAccess);
                const bool writeAfterRead = (req.isWrite || dst.isWrite) && (node.currentStage != VK_PIPELINE_STAGE_2_NONE);

                if(prevWasWrite || writeAfterRead) {
                    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
                    barrier.srcStageMask = node.currentStage;
                    barrier.srcAccessMask = node.currentAccess;
                    barrier.dstStageMask = dst.stage;
                    barrier.dstAccessMask = dst.access;
                    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = node.info.buffer;
                    barrier.offset = 0;
                    barrier.size = node.info.size ? node.info.size : VK_WHOLE_SIZE;
                    pass.bufferBarriers.push_back(barrier);
                }

                node.currentStage = dst.stage;
                node.currentAccess = dst.access;
            }
        }

        for(auto& node : images) {
            if(node.info.finalLayout == VK_IMAGE_LAYOUT_UNDEFINED) continue;
            if(node.currentLayout != node.info.finalLayout || isWriteAccessMask(node.currentAccess)) {
                VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                barrier.srcStageMask = node.currentStage;
                barrier.srcAccessMask = node.currentAccess;
                barrier.dstStageMask = node.info.finalStage;
                barrier.dstAccessMask = node.info.finalAccess;
                barrier.oldLayout = node.currentLayout;
                barrier.newLayout = node.info.finalLayout;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.image = node.info.image;
                barrier.subresourceRange = {
                    node.info.aspect, 0, node.info.mipLevels, 0, node.info.layerCount
                };
                finalImageBarriers.push_back(barrier);
                node.currentLayout = node.info.finalLayout;
            }
        }

        compiled = true;
    }

    void RenderGraph::execute(VkCommandBuffer cmd, GpuTimer* timer, uint32_t frameSlot) {
        if(!compiled) compile();

        if(timer) timer->beginFrame(cmd, frameSlot);

        for(const auto& pass : passes) {
            if(!pass.imageBarriers.empty() || !pass.bufferBarriers.empty()) {
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = static_cast<uint32_t>(pass.imageBarriers.size());
                dep.pImageMemoryBarriers = pass.imageBarriers.data();
                dep.bufferMemoryBarrierCount = static_cast<uint32_t>(pass.bufferBarriers.size());
                dep.pBufferMemoryBarriers = pass.bufferBarriers.data();
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            const uint32_t timerIdx = timer ? timer->beginPass(cmd, frameSlot, pass.name) : UINT32_MAX;
            if(pass.execute) pass.execute(cmd);
            if(timer) timer->endPass(cmd, frameSlot, timerIdx);
        }

        if(!finalImageBarriers.empty()) {
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(finalImageBarriers.size());
            dep.pImageMemoryBarriers = finalImageBarriers.data();
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        if(timer) timer->finishFrame(frameSlot);
    }

} // namespace vpbr
