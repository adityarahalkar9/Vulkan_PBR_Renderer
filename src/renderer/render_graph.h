#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace vpbr {

    struct GpuTimer;

    struct RGImageHandle {
        uint32_t index = UINT32_MAX;
        bool valid() const { return index != UINT32_MAX; }
        bool operator==(const RGImageHandle&) const = default;
    };

    struct RGBufferHandle {
        uint32_t index = UINT32_MAX;
        bool valid() const { return index != UINT32_MAX; }
        bool operator==(const RGBufferHandle&) const = default;
    };

    enum class RGImageUsage {
        Undefined,
        ColorAttachmentWrite,
        DepthAttachmentWrite,
        LocalReadAttachment,
        DepthLocalReadAttachment,
        FragmentShaderRead,
        DepthShaderRead,
        ComputeShaderRead,
        ComputeStorageWrite,
        TransferSrc,
        TransferDst,
        Present
    };

    enum class RGBufferUsage {
        Undefined,
        IndirectRead,
        StorageRead,
        StorageWrite,
        VertexIndexRead,
        TransferSrc,
        TransferDst
    };

    struct RGImageImport {
        std::string_view name;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t mipLevels = 1;
        uint32_t layerCount = 1;
        VkImageLayout initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 initialStage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 initialAccess = VK_ACCESS_2_NONE;
        VkImageLayout finalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 finalStage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 finalAccess = VK_ACCESS_2_NONE;
    };

    struct RGBufferImport {
        std::string_view name;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkPipelineStageFlags2 initialStage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 initialAccess = VK_ACCESS_2_NONE;
    };

    class RenderGraph;

    class RGPassBuilder {
    public:
        void read(RGImageHandle image, RGImageUsage usage);
        void write(RGImageHandle image, RGImageUsage usage);
        void read(RGBufferHandle buffer, RGBufferUsage usage);
        void write(RGBufferHandle buffer, RGBufferUsage usage);

    private:
        friend class RenderGraph;
        struct ImageAccess {
            RGImageHandle handle;
            RGImageUsage usage;
            bool isWrite = false;
        };
        struct BufferAccess {
            RGBufferHandle handle;
            RGBufferUsage usage;
            bool isWrite = false;
        };
        std::vector<ImageAccess> imageAccesses;
        std::vector<BufferAccess> bufferAccesses;
    };

    class RenderGraph {
    public:
        using SetupFn = std::function<void(RGPassBuilder&)>;
        using ExecuteFn = std::function<void(VkCommandBuffer)>;

        void reset();

        RGImageHandle importImage(const RGImageImport& info);
        RGBufferHandle importBuffer(const RGBufferImport& info);

        void addPass(std::string_view name, SetupFn setup, ExecuteFn execute);

        void compile();
        void execute(VkCommandBuffer cmd, GpuTimer* timer = nullptr, uint32_t frameSlot = 0);

        size_t passCount() const { return passes.size(); }
        size_t passImageBarrierCount(size_t passIndex) const { return passes[passIndex].imageBarriers.size(); }
        const std::vector<VkImageMemoryBarrier2>& getFinalImageBarriers() const { return finalImageBarriers; }

    private:
        struct ImageNode {
            RGImageImport info;
            VkImageLayout currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkPipelineStageFlags2 currentStage = VK_PIPELINE_STAGE_2_NONE;
            VkAccessFlags2 currentAccess = VK_ACCESS_2_NONE;
        };

        struct BufferNode {
            RGBufferImport info;
            VkPipelineStageFlags2 currentStage = VK_PIPELINE_STAGE_2_NONE;
            VkAccessFlags2 currentAccess = VK_ACCESS_2_NONE;
        };

        struct CompiledPass {
            std::string name;
            RGPassBuilder builder;
            ExecuteFn execute;
            std::vector<VkImageMemoryBarrier2> imageBarriers;
            std::vector<VkBufferMemoryBarrier2> bufferBarriers;
        };

        std::vector<ImageNode> images;
        std::vector<BufferNode> buffers;
        std::vector<CompiledPass> passes;
        std::vector<VkImageMemoryBarrier2> finalImageBarriers;
        bool compiled = false;
    };

} // namespace vpbr
