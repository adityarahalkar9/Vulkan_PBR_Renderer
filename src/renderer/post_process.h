#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "memory/buffer.h"
#include "memory/image.h"
#include "renderer/vulkancontext.h"

namespace vpbr {

    inline constexpr uint32_t BLOOM_MAX_MIPS = 6;
    inline constexpr uint32_t EXPOSURE_HIST_BINS = 256;

    // Halton low-discrepancy sequence in [0, 1)
    inline float halton(uint32_t index, uint32_t base) {
        float f = 1.0f;
        float r = 0.0f;
        uint32_t i = index;
        while(i > 0u) {
            f /= static_cast<float>(base);
            r += f * static_cast<float>(i % base);
            i /= base;
        }
        return r;
    }

    // Subpixel NDC jitter for 16-phase Halton(2,3) TAA
    inline glm::vec2 computeTaaJitter(uint32_t frameIndex, uint32_t width, uint32_t height) {
        const uint32_t sample = (frameIndex % 16u) + 1u;
        const float jx = (halton(sample, 2u) - 0.5f) * 2.0f / static_cast<float>(std::max(1u, width));
        const float jy = (halton(sample, 3u) - 0.5f) * 2.0f / static_cast<float>(std::max(1u, height));
        return {jx, jy};
    }

    struct PostProcessSettings {
        bool gtaoEnabled = true;
        bool gtaoPreview = false;
        float gtaoRadius = 0.65f;
        float gtaoStrength = 1.0f;

        bool taaEnabled = true;
        float taaBlend = 0.08f;

        bool bloomEnabled = true;
        float bloomThreshold = 1.1f;
        float bloomKnee = 0.5f;
        float bloomIntensity = 0.06f;
        float bloomRadius = 1.0f;

        bool autoExposureEnabled = false;
        float autoExposureSpeed = 2.0f;
        float autoExposureKey = 0.18f;
    };

    struct PostCompositePush {
        float bloomIntensity = 0.06f;
        float gtaoStrength = 1.0f;
        uint32_t useAutoExposure = 0;
        uint32_t gtaoPreview = 0;
        uint32_t bloomEnabled = 1;
        uint32_t gtaoEnabled = 1;
        uint32_t _pad0 = 0;
        uint32_t _pad1 = 0;
    };
    static_assert(sizeof(PostCompositePush) == 32);

    class PostProcessStack {
    public:
        void init(VulkanContext& ctx, VkExtent2D extent, const std::filesystem::path& shaderDir);
        void resize(VulkanContext& ctx, VkExtent2D extent);
        void cleanup(VulkanContext& ctx);

        void resetHistory() { historyValid = false; }
        void flipTaaHistory() {
            if(lastRanTaa) {
                taaWriteIdx = 1u - taaWriteIdx;
                lastRanTaa = false;
            }
        }

        void execute(VkCommandBuffer cmd,
                     VkImageView hdrView, VkSampler hdrSampler,
                     VkImageView depthView, VkImageView normalView,
                     const glm::mat4& view, const glm::mat4& proj,
                     const glm::mat4& invViewProj, const glm::mat4& prevViewProj,
                     float nearPlane, float farPlane, float dt,
                     const PostProcessSettings& settings,
                     bool captureMode, int debugView);

        VkImage taaCurrentImage() const { return taaHistory[taaWriteIdx].image; }
        VkImage taaPrevImage() const { return taaHistory[1u - taaWriteIdx].image; }
        VkImageView activeHdrOutputView(VkImageView fallbackHdrView) const {
            return lastRanTaa ? taaHistory[taaWriteIdx].view : fallbackHdrView;
        }
        VkSampler linearSampler() const { return clampLinearSampler; }
        VkImageView bloomOutputView() const { return bloomMipViews.empty() ? VK_NULL_HANDLE : bloomMipViews[0]; }
        VkImageView gtaoOutputView() const { return gtaoBlur.view; }
        VkBuffer exposureBufferHandle() const { return exposureBuffer.buffer; }

        VkImage gtaoRawImage() const { return gtaoRaw.image; }
        VkImage gtaoBlurImage() const { return gtaoBlur.image; }
        VkImage bloomImageHandle() const { return bloomImage.image; }
        uint32_t bloomMipCount() const { return bloomMips; }

    private:
        void createSizeDependentResources(VulkanContext& ctx, VkExtent2D extent);
        void destroySizeDependentResources(VulkanContext& ctx);
        void createPipelines(VulkanContext& ctx, const std::filesystem::path& shaderDir);

        VkExtent2D extent{1, 1};
        VkSampler clampLinearSampler = VK_NULL_HANDLE;
        VkSampler clampNearestSampler = VK_NULL_HANDLE;

        // GTAO images (full-res R16_SFLOAT)
        Image gtaoRaw;
        Image gtaoBlur;

        // TAA ping-pong history (full-res R16G16B16A16_SFLOAT)
        std::array<Image, 2> taaHistory{};
        uint32_t taaWriteIdx = 0;
        bool historyValid = false;
        bool lastRanTaa = false;

        // Dual-filter bloom mip chain (half-res down to 6 mips, R16G16B16A16_SFLOAT)
        Image bloomImage;
        std::vector<VkImageView> bloomMipViews;
        std::vector<VkExtent2D> bloomMipExtents;
        uint32_t bloomMips = 1;

        // Compute log-luminance histogram & adapted exposure SSBO
        Buffer histogramBuffer;
        Buffer exposureBuffer;

        // Push-descriptor compute pipelines (Vulkan 1.4)
        VkDescriptorSetLayout gtaoSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout gtaoPipeLayout = VK_NULL_HANDLE;
        VkPipeline gtaoPipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout gtaoBlurSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout gtaoBlurPipeLayout = VK_NULL_HANDLE;
        VkPipeline gtaoBlurPipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout taaSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout taaPipeLayout = VK_NULL_HANDLE;
        VkPipeline taaPipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout bloomSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout bloomPipeLayout = VK_NULL_HANDLE;
        VkPipeline bloomDownPipeline = VK_NULL_HANDLE;
        VkPipeline bloomUpPipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout histSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout histPipeLayout = VK_NULL_HANDLE;
        VkPipeline histPipeline = VK_NULL_HANDLE;

        VkDescriptorSetLayout adaptSetLayout = VK_NULL_HANDLE;
        VkPipelineLayout adaptPipeLayout = VK_NULL_HANDLE;
        VkPipeline adaptPipeline = VK_NULL_HANDLE;
    };

} // namespace vpbr
