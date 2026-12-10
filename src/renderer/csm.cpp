#include "renderer/csm.h"
#include "utils/vulkanutils.h"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>

namespace vpbr {

    void CascadeShadowMap::create(VulkanContext& ctx, uint32_t resolution, VkFormat format) {
        cleanup(ctx);
        size = std::max(256u, resolution);
        depthFormat = format;

        shadowArray.create(ctx.allocator, size, size, depthFormat,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                           1, CSM_CASCADE_COUNT);
        shadowArray.createView(ctx.device, depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT,
                               1, VK_IMAGE_VIEW_TYPE_2D_ARRAY, CSM_CASCADE_COUNT);

        for(uint32_t c = 0; c < CSM_CASCADE_COUNT; ++c) {
            cascadeViews[c] = shadowArray.createSubresourceView(
                ctx.device, depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_VIEW_TYPE_2D, 0, 1, c, 1);
        }

        // Hardware 2x2 PCF comparison sampler
        VkSamplerCreateInfo cmpInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        cmpInfo.magFilter = VK_FILTER_LINEAR;
        cmpInfo.minFilter = VK_FILTER_LINEAR;
        cmpInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        cmpInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        cmpInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        cmpInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        cmpInfo.compareEnable = VK_TRUE;
        cmpInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        cmpInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VK_CHECK(vkCreateSampler(ctx.device, &cmpInfo, nullptr, &cmpSampler), "CSM compare sampler");

        // Raw depth sampler for PCSS blocker search
        VkSamplerCreateInfo rawInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        rawInfo.magFilter = VK_FILTER_NEAREST;
        rawInfo.minFilter = VK_FILTER_NEAREST;
        rawInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        rawInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        rawInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        rawInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        rawInfo.compareEnable = VK_FALSE;
        rawInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VK_CHECK(vkCreateSampler(ctx.device, &rawInfo, nullptr, &rawSampler), "CSM raw depth sampler");

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            ubos[i].createHostVisible(ctx.allocator, sizeof(CsmUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            ubos[i].upload(ctx.allocator, &cachedUbo, sizeof(CsmUBO));
        }

        // Transition all 4 layers to DEPTH_STENCIL_READ_ONLY_OPTIMAL initially
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = shadowArray.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, CSM_CASCADE_COUNT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
        ctx.endSingleTimeCommands(cmd);
    }

    void CascadeShadowMap::cleanup(VulkanContext& ctx) {
        for(auto& b : ubos) b.destroy(ctx.allocator);
        if(cmpSampler != VK_NULL_HANDLE) {
            vkDestroySampler(ctx.device, cmpSampler, nullptr);
            cmpSampler = VK_NULL_HANDLE;
        }
        if(rawSampler != VK_NULL_HANDLE) {
            vkDestroySampler(ctx.device, rawSampler, nullptr);
            rawSampler = VK_NULL_HANDLE;
        }
        for(auto& v : cascadeViews) {
            if(v != VK_NULL_HANDLE) {
                vkDestroyImageView(ctx.device, v, nullptr);
                v = VK_NULL_HANDLE;
            }
        }
        shadowArray.destroy(ctx.allocator, ctx.device);
    }

    void CascadeShadowMap::update(VulkanContext& ctx, uint32_t frameIdx,
                                  const Camera& camera, float aspect,
                                  const glm::vec3& lightDir,
                                  float splitLambda, float maxShadowDist,
                                  float lightSize, float shadowBias,
                                  bool pcssEnabled, bool showCascades)
    {
        const float clampedFar = std::clamp(maxShadowDist, camera.nearPlane + 1.0f, camera.farPlane);
        const auto splits = computeCascadeSplits(camera.nearPlane, clampedFar, splitLambda);

        const glm::vec3 dir = glm::length(lightDir) > 1e-5f
            ? glm::normalize(lightDir)
            : glm::normalize(glm::vec3(-0.4f, -1.0f, -0.3f));
        const glm::vec3 up = std::abs(dir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::mat4 camView = camera.getViewMatrix();

        CsmUBO ubo{};
        ubo.lightSize = std::clamp(lightSize, 0.002f, 0.25f);
        ubo.shadowBias = std::clamp(shadowBias, 0.0001f, 0.02f);
        ubo.pcssEnabled = pcssEnabled ? 1 : 0;
        ubo.showCascades = showCascades ? 1 : 0;

        float prevSplit = camera.nearPlane;
        for(uint32_t c = 0; c < CSM_CASCADE_COUNT; ++c) {
            const float splitFar = splits[c];
            ubo.cascadeSplits[c] = splitFar;

            glm::mat4 sliceProj = glm::perspective(glm::radians(camera.fov), aspect, prevSplit, splitFar);
            sliceProj[1][1] *= -1.0f;
            const glm::mat4 invSliceVP = glm::inverse(sliceProj * camView);

            std::array<glm::vec3, 8> corners{};
            glm::vec3 center(0.0f);
            uint32_t idx = 0;
            for(int x = 0; x < 2; ++x) {
                for(int y = 0; y < 2; ++y) {
                    for(int z = 0; z < 2; ++z) {
                        const glm::vec4 pt = invSliceVP * glm::vec4(
                            x ? 1.0f : -1.0f,
                            y ? 1.0f : -1.0f,
                            z ? 1.0f : 0.0f,
                            1.0f);
                        corners[idx] = glm::vec3(pt) / pt.w;
                        center += corners[idx];
                        ++idx;
                    }
                }
            }
            center /= 8.0f;

            // Rotation-invariant bounding sphere radius eliminates shadow edge swimming
            float radius = 0.0f;
            for(const auto& corner : corners) {
                radius = std::max(radius, glm::length(corner - center));
            }
            radius = std::max(0.5f, std::ceil(radius * 16.0f) / 16.0f);

            const float worldUnitsPerTexel = (2.0f * radius) / static_cast<float>(size);
            ubo.cascadeTexelSizes[c] = worldUnitsPerTexel;

            // Snap center in light-space XY to integer texel grid
            glm::mat4 lightView = glm::lookAt(center - dir * (radius * 2.0f), center, up);
            glm::vec4 shadowOrigin = lightView * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            shadowOrigin.x = std::floor(shadowOrigin.x / worldUnitsPerTexel) * worldUnitsPerTexel;
            shadowOrigin.y = std::floor(shadowOrigin.y / worldUnitsPerTexel) * worldUnitsPerTexel;
            const glm::vec4 snappedOrigin = glm::inverse(lightView) * shadowOrigin;
            const glm::vec3 snapOffset = glm::vec3(snappedOrigin);

            // Pull shadow camera back so casters outside the camera frustum still cast shadows
            const float zPullback = std::max(radius * 3.0f, 35.0f);
            const glm::vec3 eye = center - snapOffset - dir * zPullback;
            const glm::vec3 target = center - snapOffset;
            lightView = glm::lookAt(eye, target, up);

            glm::mat4 lightProj = glm::ortho(-radius, radius, -radius, radius,
                                             0.1f, zPullback + radius * 2.0f);
            lightProj[1][1] *= -1.0f;

            ubo.cascadeViewProj[c] = lightProj * lightView;
            prevSplit = splitFar;
        }

        cachedUbo = ubo;
        ubos[frameIdx].upload(ctx.allocator, &ubo, sizeof(CsmUBO));
    }

} // namespace vpbr
