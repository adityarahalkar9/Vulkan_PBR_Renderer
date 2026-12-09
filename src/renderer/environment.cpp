#include "renderer/environment.h"
#include "memory/buffer.h"
#include "utils/scope_exit.h"
#include "utils/vulkanutils.h"

#include <stb_image.h>
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace vpbr {
    namespace {
        constexpr float pi = std::numbers::pi_v<float>;
        using Color = glm::vec3;

        Color direction(float u, float v) {
            const float phi = (u - .5f) * 2 * pi, theta = v * pi;
            return {std::cos(phi) * std::sin(theta), std::cos(theta), std::sin(phi) * std::sin(theta)};
        }

        struct EquirectData {
            uint32_t width = 256, height = 128;
            std::vector<uint16_t> rgba16f;

            explicit EquirectData(const std::filesystem::path& path) {
                if(!path.empty()) {
                    std::ifstream stream(path, std::ios::binary | std::ios::ate);
                    const auto size = stream.tellg();
                    if(size <= 0 || size > 128 * 1024 * 1024)
                        throw std::runtime_error("Missing or oversized HDR panorama");
                    std::vector<stbi_uc> bytes(static_cast<size_t>(size));
                    stream.seekg(0);
                    if(!stream.read(reinterpret_cast<char*>(bytes.data()), size))
                        throw std::runtime_error("Short HDR read");
                    const int n = static_cast<int>(bytes.size());
                    int w{}, h{}, channels{};
                    if(!stbi_is_hdr_from_memory(bytes.data(), n) ||
                       !stbi_info_from_memory(bytes.data(), n, &w, &h, &channels) ||
                       w < 2 || h < 1 || w > 8192 || h > 4096 || w != 2 * h)
                        throw std::runtime_error("Expected a 2:1 Radiance HDR panorama, up to 8192 x 4096");
                    std::unique_ptr<float, decltype(&stbi_image_free)> decoded(
                        stbi_loadf_from_memory(bytes.data(), n, &w, &h, &channels, 3), stbi_image_free);
                    if(!decoded) throw std::runtime_error("HDR panorama decode failed");
                    width = static_cast<uint32_t>(w);
                    height = static_cast<uint32_t>(h);
                    rgba16f.reserve(size_t(width) * height * 4);
                    for(size_t i = 0; i < size_t(width) * height; ++i) {
                        Color c = glm::clamp(Color(decoded.get()[3 * i], decoded.get()[3 * i + 1], decoded.get()[3 * i + 2]),
                                             Color(0), Color(65504));
                        rgba16f.push_back(glm::packHalf1x16(c.r));
                        rgba16f.push_back(glm::packHalf1x16(c.g));
                        rgba16f.push_back(glm::packHalf1x16(c.b));
                        rgba16f.push_back(glm::packHalf1x16(1.f));
                    }
                    return;
                }
                rgba16f.reserve(size_t(width) * height * 4);
                const auto key = glm::normalize(Color(-1, 1, 1));
                const auto rim = glm::normalize(Color(1, .3f, -.7f));
                for(uint32_t y = 0; y < height; ++y) {
                    for(uint32_t x = 0; x < width; ++x) {
                        auto d = direction((x + .5f) / width, (y + .5f) / height);
                        auto base = glm::mix(Color(.10f, .09f, .08f), Color(.36f, .44f, .58f), d.y * .5f + .5f);
                        Color c = base + Color(6, 5.4f, 4.7f) * std::pow(std::max(0.f, glm::dot(d, key)), 32.f)
                            + Color(2, 2.6f, 4) * std::pow(std::max(0.f, glm::dot(d, rim)), 64.f);
                        c = glm::clamp(c, Color(0), Color(65504));
                        rgba16f.push_back(glm::packHalf1x16(c.r));
                        rgba16f.push_back(glm::packHalf1x16(c.g));
                        rgba16f.push_back(glm::packHalf1x16(c.b));
                        rgba16f.push_back(glm::packHalf1x16(1.f));
                    }
                }
            }
        };

        VkPipeline createComputePipeline(VkDevice device, const char* shaderPath,
                                         VkPipelineLayout layout) {
            const auto code = readShaderFile(shaderPath);
            VkShaderModuleCreateInfo modInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            modInfo.codeSize = code.size() * sizeof(uint32_t);
            modInfo.pCode = code.data();

            VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            info.stage.pNext = &modInfo;
            info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.module = VK_NULL_HANDLE;
            info.stage.pName = "main";
            info.layout = layout;

            VkPipeline pipeline = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
                     "Compute pipeline creation failed");
            return pipeline;
        }
    }

    void Environment::create(VulkanContext& ctx, const std::filesystem::path& path, float intensity) {
        constexpr VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr uint32_t envSize = 256;
        constexpr uint32_t irrSize = 32;
        constexpr uint32_t prefSize = 256;
        constexpr uint32_t prefMips = 6;
        constexpr uint32_t brdfSize = 128;

        const EquirectData eqData(path);

        Buffer staging;
        staging.create(ctx.allocator, eqData.rgba16f.size() * sizeof(uint16_t),
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY);
        staging.upload(ctx.allocator, eqData.rgba16f.data(), staging.size);

        Image equirect;
        equirect.create(ctx.allocator, eqData.width, eqData.height, format,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        equirect.createView(ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        {
            Sampling s{};
            s.u = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            s.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.mipmaps = false;
            equirect.createSampler(ctx.device, s);
        }

        auto makeCube = [&](Image& img, uint32_t size, uint32_t mips) {
            img.create(ctx.allocator, size, size, format,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                       mips, 6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
            img.createView(ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, mips, VK_IMAGE_VIEW_TYPE_CUBE, 6);
            Sampling s{};
            s.u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.mipmaps = mips > 1;
            img.createSampler(ctx.device, s);
        };

        makeCube(envCubemap, envSize, 1);
        makeCube(irradiance, irrSize, 1);
        makeCube(reflection, prefSize, prefMips);

        brdf.create(ctx.allocator, brdfSize, brdfSize, format,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        brdf.createView(ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        {
            Sampling s{};
            s.u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            s.mipmaps = false;
            brdf.createSampler(ctx.device, s);
        }

        // Storage views for compute passes (2D_ARRAY for cubemap faces).
        VkImageView envStorageView = envCubemap.createSubresourceView(
            ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 1, 0, 6);
        VkImageView irrStorageView = irradiance.createSubresourceView(
            ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 1, 0, 6);
        std::array<VkImageView, prefMips> prefMipViews{};
        for(uint32_t m = 0; m < prefMips; ++m) {
            prefMipViews[m] = reflection.createSubresourceView(
                ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY, m, 1, 0, 6);
        }
        ScopeExit releaseStorageViews([&] {
            vkDestroyImageView(ctx.device, envStorageView, nullptr);
            vkDestroyImageView(ctx.device, irrStorageView, nullptr);
            for(auto v : prefMipViews) vkDestroyImageView(ctx.device, v, nullptr);
        });

        // Descriptor layouts:
        // sampleToStorageLayout: binding 0 = combined image sampler, binding 1 = storage image
        // storageOnlyLayout:     binding 0 = storage image (BRDF)
        VkDescriptorSetLayout sampleToStorageLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout storageOnlyLayout = VK_NULL_HANDLE;
        {
            std::array<VkDescriptorSetLayoutBinding, 2> b{};
            b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ci.bindingCount = 2;
            ci.pBindings = b.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &sampleToStorageLayout), "");

            VkDescriptorSetLayoutBinding brdfBinding{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            ci.bindingCount = 1;
            ci.pBindings = &brdfBinding;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &storageOnlyLayout), "");
        }
        ScopeExit releaseLayouts([&] {
            vkDestroyDescriptorSetLayout(ctx.device, sampleToStorageLayout, nullptr);
            vkDestroyDescriptorSetLayout(ctx.device, storageOnlyLayout, nullptr);
        });

        VkPipelineLayout sampleToStoragePipeLayout = VK_NULL_HANDLE;
        VkPipelineLayout storageOnlyPipeLayout = VK_NULL_HANDLE;
        {
            VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) + sizeof(float)};
            VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            ci.setLayoutCount = 1;
            ci.pSetLayouts = &sampleToStorageLayout;
            ci.pushConstantRangeCount = 1;
            ci.pPushConstantRanges = &pc;
            VK_CHECK(vkCreatePipelineLayout(ctx.device, &ci, nullptr, &sampleToStoragePipeLayout), "");

            VkPushConstantRange brdfPc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
            ci.pSetLayouts = &storageOnlyLayout;
            ci.pPushConstantRanges = &brdfPc;
            VK_CHECK(vkCreatePipelineLayout(ctx.device, &ci, nullptr, &storageOnlyPipeLayout), "");
        }
        ScopeExit releasePipeLayouts([&] {
            vkDestroyPipelineLayout(ctx.device, sampleToStoragePipeLayout, nullptr);
            vkDestroyPipelineLayout(ctx.device, storageOnlyPipeLayout, nullptr);
        });

        VkPipeline equirectPipe = createComputePipeline(ctx.device, "shaders/ibl_equirect_to_cube.comp.spv", sampleToStoragePipeLayout);
        VkPipeline irradiancePipe = createComputePipeline(ctx.device, "shaders/ibl_irradiance.comp.spv", sampleToStoragePipeLayout);
        VkPipeline prefilterPipe = createComputePipeline(ctx.device, "shaders/ibl_prefilter.comp.spv", sampleToStoragePipeLayout);
        VkPipeline brdfPipe = createComputePipeline(ctx.device, "shaders/ibl_brdf.comp.spv", storageOnlyPipeLayout);
        ScopeExit releasePipes([&] {
            vkDestroyPipeline(ctx.device, equirectPipe, nullptr);
            vkDestroyPipeline(ctx.device, irradiancePipe, nullptr);
            vkDestroyPipeline(ctx.device, prefilterPipe, nullptr);
            vkDestroyPipeline(ctx.device, brdfPipe, nullptr);
        });

        // Allocate descriptor sets: 1 equirect + 1 irradiance + prefMips prefilter + 1 brdf
        constexpr uint32_t sampleSetCount = 2 + prefMips;
        std::array<VkDescriptorPoolSize, 2> poolSizes{{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampleSetCount},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, sampleSetCount + 1}
        }};
        VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolCI.maxSets = sampleSetCount + 1;
        poolCI.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        poolCI.pPoolSizes = poolSizes.data();
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &poolCI, nullptr, &pool), "");
        ScopeExit releasePool([&] { vkDestroyDescriptorPool(ctx.device, pool, nullptr); });

        std::vector<VkDescriptorSetLayout> setLayouts(sampleSetCount, sampleToStorageLayout);
        setLayouts.push_back(storageOnlyLayout);
        std::vector<VkDescriptorSet> sets(sampleSetCount + 1);
        VkDescriptorSetAllocateInfo allocCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocCI.descriptorPool = pool;
        allocCI.descriptorSetCount = static_cast<uint32_t>(setLayouts.size());
        allocCI.pSetLayouts = setLayouts.data();
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &allocCI, sets.data()), "");

        auto writeSampleToStorage = [&](VkDescriptorSet dst, const Image& src, VkImageView dstView) {
            VkDescriptorImageInfo srcInfo{src.sampler, src.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo dstInfo{VK_NULL_HANDLE, dstView, VK_IMAGE_LAYOUT_GENERAL};
            std::array<VkWriteDescriptorSet, 2> w{};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, 0, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &srcInfo, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dst, 1, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dstInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(ctx.device, 2, w.data(), 0, nullptr);
        };

        writeSampleToStorage(sets[0], equirect, envStorageView);
        writeSampleToStorage(sets[1], envCubemap, irrStorageView);
        for(uint32_t m = 0; m < prefMips; ++m)
            writeSampleToStorage(sets[2 + m], envCubemap, prefMipViews[m]);

        {
            VkDescriptorImageInfo brdfInfo{VK_NULL_HANDLE, brdf.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[sampleSetCount], 0, 0, 1,
                                   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &brdfInfo, nullptr, nullptr};
            vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        }

        // Record entire IBL generation into one command buffer.
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();

        // 1. Upload equirectangular source
        Image::transitionLayout(cmd, equirect.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {eqData.width, eqData.height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, equirect.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        Image::transitionLayout(cmd, equirect.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        // 2. Equirectangular -> envCubemap
        Image::transitionLayout(cmd, envCubemap.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 1, 6);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, equirectPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sampleToStoragePipeLayout, 0, 1, &sets[0], 0, nullptr);
        struct Push { uint32_t size; float param; };
        Push eqPush{envSize, intensity};
        vkCmdPushConstants(cmd, sampleToStoragePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &eqPush);
        vkCmdDispatch(cmd, (envSize + 15) / 16, (envSize + 15) / 16, 6);
        Image::transitionLayout(cmd, envCubemap.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 6);

        // 3. Diffuse irradiance cubemap
        Image::transitionLayout(cmd, irradiance.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 1, 6);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, irradiancePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sampleToStoragePipeLayout, 0, 1, &sets[1], 0, nullptr);
        Push irrPush{irrSize, 0.0f};
        vkCmdPushConstants(cmd, sampleToStoragePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &irrPush);
        vkCmdDispatch(cmd, (irrSize + 7) / 8, (irrSize + 7) / 8, 6);
        Image::transitionLayout(cmd, irradiance.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 6);

        // 4. Prefiltered GGX reflection cubemap mips
        Image::transitionLayout(cmd, reflection.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, prefMips, 6);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefilterPipe);
        for(uint32_t m = 0; m < prefMips; ++m) {
            uint32_t mipSize = std::max(1u, prefSize >> m);
            Push prefPush{mipSize, static_cast<float>(m) / static_cast<float>(prefMips - 1)};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sampleToStoragePipeLayout, 0, 1, &sets[2 + m], 0, nullptr);
            vkCmdPushConstants(cmd, sampleToStoragePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &prefPush);
            vkCmdDispatch(cmd, (mipSize + 7) / 8, (mipSize + 7) / 8, 6);
        }
        Image::transitionLayout(cmd, reflection.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, prefMips, 6);

        // 5. Split-sum BRDF LUT
        Image::transitionLayout(cmd, brdf.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 1, 1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, brdfPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, storageOnlyPipeLayout, 0, 1, &sets[sampleSetCount], 0, nullptr);
        vkCmdPushConstants(cmd, storageOnlyPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &brdfSize);
        vkCmdDispatch(cmd, (brdfSize + 15) / 16, (brdfSize + 15) / 16, 1);
        Image::transitionLayout(cmd, brdf.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 1);

        ctx.endSingleTimeCommands(cmd);
    }

    void Environment::destroy(VulkanContext& ctx) {
        envCubemap.destroy(ctx.allocator, ctx.device);
        irradiance.destroy(ctx.allocator, ctx.device);
        reflection.destroy(ctx.allocator, ctx.device);
        brdf.destroy(ctx.allocator, ctx.device);
    }
}
