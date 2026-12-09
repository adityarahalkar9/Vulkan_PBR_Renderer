#include "renderer/renderer.h"
#include "renderer/capture.h"
#include "renderer/texture_loader.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <glm/gtc/matrix_transform.hpp>
#include <SDL3/SDL.h>

#include <algorithm>
#include <cstring>
#include <array>
#include <cmath>
#include "scene/visibility.h"
#include "utils/scope_exit.h"

namespace vpbr {

    namespace {
        void barrierImage(VkCommandBuffer cmd, VkImage image,
                          VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                          VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                          VkImageLayout oldLayout, VkImageLayout newLayout,
                          VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = srcStage;
            barrier.srcAccessMask = srcAccess;
            barrier.dstStageMask = dstStage;
            barrier.dstAccessMask = dstAccess;
            barrier.oldLayout = oldLayout;
            barrier.newLayout = newLayout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = {aspect, 0, 1, 0, 1};

            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    // ═════════════════ INIT / CLEANUP ═════════════════

    void Renderer::init(VulkanContext& ctx, Swapchain& swapchain, Scene& scene, const Options& options) {
        LOG_INFO("Initializing renderer...");

        shadowSize = options.shadowSize;
        const auto& limits = ctx.deviceProperties.limits;
        if(shadowSize > std::min({limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxFramebufferHeight}))
            throw std::runtime_error("Shadow resolution exceeds device limit");
        gpuTimer.create(ctx);
        debugView = options.view;
        exposureStops = options.exposure;
        shadowsEnabled = options.shadows;

        createDescriptorSetLayouts(ctx);
        createDefaultTextures(ctx);
        environment.create(ctx, options.environment, options.environmentIntensity);
        createShadowResources(ctx);
        createHdrResources(ctx, swapchain.extent);
        createShadowPipelines(ctx);
        createPipelines(ctx, swapchain);
        createPostPipeline(ctx, swapchain);
        createUniformBuffers(ctx, MAX_FRAMES_IN_FLIGHT);
        createDescriptorPool(ctx, MAX_FRAMES_IN_FLIGHT, scene.materials.size());
        createGlobalDescriptorSets(ctx, MAX_FRAMES_IN_FLIGHT);
        createLightingDescriptorSet(ctx);
        createPostDescriptorSet(ctx);
        createMaterialDescriptorSets(ctx, scene);
        createCommandBuffers(ctx);
        createSyncObjects(ctx);
        createPresentSemaphores(ctx, swapchain.images.size());

        LOG_INFO("Renderer initialized.");
    }

    void Renderer::cleanup(VulkanContext& ctx) {
        ctx.waitIdle();

        for(auto semaphore : imageAvailableSemaphores) vkDestroySemaphore(ctx.device, semaphore, nullptr);
        for(auto semaphore : renderFinishedSemaphores) vkDestroySemaphore(ctx.device, semaphore, nullptr);
        for(auto fence : inFlightFences) vkDestroyFence(ctx.device, fence, nullptr);
        if(!commandBuffers.empty() && commandBuffers.front())
            vkFreeCommandBuffers(ctx.device, ctx.graphicsCommandPool,
                                 static_cast<uint32_t>(commandBuffers.size()), commandBuffers.data());
        commandBuffers.clear();
        imageAvailableSemaphores.clear();
        renderFinishedSemaphores.clear();
        inFlightFences.clear();
        imagesInFlight.clear();

        for(auto& ubo : cameraUBOs) ubo.destroy(ctx.allocator);
        for(auto& ubo : lightsUBOs) ubo.destroy(ctx.allocator);
        cameraUBOs.clear();
        lightsUBOs.clear();

        if(shadowSampler != VK_NULL_HANDLE) {
            vkDestroySampler(ctx.device, shadowSampler, nullptr);
            shadowSampler = VK_NULL_HANDLE;
        }
        shadowMapImage.destroy(ctx.allocator, ctx.device);
        hdrImage.destroy(ctx.allocator, ctx.device);

        gpuTimer.destroy(ctx.device);
        environment.destroy(ctx);
        defaultWhiteTex.destroy(ctx.allocator, ctx.device);
        defaultNormalTex.destroy(ctx.allocator, ctx.device);

        if(descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
            descriptorPool = VK_NULL_HANDLE;
        }

        auto destroyPipeline = [&](VkPipeline& p) {
            if(p != VK_NULL_HANDLE) {
                vkDestroyPipeline(ctx.device, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        };
        auto destroyLayout = [&](VkPipelineLayout& l) {
            if(l != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(ctx.device, l, nullptr);
                l = VK_NULL_HANDLE;
            }
        };
        auto destroySetLayout = [&](VkDescriptorSetLayout& l) {
            if(l != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
                l = VK_NULL_HANDLE;
            }
        };

        destroyPipeline(postPipeline);
        destroyPipeline(skyboxPipeline);
        destroyPipeline(graphicsBlendPipeline);
        destroyPipeline(graphicsMaskPipeline);
        destroyPipeline(graphicsPipeline);
        destroyPipeline(shadowMaskPipeline);
        destroyPipeline(shadowPipeline);

        destroyLayout(postPipelineLayout);
        destroyLayout(shadowPipelineLayout);
        destroyLayout(pipelineLayout);

        destroySetLayout(postSetLayout);
        destroySetLayout(lightingSetLayout);
        destroySetLayout(materialSetLayout);
        destroySetLayout(globalSetLayout);

        LOG_INFO("Renderer cleaned up.");
    }

    void Renderer::recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                                     uint32_t width, uint32_t height)
    {
        ctx.waitIdle();

        for(auto sem : renderFinishedSemaphores) vkDestroySemaphore(ctx.device, sem, nullptr);
        renderFinishedSemaphores.clear();

        const auto oldColor = swapchain.imageFormat;
        const auto oldDepth = swapchain.depthFormat;
        swapchain.recreate(ctx, width, height);

        hdrImage.destroy(ctx.allocator, ctx.device);
        createHdrResources(ctx, swapchain.extent);
        updatePostDescriptorSet(ctx);

        if(swapchain.depthFormat != oldDepth) {
            vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
            vkDestroyPipeline(ctx.device, graphicsMaskPipeline, nullptr);
            vkDestroyPipeline(ctx.device, graphicsBlendPipeline, nullptr);
            vkDestroyPipeline(ctx.device, skyboxPipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
            graphicsPipeline = graphicsMaskPipeline = graphicsBlendPipeline = skyboxPipeline = VK_NULL_HANDLE;
            pipelineLayout = VK_NULL_HANDLE;
            createPipelines(ctx, swapchain);
        }
        if(swapchain.imageFormat != oldColor) {
            vkDestroyPipeline(ctx.device, postPipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device, postPipelineLayout, nullptr);
            postPipeline = VK_NULL_HANDLE;
            postPipelineLayout = VK_NULL_HANDLE;
            createPostPipeline(ctx, swapchain);
        }

        createPresentSemaphores(ctx, swapchain.images.size());
        framebufferResized = false;
    }

    // ═════════════════ INPUT & UPDATE ═════════════════

    const char* Renderer::viewName() const {
        return views.at(debugView).data();
    }

    void Renderer::handleInput(const SDL_Event& event, Camera& camera) {
        switch(event.type) {
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                {
                    bool down = (event.type == SDL_EVENT_KEY_DOWN);
                    keys[event.key.scancode] = down;
                    if(down && !event.key.repeat) {
                        switch(event.key.scancode) {
                            case SDL_SCANCODE_F1: debugView = (debugView + 1) % static_cast<int>(views.size()); break;
                            case SDL_SCANCODE_F2: shadowsEnabled = !shadowsEnabled; break;
                            case SDL_SCANCODE_F3: toneMapper = (toneMapper + 1) % 3; break;
                            case SDL_SCANCODE_TAB: camera.setOrbitMode(!camera.orbitMode); break;
                            case SDL_SCANCODE_LEFTBRACKET: exposureStops = std::max(-8.0f, exposureStops - 0.5f); break;
                            case SDL_SCANCODE_RIGHTBRACKET: exposureStops = std::min(8.0f, exposureStops + 0.5f); break;
                            default: break;
                        }
                    }
                    break;
                }

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if(event.button.button == SDL_BUTTON_LEFT) mouseCaptured = true;
                if(event.button.button == SDL_BUTTON_MIDDLE || event.button.button == SDL_BUTTON_RIGHT)
                    panCaptured = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if(event.button.button == SDL_BUTTON_LEFT) mouseCaptured = false;
                if(event.button.button == SDL_BUTTON_MIDDLE || event.button.button == SDL_BUTTON_RIGHT)
                    panCaptured = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if(mouseCaptured) {
                    camera.yaw += event.motion.xrel * camera.mouseSensitivity;
                    camera.pitch -= event.motion.yrel * camera.mouseSensitivity;
                    camera.pitch = std::clamp(camera.pitch, -89.0f, 89.0f);
                    camera.updateCameraVectors();
                } else if(panCaptured && camera.orbitMode) {
                    const float panScale = camera.orbitDistance * 0.002f;
                    camera.orbitTarget -= camera.right * (event.motion.xrel * panScale);
                    camera.orbitTarget += camera.up * (event.motion.yrel * panScale);
                    camera.updateCameraVectors();
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if(camera.orbitMode) {
                    camera.orbitDistance = std::clamp(camera.orbitDistance * std::pow(0.9f, event.wheel.y), 0.3f, 100.0f);
                    camera.updateCameraVectors();
                }
                break;

            case SDL_EVENT_WINDOW_FOCUS_LOST:
                std::fill(std::begin(keys), std::end(keys), false);
                mouseCaptured = false;
                panCaptured = false;
                break;

            default:
                break;
        }
    }

    void Renderer::update(Scene& scene, float dt) {
        float speed = scene.camera.movementSpeed * std::min(dt, 0.1f);

        if(scene.camera.orbitMode) {
            if(keys[SDL_SCANCODE_W]) scene.camera.orbitTarget += scene.camera.front * speed;
            if(keys[SDL_SCANCODE_S]) scene.camera.orbitTarget -= scene.camera.front * speed;
            if(keys[SDL_SCANCODE_A]) scene.camera.orbitTarget -= scene.camera.right * speed;
            if(keys[SDL_SCANCODE_D]) scene.camera.orbitTarget += scene.camera.right * speed;
            if(keys[SDL_SCANCODE_SPACE]) scene.camera.orbitTarget += scene.camera.worldUp * speed;
            if(keys[SDL_SCANCODE_LSHIFT]) scene.camera.orbitTarget -= scene.camera.worldUp * speed;
        } else {
            if(keys[SDL_SCANCODE_W]) scene.camera.position += scene.camera.front * speed;
            if(keys[SDL_SCANCODE_S]) scene.camera.position -= scene.camera.front * speed;
            if(keys[SDL_SCANCODE_A]) scene.camera.position -= scene.camera.right * speed;
            if(keys[SDL_SCANCODE_D]) scene.camera.position += scene.camera.right * speed;
            if(keys[SDL_SCANCODE_SPACE]) scene.camera.position += scene.camera.up * speed;
            if(keys[SDL_SCANCODE_LSHIFT]) scene.camera.position -= scene.camera.up * speed;
        }

        scene.camera.updateCameraVectors();
    }

    // ═════════════════ DRAW FRAME ═════════════════

    bool Renderer::drawFrame(VulkanContext& ctx, Swapchain& swapchain, Scene& scene, const std::filesystem::path* capture) {
        VK_CHECK(vkWaitForFences(ctx.device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX), "Frame synchronization");

        gpuTimer.collect(ctx.device, currentFrame);
        uint32_t imageIndex;
        VkResult result = vkAcquireNextImageKHR(
            ctx.device, swapchain.swapchain, 200'000'000,
            imageAvailableSemaphores[currentFrame], VK_NULL_HANDLE, &imageIndex);

        if(result == VK_TIMEOUT || result == VK_NOT_READY) return false;
        if(result == VK_ERROR_OUT_OF_DATE_KHR) {
            framebufferResized = true;
            return false;
        }
        framebufferResized |= result == VK_SUBOPTIMAL_KHR;
        if(result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
        }

        if(imagesInFlight[imageIndex] != VK_NULL_HANDLE) {
            VK_CHECK(vkWaitForFences(ctx.device, 1, &imagesInFlight[imageIndex], VK_TRUE, UINT64_MAX), "Frame synchronization");
        }
        imagesInFlight[imageIndex] = inFlightFences[currentFrame];

        float aspect = swapchain.extent.width /
            static_cast<float>(swapchain.extent.height);
        updateUniformBuffers(ctx, currentFrame, scene, aspect);

        VK_CHECK(vkResetCommandBuffer(commandBuffers[currentFrame], 0), "Frame synchronization");

        VkCommandBuffer cmd = commandBuffers[currentFrame];

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo), "");

        gpuTimer.start(cmd, currentFrame);
        if(shadowsEnabled) {
            recordShadowPass(cmd, scene);
        }
        gpuTimer.endShadow(cmd, currentFrame);
        recordMainPass(cmd, swapchain, scene);
        recordPostPass(cmd, imageIndex, swapchain);
        gpuTimer.finish(cmd, currentFrame);

        Buffer readback;
        if(capture) {
            if(!swapchain.canCapture) throw std::runtime_error("Surface does not support frame capture");
            readback.create(ctx.allocator, VkDeviceSize(swapchain.extent.width) * swapchain.extent.height * 4,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);
            recordCapture(cmd, swapchain.images[imageIndex], swapchain.extent, readback.buffer);
        }
        VK_CHECK(vkEndCommandBuffer(cmd), "");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

        VkSemaphore waitSems[] = {imageAvailableSemaphores[currentFrame]};
        VkPipelineStageFlags waitStages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = waitSems;
        submit.pWaitDstStageMask = waitStages;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;

        VkSemaphore signalSems[] = {renderFinishedSemaphores[imageIndex]};
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = signalSems;

        VK_CHECK(vkResetFences(ctx.device, 1, &inFlightFences[currentFrame]), "Frame synchronization");
        VK_CHECK(vkQueueSubmit(ctx.graphicsQueue, 1, &submit,
                               inFlightFences[currentFrame]), "");

        if(capture) {
            VK_CHECK(vkWaitForFences(ctx.device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX), "Frame capture");
            saveCapture(*capture, ctx.allocator, readback, swapchain.extent, swapchain.imageFormat);
        }

        VkPresentInfoKHR present{};
        present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = signalSems;
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain.swapchain;
        present.pImageIndices = &imageIndex;

        result = vkQueuePresentKHR(ctx.presentQueue, &present);

        if(result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
            framebufferResized = true;
        } else if(result != VK_SUCCESS) {
            throw std::runtime_error("Failed to present");
        }

        currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
        return true;
    }

    // ═════════════════ DESCRIPTOR LAYOUTS ═════════════════

    void Renderer::createDescriptorSetLayouts(VulkanContext& ctx) {
        // Set 0: global (camera + lights)
        {
            std::array<VkDescriptorSetLayoutBinding, 2> b{};
            b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(b.size());
            info.pBindings = b.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &globalSetLayout), "");
        }

        // Set 1: material (5 textures + 1 UBO)
        {
            std::array<VkDescriptorSetLayoutBinding, 6> b{};
            for(uint32_t i = 0; i < 5; ++i)
                b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            b[5] = {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(b.size());
            info.pBindings = b.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &materialSetLayout), "");
        }

        // Set 2: shadow map, diffuse irradiance, prefiltered reflections, BRDF LUT, skybox env cubemap
        {
            std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
            for(uint32_t i = 0; i < bindings.size(); ++i)
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &lightingSetLayout), "");
        }

        // Post-process Set 1: HDR color texture
        {
            VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = 1;
            info.pBindings = &b;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &postSetLayout), "");
        }
    }

    // ═════════════════ DEFAULT TEXTURES ═════════════════

    void Renderer::createDefaultTextures(VulkanContext& ctx) {
        TextureLoader::createSolidColor(glm::vec4(1.0f), defaultWhiteTex, ctx);
        TextureLoader::createSolidColor(glm::vec4(0.5f, 0.5f, 1.0f, 1.0f),
                                        defaultNormalTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);
    }

    // ═════════════════ SHADOW & HDR RESOURCES ═════════════════

    void Renderer::createShadowResources(VulkanContext& ctx) {
        shadowFormat = findDepthFormat(ctx.physicalDevice,
                                       VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                       VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

        shadowMapImage.create(ctx.allocator, shadowSize, shadowSize,
                              shadowFormat,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        shadowMapImage.createView(ctx.device, shadowFormat,
                                  VK_IMAGE_ASPECT_DEPTH_BIT, 1);

        // Initialize to READ_ONLY so skipping the shadow pass or synchronizing frame 0 is valid.
        {
            VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
            Image::transitionLayout(cmd, shadowMapImage.image,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                    1, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
            ctx.endSingleTimeCommands(cmd);
        }

        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = VK_FILTER_LINEAR;
        si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        si.anisotropyEnable = VK_FALSE;
        si.compareEnable = VK_TRUE;
        si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.maxLod = 0.0f;

        VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, &shadowSampler), "");
    }

    void Renderer::createHdrResources(VulkanContext& ctx, VkExtent2D extent) {
        hdrImage.create(ctx.allocator, extent.width, extent.height, HDR_FORMAT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        hdrImage.createView(ctx.device, HDR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        Sampling s;
        s.u = s.v = s.w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s.mipmaps = false;
        hdrImage.createSampler(ctx.device, s);

        {
            VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
            Image::transitionLayout(cmd, hdrImage.image,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    1, 1, VK_IMAGE_ASPECT_COLOR_BIT);
            ctx.endSingleTimeCommands(cmd);
        }
    }

    // ═════════════════ PIPELINES ═════════════════

    void Renderer::createPipelines(VulkanContext& ctx, Swapchain& swapchain) {
        auto vertCode = readShaderFile("shaders/pbr.vert.spv");
        auto fragCode = readShaderFile("shaders/pbr.frag.spv");
        auto maskFragCode = readShaderFile("shaders/pbr_mask.frag.spv");
        auto skyVertCode = readShaderFile("shaders/skybox.vert.spv");
        auto skyFragCode = readShaderFile("shaders/skybox.frag.spv");

        VkShaderModule vertModule = createShaderModule(ctx.device, vertCode);
        ScopeExit releaseVert([&] { vkDestroyShaderModule(ctx.device, vertModule, nullptr); });
        VkShaderModule fragModule = createShaderModule(ctx.device, fragCode);
        ScopeExit releaseFrag([&] { vkDestroyShaderModule(ctx.device, fragModule, nullptr); });
        VkShaderModule maskFragModule = createShaderModule(ctx.device, maskFragCode);
        ScopeExit releaseMaskFrag([&] { vkDestroyShaderModule(ctx.device, maskFragModule, nullptr); });
        VkShaderModule skyVertModule = createShaderModule(ctx.device, skyVertCode);
        ScopeExit releaseSkyVert([&] { vkDestroyShaderModule(ctx.device, skyVertModule, nullptr); });
        VkShaderModule skyFragModule = createShaderModule(ctx.device, skyFragCode);
        ScopeExit releaseSkyFrag([&] { vkDestroyShaderModule(ctx.device, skyFragModule, nullptr); });

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(ModelPushConstant);

        std::array<VkDescriptorSetLayout, 3> layouts = {
            globalSetLayout, materialSetLayout, lightingSetLayout
        };

        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = static_cast<uint32_t>(layouts.size());
        pli.pSetLayouts = layouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;

        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pipelineLayout), "");

        const VkFormat colorFormat = HDR_FORMAT;
        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &colorFormat;
        renderingInfo.depthAttachmentFormat = swapchain.depthFormat;

        auto bindingDesc = Vertex::getBindingDescription();
        auto attrDescs = Vertex::getAttributeDescriptions();

        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &bindingDesc;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrDescs.size());
        vertexInput.pVertexAttributeDescriptions = attrDescs.data();

        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = 1;
        vs.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        cba.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        std::array<VkDynamicState, 4> dyn = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE
        };
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dy.pDynamicStates = dyn.data();

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertModule;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragModule;
        stages[1].pName = "main";

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = 2;
        pi.pStages = stages;
        pi.pVertexInputState = &vertexInput;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = pipelineLayout;

        // Opaque PBR pipeline (no discard -> early-Z preserved)
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsPipeline), "");

        // Alpha-masked PBR pipeline
        stages[1].module = maskFragModule;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsMaskPipeline), "");

        // Alpha-blended PBR pipeline
        stages[1].module = fragModule;
        ds.depthWriteEnable = VK_FALSE;
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsBlendPipeline), "");

        // Skybox pipeline (fullscreen triangle at z = 1.0)
        VkPipelineVertexInputStateCreateInfo emptyVertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        stages[0].module = skyVertModule;
        stages[1].module = skyFragModule;
        rs.cullMode = VK_CULL_MODE_NONE;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        cba.blendEnable = VK_FALSE;
        std::array<VkDynamicState, 2> skyDyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        dy.dynamicStateCount = static_cast<uint32_t>(skyDyn.size());
        dy.pDynamicStates = skyDyn.data();
        pi.pVertexInputState = &emptyVertexInput;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &skyboxPipeline), "");
    }

    void Renderer::createShadowPipelines(VulkanContext& ctx) {
        auto vertCode = readShaderFile("shaders/shadow.vert.spv");
        auto fragCode = readShaderFile("shaders/shadow.frag.spv");

        VkShaderModule vertModule = createShaderModule(ctx.device, vertCode);
        ScopeExit releaseVertex([&] { vkDestroyShaderModule(ctx.device, vertModule, nullptr); });
        VkShaderModule fragModule = createShaderModule(ctx.device, fragCode);
        ScopeExit releaseFragment([&] { vkDestroyShaderModule(ctx.device, fragModule, nullptr); });

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertModule;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragModule;
        stages[1].pName = "main";

        VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        auto attributes = Vertex::getAttributeDescriptions();
        std::array shadowAttributes{attributes[0], attributes[2], attributes[4]};

        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(shadowAttributes.size());
        vertexInput.pVertexAttributeDescriptions = shadowAttributes.data();

        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = 1;
        vs.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.depthClampEnable = ctx.depthClampEnabled ? VK_TRUE : VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = 1.25f;
        rs.depthBiasSlopeFactor = 1.75f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 0;

        std::array<VkDynamicState, 4> dyn = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE
        };
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dy.pDynamicStates = dyn.data();

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(ModelPushConstant);

        VkDescriptorSetLayout setLayouts[] = {globalSetLayout, materialSetLayout};

        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 2;
        pli.pSetLayouts = setLayouts;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;

        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &shadowPipelineLayout), "");

        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = 0;
        renderingInfo.depthAttachmentFormat = shadowFormat;

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = 1; // Opaque shadow pass: depth-only without fragment shader
        pi.pStages = stages;
        pi.pVertexInputState = &vertexInput;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = shadowPipelineLayout;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &shadowPipeline), "");

        // Alpha-masked shadow pass (runs shadow.frag for alpha-cutoff discard)
        pi.stageCount = 2;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &shadowMaskPipeline), "");
    }

    void Renderer::createPostPipeline(VulkanContext& ctx, Swapchain& swapchain) {
        auto vertCode = readShaderFile("shaders/post.vert.spv");
        auto fragCode = readShaderFile("shaders/post.frag.spv");

        VkShaderModule vertModule = createShaderModule(ctx.device, vertCode);
        ScopeExit releaseVert([&] { vkDestroyShaderModule(ctx.device, vertModule, nullptr); });
        VkShaderModule fragModule = createShaderModule(ctx.device, fragCode);
        ScopeExit releaseFrag([&] { vkDestroyShaderModule(ctx.device, fragModule, nullptr); });

        std::array<VkDescriptorSetLayout, 2> layouts = {globalSetLayout, postSetLayout};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(layouts.size());
        pli.pSetLayouts = layouts.data();
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &postPipelineLayout), "");

        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &swapchain.imageFormat;

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertModule;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragModule;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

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
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        cba.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        std::array<VkDynamicState, 2> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dy.pDynamicStates = dyn.data();

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = 2;
        pi.pStages = stages;
        pi.pVertexInputState = &vertexInput;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = postPipelineLayout;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &postPipeline), "");

        encodeSrgb = swapchain.imageFormat == VK_FORMAT_B8G8R8A8_UNORM ||
            swapchain.imageFormat == VK_FORMAT_R8G8B8A8_UNORM;
    }

    // ═════════════════ UNIFORM BUFFERS ═════════════════

    void Renderer::createUniformBuffers(VulkanContext& ctx, size_t imageCount) {
        cameraUBOs.resize(imageCount);
        lightsUBOs.resize(imageCount);

        for(size_t i = 0; i < imageCount; i++) {
            cameraUBOs[i].create(ctx.allocator, sizeof(CameraUBO),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_CPU_TO_GPU);
            lightsUBOs[i].create(ctx.allocator, sizeof(LightsUBO),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_CPU_TO_GPU);
        }
    }

    void Renderer::updateUniformBuffers(VulkanContext& ctx, uint32_t imageIdx,
                                        Scene& scene, float aspect)
    {
        // Camera
        {
            CameraUBO cam{};
            cam.view = scene.camera.getViewMatrix();
            cam.proj = scene.camera.getProjectionMatrix(aspect);
            cam.viewProj = cam.proj * cam.view;
            cam.invViewProj = glm::inverse(cam.viewProj);
            cam.cameraPos = glm::vec4(scene.camera.position, 1.0f);

            cam.exposure = std::exp2(exposureStops);
            cam.debugView = debugView;
            cam.shadowsEnabled = shadowsEnabled;
            cam.encodeSrgb = encodeSrgb;
            cam.toneMapper = toneMapper;

            cachedView = cam.view;
            cachedViewProj = cam.viewProj;
            cameraUBOs[imageIdx].upload(ctx.allocator, &cam, sizeof(cam));
        }

        // Lights
        {
            LightsUBO lubo{};
            lubo.numLights = std::min(static_cast<int>(scene.lights.size()),
                                      static_cast<int>(MAX_LIGHTS));

            if(!scene.lights.empty()) {
                scene.lights[0].lightSpaceMatrix = scene.computeLightSpaceMatrix(0);
            }

            for(int i = 0; i < lubo.numLights; i++) {
                lubo.lights[i].position = scene.lights[i].position;
                lubo.lights[i].direction = scene.lights[i].direction;
                lubo.lights[i].color = scene.lights[i].color;
                lubo.lights[i].lightSpaceMatrix = scene.lights[i].lightSpaceMatrix;
            }

            lightsUBOs[imageIdx].upload(ctx.allocator, &lubo, sizeof(lubo));
        }
    }

    // ═════════════════ DESCRIPTOR POOL & SETS ═════════════════

    void Renderer::createDescriptorPool(VulkanContext& ctx, size_t frameCount, size_t materials) {
        std::array<VkDescriptorPoolSize, 2> sizes{};

        sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        sizes[0].descriptorCount = static_cast<uint32_t>(frameCount * 2 + materials);

        sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[1].descriptorCount = static_cast<uint32_t>(5 * materials + 5 + 1);

        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.poolSizeCount = static_cast<uint32_t>(sizes.size());
        info.pPoolSizes = sizes.data();
        info.maxSets = static_cast<uint32_t>(frameCount + materials + 2);

        VK_CHECK(vkCreateDescriptorPool(ctx.device, &info, nullptr, &descriptorPool), "");
    }

    void Renderer::createGlobalDescriptorSets(VulkanContext& ctx, size_t imageCount) {
        globalDescriptorSets.resize(imageCount);

        std::vector<VkDescriptorSetLayout> layouts(imageCount, globalSetLayout);
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = static_cast<uint32_t>(imageCount);
        ai.pSetLayouts = layouts.data();

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, globalDescriptorSets.data()), "");

        for(size_t i = 0; i < imageCount; i++) {
            VkDescriptorBufferInfo camInfo{cameraUBOs[i].buffer, 0, sizeof(CameraUBO)};
            VkDescriptorBufferInfo lightInfo{lightsUBOs[i].buffer, 0, sizeof(LightsUBO)};

            VkWriteDescriptorSet writes[2] = {};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = globalDescriptorSets[i];
            writes[0].dstBinding = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &camInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = globalDescriptorSets[i];
            writes[1].dstBinding = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[1].descriptorCount = 1;
            writes[1].pBufferInfo = &lightInfo;

            vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
        }
    }

    void Renderer::createLightingDescriptorSet(VulkanContext& ctx) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &lightingSetLayout;

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &lightingDescriptorSet), "");

        auto sampled = [](const Image& image) -> VkDescriptorImageInfo {
            return {image.sampler, image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        };
        std::array<VkDescriptorImageInfo, 5> images{{
            {shadowSampler, shadowMapImage.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
            sampled(environment.irradiance),
            sampled(environment.reflection),
            sampled(environment.brdf),
            sampled(environment.envCubemap)
        }};
        std::array<VkWriteDescriptorSet, 5> writes{};
        for(uint32_t i = 0; i < writes.size(); ++i) {
            auto& w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = lightingDescriptorSet;
            w.dstBinding = i;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    void Renderer::createPostDescriptorSet(VulkanContext& ctx) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &postSetLayout;

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &postDescriptorSet), "");
        updatePostDescriptorSet(ctx);
    }

    void Renderer::updatePostDescriptorSet(VulkanContext& ctx) {
        VkDescriptorImageInfo info{hdrImage.sampler, hdrImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = postDescriptorSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &info;
        vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
    }

    void Renderer::createMaterialDescriptorSets(VulkanContext& ctx, Scene& scene) {
        for(auto& mat : scene.materials) {
            mat.paramsUBO.create(ctx.allocator, sizeof(PBRMaterialParams),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_CPU_TO_GPU);
            mat.paramsUBO.upload(ctx.allocator, &mat.params, sizeof(PBRMaterialParams));

            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = descriptorPool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &materialSetLayout;

            VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &mat.descriptorSet), "");

            std::array<VkDescriptorImageInfo, 5> images{};
            for(size_t i = 0; i < images.size(); ++i) {
                const int id = mat.textureIds[i];
                const Image& fallback = i == 2 ? defaultNormalTex : defaultWhiteTex;
                const Image& sampled = id < 0 ? fallback : scene.textures.at(id);
                images[i] = {sampled.sampler, sampled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }

            VkDescriptorBufferInfo matUBOInfo{mat.paramsUBO.buffer, 0, sizeof(PBRMaterialParams)};

            std::array<VkWriteDescriptorSet, 6> writes{};
            for(int i = 0; i < 5; i++) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = mat.descriptorSet;
                writes[i].dstBinding = i;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[i].descriptorCount = 1;
                writes[i].pImageInfo = &images[i];
            }

            writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet = mat.descriptorSet;
            writes[5].dstBinding = 5;
            writes[5].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[5].descriptorCount = 1;
            writes[5].pBufferInfo = &matUBOInfo;

            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    // ═════════════════ COMMANDS & SYNC ═════════════════

    void Renderer::createCommandBuffers(VulkanContext& ctx) {
        commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = ctx.graphicsCommandPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());

        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, commandBuffers.data()), "");
    }

    void Renderer::createSyncObjects(VulkanContext& ctx) {
        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for(size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &si, nullptr, &imageAvailableSemaphores[i]), "");
            VK_CHECK(vkCreateFence(ctx.device, &fi, nullptr, &inFlightFences[i]), "");
        }
    }

    void Renderer::createPresentSemaphores(VulkanContext& ctx, size_t count) {
        imagesInFlight.assign(count, VK_NULL_HANDLE);
        renderFinishedSemaphores.resize(count);
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for(auto& semaphore : renderFinishedSemaphores)
            VK_CHECK(vkCreateSemaphore(ctx.device, &info, nullptr, &semaphore), "Present semaphore");
    }

    // ═════════════════ RECORD COMMANDS ═════════════════

    void Renderer::recordShadowPass(VkCommandBuffer cmd, Scene& scene) {
        barrierImage(cmd, shadowMapImage.image,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_ASPECT_DEPTH_BIT);

        VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depthAtt.imageView = shadowMapImage.view;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAtt.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = {shadowSize, shadowSize};
        ri.layerCount = 1;
        ri.pDepthAttachment = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);

        VkViewport vp{0.0f, 0.0f, static_cast<float>(shadowSize), static_cast<float>(shadowSize), 0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        VkRect2D sc{{0, 0}, {shadowSize, shadowSize}};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
            VkBuffer vb[] = {scene.vertexBuffer.buffer};
            VkDeviceSize offs[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vb, offs);
            vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    shadowPipelineLayout, 0, 1,
                                    &globalDescriptorSets[currentFrame], 0, nullptr);

            // 1. Opaque shadow casters (depth-only pipeline, no fragment shader)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
            for(const auto& mesh : scene.meshes) {
                const auto& mat = scene.materials.at(mesh.materialIndex);
                if(mat.alphaMode != AlphaMode::Opaque) continue;
                const auto& asset = scene.meshAssets.at(mesh.assetIndex);

                vkCmdSetCullMode(cmd, mat.params.doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
                vkCmdSetFrontFace(cmd, mesh.mirrored ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);

                ModelPushConstant push{mesh.model, mesh.normalMatrix};
                vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(ModelPushConstant), &push);
                vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
            }

            // 2. Alpha-masked shadow casters (runs alpha-cutoff fragment shader)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowMaskPipeline);
            VkDescriptorSet lastMatSet = VK_NULL_HANDLE;
            for(const auto& mesh : scene.meshes) {
                const auto& mat = scene.materials.at(mesh.materialIndex);
                if(mat.alphaMode != AlphaMode::Mask) continue;
                const auto& asset = scene.meshAssets.at(mesh.assetIndex);

                if(mat.descriptorSet != lastMatSet) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout,
                                            1, 1, &mat.descriptorSet, 0, nullptr);
                    lastMatSet = mat.descriptorSet;
                }
                vkCmdSetCullMode(cmd, mat.params.doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
                vkCmdSetFrontFace(cmd, mesh.mirrored ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);

                ModelPushConstant push{mesh.model, mesh.normalMatrix};
                vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(ModelPushConstant), &push);
                vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
            }
        }

        vkCmdEndRendering(cmd);

        barrierImage(cmd, shadowMapImage.image,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    void Renderer::recordMainPass(VkCommandBuffer cmd, Swapchain& swapchain, Scene& scene) {
        barrierImage(cmd, hdrImage.image,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_ASPECT_COLOR_BIT);

        barrierImage(cmd, swapchain.depthImage,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_ASPECT_DEPTH_BIT);

        VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtt.imageView = hdrImage.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtt.clearValue.color = {{0.05f, 0.05f, 0.08f, 1.0f}};

        VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depthAtt.imageView = swapchain.depthImageView;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAtt.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = swapchain.extent;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;
        ri.pDepthAttachment = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);

        VkViewport vp{0.0f, 0.0f,
                      static_cast<float>(swapchain.extent.width),
                      static_cast<float>(swapchain.extent.height),
                      0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        VkRect2D sc{{0, 0}, swapchain.extent};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 0, 1,
                                &globalDescriptorSets[currentFrame], 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 2, 1,
                                &lightingDescriptorSet, 0, nullptr);

        visibleCount = 0;
        std::vector<size_t> opaqueList;
        std::vector<size_t> maskList;
        std::vector<std::pair<float, size_t>> blendList;

        opaqueList.reserve(scene.meshes.size());
        for(size_t i = 0; i < scene.meshes.size(); ++i) {
            const auto& mesh = scene.meshes[i];
            const auto& asset = scene.meshAssets.at(mesh.assetIndex);
            if(!visibleInClip(cachedViewProj * mesh.model, asset.bounds)) continue;
            ++visibleCount;

            const AlphaMode mode = (mesh.materialIndex >= 0 && mesh.materialIndex < static_cast<int>(scene.materials.size()))
                ? scene.materials[mesh.materialIndex].alphaMode
                : AlphaMode::Opaque;

            if(mode == AlphaMode::Opaque) {
                opaqueList.push_back(i);
            } else if(mode == AlphaMode::Mask) {
                maskList.push_back(i);
            } else {
                const glm::vec3 center = (asset.bounds.min + asset.bounds.max) * 0.5f;
                const glm::vec4 viewPos = cachedView * (mesh.model * glm::vec4(center, 1.0f));
                blendList.emplace_back(viewPos.z, i);
            }
        }

        auto drawBatch = [&](VkPipeline pipeline, const auto& indices, auto getIndex) {
            if(indices.empty() || scene.vertexBuffer.buffer == VK_NULL_HANDLE) return;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            VkDescriptorSet lastMatSet = VK_NULL_HANDLE;
            for(const auto& entry : indices) {
                const auto& mesh = scene.meshes[getIndex(entry)];
                const auto& asset = scene.meshAssets.at(mesh.assetIndex);
                const bool validMat = mesh.materialIndex >= 0 &&
                    mesh.materialIndex < static_cast<int>(scene.materials.size());
                const bool doubleSided = validMat && scene.materials[mesh.materialIndex].params.doubleSided != 0;

                if(validMat) {
                    const VkDescriptorSet matSet = scene.materials[mesh.materialIndex].descriptorSet;
                    if(matSet != VK_NULL_HANDLE && matSet != lastMatSet) {
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                pipelineLayout, 1, 1, &matSet, 0, nullptr);
                        lastMatSet = matSet;
                    }
                }

                vkCmdSetCullMode(cmd, doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
                vkCmdSetFrontFace(cmd, mesh.mirrored ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);

                ModelPushConstant push{mesh.model, mesh.normalMatrix};
                vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(ModelPushConstant), &push);
                vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
            }
        };

        if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
            VkBuffer vb[] = {scene.vertexBuffer.buffer};
            VkDeviceSize offs[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vb, offs);
            vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        }

        // 1. Opaque geometry
        drawBatch(graphicsPipeline, opaqueList, [](size_t idx) { return idx; });

        // 2. Alpha-masked geometry
        drawBatch(graphicsMaskPipeline, maskList, [](size_t idx) { return idx; });

        // 3. Skybox (only in full PBR view so debug views keep a uniform background)
        if(debugView == 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyboxPipeline);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }

        // 4. Transparent geometry (back-to-front sorted by view-space depth)
        if(!blendList.empty()) {
            std::sort(blendList.begin(), blendList.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            drawBatch(graphicsBlendPipeline, blendList, [](const auto& p) { return p.second; });
        }

        vkCmdEndRendering(cmd);

        barrierImage(cmd, hdrImage.image,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_ASPECT_COLOR_BIT);
    }

    void Renderer::recordPostPass(VkCommandBuffer cmd, uint32_t imageIdx, Swapchain& swapchain) {
        barrierImage(cmd, swapchain.images[imageIdx],
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_NONE,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_ASPECT_COLOR_BIT);

        VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtt.imageView = swapchain.imageViews[imageIdx];
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = swapchain.extent;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(cmd, &ri);

        VkViewport vp{0.0f, 0.0f,
                      static_cast<float>(swapchain.extent.width),
                      static_cast<float>(swapchain.extent.height),
                      0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        VkRect2D sc{{0, 0}, swapchain.extent};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                postPipelineLayout, 0, 1,
                                &globalDescriptorSets[currentFrame], 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                postPipelineLayout, 1, 1,
                                &postDescriptorSet, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        vkCmdEndRendering(cmd);

        barrierImage(cmd, swapchain.images[imageIdx],
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_NONE,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_IMAGE_ASPECT_COLOR_BIT);
    }

} // namespace vpbr
