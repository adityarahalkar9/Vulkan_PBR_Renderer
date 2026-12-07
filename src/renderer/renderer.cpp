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
        createShadowRenderPass(ctx);
        createRenderPass(ctx, swapchain);
        createDescriptorSetLayouts(ctx);
        createDefaultTextures(ctx);
        environment.create(ctx, options.environment, options.environmentIntensity);
        createShadowPipeline(ctx);
        createPipelines(ctx, swapchain);
        createShadowResources(ctx);
        createFramebuffers(ctx, swapchain);
        createUniformBuffers(ctx, MAX_FRAMES_IN_FLIGHT);
        createDescriptorPool(ctx, MAX_FRAMES_IN_FLIGHT, scene.materials.size());
        createGlobalDescriptorSets(ctx, MAX_FRAMES_IN_FLIGHT);
        createLightingDescriptorSet(ctx);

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

        gpuTimer.destroy(ctx.device);
        environment.destroy(ctx);
        defaultWhiteTex.destroy(ctx.allocator, ctx.device);
        defaultNormalTex.destroy(ctx.allocator, ctx.device);

        for(auto fb : framebuffers) {
            if(fb != VK_NULL_HANDLE) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        }
        framebuffers.clear();

        if(shadowFramebuffer != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(ctx.device, shadowFramebuffer, nullptr);
            shadowFramebuffer = VK_NULL_HANDLE;
        }

        if(descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
            descriptorPool = VK_NULL_HANDLE;
        }

        if(shadowPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx.device, shadowPipeline, nullptr);
            shadowPipeline = VK_NULL_HANDLE;
        }
        if(graphicsPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
            graphicsPipeline = VK_NULL_HANDLE;
        }

        if(shadowPipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx.device, shadowPipelineLayout, nullptr);
            shadowPipelineLayout = VK_NULL_HANDLE;
        }
        if(pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }

        if(lightingSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, lightingSetLayout, nullptr);
            lightingSetLayout = VK_NULL_HANDLE;
        }
        if(materialSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, materialSetLayout, nullptr);
            materialSetLayout = VK_NULL_HANDLE;
        }
        if(globalSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(ctx.device, globalSetLayout, nullptr);
            globalSetLayout = VK_NULL_HANDLE;
        }

        if(shadowRenderPass != VK_NULL_HANDLE) {
            vkDestroyRenderPass(ctx.device, shadowRenderPass, nullptr);
            shadowRenderPass = VK_NULL_HANDLE;
        }
        if(renderPass != VK_NULL_HANDLE) {
            vkDestroyRenderPass(ctx.device, renderPass, nullptr);
            renderPass = VK_NULL_HANDLE;
        }

        LOG_INFO("Renderer cleaned up.");
    }

    void Renderer::recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                                     uint32_t width, uint32_t height)
    {
        ctx.waitIdle();

        for(auto fb : framebuffers) {
            if(fb != VK_NULL_HANDLE) vkDestroyFramebuffer(ctx.device, fb, nullptr);
        }
        framebuffers.clear();

        for(auto sem : renderFinishedSemaphores) vkDestroySemaphore(ctx.device, sem, nullptr);
        renderFinishedSemaphores.clear();
        const auto oldColor = swapchain.imageFormat, oldDepth = swapchain.depthFormat;
        swapchain.recreate(ctx, width, height);
        if(swapchain.imageFormat != oldColor || swapchain.depthFormat != oldDepth) {
            vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
            vkDestroyRenderPass(ctx.device, renderPass, nullptr);
            graphicsPipeline = VK_NULL_HANDLE;
            pipelineLayout = VK_NULL_HANDLE;
            renderPass = VK_NULL_HANDLE;
            createRenderPass(ctx, swapchain);
            createPipelines(ctx, swapchain);
        }
        createFramebuffers(ctx, swapchain);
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
                            case SDL_SCANCODE_LEFTBRACKET: exposureStops = std::max(-8.0f, exposureStops - 0.5f); break;
                            case SDL_SCANCODE_RIGHTBRACKET: exposureStops = std::min(8.0f, exposureStops + 0.5f); break;
                            default: break;
                        }
                    }
                    break;
                }

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if(event.button.button == SDL_BUTTON_LEFT) mouseCaptured = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if(event.button.button == SDL_BUTTON_LEFT) mouseCaptured = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if(mouseCaptured) {
                    camera.yaw += event.motion.xrel * camera.mouseSensitivity;
                    camera.pitch -= event.motion.yrel * camera.mouseSensitivity;
                    camera.pitch = std::clamp(camera.pitch, -89.0f, 89.0f);
                    camera.updateCameraVectors();
                }
                break;

            case SDL_EVENT_WINDOW_FOCUS_LOST:
                std::fill(std::begin(keys), std::end(keys), false);
                mouseCaptured = false;
                break;

            default:
                break;
        }
    }

    void Renderer::update(Scene& scene, float dt) {
        float speed = scene.camera.movementSpeed * std::min(dt, 0.1f);

        if(keys[SDL_SCANCODE_W]) scene.camera.position += scene.camera.front * speed;
        if(keys[SDL_SCANCODE_S]) scene.camera.position -= scene.camera.front * speed;
        if(keys[SDL_SCANCODE_A]) scene.camera.position -= scene.camera.right * speed;
        if(keys[SDL_SCANCODE_D]) scene.camera.position += scene.camera.right * speed;
        if(keys[SDL_SCANCODE_SPACE]) scene.camera.position += scene.camera.up * speed;
        if(keys[SDL_SCANCODE_LSHIFT]) scene.camera.position -= scene.camera.up * speed;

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

        // Record commands
        VkCommandBuffer cmd = commandBuffers[currentFrame];

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo), "");

        gpuTimer.start(cmd, currentFrame);
        recordShadowPass(cmd, scene);
        gpuTimer.endShadow(cmd, currentFrame);
        recordMainPass(cmd, imageIndex, swapchain, scene);
        gpuTimer.finish(cmd, currentFrame);

        Buffer readback;
        if(capture) {
            if(!swapchain.canCapture) throw std::runtime_error("Surface does not support frame capture");
            readback.create(ctx.allocator, VkDeviceSize(swapchain.extent.width) * swapchain.extent.height * 4,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);
            recordCapture(cmd, swapchain.images[imageIndex], swapchain.extent, readback.buffer);
        }
        VK_CHECK(vkEndCommandBuffer(cmd), "");

        // Submit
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

        // Present
        VkPresentInfoKHR present{};
        present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = signalSems;
        present.swapchainCount = 1;
        present.pSwapchains = &swapchain.swapchain;
        present.pImageIndices = &imageIndex;

        result = vkQueuePresentKHR(ctx.presentQueue, &present);

        if(result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
        {
            framebufferResized = true;
        }
        else if(result != VK_SUCCESS) {
            throw std::runtime_error("Failed to present");
        }

        currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
        return true;
    }

    // ═════════════════ RENDER PASSES ═════════════════

    void Renderer::createRenderPass(VulkanContext& ctx, Swapchain& swapchain) {
        VkAttachmentDescription color{};
        color.format = swapchain.imageFormat;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentDescription depth{};
        depth.format = swapchain.depthFormat;
        depth.samples = VK_SAMPLE_COUNT_1_BIT;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.srcStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        std::array<VkAttachmentDescription, 2> attachments = {color, depth};

        VkRenderPassCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        info.attachmentCount = 2;
        info.pAttachments = attachments.data();
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = 1;
        info.pDependencies = &dep;

        VK_CHECK(vkCreateRenderPass(ctx.device, &info, nullptr, &renderPass), "");
    }

    void Renderer::createShadowRenderPass(VulkanContext& ctx) {
        VkAttachmentDescription depth{};
        depth.format = findDepthFormat(ctx.physicalDevice, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
        depth.samples = VK_SAMPLE_COUNT_1_BIT;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

        VkAttachmentReference depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        dep.dstStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.srcStageMask |= dep.dstStageMask;
        dep.srcAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkSubpassDependency sampled{};
        sampled.srcSubpass = 0;
        sampled.dstSubpass = VK_SUBPASS_EXTERNAL;
        sampled.srcStageMask = dep.dstStageMask;
        sampled.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        sampled.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        sampled.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        const std::array dependencies{dep, sampled};

        VkRenderPassCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        info.attachmentCount = 1;
        info.pAttachments = &depth;
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        info.dependencyCount = 2;
        info.pDependencies = dependencies.data();

        VK_CHECK(vkCreateRenderPass(ctx.device, &info, nullptr, &shadowRenderPass), "");
    }

    // ═════════════════ DESCRIPTOR LAYOUTS ═════════════════

    void Renderer::createDescriptorSetLayouts(VulkanContext& ctx) {
        // Set 0: global (camera + lights)
        {
            std::array<VkDescriptorSetLayoutBinding, 2> b{};

            b[0].binding = 0;
            b[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b[0].descriptorCount = 1;
            b[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            b[1].binding = 1;
            b[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b[1].descriptorCount = 1;
            b[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            VkDescriptorSetLayoutCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            info.bindingCount = 2;
            info.pBindings = b.data();

            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr,
                                                 &globalSetLayout), "");
        }

        // Set 1: material (5 textures + 1 UBO)
        {
            std::array<VkDescriptorSetLayoutBinding, 6> b{};

            for(uint32_t i = 0; i < 5; i++) {
                b[i].binding = i;
                b[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                b[i].descriptorCount = 1;
                b[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            }

            b[5].binding = 5;
            b[5].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            b[5].descriptorCount = 1;
            b[5].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

            VkDescriptorSetLayoutCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            info.bindingCount = 6;
            info.pBindings = b.data();

            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr,
                                                 &materialSetLayout), "");
        }

        // Set 2: shadow depth, diffuse irradiance, prefiltered reflections, BRDF LUT.
        {
            std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
            for(uint32_t i = 0; i < bindings.size(); ++i)
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();

            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr,
                                                 &lightingSetLayout), "");
        }

    }

    // ═════════════════ DEFAULT TEXTURES ═════════════════

    void Renderer::createDefaultTextures(VulkanContext& ctx) {
        TextureLoader::createSolidColor(glm::vec4(1.0f), defaultWhiteTex, ctx);
        TextureLoader::createSolidColor(glm::vec4(0.5f, 0.5f, 1.0f, 1.0f),
                                        defaultNormalTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);

    }

    // ═════════════════ SHADOW RESOURCES ═════════════════

    void Renderer::createShadowResources(VulkanContext& ctx) {
        VkFormat depthFormat = findDepthFormat(ctx.physicalDevice, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);

        shadowMapImage.create(ctx.allocator, shadowSize, shadowSize,
                              depthFormat,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        shadowMapImage.createView(ctx.device, depthFormat,
                                  VK_IMAGE_ASPECT_DEPTH_BIT, 1);

        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = VK_FILTER_NEAREST;
        si.minFilter = VK_FILTER_NEAREST;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.anisotropyEnable = VK_FALSE;
        si.compareEnable = VK_FALSE;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.maxLod = 1.0f;

        VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, &shadowSampler), "");

        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = shadowRenderPass;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &shadowMapImage.view;
        fbi.width = shadowSize;
        fbi.height = shadowSize;
        fbi.layers = 1;

        VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &shadowFramebuffer), "");

    }

    // ═════════════════ PIPELINES ═════════════════

    void Renderer::createPipelines(VulkanContext& ctx, Swapchain& swapchain) {
        auto vertCode = readShaderFile("shaders/pbr.vert.spv");
        auto fragCode = readShaderFile("shaders/pbr.frag.spv");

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

        auto bindingDesc = Vertex::getBindingDescription();
        auto attrDescs = Vertex::getAttributeDescriptions();

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &bindingDesc;
        vertexInput.vertexAttributeDescriptionCount =
            static_cast<uint32_t>(attrDescs.size());
        vertexInput.pVertexAttributeDescriptions = attrDescs.data();

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vs{};
        vs.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vs.viewportCount = 1;
        vs.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        cba.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        std::array<VkDynamicState, 2> dyn = {VK_DYNAMIC_STATE_VIEWPORT,
                                             VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{};
        dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn.data();

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(ModelPushConstant);

        std::array<VkDescriptorSetLayout, 3> layouts = {
            globalSetLayout, materialSetLayout, lightingSetLayout
        };

        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 3;
        pli.pSetLayouts = layouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;

        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pipelineLayout), "");

        VkGraphicsPipelineCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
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
        pi.renderPass = renderPass;
        pi.subpass = 0;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi,
                                           nullptr, &graphicsPipeline), "");

        encodeSrgb = swapchain.imageFormat == VK_FORMAT_B8G8R8A8_UNORM ||
            swapchain.imageFormat == VK_FORMAT_R8G8B8A8_UNORM;
    }

    void Renderer::createShadowPipeline(VulkanContext& ctx) {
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

        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        auto attributes = Vertex::getAttributeDescriptions();
        std::array shadowAttributes{attributes[0], attributes[2], attributes[4]};

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = static_cast<uint32_t>(shadowAttributes.size());
        vertexInput.pVertexAttributeDescriptions = shadowAttributes.data();

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vs{};
        vs.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vs.viewportCount = 1;
        vs.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.depthClampEnable = VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = 1.25f;
        rs.depthBiasSlopeFactor = 1.75f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0;

        std::array<VkDynamicState, 2> dyn = {VK_DYNAMIC_STATE_VIEWPORT,
                                             VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{};
        dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn.data();

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(ModelPushConstant);

        VkDescriptorSetLayout setLayouts[] = {globalSetLayout, materialSetLayout};

        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 2;
        pli.pSetLayouts = setLayouts;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;

        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                        &shadowPipelineLayout), "");

        VkGraphicsPipelineCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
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
        pi.layout = shadowPipelineLayout;
        pi.renderPass = shadowRenderPass;
        pi.subpass = 0;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi,
                                           nullptr, &shadowPipeline), "");

    }

    // ═════════════════ FRAMEBUFFERS ═════════════════

    void Renderer::createFramebuffers(VulkanContext& ctx, Swapchain& swapchain) {
        framebuffers.resize(swapchain.imageViews.size());

        for(size_t i = 0; i < swapchain.imageViews.size(); i++) {
            std::array<VkImageView, 2> attachments = {
                swapchain.imageViews[i], swapchain.depthImageView
            };

            VkFramebufferCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            info.renderPass = renderPass;
            info.attachmentCount = 2;
            info.pAttachments = attachments.data();
            info.width = swapchain.extent.width;
            info.height = swapchain.extent.height;
            info.layers = 1;

            VK_CHECK(vkCreateFramebuffer(ctx.device, &info, nullptr,
                                         &framebuffers[i]), "");
        }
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
            CameraUBO cam;
            cam.view = scene.camera.getViewMatrix();
            cam.proj = scene.camera.getProjectionMatrix(aspect);
            cam.viewProj = cam.proj * cam.view;
            cam.cameraPos = glm::vec4(scene.camera.position, 1.0f);

            cam.exposure = std::exp2(exposureStops);
            cam.debugView = debugView;
            cam.shadowsEnabled = shadowsEnabled;
            cam.encodeSrgb = encodeSrgb;
            cameraUBOs[imageIdx].upload(ctx.allocator, &cam, sizeof(cam));
        }

        // Lights
        {
            LightsUBO lubo{};
            lubo.numLights = std::min(static_cast<int>(scene.lights.size()),
                                      static_cast<int>(MAX_LIGHTS));

            // Update light space matrix for shadow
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
        sizes[1].descriptorCount = static_cast<uint32_t>(5 * materials + 4);

        VkDescriptorPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        info.poolSizeCount = 2;
        info.pPoolSizes = sizes.data();
        info.maxSets = static_cast<uint32_t>(frameCount + materials + 1);

        VK_CHECK(vkCreateDescriptorPool(ctx.device, &info, nullptr, &descriptorPool), "");
    }

    void Renderer::createGlobalDescriptorSets(VulkanContext& ctx, size_t imageCount) {
        globalDescriptorSets.resize(imageCount);

        std::vector<VkDescriptorSetLayout> layouts(imageCount, globalSetLayout);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = static_cast<uint32_t>(imageCount);
        ai.pSetLayouts = layouts.data();

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai,
                                          globalDescriptorSets.data()), "");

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
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = descriptorPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &lightingSetLayout;

        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai,
                                          &lightingDescriptorSet), "");

        auto sampled = [](const Image& image) -> VkDescriptorImageInfo {
            return {image.sampler, image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            };
        std::array<VkDescriptorImageInfo, 4> images{{
            {shadowSampler, shadowMapImage.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
            sampled(environment.irradiance), sampled(environment.reflection), sampled(environment.brdf)}};
        std::array<VkWriteDescriptorSet, 4> writes{};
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

    void Renderer::createMaterialDescriptorSets(VulkanContext& ctx, Scene& scene) {
        for(auto& mat : scene.materials) {
            // Create material UBO
            mat.paramsUBO.create(ctx.allocator, sizeof(PBRMaterialParams),
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                 VMA_MEMORY_USAGE_CPU_TO_GPU);
            mat.paramsUBO.upload(ctx.allocator, &mat.params,
                                 sizeof(PBRMaterialParams));

            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = descriptorPool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &materialSetLayout;

            VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai,
                                              &mat.descriptorSet), "");

            std::array<VkDescriptorImageInfo, 5> images{};

            for(size_t i = 0; i < images.size(); ++i) {
                const int id = mat.textureIds[i];
                const Image& fallback = i == 2 ? defaultNormalTex : defaultWhiteTex;
                const Image& sampled = id < 0 ? fallback : scene.textures.at(id);
                images[i] = {sampled.sampler, sampled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            }

            VkDescriptorBufferInfo matUBOInfo{};
            matUBOInfo.buffer = mat.paramsUBO.buffer;
            matUBOInfo.offset = 0;
            matUBOInfo.range = sizeof(PBRMaterialParams);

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

            vkUpdateDescriptorSets(ctx.device, 6, writes.data(), 0, nullptr);
        }
    }

    // ═════════════════ COMMANDS & SYNC ═════════════════

    void Renderer::createCommandBuffers(VulkanContext& ctx) {
        commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = ctx.graphicsCommandPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());

        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, commandBuffers.data()), "");
    }

    void Renderer::createSyncObjects(VulkanContext& ctx) {
        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);

        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for(size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &si, nullptr,
                                       &imageAvailableSemaphores[i]), "");

            VK_CHECK(vkCreateFence(ctx.device, &fi, nullptr,
                                   &inFlightFences[i]), "");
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
        VkClearValue clear{};
        clear.depthStencil = {1.0f, 0};

        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = shadowRenderPass;
        rp.framebuffer = shadowFramebuffer;
        rp.renderArea.extent = {shadowSize, shadowSize};
        rp.clearValueCount = 1;
        rp.pClearValues = &clear;

        vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

        VkViewport vp{};
        vp.width = static_cast<float>(shadowSize);
        vp.height = static_cast<float>(shadowSize);
        vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &vp);

        VkRect2D sc{};
        sc.extent = {shadowSize, shadowSize};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                shadowPipelineLayout, 0, 1,
                                &globalDescriptorSets[currentFrame], 0, nullptr);

        for(const auto& mesh : scene.meshes) {
            if(!shadowsEnabled) break;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout,
                                    1, 1, &scene.materials.at(mesh.materialIndex).descriptorSet, 0, nullptr);
            ModelPushConstant push;
            push.model = mesh.transform.getMatrix();
            vkCmdPushConstants(cmd, shadowPipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT, 0,
                               sizeof(ModelPushConstant), &push);

            VkBuffer vb[] = {mesh.vertexBuffer.buffer};
            VkDeviceSize offs[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vb, offs);
            vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(cmd);
    }

    void Renderer::recordMainPass(VkCommandBuffer cmd, uint32_t imageIdx,
                                  Swapchain& swapchain, Scene& scene)
    {
        std::array<VkClearValue, 2> clears{};
        clears[0].color = {{0.05f, 0.05f, 0.08f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0};

        VkRenderPassBeginInfo rp{};
        rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp.renderPass = renderPass;
        rp.framebuffer = framebuffers[imageIdx];
        rp.renderArea.extent = swapchain.extent;
        rp.clearValueCount = 2;
        rp.pClearValues = clears.data();

        vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

        VkViewport vp{};
        vp.width = static_cast<float>(swapchain.extent.width);
        vp.height = static_cast<float>(swapchain.extent.height);
        vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &vp);

        VkRect2D sc{};
        sc.extent = swapchain.extent;
        vkCmdSetScissor(cmd, 0, 1, &sc);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 0, 1,
                                &globalDescriptorSets[currentFrame], 0, nullptr);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 2, 1,
                                &lightingDescriptorSet, 0, nullptr);

        const glm::mat4 cameraClip = scene.camera.getProjectionMatrix(vp.width / vp.height) *
            scene.camera.getViewMatrix();
        visibleCount = 0;
        for(const auto& mesh : scene.meshes) {
            const glm::mat4 model = mesh.transform.getMatrix();
            if(!visibleInClip(cameraClip * model, mesh.bounds)) continue;
            ++visibleCount;
            if(mesh.materialIndex >= 0 &&
               mesh.materialIndex < static_cast<int>(scene.materials.size()) &&
               scene.materials[mesh.materialIndex].descriptorSet != VK_NULL_HANDLE)
            {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        pipelineLayout, 1, 1,
                                        &scene.materials[mesh.materialIndex].descriptorSet,
                                        0, nullptr);
            }

            ModelPushConstant push;
            push.model = model;
            vkCmdPushConstants(cmd, pipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT, 0,
                               sizeof(ModelPushConstant), &push);

            VkBuffer vb[] = {mesh.vertexBuffer.buffer};
            VkDeviceSize offs[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vb, offs);
            vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, mesh.indexCount, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(cmd);
    }

} // namespace vpbr
