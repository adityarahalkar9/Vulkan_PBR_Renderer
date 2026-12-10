#include "renderer/renderer.h"
#include "renderer/capture.h"
#include "renderer/texture_loader.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <glm/gtc/matrix_transform.hpp>
#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include "scene/visibility.h"

namespace vpbr {

    namespace {
        VkShaderModuleCreateInfo inlineShaderModule(const std::vector<uint32_t>& code) {
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize = code.size() * sizeof(uint32_t);
            info.pCode = code.data();
            return info;
        }
    }

    // ═════════════════ INIT / CLEANUP ═════════════════

    void Renderer::init(VulkanContext& ctx, Swapchain& swapchain, Scene& scene,
                        const Options& options, SDL_Window* window)
    {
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
        bindlessHeap.init(ctx);
        gpuScene.init(ctx, "shaders");
        hizPyramid.init(ctx, swapchain.extent, "shaders");
        environment.create(ctx, options.environment, options.environmentIntensity);
        createShadowResources(ctx);
        createHdrResources(ctx, swapchain.extent);
        createShadowPipelines(ctx);
        createPipelines(ctx, swapchain);
        createPostPipeline(ctx, swapchain);
        createUniformBuffers(ctx, MAX_FRAMES_IN_FLIGHT);
        createDescriptorPool(ctx, MAX_FRAMES_IN_FLIGHT);
        createGlobalDescriptorSets(ctx, MAX_FRAMES_IN_FLIGHT);
        createLightingDescriptorSet(ctx);
        gpuScene.uploadScene(ctx, scene, bindlessHeap, defaultWhiteTex, defaultNormalTex);
        createCommandBuffers(ctx);
        createSyncObjects(ctx);
        createPresentSemaphores(ctx, swapchain.images.size());

        if(window && options.capture.empty()) {
            debugUI.init(ctx, swapchain, window);
        }

        LOG_INFO("Renderer initialized (Phase 2 GPU-Driven + Bindless + Hi-Z).");
    }

    void Renderer::cleanup(VulkanContext& ctx) {
        ctx.waitIdle();

        debugUI.cleanup(ctx.device);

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

        hizPyramid.cleanup(ctx);
        gpuScene.cleanup(ctx);
        bindlessHeap.cleanup(ctx.device);

        gpuTimer.destroy(ctx.device);
        environment.destroy(ctx);
        defaultWhiteTex.destroy(ctx.allocator, ctx.device);
        defaultNormalTex.destroy(ctx.allocator, ctx.device);

        if(descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
            descriptorPool = VK_NULL_HANDLE;
        }

        auto destroyPipeline = [&](VkPipeline& p) {
            if(p != VK_NULL_HANDLE) { vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; }
        };
        auto destroyLayout = [&](VkPipelineLayout& l) {
            if(l != VK_NULL_HANDLE) { vkDestroyPipelineLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; }
        };
        auto destroySetLayout = [&](VkDescriptorSetLayout& l) {
            if(l != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; }
        };

        destroyPipeline(graphicsPipeline);
        destroyPipeline(graphicsMaskPipeline);
        destroyPipeline(graphicsBlendPipeline);
        destroyPipeline(skyboxPipeline);
        destroyPipeline(shadowPipeline);
        destroyPipeline(shadowMaskPipeline);
        destroyPipeline(postPipeline);

        destroyLayout(pipelineLayout);
        destroyLayout(shadowPipelineLayout);
        destroyLayout(postPipelineLayout);

        destroySetLayout(globalSetLayout);
        destroySetLayout(lightingSetLayout);
        destroySetLayout(postSetLayout);

        LOG_INFO("Renderer cleaned up.");
    }

    void Renderer::recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                                     uint32_t width, uint32_t height)
    {
        if(width == 0 || height == 0) return;

        ctx.waitIdle();

        for(auto semaphore : renderFinishedSemaphores) vkDestroySemaphore(ctx.device, semaphore, nullptr);
        renderFinishedSemaphores.clear();
        imagesInFlight.clear();
        const VkFormat oldColor = swapchain.imageFormat;
        const VkFormat oldDepth = swapchain.depthFormat;

        swapchain.recreate(ctx, width, height);
        imagesInFlight.assign(swapchain.images.size(), VK_NULL_HANDLE);

        hdrImage.destroy(ctx.allocator, ctx.device);
        createHdrResources(ctx, swapchain.extent);
        hizPyramid.resize(ctx, swapchain.extent);
        hasPrevCamera = false;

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

        debugUI.recreate(ctx, swapchain);
        createPresentSemaphores(ctx, swapchain.images.size());
        framebufferResized = false;
    }

    // ═════════════════ INPUT & UPDATE ═════════════════

    const char* Renderer::viewName() const {
        return views.at(debugView).data();
    }

    void Renderer::handleInput(const SDL_Event& event, Camera& camera) {
        debugUI.handleEvent(event);
        switch(event.type) {
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                {
                    bool down = (event.type == SDL_EVENT_KEY_DOWN);
                    if(down && debugUI.wantsKeyboard()) break;
                    keys[event.key.scancode] = down;
                    if(down && !event.key.repeat) {
                        switch(event.key.scancode) {
                            case SDL_SCANCODE_F1: debugView = (debugView + 1) % static_cast<int>(views.size()); break;
                            case SDL_SCANCODE_F2: shadowsEnabled = !shadowsEnabled; break;
                            case SDL_SCANCODE_F3: toneMapper = (toneMapper + 1) % 3; break;
                            case SDL_SCANCODE_F4: debugUI.toggleVisible(); break;
                            case SDL_SCANCODE_TAB: camera.setOrbitMode(!camera.orbitMode); break;
                            case SDL_SCANCODE_F:
                            case SDL_SCANCODE_HOME: camera.resetView(); break;
                            case SDL_SCANCODE_LEFTBRACKET: exposureStops = std::max(-8.0f, exposureStops - 0.5f); break;
                            case SDL_SCANCODE_RIGHTBRACKET: exposureStops = std::min(8.0f, exposureStops + 0.5f); break;
                            default: break;
                        }
                    }
                    break;
                }

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if(debugUI.wantsMouse()) break;
                {
                    const bool shift = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
                    if(event.button.button == SDL_BUTTON_RIGHT || (event.button.button == SDL_BUTTON_MIDDLE && shift)) {
                        panCaptured = true;
                    } else if(event.button.button == SDL_BUTTON_LEFT || event.button.button == SDL_BUTTON_MIDDLE) {
                        mouseCaptured = true;
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if(event.button.button == SDL_BUTTON_LEFT || event.button.button == SDL_BUTTON_MIDDLE)
                    mouseCaptured = false;
                if(event.button.button == SDL_BUTTON_RIGHT || event.button.button == SDL_BUTTON_MIDDLE)
                    panCaptured = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if(panCaptured) {
                    const float vpH = hdrImage.height > 0 ? static_cast<float>(hdrImage.height) : 720.0f;
                    camera.pan(event.motion.xrel, event.motion.yrel, vpH);
                } else if(mouseCaptured) {
                    camera.orbit(event.motion.xrel, event.motion.yrel);
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if(debugUI.wantsMouse()) break;
                {
                    float wheelY = event.wheel.y;
                    if(event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) wheelY = -wheelY;
                    camera.zoom(wheelY);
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
        lastDeltaTime = dt;
        if(!debugUI.wantsKeyboard()) {
            const float speed = scene.camera.movementSpeed * std::min(dt, 0.1f);
            glm::vec3 moveDelta(0.0f);
            if(keys[SDL_SCANCODE_W]) moveDelta += scene.camera.front * speed;
            if(keys[SDL_SCANCODE_S]) moveDelta -= scene.camera.front * speed;
            if(keys[SDL_SCANCODE_A]) moveDelta -= scene.camera.right * speed;
            if(keys[SDL_SCANCODE_D]) moveDelta += scene.camera.right * speed;
            if(keys[SDL_SCANCODE_SPACE]) moveDelta += scene.camera.worldUp * speed;
            if(keys[SDL_SCANCODE_LSHIFT]) moveDelta -= scene.camera.worldUp * speed;
            if(moveDelta != glm::vec3(0.0f)) scene.camera.move(moveDelta);
        }
        scene.camera.tick(dt);
    }

    // ═════════════════ DRAW FRAME (RENDER GRAPH) ═════════════════

    bool Renderer::drawFrame(VulkanContext& ctx, Swapchain& swapchain, Scene& scene,
                             const std::filesystem::path* capture)
    {
        VK_CHECK(vkWaitForFences(ctx.device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX),
                 "Frame synchronization");

        gpuTimer.collect(ctx.device, currentFrame);
        lastCullStats = gpuScene.readStats(ctx.allocator, currentFrame);
        visibleCount = lastCullStats.opaqueDrawn + lastCullStats.maskDrawn;

        uint32_t imageIndex;
        VkResult result = vkAcquireNextImageKHR(
            ctx.device, swapchain.swapchain, 200'000'000,
            imageAvailableSemaphores[currentFrame], VK_NULL_HANDLE, &imageIndex);

        if(result == VK_TIMEOUT || result == VK_NOT_READY) return false;
        if(result == VK_ERROR_OUT_OF_DATE_KHR) {
            framebufferResized = true;
            return false;
        }
        framebufferResized |= (result == VK_SUBOPTIMAL_KHR);
        if(result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
        }

        if(imagesInFlight[imageIndex] != VK_NULL_HANDLE) {
            VK_CHECK(vkWaitForFences(ctx.device, 1, &imagesInFlight[imageIndex], VK_TRUE, UINT64_MAX),
                     "Frame synchronization");
        }
        imagesInFlight[imageIndex] = inFlightFences[currentFrame];

        encodeSrgb = (swapchain.imageFormat != VK_FORMAT_B8G8R8A8_SRGB &&
                      swapchain.imageFormat != VK_FORMAT_R8G8B8A8_SRGB);

        const float aspect = swapchain.extent.width / static_cast<float>(swapchain.extent.height);
        updateUniformBuffers(ctx, currentFrame, scene, aspect);

        const bool drawUI = !capture && debugUI.isInitialized() && debugUI.isVisible();
        if(drawUI) {
            debugUI.beginFrame();
            DebugUIState uiState{};
            uiState.debugView = &debugView;
            uiState.toneMapper = &toneMapper;
            uiState.exposureStops = &exposureStops;
            uiState.shadowsEnabled = &shadowsEnabled;
            uiState.gpuFrustumCull = &gpuFrustumCull;
            uiState.gpuHiZCull = &gpuHiZCull;
            uiState.visibleMeshes = visibleCount;
            uiState.totalMeshes = static_cast<unsigned>(scene.meshes.size());
            uiState.gpuOpaqueDrawn = lastCullStats.opaqueDrawn;
            uiState.gpuMaskDrawn = lastCullStats.maskDrawn;
            uiState.gpuFrustumCulled = lastCullStats.frustumCulled;
            uiState.gpuHiZCulled = lastCullStats.hizCulled;
            uiState.bindlessTextures = bindlessHeap.textureCount();
            uiState.hizMips = hizPyramid.mipCount();
            uiState.frameDt = lastDeltaTime;
            debugUI.drawInspector(ctx, gpuTimer, scene, uiState);
        }

        VK_CHECK(vkResetCommandBuffer(commandBuffers[currentFrame], 0), "Frame synchronization");
        VkCommandBuffer cmd = commandBuffers[currentFrame];

        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo), "");

        // Build and execute Vulkan 1.4 RenderGraph
        renderGraph.reset();

        const auto rgShadow = renderGraph.importImage(RGImageImport{
            .name = "ShadowMap",
            .image = shadowMapImage.image,
            .view = shadowMapImage.view,
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .initialStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .finalStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .finalAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        });

        const auto rgHdr = renderGraph.importImage(RGImageImport{
            .name = "HdrColor",
            .image = hdrImage.image,
            .view = hdrImage.view,
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .initialStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .finalStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .finalAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        });

        const auto rgDepth = renderGraph.importImage(RGImageImport{
            .name = "SceneDepth",
            .image = swapchain.depthImage,
            .view = swapchain.depthImageView,
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .initialStage = VK_PIPELINE_STAGE_2_NONE,
            .initialAccess = VK_ACCESS_2_NONE,
            .finalLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalStage = VK_PIPELINE_STAGE_2_NONE,
            .finalAccess = VK_ACCESS_2_NONE
        });

        const auto rgHiz = renderGraph.importImage(RGImageImport{
            .name = "HiZPyramid",
            .image = hizPyramid.image(),
            .view = hizPyramid.fullView(),
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevels = hizPyramid.mipCount(),
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .initialStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .finalStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .finalAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        });

        const auto rgSwap = renderGraph.importImage(RGImageImport{
            .name = "Swapchain",
            .image = swapchain.images[imageIndex],
            .view = swapchain.imageViews[imageIndex],
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .initialStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .initialAccess = VK_ACCESS_2_NONE,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .finalStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .finalAccess = VK_ACCESS_2_NONE
        });

        const auto rgIndOpaque = renderGraph.importBuffer(RGBufferImport{
            .name = "IndirectOpaque", .buffer = gpuScene.indirectOpaqueBuffer(currentFrame)
        });
        const auto rgIndMask = renderGraph.importBuffer(RGBufferImport{
            .name = "IndirectMask", .buffer = gpuScene.indirectMaskBuffer(currentFrame)
        });
        const auto rgVisOpaque = renderGraph.importBuffer(RGBufferImport{
            .name = "VisibleOpaque", .buffer = gpuScene.visibleOpaqueBuffer(currentFrame)
        });
        const auto rgVisMask = renderGraph.importBuffer(RGBufferImport{
            .name = "VisibleMask", .buffer = gpuScene.visibleMaskBuffer(currentFrame)
        });
        const auto rgDrawCounts = renderGraph.importBuffer(RGBufferImport{
            .name = "DrawCounts", .buffer = gpuScene.drawCountBuffer(currentFrame)
        });

        const glm::mat4 pView = hasPrevCamera ? prevView : cachedView;
        const glm::mat4 pProj = hasPrevCamera ? prevProj : cachedProj;
        const glm::mat4 pVP = hasPrevCamera ? prevViewProj : cachedViewProj;
        const bool useHiZ = gpuHiZCull && hasPrevCamera && !capture;

        renderGraph.addPass("GpuCull",
            [&](RGPassBuilder& b) {
                b.read(rgHiz, RGImageUsage::ComputeShaderRead);
                b.write(rgIndOpaque, RGBufferUsage::StorageWrite);
                b.write(rgIndMask, RGBufferUsage::StorageWrite);
                b.write(rgVisOpaque, RGBufferUsage::StorageWrite);
                b.write(rgVisMask, RGBufferUsage::StorageWrite);
                b.write(rgDrawCounts, RGBufferUsage::StorageWrite);
            },
            [&](VkCommandBuffer c) {
                gpuScene.recordCullPass(c, currentFrame, cachedViewProj,
                                        pView, pProj, pVP, scene.camera.nearPlane,
                                        hizPyramid, gpuFrustumCull, useHiZ);
            });

        if(shadowsEnabled) {
            renderGraph.addPass("Shadow",
                [&](RGPassBuilder& b) {
                    b.write(rgShadow, RGImageUsage::DepthAttachmentWrite);
                },
                [&](VkCommandBuffer c) {
                    recordShadowPass(c, scene);
                });
        }

        renderGraph.addPass("Main",
            [&](RGPassBuilder& b) {
                if(shadowsEnabled) b.read(rgShadow, RGImageUsage::DepthShaderRead);
                b.read(rgIndOpaque, RGBufferUsage::IndirectRead);
                b.read(rgIndMask, RGBufferUsage::IndirectRead);
                b.read(rgDrawCounts, RGBufferUsage::IndirectRead);
                b.read(rgVisOpaque, RGBufferUsage::StorageRead);
                b.read(rgVisMask, RGBufferUsage::StorageRead);
                b.write(rgHdr, RGImageUsage::ColorAttachmentWrite);
                b.write(rgDepth, RGImageUsage::DepthAttachmentWrite);
            },
            [&](VkCommandBuffer c) {
                recordMainPass(c, swapchain, scene);
            });

        renderGraph.addPass("HiZBuild",
            [&](RGPassBuilder& b) {
                b.read(rgDepth, RGImageUsage::ComputeShaderRead);
                b.write(rgHiz, RGImageUsage::ComputeStorageWrite);
            },
            [&](VkCommandBuffer c) {
                hizPyramid.build(c, swapchain.depthImageView, swapchain.extent);
            });

        renderGraph.addPass("Post",
            [&](RGPassBuilder& b) {
                b.read(rgHdr, RGImageUsage::FragmentShaderRead);
                b.write(rgSwap, RGImageUsage::ColorAttachmentWrite);
            },
            [&](VkCommandBuffer c) {
                recordPostPass(c, imageIndex, swapchain);
            });

        if(drawUI) {
            renderGraph.addPass("DebugUI",
                [&](RGPassBuilder& b) {
                    b.write(rgSwap, RGImageUsage::ColorAttachmentWrite);
                },
                [&](VkCommandBuffer c) {
                    debugUI.render(c, swapchain.imageViews[imageIndex], swapchain.extent);
                });
        }

        renderGraph.compile();
        renderGraph.execute(cmd, &gpuTimer, currentFrame);

        prevView = cachedView;
        prevProj = cachedProj;
        prevViewProj = cachedViewProj;
        hasPrevCamera = true;

        Buffer readback;
        if(capture) {
            if(!swapchain.canCapture) throw std::runtime_error("Surface does not support frame capture");
            readback.create(ctx.allocator, VkDeviceSize(swapchain.extent.width) * swapchain.extent.height * 4,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);
            recordCapture(cmd, swapchain.images[imageIndex], swapchain.extent, readback.buffer);
        }
        VK_CHECK(vkEndCommandBuffer(cmd), "");

        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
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
        VK_CHECK(vkQueueSubmit(ctx.graphicsQueue, 1, &submit, inFlightFences[currentFrame]), "");

        if(capture) {
            VK_CHECK(vkWaitForFences(ctx.device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX), "Frame capture");
            saveCapture(*capture, ctx.allocator, readback, swapchain.extent, swapchain.imageFormat);
        }

        VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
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
        // Set 0: CameraUBO + LightsUBO
        {
            std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
            bindings[0].binding = 0;
            bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            bindings[0].descriptorCount = 1;
            bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            bindings[1].binding = 1;
            bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            bindings[1].descriptorCount = 1;
            bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &globalSetLayout), "");
        }

        // Set 2: Shadow map + IBL maps + Env cubemap
        {
            std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
            for(uint32_t i = 0; i < 5; i++) {
                bindings[i].binding = i;
                bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            }

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &lightingSetLayout), "");
        }

        // Post Set 1: Push descriptor for HDR color sampler (Vulkan 1.4)
        {
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = 0;
            binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
            info.bindingCount = 1;
            info.pBindings = &binding;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &postSetLayout), "");
        }
    }

    // ═════════════════ DEFAULT TEXTURES & RESOURCES ═════════════════

    void Renderer::createDefaultTextures(VulkanContext& ctx) {
        TextureLoader::createSolidColor(glm::vec4(1.0f, 1.0f, 1.0f, 1.0f), defaultWhiteTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);
        TextureLoader::createSolidColor(glm::vec4(0.5f, 0.5f, 1.0f, 1.0f), defaultNormalTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);
    }

    void Renderer::createShadowResources(VulkanContext& ctx) {
        shadowMapImage.create(ctx.allocator, shadowSize, shadowSize, shadowFormat,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        shadowMapImage.createView(ctx.device, shadowFormat, VK_IMAGE_ASPECT_DEPTH_BIT, 1);

        VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        samplerInfo.compareEnable = VK_TRUE;
        samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VK_CHECK(vkCreateSampler(ctx.device, &samplerInfo, nullptr, &shadowSampler), "");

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
        barrier.image = shadowMapImage.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
        ctx.endSingleTimeCommands(cmd);
    }

    void Renderer::createHdrResources(VulkanContext& ctx, VkExtent2D extent) {
        hdrImage.create(ctx.allocator, extent.width, extent.height, HDR_FORMAT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        hdrImage.createView(ctx.device, HDR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        Sampling hdrSampling{};
        hdrSampling.u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.mipmaps = false;
        hdrImage.createSampler(ctx.device, hdrSampling);

        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = hdrImage.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
        ctx.endSingleTimeCommands(cmd);
    }

    // ═════════════════ PIPELINES ═════════════════

    void Renderer::createPipelines(VulkanContext& ctx, Swapchain& swapchain) {
        const auto vertCode = readShaderFile("shaders/pbr.vert.spv");
        const auto fragCode = readShaderFile("shaders/pbr.frag.spv");
        const auto skyVertCode = readShaderFile("shaders/skybox.vert.spv");
        const auto skyFragCode = readShaderFile("shaders/skybox.frag.spv");

        auto vertMod = inlineShaderModule(vertCode);
        auto fragMod = inlineShaderModule(fragCode);
        auto skyVertMod = inlineShaderModule(skyVertCode);
        auto skyFragMod = inlineShaderModule(skyFragCode);

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(DrawPushConstant);

        std::array<VkDescriptorSetLayout, 4> layouts = {
            globalSetLayout,
            bindlessHeap.layout(),
            lightingSetLayout,
            gpuScene.sceneSetLayout()
        };

        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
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
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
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
        stages[0].pNext = &vertMod;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = &fragMod;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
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

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsPipeline), "");

        const uint32_t alphaMaskOn = 1u;
        VkSpecializationMapEntry maskSpecEntry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo maskSpecInfo{1, &maskSpecEntry, sizeof(uint32_t), &alphaMaskOn};
        stages[1].pSpecializationInfo = &maskSpecInfo;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsMaskPipeline), "");
        stages[1].pSpecializationInfo = nullptr;
        ds.depthWriteEnable = VK_FALSE;
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsBlendPipeline), "");

        VkPipelineVertexInputStateCreateInfo emptyVertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        stages[0].pNext = &skyVertMod;
        stages[1].pNext = &skyFragMod;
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
        const auto vertCode = readShaderFile("shaders/shadow.vert.spv");
        const auto fragCode = readShaderFile("shaders/shadow.frag.spv");
        auto vertMod = inlineShaderModule(vertCode);
        auto fragMod = inlineShaderModule(fragCode);

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].pNext = &vertMod;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = &fragMod;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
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
        pushRange.size = sizeof(DrawPushConstant);

        std::array<VkDescriptorSetLayout, 4> layouts = {
            globalSetLayout,
            bindlessHeap.layout(),
            lightingSetLayout,
            gpuScene.sceneSetLayout()
        };

        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(layouts.size());
        pli.pSetLayouts = layouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &shadowPipelineLayout), "");

        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.depthAttachmentFormat = shadowFormat;

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = 1;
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

        pi.stageCount = 2;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &shadowMaskPipeline), "");
    }

    void Renderer::createPostPipeline(VulkanContext& ctx, Swapchain& swapchain) {
        const auto vertCode = readShaderFile("shaders/post.vert.spv");
        const auto fragCode = readShaderFile("shaders/post.frag.spv");
        auto vertMod = inlineShaderModule(vertCode);
        auto fragMod = inlineShaderModule(fragCode);

        std::array<VkDescriptorSetLayout, 2> layouts = {globalSetLayout, postSetLayout};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(layouts.size());
        pli.pSetLayouts = layouts.data();
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &postPipelineLayout), "");

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].pNext = &vertMod;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = &fragMod;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = 1;
        vs.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        std::array<VkDynamicState, 2> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = static_cast<uint32_t>(dyn.size());
        dy.pDynamicStates = dyn.data();

        VkFormat colorFormat = swapchain.imageFormat;
        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &colorFormat;

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &renderingInfo;
        pi.stageCount = 2;
        pi.pStages = stages;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = postPipelineLayout;

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &postPipeline), "");
    }

    // ═════════════════ UNIFORMS & DESCRIPTORS ═════════════════

    void Renderer::createUniformBuffers(VulkanContext& ctx, size_t imageCount) {
        cameraUBOs.resize(imageCount);
        lightsUBOs.resize(imageCount);
        for(size_t i = 0; i < imageCount; i++) {
            cameraUBOs[i].createHostVisible(ctx.allocator, sizeof(CameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            lightsUBOs[i].createHostVisible(ctx.allocator, sizeof(LightsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        }
    }

    void Renderer::updateUniformBuffers(VulkanContext& ctx, uint32_t imageIdx,
                                        Scene& scene, float aspect)
    {
        CameraUBO cam{};
        cam.view = scene.camera.getViewMatrix();
        cam.proj = scene.camera.getProjectionMatrix(aspect);
        cam.viewProj = cam.proj * cam.view;
        cam.invViewProj = glm::inverse(cam.viewProj);
        cam.cameraPos = glm::vec4(scene.camera.position, 1.0f);
        cam.exposure = std::pow(2.0f, exposureStops);
        cam.debugView = debugView;
        cam.shadowsEnabled = shadowsEnabled ? 1 : 0;
        cam.encodeSrgb = encodeSrgb ? 1 : 0;
        cam.toneMapper = toneMapper;

        cachedView = cam.view;
        cachedProj = cam.proj;
        cachedViewProj = cam.viewProj;

        cameraUBOs[imageIdx].upload(ctx.allocator, &cam, sizeof(cam));

        LightsUBO lights{};
        lights.numLights = static_cast<int>(std::min<size_t>(scene.lights.size(), MAX_LIGHTS));
        for(int i = 0; i < lights.numLights; i++) {
            lights.lights[i].position = scene.lights[i].position;
            lights.lights[i].direction = scene.lights[i].direction;
            lights.lights[i].color = scene.lights[i].color;
            lights.lights[i].lightSpaceMatrix = glm::mat4(1.0f);
        }

        if(lights.numLights > 0 && scene.lights[0].position.w == 0.0f) {
            lights.lights[0].lightSpaceMatrix = scene.computeLightSpaceMatrix(0);
        }

        lightsUBOs[imageIdx].upload(ctx.allocator, &lights, sizeof(lights));
    }

    void Renderer::createDescriptorPool(VulkanContext& ctx, size_t frameCount) {
        std::array<VkDescriptorPoolSize, 2> sizes{};
        sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        sizes[0].descriptorCount = static_cast<uint32_t>(frameCount * 2);
        sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[1].descriptorCount = 5;

        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = static_cast<uint32_t>(frameCount + 1);
        info.poolSizeCount = static_cast<uint32_t>(sizes.size());
        info.pPoolSizes = sizes.data();
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &info, nullptr, &descriptorPool), "");
    }

    void Renderer::createGlobalDescriptorSets(VulkanContext& ctx, size_t imageCount) {
        std::vector<VkDescriptorSetLayout> layouts(imageCount, globalSetLayout);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool;
        alloc.descriptorSetCount = static_cast<uint32_t>(imageCount);
        alloc.pSetLayouts = layouts.data();

        globalDescriptorSets.resize(imageCount);
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, globalDescriptorSets.data()), "");

        for(size_t i = 0; i < imageCount; i++) {
            VkDescriptorBufferInfo camInfo{cameraUBOs[i].buffer, 0, sizeof(CameraUBO)};
            VkDescriptorBufferInfo lightInfo{lightsUBOs[i].buffer, 0, sizeof(LightsUBO)};

            std::array<VkWriteDescriptorSet, 2> writes{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = globalDescriptorSets[i];
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].pBufferInfo = &camInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = globalDescriptorSets[i];
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[1].pBufferInfo = &lightInfo;

            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void Renderer::createLightingDescriptorSet(VulkanContext& ctx) {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &lightingSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, &lightingDescriptorSet), "");

        std::array<VkDescriptorImageInfo, 5> infos{};
        infos[0] = {shadowSampler, shadowMapImage.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        infos[1] = {environment.irradiance.sampler, environment.irradiance.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        infos[2] = {environment.reflection.sampler, environment.reflection.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        infos[3] = {environment.brdf.sampler, environment.brdf.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        infos[4] = {environment.envCubemap.sampler, environment.envCubemap.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        std::array<VkWriteDescriptorSet, 5> writes{};
        for(uint32_t i = 0; i < 5; i++) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = lightingDescriptorSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    // ═════════════════ COMMANDS & SYNC ═════════════════

    void Renderer::createCommandBuffers(VulkanContext& ctx) {
        commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = ctx.graphicsCommandPool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &info, commandBuffers.data()), "");
    }

    void Renderer::createSyncObjects(VulkanContext& ctx) {
        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &semInfo, nullptr, &imageAvailableSemaphores[i]), "");
            VK_CHECK(vkCreateFence(ctx.device, &fenceInfo, nullptr, &inFlightFences[i]), "");
        }
    }

    void Renderer::createPresentSemaphores(VulkanContext& ctx, size_t count) {
        renderFinishedSemaphores.resize(count);
        imagesInFlight.assign(count, VK_NULL_HANDLE);
        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for(size_t i = 0; i < count; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &semInfo, nullptr, &renderFinishedSemaphores[i]), "");
        }
    }

    // ═════════════════ PASS RECORDING ═════════════════

    void Renderer::recordShadowPass(VkCommandBuffer cmd, Scene& scene) {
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
            VkBuffer vbs[] = {scene.vertexBuffer.buffer};
            VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vbs, offsets);
            vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

            std::array<VkDescriptorSet, 4> sets = {
                globalDescriptorSets[currentFrame],
                bindlessHeap.descriptorSet(),
                lightingDescriptorSet,
                gpuScene.sceneSet(currentFrame)
            };
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout,
                                    0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);

            VkPipeline boundPipeline = VK_NULL_HANDLE;
            for(size_t i = 0; i < scene.meshes.size(); ++i) {
                const auto& inst = scene.meshes[i];
                const auto& asset = scene.meshAssets[inst.assetIndex];
                if(asset.indexCount == 0) continue;

                AlphaMode mode = AlphaMode::Opaque;
                bool doubleSided = false;
                if(inst.materialIndex >= 0 && static_cast<size_t>(inst.materialIndex) < scene.materials.size()) {
                    const auto& mat = scene.materials[inst.materialIndex];
                    mode = mat.alphaMode;
                    doubleSided = mat.params.doubleSided != 0;
                }
                if(mode == AlphaMode::Blend) continue;

                VkPipeline want = (mode == AlphaMode::Mask) ? shadowMaskPipeline : shadowPipeline;
                if(want != boundPipeline) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                    boundPipeline = want;
                }

                vkCmdSetCullMode(cmd, doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
                vkCmdSetFrontFace(cmd, inst.mirrored ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);

                DrawPushConstant pc{static_cast<int32_t>(i), 0u, 0u, 0u};
                vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
            }
        }

        vkCmdEndRendering(cmd);
    }

    void Renderer::recordMainPass(VkCommandBuffer cmd, Swapchain& swapchain, Scene& scene) {
        VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtt.imageView = hdrImage.view;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtt.clearValue.color = {{0.02f, 0.025f, 0.035f, 1.0f}};

        VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depthAtt.imageView = swapchain.depthImageView;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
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

        std::array<VkDescriptorSet, 4> sets = {
            globalDescriptorSets[currentFrame],
            bindlessHeap.descriptorSet(),
            lightingDescriptorSet,
            gpuScene.sceneSet(currentFrame)
        };

        if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
            VkBuffer vbs[] = {scene.vertexBuffer.buffer};
            VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vbs, offsets);
            vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);

            vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);

            // 1. GPU-driven Opaque indirect draw (single vkCmdDrawIndexedIndirectCount)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);
            DrawPushConstant opaquePush{-1, 0u, 0u, 0u};
            vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(opaquePush), &opaquePush);
            vkCmdDrawIndexedIndirectCount(
                cmd,
                gpuScene.indirectOpaqueBuffer(currentFrame), 0,
                gpuScene.drawCountBuffer(currentFrame), 0,
                gpuScene.maxDraws(),
                sizeof(VkDrawIndexedIndirectCommand));

            // 2. GPU-driven Alpha-Mask indirect draw (single vkCmdDrawIndexedIndirectCount)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsMaskPipeline);
            DrawPushConstant maskPush{-1, 1u, 0u, 0u};
            vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(maskPush), &maskPush);
            vkCmdDrawIndexedIndirectCount(
                cmd,
                gpuScene.indirectMaskBuffer(currentFrame), 0,
                gpuScene.drawCountBuffer(currentFrame), sizeof(uint32_t),
                gpuScene.maxDraws(),
                sizeof(VkDrawIndexedIndirectCommand));
        }

        // 3. Skybox at far plane (lit view only; debug views keep flat clear background)
        if(debugView == 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyboxPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }

        // 4. Back-to-front sorted Alpha-Blend draws (still using Bindless + GPU Scene SSBO)
        if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
            struct BlendItem { size_t idx; float depth; };
            std::vector<BlendItem> blendItems;
            for(size_t i = 0; i < scene.meshes.size(); ++i) {
                const auto& inst = scene.meshes[i];
                if(inst.materialIndex >= 0 &&
                   static_cast<size_t>(inst.materialIndex) < scene.materials.size() &&
                   scene.materials[inst.materialIndex].alphaMode == AlphaMode::Blend)
                {
                    const auto& asset = scene.meshAssets[inst.assetIndex];
                    const glm::vec3 center = glm::vec3(inst.model * glm::vec4(0.5f * (asset.bounds.low + asset.bounds.high), 1.0f));
                    const float viewZ = (cachedView * glm::vec4(center, 1.0f)).z;
                    blendItems.push_back({i, viewZ});
                }
            }

            if(!blendItems.empty()) {
                std::sort(blendItems.begin(), blendItems.end(),
                          [](const BlendItem& a, const BlendItem& b) { return a.depth < b.depth; });

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsBlendPipeline);
                vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
                vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);

                for(const auto& item : blendItems) {
                    const auto& inst = scene.meshes[item.idx];
                    const auto& asset = scene.meshAssets[inst.assetIndex];
                    DrawPushConstant pc{static_cast<int32_t>(item.idx), 2u, 0u, 0u};
                    vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
                }
            }
        }

        vkCmdEndRendering(cmd);
    }

    void Renderer::recordPostPass(VkCommandBuffer cmd, uint32_t imageIdx, Swapchain& swapchain) {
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

        VkDescriptorImageInfo hdrInfo{hdrImage.sampler, hdrImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet pushWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        pushWrite.dstBinding = 0;
        pushWrite.descriptorCount = 1;
        pushWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        pushWrite.pImageInfo = &hdrInfo;
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postPipelineLayout, 1, 1, &pushWrite);

        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

} // namespace vpbr
