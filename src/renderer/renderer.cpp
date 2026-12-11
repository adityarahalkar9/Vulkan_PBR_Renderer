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
        csm.create(ctx, shadowSize, shadowFormat);
        clusteredLighting.init(ctx, "shaders");
        postProcess.init(ctx, swapchain.extent, "shaders");
        rayTracing.init(ctx, swapchain.extent, "shaders");
        environment.create(ctx, options.environment, options.environmentIntensity);
        createHdrAndGBufferResources(ctx, swapchain.extent);
        createShadowPipelines(ctx);
        createPipelines(ctx, swapchain);
        meshletPipeline.init(ctx, globalSetLayout, bindlessHeap.layout(), gpuScene.sceneSetLayout(),
                             HDR_FORMAT, GBUFFER_FORMAT, swapchain.depthFormat, "shaders");
        createPostPipeline(ctx, swapchain);
        createUniformBuffers(ctx, MAX_FRAMES_IN_FLIGHT);
        createDescriptorPool(ctx, MAX_FRAMES_IN_FLIGHT);
        createGlobalDescriptorSets(ctx, MAX_FRAMES_IN_FLIGHT);
        createLightingDescriptorSets(ctx, MAX_FRAMES_IN_FLIGHT);
        createGBufferDescriptorSet(ctx, swapchain);
        gpuScene.uploadScene(ctx, scene, bindlessHeap, defaultWhiteTex, defaultNormalTex);
        rayTracing.buildSceneAS(ctx, scene);
        meshletPipeline.buildFromScene(ctx, scene);
        createCommandBuffers(ctx);
        createSyncObjects(ctx);
        createPresentSemaphores(ctx, swapchain.images.size());

        if(window && options.capture.empty()) {
            debugUI.init(ctx, swapchain, window);
        }

        LOG_INFO("Renderer initialized (Phase 6 Clustered Deferred + Post Stack + Hardware RT + Mesh Shaders).");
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

        if(descriptorPool) {
            vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
            descriptorPool = VK_NULL_HANDLE;
        }
        globalDescriptorSets.clear();
        lightingDescriptorSets.clear();
        gbufferDescriptorSet = VK_NULL_HANDLE;

        for(auto& b : cameraUBOs) b.destroy(ctx.allocator);
        for(auto& b : lightsUBOs) b.destroy(ctx.allocator);
        cameraUBOs.clear();
        lightsUBOs.clear();

        meshletPipeline.cleanup(ctx);
        gpuScene.cleanup(ctx);
        hizPyramid.cleanup(ctx);
        rayTracing.cleanup(ctx);
        postProcess.cleanup(ctx);
        clusteredLighting.cleanup(ctx);
        csm.cleanup(ctx);
        bindlessHeap.cleanup(ctx.device);

        destroyHdrAndGBufferResources(ctx);

        environment.destroy(ctx);
        defaultWhiteTex.destroy(ctx.allocator, ctx.device);
        defaultNormalTex.destroy(ctx.allocator, ctx.device);

        auto destroyPipeline = [&](VkPipeline& p) {
            if(p) { vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; }
        };
        auto destroyLayout = [&](VkPipelineLayout& l) {
            if(l) { vkDestroyPipelineLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; }
        };
        auto destroySetLayout = [&](VkDescriptorSetLayout& l) {
            if(l) { vkDestroyDescriptorSetLayout(ctx.device, l, nullptr); l = VK_NULL_HANDLE; }
        };

        destroyPipeline(gbufferPipeline);
        destroyPipeline(gbufferMaskPipeline);
        destroyPipeline(deferredLightingPipeline);
        destroyPipeline(graphicsBlendPipeline);
        destroyPipeline(skyboxPipeline);
        destroyPipeline(shadowPipeline);
        destroyPipeline(shadowMaskPipeline);
        destroyPipeline(postPipeline);

        destroyLayout(pipelineLayout);
        destroyLayout(deferredPipelineLayout);
        destroyLayout(shadowPipelineLayout);
        destroyLayout(postPipelineLayout);

        destroySetLayout(globalSetLayout);
        destroySetLayout(lightingSetLayout);
        destroySetLayout(gbufferSetLayout);
        destroySetLayout(postSetLayout);

        gpuTimer.destroy(ctx.device);
        LOG_INFO("Renderer cleaned up.");
    }

    void Renderer::recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                                     uint32_t width, uint32_t height)
    {
        if(width == 0 || height == 0) return;
        ctx.waitIdle();

        const VkFormat oldColorFormat = swapchain.imageFormat;
        const VkFormat oldDepthFormat = swapchain.depthFormat;

        destroyHdrAndGBufferResources(ctx);
        swapchain.recreate(ctx, width, height);
        createHdrAndGBufferResources(ctx, swapchain.extent);
        updateGBufferDescriptorSet(ctx, swapchain);
        hizPyramid.resize(ctx, swapchain.extent);
        postProcess.resize(ctx, swapchain.extent);
        rayTracing.resize(ctx, swapchain.extent);
        hasPrevCamera = false;

        if(swapchain.depthFormat != oldDepthFormat) {
            auto destroyP = [&](VkPipeline& p) {
                if(p) { vkDestroyPipeline(ctx.device, p, nullptr); p = VK_NULL_HANDLE; }
            };
            destroyP(gbufferPipeline);
            destroyP(gbufferMaskPipeline);
            destroyP(deferredLightingPipeline);
            destroyP(graphicsBlendPipeline);
            destroyP(skyboxPipeline);
            if(pipelineLayout) { vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr); pipelineLayout = VK_NULL_HANDLE; }
            if(deferredPipelineLayout) { vkDestroyPipelineLayout(ctx.device, deferredPipelineLayout, nullptr); deferredPipelineLayout = VK_NULL_HANDLE; }
            createPipelines(ctx, swapchain);
            meshletPipeline.recreatePipelines(ctx, globalSetLayout, bindlessHeap.layout(), gpuScene.sceneSetLayout(),
                                              HDR_FORMAT, GBUFFER_FORMAT, swapchain.depthFormat, "shaders");
        }

        if(swapchain.imageFormat != oldColorFormat) {
            if(postPipeline) { vkDestroyPipeline(ctx.device, postPipeline, nullptr); postPipeline = VK_NULL_HANDLE; }
            if(postPipelineLayout) { vkDestroyPipelineLayout(ctx.device, postPipelineLayout, nullptr); postPipelineLayout = VK_NULL_HANDLE; }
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
        elapsedTime += std::clamp(dt, 0.0f, 0.1f);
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
        lastMeshletStats = meshletPipeline.readAndResetStats(ctx.allocator, currentFrame);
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

        const bool isCapture = (capture != nullptr);
        postProcess.flipTaaHistory();
        updateUniformBuffers(ctx, currentFrame, scene, swapchain.extent, isCapture);
        meshletPipeline.updateCullUBO(ctx.allocator, currentFrame, cachedViewProj);
        clusteredLighting.updateLights(ctx, currentFrame, scene,
                                       capture ? 0u : static_cast<uint32_t>(std::max(0, dynamicStressLights)),
                                       elapsedTime);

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
            uiState.pcssEnabled = &pcssEnabled;
            uiState.showCascades = &showCascades;
            uiState.csmLightSize = &csmLightSize;
            uiState.csmSplitLambda = &csmSplitLambda;
            uiState.dynamicStressLights = &dynamicStressLights;
            uiState.showClusterHeatmap = &showClusterHeatmap;
            uiState.activeClusterLights = clusteredLighting.activeLightCount();
            uiState.postSettings = &postSettings;
            uiState.bloomMips = postProcess.bloomMipCount();
            uiState.rtSettings = &rtSettings;
            uiState.rtSupported = rayTracing.isReady();
            uiState.rtBlasCount = rayTracing.blasCount();
            uiState.rtTlasInstances = rayTracing.tlasInstanceCount();
            uiState.meshletSettings = &meshletSettings;
            uiState.meshShaderSupported = meshletPipeline.isReady();
            uiState.uniqueMeshlets = meshletPipeline.uniqueMeshletCount();
            uiState.totalMeshletDraws = meshletPipeline.totalMeshletDraws();
            uiState.meshletsVisible = lastMeshletStats.visibleMeshlets;
            uiState.meshletsCulledFrustum = lastMeshletStats.culledFrustum;
            uiState.meshletsCulledCone = lastMeshletStats.culledCone;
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

        gpuTimer.beginFrame(cmd, currentFrame);

        // Build and execute Vulkan 1.4 RenderGraph
        renderGraph.reset();

        const auto rgShadow = renderGraph.importImage(RGImageImport{
            .name = "ShadowMapCSM",
            .image = csm.image(),
            .view = csm.arrayView(),
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .mipLevels = 1,
            .layerCount = CSM_CASCADE_COUNT,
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
            .initialStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .finalStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .finalAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        });

        auto importGBuf = [&](std::string_view name, const Image& img) {
            return renderGraph.importImage(RGImageImport{
                .name = name,
                .image = img.image,
                .view = img.view,
                .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevels = 1,
                .layerCount = 1,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .initialStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .initialAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .finalLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalStage = VK_PIPELINE_STAGE_2_NONE,
                .finalAccess = VK_ACCESS_2_NONE
            });
        };
        const auto rgGbAlbedo = importGBuf("GBufferAlbedoAO", gbAlbedoAO);
        const auto rgGbNormal = importGBuf("GBufferNormalRough", gbNormalRough);
        const auto rgGbMetal  = importGBuf("GBufferMetalEmissive", gbMetalEmissive);

        const auto rgDepth = renderGraph.importImage(RGImageImport{
            .name = "SceneDepth",
            .image = swapchain.depthImage,
            .view = swapchain.depthImageView,
            .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .initialStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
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
        const auto rgClusterGrid = renderGraph.importBuffer(RGBufferImport{
            .name = "ClusterLightGrid", .buffer = clusteredLighting.lightGridBuffer(currentFrame)
        });
        const auto rgClusterIndices = renderGraph.importBuffer(RGBufferImport{
            .name = "ClusterLightIndices", .buffer = clusteredLighting.lightIndexBuffer(currentFrame)
        });

        const auto rgGtaoRaw = renderGraph.importImage(RGImageImport{
            .name = "GtaoRaw",
            .image = postProcess.gtaoRawImage(),
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevels = 1,
            .layerCount = 1,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .initialStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .finalLayout = VK_IMAGE_LAYOUT_UNDEFINED
        });
        auto importPostSampled = [&](std::string_view name, VkImage img, uint32_t mips) {
            return renderGraph.importImage(RGImageImport{
                .name = name,
                .image = img,
                .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevels = mips,
                .layerCount = 1,
                .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .initialStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .finalStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .finalAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
            });
        };
        const auto rgGtaoBlur = importPostSampled("GtaoBlur", postProcess.gtaoBlurImage(), 1);
        const auto rgTaaCurr  = importPostSampled("TaaCurr", postProcess.taaCurrentImage(), 1);
        const auto rgTaaPrev  = importPostSampled("TaaPrev", postProcess.taaPrevImage(), 1);
        const auto rgBloom    = importPostSampled("BloomPyramid", postProcess.bloomImageHandle(), postProcess.bloomMipCount());
        const auto rgExposure = renderGraph.importBuffer(RGBufferImport{
            .name = "ExposureSSBO",
            .buffer = postProcess.exposureBufferHandle(),
            .size = sizeof(float) * 4,
            .initialStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .initialAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        });

        const glm::mat4 pView = hasPrevCamera ? prevView : cachedView;
        const glm::mat4 pProj = hasPrevCamera ? prevProj : cachedProj;
        const glm::mat4 pVP = hasPrevCamera ? prevViewProj : cachedViewProj;
        const bool useHiZ = gpuHiZCull && hasPrevCamera && !capture;
        const glm::mat4 invProj = glm::inverse(cachedProj);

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

        renderGraph.addPass("ClusterCull",
            [&](RGPassBuilder& b) {
                b.write(rgClusterGrid, RGBufferUsage::StorageWrite);
                b.write(rgClusterIndices, RGBufferUsage::StorageWrite);
            },
            [&](VkCommandBuffer c) {
                clusteredLighting.recordBuildAndCull(c, currentFrame, cachedView, invProj,
                                                     swapchain.extent, scene.camera.nearPlane,
                                                     scene.camera.farPlane,
                                                     !capture && showClusterHeatmap);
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

        renderGraph.addPass("MainHDR",
            [&](RGPassBuilder& b) {
                if(shadowsEnabled) b.read(rgShadow, RGImageUsage::DepthShaderRead);
                b.read(rgIndOpaque, RGBufferUsage::IndirectRead);
                b.read(rgIndMask, RGBufferUsage::IndirectRead);
                b.read(rgDrawCounts, RGBufferUsage::IndirectRead);
                b.read(rgVisOpaque, RGBufferUsage::StorageRead);
                b.read(rgVisMask, RGBufferUsage::StorageRead);
                b.read(rgClusterGrid, RGBufferUsage::StorageRead);
                b.read(rgClusterIndices, RGBufferUsage::StorageRead);
                b.write(rgHdr, RGImageUsage::ColorAttachmentWrite);
                b.write(rgGbAlbedo, RGImageUsage::LocalReadAttachment);
                b.write(rgGbNormal, RGImageUsage::LocalReadAttachment);
                b.write(rgGbMetal, RGImageUsage::LocalReadAttachment);
                b.write(rgDepth, RGImageUsage::DepthLocalReadAttachment);
            },
            [&](VkCommandBuffer c) {
                recordMainPass(c, ctx, swapchain, scene, isCapture);
            });

        renderGraph.addPass("HiZBuild",
            [&](RGPassBuilder& b) {
                b.read(rgDepth, RGImageUsage::ComputeShaderRead);
                b.write(rgHiz, RGImageUsage::ComputeStorageWrite);
            },
            [&](VkCommandBuffer c) {
                hizPyramid.build(c, swapchain.depthImageView, swapchain.extent);
            });

        const bool runRT = rayTracing.isReady() && rtSettings.enabled && !isCapture && debugView == 0 &&
                           (rtSettings.rtShadows || rtSettings.rtReflections || rtSettings.rtAO || rtSettings.debugMode != 0);

        RGImageHandle rgPostInputHdr = rgHdr;
        VkImageView postInputHdrView = hdrImage.view;

        if(runRT) {
            const auto rgRtHdr = importPostSampled("RayTracedHDR", rayTracing.outputImage(), 1);
            renderGraph.addPass("RayTrace",
                [&](RGPassBuilder& b) {
                    b.read(rgHdr, RGImageUsage::ComputeShaderRead);
                    b.read(rgGbAlbedo, RGImageUsage::ComputeShaderRead);
                    b.read(rgGbNormal, RGImageUsage::ComputeShaderRead);
                    b.read(rgGbMetal, RGImageUsage::ComputeShaderRead);
                    b.read(rgDepth, RGImageUsage::ComputeShaderRead);
                    b.write(rgRtHdr, RGImageUsage::ComputeStorageWrite);
                },
                [&](VkCommandBuffer c) {
                    rayTracing.execute(c, hdrImage.view, hdrImage.sampler,
                                       gbAlbedoAO.view, gbNormalRough.view, gbMetalEmissive.view,
                                       swapchain.depthImageView, environment,
                                       cameraUBOs[currentFrame].buffer, lightsUBOs[currentFrame].buffer,
                                       scene, gpuScene, frameCounter, rtSettings);
                });
            rgPostInputHdr = rgRtHdr;
            postInputHdrView = rayTracing.outputView();
        }

        renderGraph.addPass("PostCompute",
            [&](RGPassBuilder& b) {
                b.read(rgPostInputHdr, RGImageUsage::ComputeShaderRead);
                b.read(rgDepth, RGImageUsage::ComputeShaderRead);
                b.read(rgGbNormal, RGImageUsage::ComputeShaderRead);
                b.read(rgTaaPrev, RGImageUsage::ComputeShaderRead);
                b.write(rgGtaoRaw, RGImageUsage::ComputeStorageWrite);
                b.write(rgGtaoBlur, RGImageUsage::ComputeStorageWrite);
                b.write(rgTaaCurr, RGImageUsage::ComputeStorageWrite);
                b.write(rgBloom, RGImageUsage::ComputeStorageWrite);
                b.write(rgExposure, RGBufferUsage::StorageWrite);
            },
            [&](VkCommandBuffer c) {
                postProcess.execute(c, postInputHdrView, hdrImage.sampler,
                                    swapchain.depthImageView, gbNormalRough.view,
                                    cachedView, cachedProj, glm::inverse(cachedViewProj), pVP,
                                    scene.camera.nearPlane, scene.camera.farPlane,
                                    lastDeltaTime > 0.0f ? lastDeltaTime : 0.016f,
                                    postSettings, isCapture, debugView);
            });

        renderGraph.addPass("Post",
            [&](RGPassBuilder& b) {
                b.read(rgPostInputHdr, RGImageUsage::FragmentShaderRead);
                b.read(rgTaaCurr, RGImageUsage::FragmentShaderRead);
                b.read(rgBloom, RGImageUsage::FragmentShaderRead);
                b.read(rgGtaoBlur, RGImageUsage::FragmentShaderRead);
                b.read(rgExposure, RGBufferUsage::StorageRead);
                b.write(rgSwap, RGImageUsage::ColorAttachmentWrite);
            },
            [&](VkCommandBuffer c) {
                recordPostPass(c, imageIndex, swapchain, isCapture, postInputHdrView);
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
        gpuTimer.finishFrame(currentFrame);

        prevView = cachedView;
        prevProj = cachedProj;
        prevViewProj = cachedViewProj;
        hasPrevCamera = true;
        ++frameCounter;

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
            bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                               (ctx.meshShaderEnabled ? (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT) : 0u),
                           nullptr};
            bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &globalSetLayout), "");
        }

        // Set 1 (Deferred Lighting): 4 Input Attachments (AlbedoAO, NormalRough, MetalEmissive, Depth)
        {
            std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
            for(uint32_t i = 0; i < 4; ++i) {
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            }
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &gbufferSetLayout), "");
        }

        // Set 2: 4-Cascade CSM compare/depth + IBL maps + Env cubemap + CsmUBO
        {
            std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
            for(uint32_t i = 0; i < 6; ++i) {
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            }
            bindings[6] = {6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &lightingSetLayout), "");
        }

        // Post Set 1: Push descriptors for HDR/TAA, Bloom, GTAO & Exposure SSBO (Vulkan 1.4)
        {
            std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
            bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            bindings[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
            info.bindingCount = static_cast<uint32_t>(bindings.size());
            info.pBindings = bindings.data();
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &info, nullptr, &postSetLayout), "");
        }
    }

    // ═════════════════ DEFAULT TEXTURES & G-BUFFER RESOURCES ═════════════════

    void Renderer::createDefaultTextures(VulkanContext& ctx) {
        TextureLoader::createSolidColor(glm::vec4(1.0f, 1.0f, 1.0f, 1.0f), defaultWhiteTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);
        TextureLoader::createSolidColor(glm::vec4(0.5f, 0.5f, 1.0f, 1.0f), defaultNormalTex, ctx, VK_FORMAT_R8G8B8A8_UNORM);
    }

    void Renderer::createHdrAndGBufferResources(VulkanContext& ctx, VkExtent2D extent) {
        hdrImage.create(ctx.allocator, extent.width, extent.height, HDR_FORMAT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        hdrImage.createView(ctx.device, HDR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        Sampling hdrSampling{};
        hdrSampling.u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        hdrSampling.mipmaps = false;
        hdrImage.createSampler(ctx.device, hdrSampling);

        const VkImageUsageFlags gbUsage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT;
        auto makeGBuf = [&](Image& img) {
            img.create(ctx.allocator, extent.width, extent.height, GBUFFER_FORMAT, gbUsage, 1);
            img.createView(ctx.device, GBUFFER_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        };
        makeGBuf(gbAlbedoAO);
        makeGBuf(gbNormalRough);
        makeGBuf(gbMetalEmissive);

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

    void Renderer::destroyHdrAndGBufferResources(VulkanContext& ctx) {
        hdrImage.destroy(ctx.allocator, ctx.device);
        gbAlbedoAO.destroy(ctx.allocator, ctx.device);
        gbNormalRough.destroy(ctx.allocator, ctx.device);
        gbMetalEmissive.destroy(ctx.allocator, ctx.device);
    }

    // ═════════════════ PIPELINES ═════════════════

    void Renderer::createPipelines(VulkanContext& ctx, Swapchain& swapchain) {
        const auto gbVertCode = readShaderFile("shaders/gbuffer.vert.spv");
        const auto gbFragCode = readShaderFile("shaders/gbuffer.frag.spv");
        const auto defVertCode = readShaderFile("shaders/deferred_lighting.vert.spv");
        const auto defFragCode = readShaderFile("shaders/deferred_lighting.frag.spv");
        const auto pbrVertCode = readShaderFile("shaders/pbr.vert.spv");
        const auto pbrFragCode = readShaderFile("shaders/pbr.frag.spv");
        const auto skyVertCode = readShaderFile("shaders/skybox.vert.spv");
        const auto skyFragCode = readShaderFile("shaders/skybox.frag.spv");

        auto gbVertMod = inlineShaderModule(gbVertCode);
        auto gbFragMod = inlineShaderModule(gbFragCode);
        auto defVertMod = inlineShaderModule(defVertCode);
        auto defFragMod = inlineShaderModule(defFragCode);
        auto pbrVertMod = inlineShaderModule(pbrVertCode);
        auto pbrFragMod = inlineShaderModule(pbrFragCode);
        auto skyVertMod = inlineShaderModule(skyVertCode);
        auto skyFragMod = inlineShaderModule(skyFragCode);

        // Main geometry/skybox/blend pipeline layout: Set 0 Global, Set 1 Bindless, Set 2 Lighting/CSM, Set 3 GpuScene
        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        pushRange.size = sizeof(DrawPushConstant);

        std::array<VkDescriptorSetLayout, 4> geomLayouts = {
            globalSetLayout,
            bindlessHeap.layout(),
            lightingSetLayout,
            gpuScene.sceneSetLayout()
        };
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(geomLayouts.size());
        pli.pSetLayouts = geomLayouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pushRange;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pipelineLayout), "");

        // Deferred lighting pipeline layout: Set 0 Global, Set 1 GBuffer InputAtts, Set 2 Lighting/CSM, Set 3 Clusters
        std::array<VkDescriptorSetLayout, 4> defLayouts = {
            globalSetLayout,
            gbufferSetLayout,
            lightingSetLayout,
            clusteredLighting.shadingSetLayout()
        };
        VkPipelineLayoutCreateInfo dpli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        dpli.setLayoutCount = static_cast<uint32_t>(defLayouts.size());
        dpli.pSetLayouts = defLayouts.data();
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &dpli, nullptr, &deferredPipelineLayout), "");

        // All pipelines in MainHDR share the 4-color-attachment dynamic rendering signature
        std::array<VkFormat, 4> colorFormats = {
            HDR_FORMAT, GBUFFER_FORMAT, GBUFFER_FORMAT, GBUFFER_FORMAT
        };
        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size());
        renderingInfo.pColorAttachmentFormats = colorFormats.data();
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

        constexpr VkColorComponentFlags kRGBA =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        // 1. G-Buffer pipelines (write attachments 1..3; mask off attachment 0 HDR)
        std::array<VkPipelineColorBlendAttachmentState, 4> gbBlends{};
        gbBlends[0].colorWriteMask = 0;
        gbBlends[1].colorWriteMask = kRGBA;
        gbBlends[2].colorWriteMask = kRGBA;
        gbBlends[3].colorWriteMask = kRGBA;

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = static_cast<uint32_t>(gbBlends.size());
        cb.pAttachments = gbBlends.data();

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
        stages[0].pNext = &gbVertMod;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].pNext = &gbFragMod;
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

        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &gbufferPipeline), "");

        const uint32_t alphaMaskOn = 1u;
        VkSpecializationMapEntry maskSpecEntry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo maskSpecInfo{1, &maskSpecEntry, sizeof(uint32_t), &alphaMaskOn};
        stages[1].pSpecializationInfo = &maskSpecInfo;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &gbufferMaskPipeline), "");
        stages[1].pSpecializationInfo = nullptr;

        // 2. Deferred Clustered Lighting pipeline (Vulkan 1.4 dynamicRenderingLocalRead)
        VkPipelineVertexInputStateCreateInfo emptyVertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        std::array<VkPipelineColorBlendAttachmentState, 4> hdrOnlyBlends{};
        hdrOnlyBlends[0].colorWriteMask = kRGBA;
        hdrOnlyBlends[1].colorWriteMask = 0;
        hdrOnlyBlends[2].colorWriteMask = 0;
        hdrOnlyBlends[3].colorWriteMask = 0;

        std::array<uint32_t, 4> colorInputIndices = {VK_ATTACHMENT_UNUSED, 0u, 1u, 2u};
        uint32_t depthInputIndex = 3u;
        VkRenderingInputAttachmentIndexInfo inputIdxInfo{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO};
        inputIdxInfo.pNext = &renderingInfo;
        inputIdxInfo.colorAttachmentCount = static_cast<uint32_t>(colorInputIndices.size());
        inputIdxInfo.pColorAttachmentInputIndices = colorInputIndices.data();
        inputIdxInfo.pDepthInputAttachmentIndex = &depthInputIndex;

        std::array<VkDynamicState, 2> fsDyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo fsDy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        fsDy.dynamicStateCount = static_cast<uint32_t>(fsDyn.size());
        fsDy.pDynamicStates = fsDyn.data();

        VkPipelineDepthStencilStateCreateInfo noDepth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        noDepth.depthTestEnable = VK_FALSE;
        noDepth.depthWriteEnable = VK_FALSE;

        cb.pAttachments = hdrOnlyBlends.data();
        stages[0].pNext = &defVertMod;
        stages[1].pNext = &defFragMod;
        pi.pNext = &inputIdxInfo;
        pi.pVertexInputState = &emptyVertexInput;
        pi.pDepthStencilState = &noDepth;
        pi.pDynamicState = &fsDy;
        pi.layout = deferredPipelineLayout;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &deferredLightingPipeline), "");

        // 3. Forward Alpha-Blend transparent pipeline (writes attachment 0 HDR only, tests depth)
        std::array<VkPipelineColorBlendAttachmentState, 4> blendAtts{};
        blendAtts[0].colorWriteMask = kRGBA;
        blendAtts[0].blendEnable = VK_TRUE;
        blendAtts[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blendAtts[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blendAtts[0].colorBlendOp = VK_BLEND_OP_ADD;
        blendAtts[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blendAtts[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blendAtts[0].alphaBlendOp = VK_BLEND_OP_ADD;
        blendAtts[1].colorWriteMask = 0;
        blendAtts[2].colorWriteMask = 0;
        blendAtts[3].colorWriteMask = 0;

        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        cb.pAttachments = blendAtts.data();
        stages[0].pNext = &pbrVertMod;
        stages[1].pNext = &pbrFragMod;
        pi.pNext = &renderingInfo;
        pi.pVertexInputState = &vertexInput;
        pi.pDepthStencilState = &ds;
        pi.pDynamicState = &dy;
        pi.layout = pipelineLayout;
        VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, nullptr, &graphicsBlendPipeline), "");

        // 4. Skybox pipeline (writes attachment 0 HDR only at depth == 1.0)
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        cb.pAttachments = hdrOnlyBlends.data();
        stages[0].pNext = &skyVertMod;
        stages[1].pNext = &skyFragMod;
        pi.pVertexInputState = &emptyVertexInput;
        pi.pDynamicState = &fsDy;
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

        VkPushConstantRange postPushRange{};
        postPushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        postPushRange.size = sizeof(PostCompositePush);

        std::array<VkDescriptorSetLayout, 2> layouts = {globalSetLayout, postSetLayout};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = static_cast<uint32_t>(layouts.size());
        pli.pSetLayouts = layouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &postPushRange;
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

        VkPipelineVertexInputStateCreateInfo emptyVI{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = 1;
        vs.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;
        rs.cullMode = VK_CULL_MODE_NONE;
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

        VkFormat colorFmt = swapchain.imageFormat;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &colorFmt;

        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.pNext = &ri;
        pi.stageCount = 2;
        pi.pStages = stages;
        pi.pVertexInputState = &emptyVI;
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

    // ═════════════════ UNIFORM BUFFERS & DESCRIPTOR SETS ═════════════════

    void Renderer::createUniformBuffers(VulkanContext& ctx, size_t imageCount) {
        cameraUBOs.resize(imageCount);
        lightsUBOs.resize(imageCount);
        for(size_t i = 0; i < imageCount; i++) {
            cameraUBOs[i].createHostVisible(ctx.allocator, sizeof(CameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            lightsUBOs[i].createHostVisible(ctx.allocator, sizeof(LightsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        }
    }

    void Renderer::updateUniformBuffers(VulkanContext& ctx, uint32_t imageIdx,
                                        Scene& scene, VkExtent2D extent, bool captureMode)
    {
        const float aspect = extent.width / static_cast<float>(std::max(1u, extent.height));
        const glm::mat4 unjitteredProj = scene.camera.getProjectionMatrix(aspect);

        CameraUBO cam{};
        cam.view = scene.camera.getViewMatrix();
        cam.proj = unjitteredProj;
        if(postSettings.taaEnabled && !captureMode && debugView == 0) {
            const glm::vec2 jitter = computeTaaJitter(frameCounter, extent.width, extent.height);
            cam.proj[2][0] += jitter.x;
            cam.proj[2][1] += jitter.y;
        }
        cam.viewProj = cam.proj * cam.view;
        cam.invViewProj = glm::inverse(cam.viewProj);
        cam.cameraPos = glm::vec4(scene.camera.position, 1.0f);
        cam.exposure = std::pow(2.0f, exposureStops);
        cam.debugView = debugView;
        cam.shadowsEnabled = shadowsEnabled ? 1 : 0;
        cam.encodeSrgb = encodeSrgb ? 1 : 0;
        cam.toneMapper = toneMapper;

        cachedView = cam.view;
        cachedProj = unjitteredProj;
        cachedViewProj = unjitteredProj * cam.view;

        cameraUBOs[imageIdx].upload(ctx.allocator, &cam, sizeof(cam));

        LightsUBO lights{};
        lights.numLights = static_cast<int>(std::min<size_t>(scene.lights.size(), MAX_LIGHTS));
        glm::vec3 primaryLightDir(-0.4f, -1.0f, -0.3f);
        for(int i = 0; i < lights.numLights; i++) {
            lights.lights[i].position = scene.lights[i].position;
            lights.lights[i].direction = scene.lights[i].direction;
            lights.lights[i].color = scene.lights[i].color;
            lights.lights[i].lightSpaceMatrix = glm::mat4(1.0f);
        }

        if(lights.numLights > 0 && scene.lights[0].position.w == 0.0f) {
            lights.lights[0].lightSpaceMatrix = scene.computeLightSpaceMatrix(0);
            primaryLightDir = glm::vec3(scene.lights[0].direction);
        }

        lightsUBOs[imageIdx].upload(ctx.allocator, &lights, sizeof(lights));

        const float maxShadowDist = std::min(scene.camera.farPlane, 45.0f);
        csm.update(ctx, imageIdx, scene.camera, aspect, primaryLightDir,
                   csmSplitLambda, maxShadowDist, csmLightSize, 0.0012f,
                   pcssEnabled, showCascades);
    }

    void Renderer::createDescriptorPool(VulkanContext& ctx, size_t frameCount) {
        std::array<VkDescriptorPoolSize, 3> sizes{};
        sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(frameCount * 3)};
        sizes[1] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<uint32_t>(frameCount * 6)};
        sizes[2] = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4u};

        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = static_cast<uint32_t>(frameCount * 2 + 1);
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

    void Renderer::createLightingDescriptorSets(VulkanContext& ctx, size_t frameCount) {
        std::vector<VkDescriptorSetLayout> layouts(frameCount, lightingSetLayout);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool;
        alloc.descriptorSetCount = static_cast<uint32_t>(frameCount);
        alloc.pSetLayouts = layouts.data();

        lightingDescriptorSets.resize(frameCount);
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, lightingDescriptorSets.data()), "");

        for(size_t f = 0; f < frameCount; ++f) {
            std::array<VkDescriptorImageInfo, 6> infos{};
            infos[0] = {csm.compareSampler(), csm.arrayView(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            infos[1] = {environment.irradiance.sampler, environment.irradiance.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            infos[2] = {environment.reflection.sampler, environment.reflection.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            infos[3] = {environment.brdf.sampler, environment.brdf.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            infos[4] = {environment.envCubemap.sampler, environment.envCubemap.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            infos[5] = {csm.depthSampler(), csm.arrayView(), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

            VkDescriptorBufferInfo csmBuf{csm.uboBuffer(static_cast<uint32_t>(f)), 0, sizeof(CsmUBO)};

            std::array<VkWriteDescriptorSet, 7> writes{};
            for(uint32_t i = 0; i < 6; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = lightingDescriptorSets[f];
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[i].pImageInfo = &infos[i];
            }
            writes[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[6].dstSet = lightingDescriptorSets[f];
            writes[6].dstBinding = 6;
            writes[6].descriptorCount = 1;
            writes[6].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[6].pBufferInfo = &csmBuf;

            vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void Renderer::createGBufferDescriptorSet(VulkanContext& ctx, Swapchain& swapchain) {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &gbufferSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &alloc, &gbufferDescriptorSet), "");
        updateGBufferDescriptorSet(ctx, swapchain);
    }

    void Renderer::updateGBufferDescriptorSet(VulkanContext& ctx, Swapchain& swapchain) {
        std::array<VkDescriptorImageInfo, 4> infos{};
        infos[0] = {VK_NULL_HANDLE, gbAlbedoAO.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ};
        infos[1] = {VK_NULL_HANDLE, gbNormalRough.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ};
        infos[2] = {VK_NULL_HANDLE, gbMetalEmissive.view, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ};
        infos[3] = {VK_NULL_HANDLE, swapchain.depthImageView, VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ};

        std::array<VkWriteDescriptorSet, 4> writes{};
        for(uint32_t i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = gbufferDescriptorSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            writes[i].pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    // ═════════════════ COMMANDS & SYNC ═════════════════

    void Renderer::createCommandBuffers(VulkanContext& ctx) {
        commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = ctx.graphicsCommandPool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &alloc, commandBuffers.data()), "");
    }

    void Renderer::createSyncObjects(VulkanContext& ctx) {
        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for(size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &semInfo, nullptr, &imageAvailableSemaphores[i]), "");
            VK_CHECK(vkCreateFence(ctx.device, &fenceInfo, nullptr, &inFlightFences[i]), "");
        }
    }

    void Renderer::createPresentSemaphores(VulkanContext& ctx, size_t count) {
        for(auto s : renderFinishedSemaphores) vkDestroySemaphore(ctx.device, s, nullptr);
        renderFinishedSemaphores.assign(count, VK_NULL_HANDLE);
        imagesInFlight.assign(count, VK_NULL_HANDLE);

        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for(size_t i = 0; i < count; i++) {
            VK_CHECK(vkCreateSemaphore(ctx.device, &semInfo, nullptr, &renderFinishedSemaphores[i]), "");
        }
    }

    // ═════════════════ RENDER PASSES ═════════════════

    void Renderer::recordShadowPass(VkCommandBuffer cmd, Scene& scene) {
        std::array<VkDescriptorSet, 4> sets = {
            globalDescriptorSets[currentFrame],
            bindlessHeap.descriptorSet(),
            lightingDescriptorSets[currentFrame],
            gpuScene.sceneSet(currentFrame)
        };

        const uint32_t res = csm.resolution();
        VkViewport vp{0.0f, 0.0f, static_cast<float>(res), static_cast<float>(res), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {res, res}};

        for(uint32_t cascade = 0; cascade < CSM_CASCADE_COUNT; ++cascade) {
            VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            depthAtt.imageView = csm.cascadeView(cascade);
            depthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depthAtt.clearValue.depthStencil = {1.0f, 0};

            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea.extent = {res, res};
            ri.layerCount = 1;
            ri.pDepthAttachment = &depthAtt;

            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);

            if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
                VkBuffer vbs[] = {scene.vertexBuffer.buffer};
                VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(cmd, 0, 1, vbs, offsets);
                vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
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

                    DrawPushConstant pc{static_cast<int32_t>(i), cascade, 0u, 0u};
                    vkCmdPushConstants(cmd, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cmd, asset.indexCount, 1, asset.firstIndex, asset.vertexOffset, 0);
                }
            }

            vkCmdEndRendering(cmd);
        }
    }

    void Renderer::recordMainPass(VkCommandBuffer cmd, const VulkanContext& ctx,
                                  Swapchain& swapchain, Scene& scene, bool captureMode) {
        std::array<VkRenderingAttachmentInfo, 4> colorAtts{};
        colorAtts[0] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtts[0].imageView = hdrImage.view;
        colorAtts[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtts[0].clearValue.color = {{0.02f, 0.025f, 0.035f, 1.0f}};

        auto setupGBufAtt = [&](uint32_t idx, VkImageView view) {
            colorAtts[idx] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            colorAtts[idx].imageView = view;
            colorAtts[idx].imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
            colorAtts[idx].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colorAtts[idx].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            colorAtts[idx].clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        };
        setupGBufAtt(1, gbAlbedoAO.view);
        setupGBufAtt(2, gbNormalRough.view);
        setupGBufAtt(3, gbMetalEmissive.view);
        colorAtts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE; // Preserved for Phase 5 RT
        colorAtts[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE; // Preserved for Phase 4 GTAO + Phase 5 RT
        colorAtts[3].storeOp = VK_ATTACHMENT_STORE_OP_STORE; // Preserved for Phase 5 RT

        VkRenderingAttachmentInfo depthAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depthAtt.imageView = swapchain.depthImageView;
        depthAtt.imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ;
        depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depthAtt.clearValue.depthStencil = {1.0f, 0};

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = swapchain.extent;
        ri.layerCount = 1;
        ri.colorAttachmentCount = static_cast<uint32_t>(colorAtts.size());
        ri.pColorAttachments = colorAtts.data();
        ri.pDepthAttachment = &depthAtt;

        vkCmdBeginRendering(cmd, &ri);

        VkViewport vp{0.0f, 0.0f,
                      static_cast<float>(swapchain.extent.width),
                      static_cast<float>(swapchain.extent.height),
                      0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        VkRect2D sc{{0, 0}, swapchain.extent};
        vkCmdSetScissor(cmd, 0, 1, &sc);

        std::array<VkDescriptorSet, 4> geomSets = {
            globalDescriptorSets[currentFrame],
            bindlessHeap.descriptorSet(),
            lightingDescriptorSets[currentFrame],
            gpuScene.sceneSet(currentFrame)
        };

        // ─── SUBPASS 1: Mesh-Shader (Phase 6) or GPU-Driven Indirect (Phase 2/3) G-Buffer Fill ───
        if(meshletPipeline.isReady() && meshletSettings.enabled && !captureMode) {
            meshletPipeline.recordDraw(cmd, currentFrame,
                                       globalDescriptorSets[currentFrame],
                                       bindlessHeap.descriptorSet(),
                                       gpuScene.sceneSet(currentFrame),
                                       ctx, meshletSettings);
        } else if(scene.vertexBuffer.buffer != VK_NULL_HANDLE && scene.indexBuffer.buffer != VK_NULL_HANDLE) {
            VkBuffer vbs[] = {scene.vertexBuffer.buffer};
            VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(cmd, 0, 1, vbs, offsets);
            vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, static_cast<uint32_t>(geomSets.size()), geomSets.data(), 0, nullptr);

            vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gbufferPipeline);
            DrawPushConstant opaquePush{-1, 0u, 0u, 0u};
            vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(opaquePush), &opaquePush);
            vkCmdDrawIndexedIndirectCount(
                cmd,
                gpuScene.indirectOpaqueBuffer(currentFrame), 0,
                gpuScene.drawCountBuffer(currentFrame), 0,
                gpuScene.maxDraws(),
                sizeof(VkDrawIndexedIndirectCommand));

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gbufferMaskPipeline);
            DrawPushConstant maskPush{-1, 1u, 0u, 0u};
            vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(maskPush), &maskPush);
            vkCmdDrawIndexedIndirectCount(
                cmd,
                gpuScene.indirectMaskBuffer(currentFrame), 0,
                gpuScene.drawCountBuffer(currentFrame), sizeof(uint32_t),
                gpuScene.maxDraws(),
                sizeof(VkDrawIndexedIndirectCommand));
        }

        // ─── IN-PASS BY_REGION LOCAL-READ BARRIER (Vulkan 1.4 dynamicRenderingLocalRead) ───
        {
            VkMemoryBarrier2 localBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            localBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            localBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            localBarrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            localBarrier.dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;

            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &localBarrier;
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        // ─── SUBPASS 2: Single-Pass Clustered Deferred PBR + 4-Cascade CSM/PCSS ───
        {
            std::array<uint32_t, 4> colorInputIndices = {VK_ATTACHMENT_UNUSED, 0u, 1u, 2u};
            uint32_t depthInputIndex = 3u;
            VkRenderingInputAttachmentIndexInfo inputIdxInfo{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO};
            inputIdxInfo.colorAttachmentCount = static_cast<uint32_t>(colorInputIndices.size());
            inputIdxInfo.pColorAttachmentInputIndices = colorInputIndices.data();
            inputIdxInfo.pDepthInputAttachmentIndex = &depthInputIndex;
            vkCmdSetRenderingInputAttachmentIndices(cmd, &inputIdxInfo);

            std::array<VkDescriptorSet, 4> defSets = {
                globalDescriptorSets[currentFrame],
                gbufferDescriptorSet,
                lightingDescriptorSets[currentFrame],
                clusteredLighting.shadingSet(currentFrame)
            };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, deferredLightingPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, deferredPipelineLayout,
                                    0, static_cast<uint32_t>(defSets.size()), defSets.data(), 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);

            // Reset input attachment indices to implicit defaults for skybox / forward blend pipelines
            VkRenderingInputAttachmentIndexInfo defaultInputIdx{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO};
            defaultInputIdx.colorAttachmentCount = static_cast<uint32_t>(colorInputIndices.size());
            vkCmdSetRenderingInputAttachmentIndices(cmd, &defaultInputIdx);
        }

        // ─── IN-PASS BY_REGION BARRIER: Deferred HDR Write -> Skybox / Forward Alpha-Blend ───
        {
            VkMemoryBarrier2 postDef{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            postDef.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            postDef.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
            postDef.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            postDef.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &postDef;
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        // ─── SUBPASS 3: Skybox (lit view only) + Forward Back-to-Front Alpha-Blend ───
        if(debugView == 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyboxPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, static_cast<uint32_t>(geomSets.size()), geomSets.data(), 0, nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
        }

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

                VkBuffer vbs[] = {scene.vertexBuffer.buffer};
                VkDeviceSize offsets[] = {0};
                vkCmdBindVertexBuffers(cmd, 0, 1, vbs, offsets);
                vkCmdBindIndexBuffer(cmd, scene.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsBlendPipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                        0, static_cast<uint32_t>(geomSets.size()), geomSets.data(), 0, nullptr);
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

    void Renderer::recordPostPass(VkCommandBuffer cmd, uint32_t imageIdx, Swapchain& swapchain, bool captureMode, VkImageView activeHdrView) {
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

        VkDescriptorImageInfo hdrInfo{
            hdrImage.sampler, postProcess.activeHdrOutputView(activeHdrView), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkDescriptorImageInfo bloomInfo{
            postProcess.linearSampler(), postProcess.bloomOutputView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkDescriptorImageInfo gtaoInfo{
            postProcess.linearSampler(), postProcess.gtaoOutputView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        VkDescriptorBufferInfo expInfo{postProcess.exposureBufferHandle(), 0, sizeof(float) * 4};

        std::array<VkWriteDescriptorSet, 4> pushWrites{};
        pushWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hdrInfo, nullptr, nullptr};
        pushWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bloomInfo, nullptr, nullptr};
        pushWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gtaoInfo, nullptr, nullptr};
        pushWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &expInfo, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, postPipelineLayout, 1,
                               static_cast<uint32_t>(pushWrites.size()), pushWrites.data());

        PostCompositePush pc{};
        pc.bloomIntensity = postSettings.bloomIntensity;
        pc.gtaoStrength = postSettings.gtaoStrength;
        pc.useAutoExposure = (postSettings.autoExposureEnabled && !captureMode && debugView == 0) ? 1u : 0u;
        pc.gtaoPreview = (postSettings.gtaoEnabled && postSettings.gtaoPreview && !captureMode) ? 1u : 0u;
        pc.bloomEnabled = (postSettings.bloomEnabled && debugView == 0) ? 1u : 0u;
        pc.gtaoEnabled = (postSettings.gtaoEnabled && debugView == 0) ? 1u : 0u;
        vkCmdPushConstants(cmd, postPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);

        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
    }

} // namespace vpbr
