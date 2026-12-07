#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <vector>
#include "core/options.h"
#include "renderer/environment.h"
#include "renderer/gpu_timer.h"

#include "renderer/swapchain.h"
#include "renderer/vulkancontext.h"
#include "common/types.h"
#include "scene/scene.h"
#include "memory/buffer.h"
#include "memory/image.h"

namespace vpbr {

    class Renderer {
    public:
        void init(VulkanContext& ctx, Swapchain& swapchain, Scene& scene, const Options& options);
        void cleanup(VulkanContext& ctx);
        void recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                               uint32_t width, uint32_t height);
        void update(Scene& scene, float deltaTime);
        bool drawFrame(VulkanContext& ctx, Swapchain& swapchain, Scene& scene, const std::filesystem::path* capture = nullptr);
        bool needsResize() const { return framebufferResized; }
        unsigned visibleMeshes() const { return visibleCount; }
        const char* viewName() const;
        const GpuTimer& gpuTiming() const { return gpuTimer; }
        float exposureEV() const { return exposureStops; }
        void handleInput(const SDL_Event& event, Camera& camera);

    private:
        void createRenderPass(VulkanContext& ctx, Swapchain& swapchain);
        void createShadowRenderPass(VulkanContext& ctx);
        void createDescriptorSetLayouts(VulkanContext& ctx);
        void createDefaultTextures(VulkanContext& ctx);
        void createShadowResources(VulkanContext& ctx);
        void createPipelines(VulkanContext& ctx, Swapchain& swapchain);
        void createShadowPipeline(VulkanContext& ctx);
        void createFramebuffers(VulkanContext& ctx, Swapchain& swapchain);
        void createUniformBuffers(VulkanContext& ctx, size_t imageCount);
        void createDescriptorPool(VulkanContext& ctx, size_t frameCount, size_t materials);
        void createGlobalDescriptorSets(VulkanContext& ctx, size_t imageCount);
        void createLightingDescriptorSet(VulkanContext& ctx);

        void createMaterialDescriptorSets(VulkanContext& ctx, Scene& scene);
        void createCommandBuffers(VulkanContext& ctx);
        void createSyncObjects(VulkanContext& ctx);

        void updateUniformBuffers(VulkanContext& ctx, uint32_t imageIdx,
                                  Scene& scene, float aspect);
        void recordShadowPass(VkCommandBuffer cmd, Scene& scene);
        void recordMainPass(VkCommandBuffer cmd, uint32_t imageIdx,
                            Swapchain& swapchain, Scene& scene);

        // Render passes
        VkRenderPass renderPass = VK_NULL_HANDLE;
        VkRenderPass shadowRenderPass = VK_NULL_HANDLE;

        // Descriptor layouts
        VkDescriptorSetLayout globalSetLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout materialSetLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout lightingSetLayout = VK_NULL_HANDLE;

        // Pipelines
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
        VkPipeline graphicsPipeline = VK_NULL_HANDLE;
        VkPipeline shadowPipeline = VK_NULL_HANDLE;

        // Descriptors
        VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> globalDescriptorSets;
        VkDescriptorSet lightingDescriptorSet = VK_NULL_HANDLE;

        // Framebuffers
        std::vector<VkFramebuffer> framebuffers;
        VkFramebuffer shadowFramebuffer = VK_NULL_HANDLE;

        // Shadow map
        Image shadowMapImage;
        VkSampler shadowSampler = VK_NULL_HANDLE;

        // Uniform buffers
        std::vector<Buffer> cameraUBOs;
        std::vector<Buffer> lightsUBOs;

        // Default textures
        GpuTimer gpuTimer;
        uint32_t shadowSize = 2048;
        Environment environment;
        Image defaultWhiteTex;
        Image defaultNormalTex;

        // Sync
        std::vector<VkSemaphore> imageAvailableSemaphores;
        std::vector<VkSemaphore> renderFinishedSemaphores;
        std::vector<VkFence> inFlightFences;
        std::vector<VkFence> imagesInFlight;

        // Commands
        std::vector<VkCommandBuffer> commandBuffers;

        // Input
        bool mouseCaptured = false;
        bool keys[SDL_SCANCODE_COUNT] = {};

        // Frame
        uint32_t currentFrame = 0;
        bool framebufferResized = false;

        unsigned visibleCount = 0;
        int debugView = 0;
        float exposureStops = 0.0f;
        bool shadowsEnabled = true;
        bool encodeSrgb = false;
        void createPresentSemaphores(VulkanContext& ctx, size_t count);
    };

} // namespace vpbr
