#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <vector>
#include "core/options.h"
#include "renderer/bindless.h"
#include "renderer/clustered_lighting.h"
#include "renderer/csm.h"
#include "renderer/debug_ui.h"
#include "renderer/environment.h"
#include "renderer/gpu_scene.h"
#include "renderer/gpu_timer.h"
#include "renderer/hiz.h"
#include "renderer/post_process.h"
#include "renderer/meshlet.h"
#include "renderer/ray_tracing.h"
#include "renderer/render_graph.h"

#include "renderer/swapchain.h"
#include "renderer/vulkancontext.h"
#include "common/types.h"
#include "scene/scene.h"
#include "memory/buffer.h"
#include "memory/image.h"

namespace vpbr {

    class Renderer {
    public:
        void init(VulkanContext& ctx, Swapchain& swapchain, Scene& scene,
                  const Options& options, SDL_Window* window = nullptr);
        void cleanup(VulkanContext& ctx);
        void recreateSwapchain(VulkanContext& ctx, Swapchain& swapchain,
                               uint32_t width, uint32_t height);
        void update(Scene& scene, float deltaTime);
        bool drawFrame(VulkanContext& ctx, Swapchain& swapchain, Scene& scene,
                       const std::filesystem::path* capture = nullptr);
        bool needsResize() const { return framebufferResized; }
        unsigned visibleMeshes() const { return visibleCount; }
        const char* viewName() const;
        const GpuTimer& gpuTiming() const { return gpuTimer; }
        float exposureEV() const { return exposureStops; }
        void handleInput(const SDL_Event& event, Camera& camera);

    private:
        void createDescriptorSetLayouts(VulkanContext& ctx);
        void createDefaultTextures(VulkanContext& ctx);
        void createHdrAndGBufferResources(VulkanContext& ctx, VkExtent2D extent);
        void destroyHdrAndGBufferResources(VulkanContext& ctx);
        void createPipelines(VulkanContext& ctx, Swapchain& swapchain);
        void createShadowPipelines(VulkanContext& ctx);
        void createPostPipeline(VulkanContext& ctx, Swapchain& swapchain);
        void createUniformBuffers(VulkanContext& ctx, size_t imageCount);
        void createDescriptorPool(VulkanContext& ctx, size_t frameCount);
        void createGlobalDescriptorSets(VulkanContext& ctx, size_t imageCount);
        void createLightingDescriptorSets(VulkanContext& ctx, size_t frameCount);
        void createGBufferDescriptorSet(VulkanContext& ctx, Swapchain& swapchain);
        void updateGBufferDescriptorSet(VulkanContext& ctx, Swapchain& swapchain);
        void createCommandBuffers(VulkanContext& ctx);
        void createSyncObjects(VulkanContext& ctx);
        void createPresentSemaphores(VulkanContext& ctx, size_t count);

        void updateUniformBuffers(VulkanContext& ctx, uint32_t imageIdx,
                                  Scene& scene, VkExtent2D extent, bool captureMode);
        void recordShadowPass(VkCommandBuffer cmd, Scene& scene);
        void recordMainPass(VkCommandBuffer cmd, const VulkanContext& ctx,
                            Swapchain& swapchain, Scene& scene, bool captureMode);
        void recordPostPass(VkCommandBuffer cmd, uint32_t imageIdx, Swapchain& swapchain, bool captureMode, VkImageView activeHdrView);

        // Descriptor layouts
        VkDescriptorSetLayout globalSetLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout lightingSetLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout gbufferSetLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout postSetLayout = VK_NULL_HANDLE; // Push descriptor layout (Vulkan 1.4)

        // Pipelines
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipelineLayout deferredPipelineLayout = VK_NULL_HANDLE;
        VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
        VkPipelineLayout postPipelineLayout = VK_NULL_HANDLE;
        VkPipeline gbufferPipeline = VK_NULL_HANDLE;
        VkPipeline gbufferMaskPipeline = VK_NULL_HANDLE;
        VkPipeline deferredLightingPipeline = VK_NULL_HANDLE;
        VkPipeline graphicsBlendPipeline = VK_NULL_HANDLE;
        VkPipeline skyboxPipeline = VK_NULL_HANDLE;
        VkPipeline shadowPipeline = VK_NULL_HANDLE;
        VkPipeline shadowMaskPipeline = VK_NULL_HANDLE;
        VkPipeline postPipeline = VK_NULL_HANDLE;

        // Descriptors
        VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> globalDescriptorSets;
        std::vector<VkDescriptorSet> lightingDescriptorSets;
        VkDescriptorSet gbufferDescriptorSet = VK_NULL_HANDLE;

        // Phase 2: Bindless heap, GPU-driven scene & Hi-Z pyramid
        BindlessHeap bindlessHeap;
        GpuScene gpuScene;
        HiZPyramid hizPyramid;
        GpuCullStats lastCullStats{};
        bool gpuFrustumCull = true;
        bool gpuHiZCull = true;

        // Phase 3: 4-Cascade CSM/PCSS & Clustered Deferred (dynamicRenderingLocalRead)
        CascadeShadowMap csm;
        ClusteredLighting clusteredLighting;
        Image gbAlbedoAO;
        Image gbNormalRough;
        Image gbMetalEmissive;
        static constexpr VkFormat GBUFFER_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
        bool pcssEnabled = true;
        bool showCascades = false;
        float csmLightSize = 0.035f;
        float csmSplitLambda = 0.75f;
        int dynamicStressLights = 0;
        bool showClusterHeatmap = false;
        float elapsedTime = 0.0f;

        // Phase 4: Production Post-Processing Stack (GTAO, TAA, Bloom, Auto-Exposure)
        PostProcessStack postProcess;
        PostProcessSettings postSettings{};
        uint32_t frameCounter = 0;

        // Phase 5: Hardware Ray Tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query)
        RayTracingContext rayTracing;
        RayTracingSettings rtSettings{};

        // Phase 6: Mesh Shaders (VK_EXT_mesh_shader)
        MeshletPipeline meshletPipeline;
        MeshletSettings meshletSettings{};
        MeshletStats lastMeshletStats{};

        // Offscreen HDR color buffer
        Image hdrImage;
        static constexpr VkFormat HDR_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
        VkFormat shadowFormat = VK_FORMAT_D32_SFLOAT;

        // Uniform buffers
        std::vector<Buffer> cameraUBOs;
        std::vector<Buffer> lightsUBOs;

        // Default textures, environment & graph
        RenderGraph renderGraph;
        DebugUI debugUI;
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
        bool panCaptured = false;
        bool keys[SDL_SCANCODE_COUNT] = {};

        // Frame & state
        uint32_t currentFrame = 0;
        bool framebufferResized = false;
        unsigned visibleCount = 0;
        int debugView = 0;
        int toneMapper = 0;
        float exposureStops = 0.0f;
        bool shadowsEnabled = true;
        bool encodeSrgb = false;
        float lastDeltaTime = 0.0f;
        glm::mat4 cachedView{1.0f};
        glm::mat4 cachedProj{1.0f};
        glm::mat4 cachedViewProj{1.0f};
        glm::mat4 prevView{1.0f};
        glm::mat4 prevProj{1.0f};
        glm::mat4 prevViewProj{1.0f};
        bool hasPrevCamera = false;
    };

} // namespace vpbr
