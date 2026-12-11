#pragma once

#include <vulkan/vulkan.h>
#include <SDL3/SDL.h>
#include <cstdint>

namespace vpbr {

    class VulkanContext;
    class Swapchain;
    class Scene;
    struct GpuTimer;
    struct PostProcessSettings;
    struct RayTracingSettings;
    struct MeshletSettings;

    struct DebugUIState {
        int* debugView = nullptr;
        int* toneMapper = nullptr;
        float* exposureStops = nullptr;
        bool* shadowsEnabled = nullptr;
        bool* gpuFrustumCull = nullptr;
        bool* gpuHiZCull = nullptr;
        // Phase 3: CSM/PCSS & Clustered Deferred controls
        bool* pcssEnabled = nullptr;
        bool* showCascades = nullptr;
        float* csmLightSize = nullptr;
        float* csmSplitLambda = nullptr;
        int* dynamicStressLights = nullptr;
        bool* showClusterHeatmap = nullptr;
        uint32_t activeClusterLights = 0;
        // Phase 4: GTAO, TAA, Bloom, Auto-Exposure controls
        PostProcessSettings* postSettings = nullptr;
        uint32_t bloomMips = 0;
        // Phase 5: Hardware Ray Tracing controls
        RayTracingSettings* rtSettings = nullptr;
        bool rtSupported = false;
        uint32_t rtBlasCount = 0;
        uint32_t rtTlasInstances = 0;
        // Phase 6: Mesh Shaders (VK_EXT_mesh_shader) controls
        MeshletSettings* meshletSettings = nullptr;
        bool meshShaderSupported = false;
        uint32_t uniqueMeshlets = 0;
        uint32_t totalMeshletDraws = 0;
        uint32_t meshletsVisible = 0;
        uint32_t meshletsCulledFrustum = 0;
        uint32_t meshletsCulledCone = 0;

        unsigned visibleMeshes = 0;
        unsigned totalMeshes = 0;
        uint32_t gpuOpaqueDrawn = 0;
        uint32_t gpuMaskDrawn = 0;
        uint32_t gpuFrustumCulled = 0;
        uint32_t gpuHiZCulled = 0;
        uint32_t bindlessTextures = 0;
        uint32_t hizMips = 0;
        float frameDt = 0.0f;
    };

    class DebugUI {
    public:
        void init(VulkanContext& ctx, Swapchain& swapchain, SDL_Window* window);
        void cleanup(VkDevice device);
        void recreate(VulkanContext& ctx, Swapchain& swapchain);

        bool handleEvent(const SDL_Event& event);
        bool wantsMouse() const;
        bool wantsKeyboard() const;

        void beginFrame();
        void drawInspector(const VulkanContext& ctx, const GpuTimer& timer,
                           Scene& scene, DebugUIState& state);
        void render(VkCommandBuffer cmd, VkImageView targetView, VkExtent2D extent);

        bool isInitialized() const { return initialized; }
        bool isVisible() const { return visible; }
        void toggleVisible() { visible = !visible; }

    private:
        void initVulkanBackend(VulkanContext& ctx, Swapchain& swapchain);

        bool initialized = false;
        bool vulkanInitialized = false;
        bool visible = true;
        VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    };

} // namespace vpbr
