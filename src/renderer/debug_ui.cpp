#include "renderer/debug_ui.h"
#include "renderer/gpu_timer.h"
#include "renderer/post_process.h"
#include "renderer/meshlet.h"
#include "renderer/ray_tracing.h"
#include "renderer/swapchain.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"
#include "core/options.h"

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <array>

namespace vpbr {

    namespace {
        template <typename InitInfo>
        void configureDynamicRendering(InitInfo& info, const VkPipelineRenderingCreateInfo& renderingInfo) {
            if constexpr (requires { info.PipelineInfoMain; }) {
                info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                info.PipelineInfoMain.PipelineRenderingCreateInfo = renderingInfo;
            } else {
                info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                info.PipelineRenderingCreateInfo = renderingInfo;
            }
        }
    } // namespace

    void DebugUI::initVulkanBackend(VulkanContext& ctx, Swapchain& swapchain) {
        colorFormat = swapchain.imageFormat;

        VkPipelineRenderingCreateInfo renderingInfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &colorFormat;

        ImGui_ImplVulkan_InitInfo info{};
        info.ApiVersion = VK_API_VERSION_1_4;
        info.Instance = ctx.instance;
        info.PhysicalDevice = ctx.physicalDevice;
        info.Device = ctx.device;
        info.QueueFamily = ctx.graphicsQueueFamily;
        info.Queue = ctx.graphicsQueue;
        info.DescriptorPoolSize = 16;
        info.MinImageCount = static_cast<uint32_t>(std::max<size_t>(2, swapchain.images.size()));
        info.ImageCount = static_cast<uint32_t>(std::max<size_t>(2, swapchain.images.size()));
        info.UseDynamicRendering = true;
        configureDynamicRendering(info, renderingInfo);

        ImGui_ImplVulkan_Init(&info);
        vulkanInitialized = true;
    }

    void DebugUI::init(VulkanContext& ctx, Swapchain& swapchain, SDL_Window* window) {
        if(!window || initialized) return;

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.IniFilename = nullptr;

        ImGui::StyleColorsDark();
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 6.0f;
        style.FrameRounding = 4.0f;
        style.GrabRounding = 4.0f;
        style.WindowBorderSize = 1.0f;
        style.Colors[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.08f, 0.11f, 0.88f);
        style.Colors[ImGuiCol_Header] = ImVec4(0.08f, 0.45f, 0.68f, 0.75f);
        style.Colors[ImGuiCol_FrameBg] = ImVec4(0.12f, 0.16f, 0.22f, 0.90f);

        ImGui_ImplSDL3_InitForVulkan(window);
        initVulkanBackend(ctx, swapchain);
        initialized = true;
    }

    void DebugUI::recreate(VulkanContext& ctx, Swapchain& swapchain) {
        if(!initialized) return;
        if(swapchain.imageFormat != colorFormat) {
            if(vulkanInitialized) {
                ImGui_ImplVulkan_Shutdown();
                vulkanInitialized = false;
            }
            initVulkanBackend(ctx, swapchain);
        }
    }

    void DebugUI::cleanup(VkDevice device) {
        if(!initialized) return;
        if(device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);
        if(vulkanInitialized) {
            ImGui_ImplVulkan_Shutdown();
            vulkanInitialized = false;
        }
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        initialized = false;
    }

    bool DebugUI::handleEvent(const SDL_Event& event) {
        if(!initialized || !visible) return false;
        return ImGui_ImplSDL3_ProcessEvent(&event);
    }

    bool DebugUI::wantsMouse() const {
        return initialized && visible && ImGui::GetIO().WantCaptureMouse;
    }

    bool DebugUI::wantsKeyboard() const {
        return initialized && visible && ImGui::GetIO().WantCaptureKeyboard;
    }

    void DebugUI::beginFrame() {
        if(!initialized || !visible) return;
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
    }

    void DebugUI::drawInspector(const VulkanContext& ctx, const GpuTimer& timer,
                                Scene& scene, DebugUIState& state)
    {
        if(!initialized || !visible) return;

        ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(355.0f, 0.0f), ImGuiCond_FirstUseEver);

        if(ImGui::Begin("Vulkan 1.4 Inspector (F4)", &visible)) {
            ImGui::TextUnformatted(ctx.deviceProperties.deviceName);
            const float fps = state.frameDt > 0.0f ? (1.0f / state.frameDt) : 0.0f;
            ImGui::Text("CPU: %.2f ms (%.0f FPS) | Instances: %u",
                        state.frameDt * 1000.0f, fps, state.totalMeshes);

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Render Graph GPU Timings", ImGuiTreeNodeFlags_DefaultOpen)) {
                if(timer.hasResult) {
                    const double total = std::max(0.0001, timer.totalMs());
                    ImGui::Text("Total GPU: %.3f ms", timer.totalMs());
                    for(const auto& p : timer.passes()) {
                        const float frac = static_cast<float>(p.ms / total);
                        ImGui::Text("%-12s %6.3f ms", p.name.c_str(), p.ms);
                        ImGui::SameLine();
                        ImGui::ProgressBar(frac, ImVec2(-1.0f, 0.0f), "");
                    }
                } else {
                    ImGui::TextDisabled("Collecting GPU timestamps...");
                }
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Phase 6: Mesh Shaders (VK_EXT_mesh_shader)", ImGuiTreeNodeFlags_DefaultOpen)) {
                if(!state.meshShaderSupported) {
                    ImGui::TextDisabled("Mesh shaders not supported on this GPU (indirect VS fallback)");
                } else if(auto* ms = state.meshletSettings) {
                    ImGui::Text("Clusters: %u unique | %u instance meshlets", state.uniqueMeshlets, state.totalMeshletDraws);
                    ImGui::Checkbox("Enable Mesh Shader G-Buffer", &ms->enabled);
                    if(ms->enabled) {
                        ImGui::Checkbox("Task Frustum Culling", &ms->frustumCull);
                        ImGui::Checkbox("Backface Normal-Cone Culling", &ms->coneCull);
                        ImGui::Checkbox("Visualize Meshlet Clusters", &ms->visualizeMeshlets);
                        ImGui::Text("Task Output: %u visible | %u frustum | %u cone culled",
                                    state.meshletsVisible, state.meshletsCulledFrustum, state.meshletsCulledCone);
                    }
                }
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Phase 5: Hardware Ray Tracing (VK_KHR_ray_query)")) {
                if(!state.rtSupported) {
                    ImGui::TextDisabled("Hardware RT not supported on this GPU (CSM/IBL fallback)");
                } else if(auto* rt = state.rtSettings) {
                    ImGui::Text("BVH: %u BLAS, %u TLAS instances", state.rtBlasCount, state.rtTlasInstances);
                    ImGui::Checkbox("Enable Hardware Ray Tracing", &rt->enabled);
                    if(rt->enabled) {
                        ImGui::Checkbox("RT Soft Shadows", &rt->rtShadows);
                        if(rt->rtShadows) {
                            ImGui::SliderInt("RT Shadow Rays", &rt->rtShadowSamples, 1, 4);
                            ImGui::SliderFloat("Sun Angular Radius", &rt->rtSunAngularRadius, 0.0f, 0.08f, "%.3f");
                        }
                        ImGui::Checkbox("RT Glossy Reflections", &rt->rtReflections);
                        if(rt->rtReflections) {
                            ImGui::SliderFloat("RT Max Roughness", &rt->rtMaxRoughness, 0.05f, 1.0f, "%.2f");
                            ImGui::SliderFloat("RT Reflection Strength", &rt->rtReflectionStrength, 0.0f, 1.5f, "%.2f");
                        }
                        ImGui::Checkbox("RT Ambient Occlusion (RTAO)", &rt->rtAO);
                        if(rt->rtAO) {
                            ImGui::SliderFloat("RTAO Radius", &rt->rtAoRadius, 0.25f, 4.0f, "%.2f m");
                        }
                        static constexpr std::array<const char*, 4> rtDebugLabels = {
                            "Composite", "RT Reflections Only", "RT Shadows Only", "RTAO Only"
                        };
                        ImGui::Combo("RT Inspect", &rt->debugMode,
                                     rtDebugLabels.data(), static_cast<int>(rtDebugLabels.size()));
                    }
                }
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Phase 4: Post-Processing Stack")) {
                if(auto* ps = state.postSettings) {
                    ImGui::Checkbox("GTAO (Screen-Space AO)", &ps->gtaoEnabled);
                    if(ps->gtaoEnabled) {
                        ImGui::SameLine();
                        ImGui::Checkbox("AO Preview", &ps->gtaoPreview);
                        ImGui::SliderFloat("GTAO Radius", &ps->gtaoRadius, 0.1f, 2.5f, "%.2f m");
                        ImGui::SliderFloat("GTAO Strength", &ps->gtaoStrength, 0.0f, 2.0f, "%.2f");
                    }

                    ImGui::Checkbox("TAA (16x Halton + YCoCg Clip)", &ps->taaEnabled);
                    if(ps->taaEnabled) {
                        ImGui::SliderFloat("TAA Feedback", &ps->taaBlend, 0.02f, 0.35f, "%.2f");
                    }

                    ImGui::Checkbox("Physical HDR Bloom", &ps->bloomEnabled);
                    if(ps->bloomEnabled) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("(%u mips)", state.bloomMips);
                        ImGui::SliderFloat("Bloom Threshold", &ps->bloomThreshold, 0.25f, 4.0f, "%.2f");
                        ImGui::SliderFloat("Bloom Intensity", &ps->bloomIntensity, 0.0f, 0.4f, "%.3f");
                        ImGui::SliderFloat("Bloom Radius", &ps->bloomRadius, 0.25f, 2.5f, "%.2f");
                    }

                    ImGui::Checkbox("Histogram Auto-Exposure", &ps->autoExposureEnabled);
                    if(ps->autoExposureEnabled) {
                        ImGui::SliderFloat("Adapt Speed", &ps->autoExposureSpeed, 0.25f, 8.0f, "%.2f");
                        ImGui::SliderFloat("Middle Grey Key", &ps->autoExposureKey, 0.05f, 0.45f, "%.2f");
                    }
                }
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Lighting & Tone Mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
                if(state.exposureStops) {
                    ImGui::SliderFloat("Exposure (EV)", state.exposureStops, -8.0f, 8.0f, "%+.1f");
                }
                if(state.toneMapper) {
                    static constexpr std::array<const char*, 3> toneMappers = {
                        "Khronos PBR Neutral", "ACES Filmic", "Reinhard"
                    };
                    ImGui::Combo("Tone Mapper (F3)", state.toneMapper,
                                 toneMappers.data(), static_cast<int>(toneMappers.size()));
                }
                if(state.debugView) {
                    static constexpr std::array<const char*, 7> viewLabels = {
                        "lit", "albedo", "normal", "metallic", "roughness", "occlusion", "shadow"
                    };
                    ImGui::Combo("Debug View (F1)", state.debugView,
                                 viewLabels.data(), static_cast<int>(viewLabels.size()));
                }
                if(state.shadowsEnabled) {
                    ImGui::Checkbox("Directional Shadows (F2)", state.shadowsEnabled);
                }
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Phase 3: Clustered Deferred & 4-CSM")) {
                ImGui::Text("LocalRead G-Buffer: 1-Pass (3x RGBA16F + D32F)");
                ImGui::Text("Froxel Grid: 16x9x24 (3456) | Active Lights: %u", state.activeClusterLights);
                if(state.pcssEnabled) ImGui::Checkbox("PCSS Variable Soft Shadows", state.pcssEnabled);
                if(state.csmLightSize) ImGui::SliderFloat("PCSS Light Size", state.csmLightSize, 0.005f, 0.15f, "%.3f");
                if(state.csmSplitLambda) ImGui::SliderFloat("CSM Split Lambda", state.csmSplitLambda, 0.0f, 1.0f, "%.2f");
                if(state.showCascades) ImGui::Checkbox("Visualize Shadow Cascades", state.showCascades);
                if(state.dynamicStressLights) ImGui::SliderInt("Dynamic Point Lights", state.dynamicStressLights, 0, 128);
                if(state.showClusterHeatmap) ImGui::Checkbox("Cluster Light Heatmap", state.showClusterHeatmap);
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Phase 2: GPU-Driven Pipeline")) {
                ImGui::Text("Bindless Textures: %u / %u", state.bindlessTextures, ctx.maxBindlessTextures);
                ImGui::Text("Indirect Drawn: %u opaque, %u mask", state.gpuOpaqueDrawn, state.gpuMaskDrawn);
                ImGui::Text("GPU Culled: %u frustum, %u Hi-Z (%u mips)",
                            state.gpuFrustumCulled, state.gpuHiZCulled, state.hizMips);
                if(state.gpuFrustumCull) ImGui::Checkbox("GPU Frustum Culling", state.gpuFrustumCull);
                if(state.gpuHiZCull) ImGui::Checkbox("Hi-Z Occlusion Culling", state.gpuHiZCull);
            }

            ImGui::Separator();
            if(ImGui::CollapsingHeader("Camera (Blender Orbit)")) {
                bool orbit = scene.camera.orbitMode;
                if(ImGui::Checkbox("Orbit Mode (Tab)", &orbit)) {
                    scene.camera.setOrbitMode(orbit);
                }
                if(ImGui::Button("Reset View (F / Home)")) {
                    scene.camera.resetView();
                }
                ImGui::Text("Pos: (%.2f, %.2f, %.2f)",
                            scene.camera.position.x, scene.camera.position.y, scene.camera.position.z);
            }
        }
        ImGui::End();
        ImGui::Render();
    }

    void DebugUI::render(VkCommandBuffer cmd, VkImageView targetView, VkExtent2D extent) {
        if(!initialized || !visible) return;
        ImDrawData* drawData = ImGui::GetDrawData();
        if(!drawData) return;

        VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtt.imageView = targetView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = extent;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(cmd, &ri);
        ImGui_ImplVulkan_RenderDrawData(drawData, cmd);
        vkCmdEndRendering(cmd);
    }

} // namespace vpbr
