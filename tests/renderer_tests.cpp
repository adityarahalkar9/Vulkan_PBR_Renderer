#include "renderer/render_graph.h"
#include "renderer/gpu_scene.h"
#include "renderer/csm.h"
#include "renderer/clustered_lighting.h"
#include "renderer/hiz.h"
#include "renderer/post_process.h"
#include "renderer/meshlet.h"
#include "renderer/ray_tracing.h"
#include "core/options.h"
#include "scene/visibility.h"
#include <glm/gtc/matrix_transform.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    void check(bool value, const char* message) {
        if(!value) throw std::runtime_error(message);
    }
    vpbr::Options parse(std::vector<std::string> args) {
        std::vector<char*> argv;
        for(auto& item : args) argv.push_back(item.data());
        return vpbr::parseOptions(static_cast<int>(argv.size()), argv.data());
    }
}

int main() {
    using namespace vpbr;
    try {
        const glm::mat4 identity(1);
        check(visibleInClip(identity, {{-.2f,-.2f,.1f},{.2f,.2f,.5f}}), "inside box");
        check(visibleInClip(identity, {{-3,-3,-3},{3,3,3}}), "enclosing box");
        check(!visibleInClip(identity, {{-1,-1,-1},{1,1,-.01f}}), "Vulkan near plane");
        check(!visibleInClip(identity, {{2,-1,0},{3,1,1}}), "outside right plane");
        check(visibleInClip(identity, {{1,-1,1},{2,1,2}}), "touching clip boundary");
        auto projection = glm::perspective(glm::radians(60.f), 1.f, .1f, 10.f);
        check(!visibleInClip(projection, {{-1,-1,1},{1,1,2}}), "behind camera");
        check(visibleInClip(projection, {{-.5f,-.5f,-2},{.5f,.5f,-1}}), "front of camera");
        auto o = parse({"viewer","--capture","frame.ppm","--view","roughness","--exposure","-1.5"});
        check(o.frames == 1 && o.view == 4 && o.exposure == -1.5f, "capture options");
        for(auto args : std::vector<std::vector<std::string>>{
            {"app","--frames","0"},{"app","--size","2"},{"app","--exposure","nan"},{"app","--unknown"},
            {"app","--size","64x","64"},{"app","--frames","4294967296"},{"app","--view","?"}}) {
            bool rejected = false;
            try { parse(args); }
            catch(const std::invalid_argument&) { rejected = true; }
            check(rejected, "invalid option accepted");
        }

        // Phase 1: RenderGraph compilation and barrier synthesis tests
        {
            RenderGraph rg;
            const auto shadowImg = reinterpret_cast<VkImage>(static_cast<uintptr_t>(0x1));
            const auto hdrImg    = reinterpret_cast<VkImage>(static_cast<uintptr_t>(0x2));
            const auto swapImg   = reinterpret_cast<VkImage>(static_cast<uintptr_t>(0x3));

            const auto shadow = rg.importImage(RGImageImport{
                .name          = "Shadow",
                .image         = shadowImg,
                .view          = VK_NULL_HANDLE,
                .aspect        = VK_IMAGE_ASPECT_DEPTH_BIT,
                .mipLevels     = 1,
                .layerCount    = 1,
                .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                .initialStage  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .finalLayout   = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalStage    = VK_PIPELINE_STAGE_2_NONE,
                .finalAccess   = VK_ACCESS_2_NONE
            });
            const auto hdr = rg.importImage(RGImageImport{
                .name          = "Hdr",
                .image         = hdrImg,
                .view          = VK_NULL_HANDLE,
                .aspect        = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevels     = 1,
                .layerCount    = 1,
                .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .initialStage  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .initialAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .finalLayout   = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .finalStage    = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .finalAccess   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
            });
            const auto swap = rg.importImage(RGImageImport{
                .name          = "Swap",
                .image         = swapImg,
                .view          = VK_NULL_HANDLE,
                .aspect        = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevels     = 1,
                .layerCount    = 1,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .initialStage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .initialAccess = VK_ACCESS_2_NONE,
                .finalLayout   = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                .finalStage    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .finalAccess   = VK_ACCESS_2_NONE
            });

            rg.addPass("Shadow", [&](RGPassBuilder& b) {
                b.write(shadow, RGImageUsage::DepthAttachmentWrite);
            }, nullptr);
            rg.addPass("Main", [&](RGPassBuilder& b) {
                b.read(shadow, RGImageUsage::DepthShaderRead);
                b.write(hdr, RGImageUsage::ColorAttachmentWrite);
            }, nullptr);
            rg.addPass("Post", [&](RGPassBuilder& b) {
                b.read(hdr, RGImageUsage::FragmentShaderRead);
                b.write(swap, RGImageUsage::ColorAttachmentWrite);
            }, nullptr);

            rg.compile();
            check(rg.passCount() == 3, "3 passes registered");
            check(rg.passImageBarrierCount(0) == 1, "Shadow pass needs 1 barrier");
            check(rg.passImageBarrierCount(1) == 2, "Main pass needs 2 barriers (shadow + hdr)");
            check(rg.passImageBarrierCount(2) == 2, "Post pass needs 2 barriers (hdr + swap)");

            const auto& finalBarriers = rg.getFinalImageBarriers();
            bool hasSwapPresent = false;
            for(const auto& b : finalBarriers) {
                if(b.image == swapImg && b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                    hasSwapPresent = true;
                }
            }
            check(hasSwapPresent, "Swapchain final transition to PRESENT_SRC_KHR");
        }

        // Phase 2: Frustum plane extraction, world bounding sphere, and Hi-Z mip count tests
        {
            check(computeHiZMipCount(1, 1) == 1, "1x1 Hi-Z mip count");
            check(computeHiZMipCount(800, 450) == 10, "800x450 Hi-Z mip count");
            check(computeHiZMipCount(1024, 512) == 11, "1024x512 Hi-Z mip count");

            glm::mat4 proj = glm::perspective(glm::radians(60.0f), 16.0f / 9.0f, 0.1f, 100.0f);
            proj[1][1] *= -1.0f;
            const glm::mat4 view = glm::lookAt(glm::vec3(0, 0, 5), glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
            glm::vec4 planes[6];
            extractFrustumPlanes(proj * view, planes);

            auto sphereVisible = [&](const glm::vec3& c, float r) {
                for(int i = 0; i < 6; ++i) {
                    if(glm::dot(glm::vec3(planes[i]), c) + planes[i].w < -r) return false;
                }
                return true;
            };
            check(sphereVisible(glm::vec3(0, 0, 0), 0.5f), "origin sphere visible");
            check(!sphereVisible(glm::vec3(0, 0, 10), 0.5f), "behind camera sphere culled");
            check(!sphereVisible(glm::vec3(50, 0, 0), 0.5f), "far right sphere culled");

            const Bounds unitBox{glm::vec3(-1.0f), glm::vec3(1.0f)};
            const glm::mat4 scaled = glm::translate(glm::mat4(1.0f), glm::vec3(2, 3, 4)) *
                                     glm::scale(glm::mat4(1.0f), glm::vec3(2.0f, 1.0f, 1.0f));
            const glm::vec4 bs = computeWorldBoundingSphere(unitBox, scaled);
            check(glm::length(glm::vec3(bs) - glm::vec3(2, 3, 4)) < 1e-4f, "bounding sphere center");
            check(std::abs(bs.w - 2.0f * std::sqrt(3.0f)) < 1e-3f, "bounding sphere radius");
        }

        // Phase 3: 4-Cascade CSM practical split scheme & LocalRead RenderGraph checks
        {
            static_assert(sizeof(CsmUBO) == 304);
            static_assert(sizeof(ClusterLight) == 32);
            static_assert(sizeof(ClusterAABB) == 32);
            static_assert(sizeof(ClusterUBO) == 176);

            const auto splits = computeCascadeSplits(0.1f, 45.0f, 0.75f);
            check(splits[0] > 0.1f, "csm split 0 > near");
            check(splits[1] > splits[0], "csm split 1 > split 0");
            check(splits[2] > splits[1], "csm split 2 > split 1");
            check(splits[3] > splits[2], "csm split 3 > split 2");
            check(std::abs(splits[3] - 45.0f) < 1e-3f, "csm split 3 == maxDist");

            RenderGraph rg;
            const auto gb = rg.importImage(RGImageImport{
                .name = "GBuf", .image = reinterpret_cast<VkImage>(0x100),
                .aspect = VK_IMAGE_ASPECT_COLOR_BIT, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
            });
            const auto depth = rg.importImage(RGImageImport{
                .name = "Depth", .image = reinterpret_cast<VkImage>(0x200),
                .aspect = VK_IMAGE_ASPECT_DEPTH_BIT, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
            });
            rg.addPass("MainHDR", [&](RGPassBuilder& b) {
                b.write(gb, RGImageUsage::LocalReadAttachment);
                b.write(depth, RGImageUsage::DepthLocalReadAttachment);
            }, {});
            rg.addPass("HiZ", [&](RGPassBuilder& b) {
                b.read(depth, RGImageUsage::ComputeShaderRead);
            }, {});
            rg.compile();
            check(rg.passCount() == 2, "local-read graph pass count");
            check(rg.passImageBarrierCount(0) == 2, "local-read graph initial barriers");
            check(rg.passImageBarrierCount(1) == 1, "local-read depth->hiz barrier");
        }

        // Phase 4: Halton(2,3) TAA jitter, PostCompositePush layout, and multi-stage read sync
        {
            static_assert(sizeof(PostCompositePush) == 32);
            check(std::abs(halton(1, 2) - 0.5f) < 1e-6f, "halton(1,2) == 0.5");
            check(std::abs(halton(2, 2) - 0.25f) < 1e-6f, "halton(2,2) == 0.25");
            check(std::abs(halton(1, 3) - (1.0f / 3.0f)) < 1e-6f, "halton(1,3) == 1/3");

            for(uint32_t f = 0; f < 16; ++f) {
                const glm::vec2 j = computeTaaJitter(f, 1600, 900);
                check(std::abs(j.x) <= 1.0f / 1600.0f + 1e-6f, "TAA jitter X within half pixel");
                check(std::abs(j.y) <= 1.0f / 900.0f + 1e-6f, "TAA jitter Y within half pixel");
            }
            check(computeTaaJitter(0, 1600, 900) == computeTaaJitter(16, 1600, 900), "TAA 16-phase wrap");

            // Verify multi-stage read barrier (ColorAttachment -> ComputeShaderRead -> FragmentShaderRead)
            RenderGraph rg;
            const auto hdr = rg.importImage(RGImageImport{
                .name = "Hdr", .image = reinterpret_cast<VkImage>(0x300),
                .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
            });
            rg.addPass("MainHDR", [&](RGPassBuilder& b) { b.write(hdr, RGImageUsage::ColorAttachmentWrite); }, {});
            rg.addPass("PostCompute", [&](RGPassBuilder& b) { b.read(hdr, RGImageUsage::ComputeShaderRead); }, {});
            rg.addPass("Post", [&](RGPassBuilder& b) { b.read(hdr, RGImageUsage::FragmentShaderRead); }, {});
            rg.compile();
            check(rg.passImageBarrierCount(1) == 1, "MainHDR -> PostCompute barrier");
            check(rg.passImageBarrierCount(2) == 1, "PostCompute -> Post stage-visibility barrier");
        }

        // Phase 5: Hardware Ray Tracing layout, 3x4 row-major transform, and scratch alignment checks
        {
            static_assert(sizeof(Vertex) == 64);
            static_assert(sizeof(RtPushConstants) == 48);

            const glm::mat4 t = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, -2.0f, 5.5f));
            const VkTransformMatrixKHR vkT = toVkTransformMatrix(t);
            check(std::abs(vkT.matrix[0][0] - 1.0f) < 1e-6f, "RT transform diag X");
            check(std::abs(vkT.matrix[0][3] - 3.0f) < 1e-6f, "RT transform tx");
            check(std::abs(vkT.matrix[1][3] + 2.0f) < 1e-6f, "RT transform ty");
            check(std::abs(vkT.matrix[2][3] - 5.5f) < 1e-6f, "RT transform tz");

            check(alignDeviceAddress(0x101, 256) == 0x200, "RT scratch align up");
            check(alignDeviceAddress(0x200, 256) == 0x200, "RT scratch already aligned");
        }

        // Phase 6: Meshlet decomposition, bounds, normal cone, and struct layout checks
        {
            static_assert(sizeof(GpuMeshlet) == 48);
            static_assert(sizeof(GpuMeshletDraw) == 16);
            static_assert(sizeof(MeshletCullUBO) == 96);
            static_assert(sizeof(MeshletPushConstant) == 16);
            static_assert(sizeof(MeshletStats) == 16);

            std::vector<Vertex> gridVerts;
            std::vector<uint32_t> gridIndices;
            constexpr uint32_t N = 20;
            for(uint32_t z = 0; z <= N; ++z) {
                for(uint32_t x = 0; x <= N; ++x) {
                    Vertex v{};
                    v.position = glm::vec3(static_cast<float>(x), 0.0f, static_cast<float>(z));
                    v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                    gridVerts.push_back(v);
                }
            }
            for(uint32_t z = 0; z < N; ++z) {
                for(uint32_t x = 0; x < N; ++x) {
                    const uint32_t i0 = z * (N + 1) + x;
                    const uint32_t i1 = i0 + 1;
                    const uint32_t i2 = i0 + (N + 1);
                    const uint32_t i3 = i2 + 1;
                    gridIndices.insert(gridIndices.end(), {i0, i2, i1, i1, i2, i3});
                }
            }
            MeshAsset asset{};
            asset.firstIndex = 0;
            asset.indexCount = static_cast<uint32_t>(gridIndices.size());
            asset.vertexOffset = 0;

            const MeshletBuildOutput out = buildMeshlets(gridVerts, gridIndices, {asset});
            check(out.meshlets.size() >= 7, "20x20 grid (800 tris) splits into multiple meshlets");
            check(out.assetMeshletCount.size() == 1 && out.assetMeshletCount[0] == out.meshlets.size(), "Asset meshlet count matches");
            uint32_t totalTris = 0;
            for(const auto& m : out.meshlets) {
                check(m.vertexCount > 0 && m.vertexCount <= MESHLET_MAX_VERTICES, "Meshlet vertex budget <= 64");
                check(m.triangleCount > 0 && m.triangleCount <= MESHLET_MAX_TRIANGLES, "Meshlet triangle budget <= 124");
                check(m.boundingSphere.w > 0.0f && std::isfinite(m.boundingSphere.w), "Meshlet bounding sphere valid");
                check(m.coneAxisCutoff.w < 0.01f, "Flat grid meshlet has tight normal cone");
                totalTris += m.triangleCount;
            }
            check(totalTris == gridIndices.size() / 3, "All grid triangles preserved in meshlets");
        }
    }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
