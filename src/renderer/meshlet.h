#pragma once

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "memory/buffer.h"
#include "renderer/gpu_scene.h"
#include "renderer/vulkancontext.h"
#include "scene/scene.h"

namespace vpbr {

    inline constexpr uint32_t MESHLET_MAX_VERTICES = 64;
    inline constexpr uint32_t MESHLET_MAX_TRIANGLES = 124;

    struct alignas(16) GpuMeshlet {
        glm::vec4 boundingSphere{0.0f, 0.0f, 0.0f, 1.0f}; // object-space xyz center, w radius
        glm::vec4 coneAxisCutoff{0.0f, 1.0f, 0.0f, 2.0f}; // object-space normal cone xyz axis, w = sin(halfAngle) or 2.0 if uncullable
        uint32_t vertexOffset = 0;
        uint32_t triangleOffset = 0;
        uint32_t vertexCount = 0;
        uint32_t triangleCount = 0;
    };
    static_assert(sizeof(GpuMeshlet) == 48);

    struct alignas(16) GpuMeshletDraw {
        uint32_t instanceIndex = 0;
        uint32_t meshletIndex = 0;
        uint32_t bucket = 0; // 0 = opaque, 1 = mask
        uint32_t flags = 0;  // bit 0 = doubleSided, bit 1 = mirrored
    };
    static_assert(sizeof(GpuMeshletDraw) == 16);

    struct alignas(16) MeshletCullUBO {
        glm::vec4 frustumPlanes[6];
    };
    static_assert(sizeof(MeshletCullUBO) == 96);

    struct MeshletPushConstant {
        uint32_t drawCount = 0;
        uint32_t bucket = 0;
        uint32_t visualizeMeshlets = 0;
        uint32_t flags = 3; // bit 0 = frustumCull, bit 1 = coneCull
    };
    static_assert(sizeof(MeshletPushConstant) == 16);

    struct MeshletStats {
        uint32_t visibleMeshlets = 0;
        uint32_t culledFrustum = 0;
        uint32_t culledCone = 0;
        uint32_t _pad = 0;
    };
    static_assert(sizeof(MeshletStats) == 16);

    struct MeshletSettings {
        bool enabled = true;
        bool frustumCull = true;
        bool coneCull = true;
        bool visualizeMeshlets = false;
    };

    struct MeshletBuildOutput {
        std::vector<GpuMeshlet> meshlets;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint32_t> meshletTriangles; // packed i0 | (i1 << 8) | (i2 << 16)
        std::vector<uint32_t> assetFirstMeshlet;
        std::vector<uint32_t> assetMeshletCount;
    };

    // Pure CPU greedy meshletizer (64 verts / 124 tris per cluster + bounding sphere + normal cone)
    inline MeshletBuildOutput buildMeshlets(const std::vector<Vertex>& vertices,
                                     const std::vector<uint32_t>& indices,
                                     const std::vector<MeshAsset>& assets)
    {
        MeshletBuildOutput out{};
        out.assetFirstMeshlet.resize(assets.size(), 0u);
        out.assetMeshletCount.resize(assets.size(), 0u);

        for(size_t a = 0; a < assets.size(); ++a) {
            const auto& asset = assets[a];
            out.assetFirstMeshlet[a] = static_cast<uint32_t>(out.meshlets.size());
            if(asset.indexCount < 3) continue;

            const uint32_t triCount = asset.indexCount / 3u;
            std::vector<uint32_t> curVerts;
            std::vector<uint32_t> curTris;
            std::unordered_map<uint32_t, uint8_t> vertToLocal;
            curVerts.reserve(MESHLET_MAX_VERTICES);
            curTris.reserve(MESHLET_MAX_TRIANGLES);

            auto flushMeshlet = [&]() {
                if(curTris.empty()) return;

                GpuMeshlet m{};
                m.vertexOffset = static_cast<uint32_t>(out.meshletVertices.size());
                m.triangleOffset = static_cast<uint32_t>(out.meshletTriangles.size());
                m.vertexCount = static_cast<uint32_t>(curVerts.size());
                m.triangleCount = static_cast<uint32_t>(curTris.size());

                // Compute object-space bounding sphere (AABB center + max radius)
                glm::vec3 bMin(1e30f), bMax(-1e30f);
                for(uint32_t vIdx : curVerts) {
                    const glm::vec3& p = vertices[vIdx].position;
                    bMin = glm::min(bMin, p);
                    bMax = glm::max(bMax, p);
                }
                const glm::vec3 center = 0.5f * (bMin + bMax);
                float maxDistSq = 0.0f;
                for(uint32_t vIdx : curVerts) {
                    const glm::vec3 d = vertices[vIdx].position - center;
                    maxDistSq = std::max(maxDistSq, glm::dot(d, d));
                }
                m.boundingSphere = glm::vec4(center, std::max(0.001f, std::sqrt(maxDistSq)));

                // Compute conservative normal cone for backface meshlet culling
                glm::vec3 avgNormal(0.0f);
                std::vector<glm::vec3> triNormals;
                triNormals.reserve(curTris.size());
                for(uint32_t packed : curTris) {
                    const uint32_t i0 = curVerts[packed & 0xFFu];
                    const uint32_t i1 = curVerts[(packed >> 8u) & 0xFFu];
                    const uint32_t i2 = curVerts[(packed >> 16u) & 0xFFu];
                    const glm::vec3 e1 = vertices[i1].position - vertices[i0].position;
                    const glm::vec3 e2 = vertices[i2].position - vertices[i0].position;
                    const glm::vec3 n = glm::cross(e1, e2);
                    const float len = glm::length(n);
                    if(len > 1e-8f) {
                        const glm::vec3 unitN = n / len;
                        triNormals.push_back(unitN);
                        avgNormal += unitN;
                    }
                }
                const float avgLen = glm::length(avgNormal);
                if(avgLen > 1e-6f && !triNormals.empty()) {
                    const glm::vec3 axis = avgNormal / avgLen;
                    float minDot = 1.0f;
                    for(const auto& tn : triNormals) {
                        minDot = std::min(minDot, glm::dot(tn, axis));
                    }
                    // Conservative sin(halfAngle); if cone spans >= ~85 deg, mark uncullable (2.0)
                    const float cutoff = (minDot > 0.087f)
                        ? std::sqrt(std::max(0.0f, 1.0f - minDot * minDot))
                        : 2.0f;
                    m.coneAxisCutoff = glm::vec4(axis, cutoff);
                } else {
                    m.coneAxisCutoff = glm::vec4(0.0f, 1.0f, 0.0f, 2.0f);
                }

                out.meshletVertices.insert(out.meshletVertices.end(), curVerts.begin(), curVerts.end());
                out.meshletTriangles.insert(out.meshletTriangles.end(), curTris.begin(), curTris.end());
                out.meshlets.push_back(m);

                curVerts.clear();
                curTris.clear();
                vertToLocal.clear();
            };

            for(uint32_t t = 0; t < triCount; ++t) {
                const uint32_t g0 = static_cast<uint32_t>(static_cast<int32_t>(indices[asset.firstIndex + t * 3u + 0u]) + asset.vertexOffset);
                const uint32_t g1 = static_cast<uint32_t>(static_cast<int32_t>(indices[asset.firstIndex + t * 3u + 1u]) + asset.vertexOffset);
                const uint32_t g2 = static_cast<uint32_t>(static_cast<int32_t>(indices[asset.firstIndex + t * 3u + 2u]) + asset.vertexOffset);
                if(g0 >= vertices.size() || g1 >= vertices.size() || g2 >= vertices.size()) continue;

                uint32_t needed = 0;
                if(vertToLocal.find(g0) == vertToLocal.end()) ++needed;
                if(g1 != g0 && vertToLocal.find(g1) == vertToLocal.end()) ++needed;
                if(g2 != g0 && g2 != g1 && vertToLocal.find(g2) == vertToLocal.end()) ++needed;

                if(curVerts.size() + needed > MESHLET_MAX_VERTICES ||
                   curTris.size() + 1u > MESHLET_MAX_TRIANGLES)
                {
                    flushMeshlet();
                }

                auto addVert = [&](uint32_t g) -> uint8_t {
                    auto it = vertToLocal.find(g);
                    if(it != vertToLocal.end()) return it->second;
                    const uint8_t local = static_cast<uint8_t>(curVerts.size());
                    curVerts.push_back(g);
                    vertToLocal[g] = local;
                    return local;
                };

                const uint8_t l0 = addVert(g0);
                const uint8_t l1 = addVert(g1);
                const uint8_t l2 = addVert(g2);
                const uint32_t packed = static_cast<uint32_t>(l0) |
                                        (static_cast<uint32_t>(l1) << 8u) |
                                        (static_cast<uint32_t>(l2) << 16u);
                curTris.push_back(packed);
            }
            flushMeshlet();

            out.assetMeshletCount[a] = static_cast<uint32_t>(out.meshlets.size()) - out.assetFirstMeshlet[a];
        }

        return out;
    }

    class MeshletPipeline {
    public:
        void init(VulkanContext& ctx,
                  VkDescriptorSetLayout globalSetLayout,
                  VkDescriptorSetLayout bindlessSetLayout,
                  VkDescriptorSetLayout sceneSetLayout,
                  VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                  const std::filesystem::path& shaderDir);
        void recreatePipelines(VulkanContext& ctx,
                               VkDescriptorSetLayout globalSetLayout,
                               VkDescriptorSetLayout bindlessSetLayout,
                               VkDescriptorSetLayout sceneSetLayout,
                               VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                               const std::filesystem::path& shaderDir);
        void buildFromScene(VulkanContext& ctx, const Scene& scene);
        void cleanup(VulkanContext& ctx);

        MeshletStats readAndResetStats(VmaAllocator allocator, uint32_t frameSlot);
        void updateCullUBO(VmaAllocator allocator, uint32_t frameSlot, const glm::mat4& viewProj);

        void recordDraw(VkCommandBuffer cmd, uint32_t frameSlot,
                        VkDescriptorSet globalSet, VkDescriptorSet bindlessSet, VkDescriptorSet sceneSet,
                        const VulkanContext& ctx, const MeshletSettings& settings);

        bool isReady() const { return supported && totalDraws > 0 && opaquePipeline != VK_NULL_HANDLE; }
        uint32_t uniqueMeshletCount() const { return totalUniqueMeshlets; }
        uint32_t totalMeshletDraws() const { return totalDraws; }

    private:
        void destroyPipelines(VkDevice device);
        void createPipelines(VulkanContext& ctx,
                             VkDescriptorSetLayout globalSetLayout,
                             VkDescriptorSetLayout bindlessSetLayout,
                             VkDescriptorSetLayout sceneSetLayout,
                             VkFormat hdrFormat, VkFormat gbufFormat, VkFormat depthFormat,
                             const std::filesystem::path& shaderDir);
        void destroySceneBuffers(VulkanContext& ctx);

        bool supported = false;
        uint32_t totalUniqueMeshlets = 0;
        uint32_t totalDraws = 0;

        VkDescriptorSetLayout meshletSetLayout = VK_NULL_HANDLE;
        VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline opaquePipeline = VK_NULL_HANDLE;
        VkPipeline maskPipeline = VK_NULL_HANDLE;

        Buffer meshletBuffer;
        Buffer meshletVertexBuffer;
        Buffer meshletTriangleBuffer;
        Buffer meshletDrawBuffer;

        struct FrameData {
            Buffer cullUBO;
            Buffer statsBuffer;
            VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
            bool statsValid = false;
        };
        std::array<FrameData, MAX_FRAMES_IN_FLIGHT> frameData{};
    };

} // namespace vpbr
