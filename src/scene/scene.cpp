#include "scene/scene.h"
#include "renderer/mesh_loader.h"
#include "utils/logger.h"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace vpbr {

    void Scene::uploadGeometry(VulkanContext& ctx,
                               const std::vector<Vertex>& vertices,
                               const std::vector<uint32_t>& indices) {
        MeshLoader::uploadBuffers(ctx, vertexBuffer, indexBuffer, vertices, indices);
    }

    void Scene::loadDefaultScene(VulkanContext& ctx) {
        LOG_INFO("Loading default scene...");

        camera.position = glm::vec3(0, 2.8f, 6.8f);
        camera.pitch = -16.0f;
        camera.orbitTarget = glm::vec3(0.0f, 0.7f, 0.0f);
        camera.updateCameraVectors();

        // Material 0: grey floor
        {
            Material m;
            m.name = "grey";
            m.params.baseColorFactor = glm::vec4(0.7f, 0.7f, 0.7f, 1.0f);
            m.params.metallicFactor = 0.05f;
            m.params.roughnessFactor = 0.8f;
            materials.push_back(std::move(m));
        }

        // Material 1: red plastic
        {
            Material m;
            m.name = "red";
            m.params.baseColorFactor = glm::vec4(0.85f, 0.15f, 0.1f, 1.0f);
            m.params.metallicFactor = 0.0f;
            m.params.roughnessFactor = 0.35f;
            materials.push_back(std::move(m));
        }

        // Material 2: gold metal
        {
            Material m;
            m.name = "gold";
            m.params.baseColorFactor = glm::vec4(1.0f, 0.766f, 0.336f, 1.0f);
            m.params.metallicFactor = 1.0f;
            m.params.roughnessFactor = 0.25f;
            materials.push_back(std::move(m));
        }

        std::vector<Vertex> allVerts;
        std::vector<uint32_t> allIndices;

        auto appendAsset = [&](const std::vector<Vertex>& verts, const std::vector<uint32_t>& inds) -> size_t {
            MeshAsset asset{};
            asset.vertexOffset = static_cast<int32_t>(allVerts.size());
            asset.vertexCount = static_cast<uint32_t>(verts.size());
            asset.firstIndex = static_cast<uint32_t>(allIndices.size());
            asset.indexCount = static_cast<uint32_t>(inds.size());
            for(const auto& v : verts) asset.bounds.include(v.position);
            allVerts.insert(allVerts.end(), verts.begin(), verts.end());
            allIndices.insert(allIndices.end(), inds.begin(), inds.end());
            size_t idx = meshAssets.size();
            meshAssets.push_back(asset);
            return idx;
        };

        // Ground plane
        {
            auto [verts, indices] = MeshLoader::createPlane(30.0f);
            MeshInstance inst{};
            inst.assetIndex = appendAsset(verts, indices);
            inst.name = "ground";
            inst.materialIndex = 0;
            inst.setModel(glm::mat4(1.0f));
            meshes.push_back(std::move(inst));
        }

        // Cube (red)
        size_t unitCubeAsset = 0;
        {
            auto [verts, indices] = MeshLoader::createCube(1.0f);
            unitCubeAsset = appendAsset(verts, indices);
            MeshInstance inst{};
            inst.assetIndex = unitCubeAsset;
            inst.name = "cube";
            inst.materialIndex = 1;
            Transform t{};
            t.position = glm::vec3(0.0f, 0.5f, 0.0f);
            inst.setModel(t.getMatrix());
            meshes.push_back(std::move(inst));
        }

        // Sphere (gold)
        {
            auto [verts, indices] = MeshLoader::createSphere(0.6f, 32);
            MeshInstance inst{};
            inst.assetIndex = appendAsset(verts, indices);
            inst.name = "sphere";
            inst.materialIndex = 2;
            Transform t{};
            t.position = glm::vec3(2.5f, 0.6f, 0.0f);
            inst.setModel(t.getMatrix());
            meshes.push_back(std::move(inst));
        }

        // Rotated cube (instancing unitCubeAsset)
        {
            MeshInstance inst{};
            inst.assetIndex = unitCubeAsset;
            inst.name = "cube2";
            inst.materialIndex = 0;
            Transform t{};
            t.position = glm::vec3(-2.5f, 0.4f, 1.0f);
            t.rotation = glm::angleAxis(glm::radians(45.0f), glm::vec3(0.0f, 1.0f, 0.0f));
            t.scale = glm::vec3(0.8f);
            inst.setModel(t.getMatrix());
            meshes.push_back(std::move(inst));
        }

        uploadGeometry(ctx, allVerts, allIndices);
        addStudioLights();
    }

    void Scene::addStudioLights() {
        // Directional light (sun)
        {
            Light sun;
            sun.position = glm::vec4(0.0f, 0.0f, 0.0f, 0.0f);
            sun.direction = glm::vec4(
                glm::normalize(glm::vec3(-0.4f, -1.0f, -0.3f)), 0.0f);
            sun.color = glm::vec4(1.0f, 0.98f, 0.95f, 2.5f);

            lights.push_back(sun);
        }

        // Point light (blue)
        {
            Light pl;
            pl.position = glm::vec4(-3.0f, 3.0f, 2.0f, 1.0f);
            pl.direction = glm::vec4(0.0f);
            pl.color = glm::vec4(0.2f, 0.3f, 0.8f, 4.0f);
            lights.push_back(pl);
        }

        // Point light (warm)
        {
            Light pl;
            pl.position = glm::vec4(3.0f, 2.0f, -2.0f, 1.0f);
            pl.direction = glm::vec4(0.0f);
            pl.color = glm::vec4(1.0f, 0.8f, 0.3f, 3.0f);
            lights.push_back(pl);
        }

        LOG_INFO("Scene: %zu instances (%zu unique meshes), %zu materials, %zu lights",
                 meshes.size(), meshAssets.size(), materials.size(), lights.size());
    }

    void Scene::cleanup(VulkanContext& ctx) {
        vertexBuffer.destroy(ctx.allocator);
        indexBuffer.destroy(ctx.allocator);
        meshAssets.clear();
        meshes.clear();

        for(auto& mat : materials) {
            if(mat.paramsUBO.buffer != VK_NULL_HANDLE) {
                mat.paramsUBO.destroy(ctx.allocator);
            }
        }
        for(auto& image : textures) image.destroy(ctx.allocator, ctx.device);
        textures.clear();
        materials.clear();
        lights.clear();
        LOG_INFO("Scene cleaned up.");
    }

    glm::mat4 Scene::computeLightSpaceMatrix(uint32_t lightIndex) const {
        if(lightIndex >= lights.size()) return glm::mat4(1.0f);

        const Light& light = lights[lightIndex];

        if(light.position.w == 0.0f) {
            const glm::vec3 dir = glm::normalize(glm::vec3(light.direction));
            const glm::vec3 up = std::abs(dir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);

            Bounds worldBounds;
            for(const auto& inst : meshes) {
                const auto& b = meshAssets[inst.assetIndex].bounds;
                for(unsigned i = 0; i < 8; ++i) {
                    const glm::vec3 corner(
                        i & 1 ? b.high.x : b.low.x,
                        i & 2 ? b.high.y : b.low.y,
                        i & 4 ? b.high.z : b.low.z);
                    worldBounds.include(glm::vec3(inst.model * glm::vec4(corner, 1.0f)));
                }
            }

            if(meshes.empty() || worldBounds.low.x > worldBounds.high.x) {
                glm::mat4 view = glm::lookAt(-dir * 15.0f, glm::vec3(0.0f), up);
                glm::mat4 proj = glm::ortho(-15.0f, 15.0f, -15.0f, 15.0f, 1.0f, 40.0f);
                proj[1][1] *= -1.0f;
                return proj * view;
            }

            const glm::vec3 center = (worldBounds.low + worldBounds.high) * 0.5f;
            const float radius = std::max(0.5f, glm::length(worldBounds.high - center));
            const glm::vec3 eye = center - dir * (radius + 10.0f);
            const glm::mat4 view = glm::lookAt(eye, center, up);

            glm::vec3 lsMin(std::numeric_limits<float>::max());
            glm::vec3 lsMax(std::numeric_limits<float>::lowest());
            for(unsigned i = 0; i < 8; ++i) {
                const glm::vec3 corner(
                    i & 1 ? worldBounds.high.x : worldBounds.low.x,
                    i & 2 ? worldBounds.high.y : worldBounds.low.y,
                    i & 4 ? worldBounds.high.z : worldBounds.low.z);
                const glm::vec3 p = glm::vec3(view * glm::vec4(corner, 1.0f));
                lsMin = glm::min(lsMin, p);
                lsMax = glm::max(lsMax, p);
            }

            const float padXY = std::max(0.25f, std::max(lsMax.x - lsMin.x, lsMax.y - lsMin.y) * 0.05f);
            const float padZ = std::max(1.0f, (lsMax.z - lsMin.z) * 0.1f);
            const float nearPlane = std::max(0.1f, -lsMax.z - padZ);
            const float farPlane = std::max(nearPlane + 1.0f, -lsMin.z + padZ);

            glm::mat4 proj = glm::ortho(lsMin.x - padXY, lsMax.x + padXY,
                                        lsMin.y - padXY, lsMax.y + padXY,
                                        nearPlane, farPlane);
            proj[1][1] *= -1.0f;
            return proj * view;
        }
        else {
            glm::vec3 pos = glm::vec3(light.position);
            glm::mat4 view = glm::lookAt(pos, glm::vec3(0.0f), glm::vec3(0, 1, 0));
            glm::mat4 proj = glm::perspective(glm::radians(90.0f), 1.0f, 0.1f, 50.0f);
            proj[1][1] *= -1.0f;
            return proj * view;
        }
    }

}
