#include "renderer/mesh_loader.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace vpbr {

    std::pair<std::vector<Vertex>, std::vector<uint32_t>>
        MeshLoader::createCube(float size) {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        float h = size * 0.5f;

        auto addFace = [&](const glm::vec3& normal,
                           const glm::vec3& up,
                           const glm::vec3& right) {
            uint32_t base = static_cast<uint32_t>(vertices.size());
            glm::vec3 tangent = glm::normalize(right);

            std::array<glm::vec3, 4> corners = {
                -right * h - up * h,
                 right * h - up * h,
                 right * h + up * h,
                -right * h + up * h
            };

            std::array<glm::vec2, 4> uvs = {
                glm::vec2(0.0f, 0.0f),
                glm::vec2(1.0f, 0.0f),
                glm::vec2(1.0f, 1.0f),
                glm::vec2(0.0f, 1.0f)
            };

            for(int i = 0; i < 4; i++) {
                Vertex v;
                v.position = corners[i] + normal * h;
                v.normal = normal;
                v.texCoord = uvs[i];
                v.tangent = glm::vec4(tangent, 1.0f);
                vertices.push_back(v);
            }

            indices.insert(indices.end(), {
                base, base + 1, base + 2,
                base, base + 2, base + 3
            });
        };

        addFace(glm::vec3(0, 0, 1), glm::vec3(0, 1, 0), glm::vec3(1, 0, 0));
        addFace(glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), glm::vec3(-1, 0, 0));
        addFace(glm::vec3(1, 0, 0), glm::vec3(0, 1, 0), glm::vec3(0, 0, -1));
        addFace(glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0), glm::vec3(0, 0, 1));
        addFace(glm::vec3(0, 1, 0), glm::vec3(0, 0, -1), glm::vec3(1, 0, 0));
        addFace(glm::vec3(0, -1, 0), glm::vec3(0, 0, 1), glm::vec3(1, 0, 0));

        return {vertices, indices};
    }

    std::pair<std::vector<Vertex>, std::vector<uint32_t>>
        MeshLoader::createPlane(float size) {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        float h = size * 0.5f;

        Vertex v;
        v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);

        v.position = glm::vec3(-h, 0.0f, -h); v.texCoord = glm::vec2(0, 0); vertices.push_back(v);
        v.position = glm::vec3(h, 0.0f, -h); v.texCoord = glm::vec2(1, 0); vertices.push_back(v);
        v.position = glm::vec3(h, 0.0f, h); v.texCoord = glm::vec2(1, 1); vertices.push_back(v);
        v.position = glm::vec3(-h, 0.0f, h); v.texCoord = glm::vec2(0, 1); vertices.push_back(v);

        indices = {0, 2, 1, 0, 3, 2};
        return {vertices, indices};
    }

    std::pair<std::vector<Vertex>, std::vector<uint32_t>>
        MeshLoader::createSphere(float radius, uint32_t segments) {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;

        if(!std::isfinite(radius) || radius <= 0 || segments < 3 || segments > 1024)
            throw std::invalid_argument("Invalid sphere dimensions");
        const uint32_t latSegs = segments;
        const uint32_t lonSegs = segments;

        for(uint32_t lat = 0; lat <= latSegs; lat++) {
            float theta = static_cast<float>(lat) / latSegs * static_cast<float>(M_PI);
            float sinTheta = std::sin(theta);
            float cosTheta = std::cos(theta);

            for(uint32_t lon = 0; lon <= lonSegs; lon++) {
                float phi = static_cast<float>(lon) / lonSegs * 2.0f * static_cast<float>(M_PI);

                Vertex v;
                v.position = glm::vec3(
                    radius * sinTheta * std::cos(phi),
                    radius * cosTheta,
                    radius * sinTheta * std::sin(phi));
                v.normal = glm::normalize(v.position);
                v.texCoord = glm::vec2(
                    static_cast<float>(lon) / lonSegs,
                    1.0f - static_cast<float>(lat) / latSegs);

                glm::vec3 tangent = glm::vec3(-std::sin(phi), 0, std::cos(phi));
                v.tangent = glm::vec4(tangent, -1.0f);
                vertices.push_back(v);
            }
        }

        for(uint32_t lat = 0; lat < latSegs; lat++) {
            for(uint32_t lon = 0; lon < lonSegs; lon++) {
                uint32_t first = (lat * (lonSegs + 1)) + lon;
                uint32_t second = first + lonSegs + 1;

                if(lat != 0) indices.insert(indices.end(), {first, first + 1, second});
                if(lat + 1 != latSegs) indices.insert(indices.end(), {second, first + 1, second + 1});
            }
        }

        return {vertices, indices};
    }

    void MeshLoader::uploadBuffers(VulkanContext& ctx,
                                   Buffer& vertexBuffer, Buffer& indexBuffer,
                                   const std::vector<Vertex>& vertices,
                                   const std::vector<uint32_t>& indices) {
        if(vertices.empty() || indices.empty() || indices.size() > UINT32_MAX || vertices.size() > UINT32_MAX)
            throw std::invalid_argument("Invalid mesh size");

        VkBufferUsageFlags extraUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if(ctx.rayTracingEnabled) {
            extraUsage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        }

        const VkDeviceSize vertexSize = sizeof(Vertex) * vertices.size();
        vertexBuffer.create(ctx.allocator, vertexSize,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage,
                            VMA_MEMORY_USAGE_GPU_ONLY);

        const VkDeviceSize indexSize = sizeof(uint32_t) * indices.size();
        indexBuffer.create(ctx.allocator, indexSize,
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage,
                           VMA_MEMORY_USAGE_GPU_ONLY);

        Buffer staging;
        staging.createHostVisible(ctx.allocator, vertexSize + indexSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto* dst = static_cast<std::byte*>(staging.mappedData);
        std::memcpy(dst, vertices.data(), static_cast<size_t>(vertexSize));
        std::memcpy(dst + vertexSize, indices.data(), static_cast<size_t>(indexSize));
        VK_CHECK(vmaFlushAllocation(ctx.allocator, staging.allocation, 0, staging.size), "Mesh staging flush");

        auto cmd = ctx.beginSingleTimeCommands();
        VkBufferCopy vertexCopy{0, 0, vertexSize}, indexCopy{vertexSize, 0, indexSize};
        vkCmdCopyBuffer(cmd, staging.buffer, vertexBuffer.buffer, 1, &vertexCopy);
        vkCmdCopyBuffer(cmd, staging.buffer, indexBuffer.buffer, 1, &indexCopy);

        VkMemoryBarrier2 ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        ready.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        ready.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ready.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        ready.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
                              VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        if(ctx.rayTracingEnabled) {
            ready.dstStageMask |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            ready.dstAccessMask |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        }
        if(ctx.meshShaderEnabled) {
            ready.dstStageMask |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
        }
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &ready;
        vkCmdPipelineBarrier2(cmd, &dep);

        ctx.endSingleTimeCommands(cmd);
    }

} // namespace vpbr
