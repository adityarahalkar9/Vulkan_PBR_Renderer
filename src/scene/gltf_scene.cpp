#define CGLTF_IMPLEMENTATION
#include "utils/utf8_path.h"
#include <cgltf.h>

#include "scene/gltf_scene.h"
#include "renderer/mesh_loader.h"
#include "renderer/texture_loader.h"
#include "scene/scene.h"
#include "utils/logger.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>

namespace vpbr {
    namespace {
        namespace fs = std::filesystem;
        using Bytes = std::vector<unsigned char>;
        constexpr size_t maxFile = 256 * 1024 * 1024;
        constexpr size_t maxVertices = 4'000'000;
        constexpr size_t maxIndices = 12'000'000;

        void require(bool condition, const std::string& message) {
            if(!condition) throw std::runtime_error("glTF: " + message);
        }

        Bytes readFile(const fs::path& path, size_t limit = maxFile) {
            std::ifstream stream(path, std::ios::binary | std::ios::ate);
            const auto size = stream.tellg();
            require(size > 0 && size <= static_cast<std::streamoff>(limit),
                    "missing, empty or oversized file " + path.string());
            Bytes result(static_cast<size_t>(size));
            stream.seekg(0);
            require(bool(stream.read(reinterpret_cast<char*>(result.data()), size)), "short read " + path.string());
            return result;
        }

        Bytes readUri(const fs::path& root, std::string uri) {
            if(uri.starts_with("data:")) {
                auto comma = uri.find(',');
                require(comma != uri.npos && std::string_view(uri).substr(0, comma).ends_with(";base64"),
                        "expected base64 data URI");
                std::string_view encoded(uri.data() + comma + 1, uri.size() - comma - 1);
                require(!encoded.empty() && encoded.size() % 4 == 0, "invalid base64 length");
                size_t padding = encoded.ends_with("==") ? 2 : encoded.ends_with("=") ? 1 : 0;
                require(encoded.substr(0, encoded.size() - padding).find_first_not_of(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") == encoded.npos, "invalid base64");
                size_t bytes = encoded.size() / 4 * 3 - padding;
                require(bytes <= maxFile, "data URI exceeds size limit");
                void* raw{};
                cgltf_options options{};
                require(cgltf_load_buffer_base64(&options, bytes, encoded.data(), &raw) == cgltf_result_success,
                        "base64 decoding failed");
                std::unique_ptr<void, decltype(&std::free)> release(raw, std::free);
                auto* first = static_cast<unsigned char*>(raw);
                return Bytes(first, first + bytes);
            }

            uri.resize(cgltf_decode_uri(uri.data()));
            require(uri.find('\0') == uri.npos && uri.find(':') == uri.npos && uri.find('\\') == uri.npos,
                    "expected a relative file URI");
            const auto file = utf8Path(uri);
            require(!file.empty() && !file.has_root_path(), "expected a relative file URI");
            const auto path = fs::weakly_canonical(root / file);
            auto relative = path.lexically_relative(root);
            require(!relative.empty() && !relative.is_absolute() && *relative.begin() != "..", "URI leaves asset directory");
            return readFile(path);
        }

        bool fits(size_t offset, size_t count, size_t stride, size_t element, size_t available) {
            return count && element && stride >= element && offset <= available &&
                element <= available - offset && (count - 1) <= (available - offset - element) / stride;
        }

        // Check ranges without overflowing before allowing cgltf to dereference buffer memory.
        void checkRanges(const cgltf_data& data) {
            for(size_t i = 0; i < data.buffer_views_count; ++i) {
                const auto& v = data.buffer_views[i];
                require(v.buffer && v.offset <= v.buffer->size && v.size <= v.buffer->size - v.offset,
                        "buffer view exceeds declared buffer size");
            }
            for(size_t i = 0; i < data.accessors_count; ++i) {
                const auto& a = data.accessors[i];
                require(!a.is_sparse, "sparse accessors are unsupported");
                if(!a.buffer_view) continue;
                size_t element = cgltf_calc_size(a.type, a.component_type);
                size_t alignment = cgltf_component_size(a.component_type);
                require(fits(a.offset, a.count, a.stride, element, a.buffer_view->size) && alignment &&
                        (a.buffer_view->offset + a.offset) % alignment == 0 && a.stride % alignment == 0,
                        "invalid accessor range or alignment");
            }
        }

        VkSamplerAddressMode wrap(cgltf_wrap_mode mode) {
            switch(mode) {
                case cgltf_wrap_mode_clamp_to_edge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                case cgltf_wrap_mode_mirrored_repeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
                default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
            }
        }

        Sampling samplerFor(const cgltf_sampler* source) {
            Sampling sampling;
            if(!source) return sampling;
            sampling.u = wrap(source->wrap_s);
            sampling.v = wrap(source->wrap_t);
            sampling.mag = source->mag_filter == cgltf_filter_type_nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
            auto f = source->min_filter;
            sampling.min = (f == cgltf_filter_type_nearest || f == cgltf_filter_type_nearest_mipmap_nearest ||
                            f == cgltf_filter_type_nearest_mipmap_linear) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
            sampling.mipmaps = f != cgltf_filter_type_nearest && f != cgltf_filter_type_linear;
            sampling.mip = (f == cgltf_filter_type_nearest_mipmap_nearest || f == cgltf_filter_type_linear_mipmap_nearest)
                ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
            return sampling;
        }

        struct PendingTexture {
            Bytes ownedBytes;
            std::span<const unsigned char> viewBytes;
            VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
            Sampling sampling{};
        };

        struct Import {
            Scene& scene;
            VulkanContext& ctx;
            const cgltf_data& data;
            fs::path directory;
            std::map<std::pair<size_t, VkFormat>, int> textures;
            std::vector<PendingTexture> pendingTextures;
            std::map<const cgltf_material*, int> materials;
            std::map<const cgltf_primitive*, size_t> primitiveAssets;
            std::vector<Vertex> allVertices;
            std::vector<uint32_t> allIndices;
            size_t verticesLeft = maxVertices;
            size_t indicesLeft = maxIndices;

            int texture(const cgltf_texture_view& view, VkFormat format) {
                if(!view.texture) return -1;
                require(view.texcoord == 0 && !view.has_transform, "only untransformed TEXCOORD_0 is supported");
                const auto key = std::pair{cgltf_texture_index(&data, view.texture), format};
                if(auto found = textures.find(key); found != textures.end()) return found->second;
                const auto* image = view.texture->image;
                require(image, "missing PNG/JPEG texture source");

                PendingTexture pending{};
                pending.format = format;
                pending.sampling = samplerFor(view.texture->sampler);
                if(image->buffer_view) {
                    pending.viewBytes = {cgltf_buffer_view_data(image->buffer_view), image->buffer_view->size};
                }
                else {
                    require(image->uri, "missing image URI");
                    pending.ownedBytes = readUri(directory, image->uri);
                    pending.viewBytes = pending.ownedBytes;
                }

                int id = static_cast<int>(pendingTextures.size());
                pendingTextures.push_back(std::move(pending));
                if(!pendingTextures.back().ownedBytes.empty()) {
                    pendingTextures.back().viewBytes = pendingTextures.back().ownedBytes;
                }
                textures.emplace(key, id);
                return id;
            }

            int material(const cgltf_material* source) {
                if(auto found = materials.find(source); found != materials.end()) return found->second;
                const int index = static_cast<int>(scene.materials.size());
                auto& m = scene.materials.emplace_back();
                if(source) {
                    m.name = source->name ? source->name : "Material";
                    const auto& pbr = source->pbr_metallic_roughness;
                    if(source->has_pbr_metallic_roughness) {
                        m.params.baseColorFactor = glm::make_vec4(pbr.base_color_factor);
                        m.params.metallicFactor = pbr.metallic_factor;
                        m.params.roughnessFactor = pbr.roughness_factor;
                    }
                    m.params.emissiveFactor = glm::vec4(glm::make_vec3(source->emissive_factor), 0);
                    if(source->alpha_mode == cgltf_alpha_mode_mask) {
                        m.alphaMode = AlphaMode::Mask;
                        m.params.alphaCutoff = source->alpha_cutoff;
                    }
                    else if(source->alpha_mode == cgltf_alpha_mode_blend) {
                        m.alphaMode = AlphaMode::Blend;
                        m.params.alphaCutoff = -1.0f;
                    }
                    else {
                        m.alphaMode = AlphaMode::Opaque;
                        m.params.alphaCutoff = -1.0f;
                    }
                    m.params.doubleSided = source->double_sided;
                    m.params.normalScale = source->normal_texture.scale;
                    m.params.occlusionStrength = source->occlusion_texture.scale;
                    m.textureIds = {texture(pbr.base_color_texture, VK_FORMAT_R8G8B8A8_SRGB),
                                    texture(pbr.metallic_roughness_texture, VK_FORMAT_R8G8B8A8_UNORM),
                                    texture(source->normal_texture, VK_FORMAT_R8G8B8A8_UNORM),
                                    texture(source->occlusion_texture, VK_FORMAT_R8G8B8A8_UNORM),
                                    texture(source->emissive_texture, VK_FORMAT_R8G8B8A8_SRGB)};
                }
                materials.emplace(source, index);
                return index;
            }

            size_t buildPrimitiveAsset(const cgltf_primitive& prim, int matId) {
                if(auto found = primitiveAssets.find(&prim); found != primitiveAssets.end()) {
                    return found->second;
                }

                require(prim.type == cgltf_primitive_type_triangles && !prim.targets_count &&
                        !prim.has_draco_mesh_compression, "expected an uncompressed static triangle primitive");
                auto attr = [&](cgltf_attribute_type type) { return cgltf_find_accessor(&prim, type, 0); };
                const auto* positions = attr(cgltf_attribute_type_position);
                const auto* normals = attr(cgltf_attribute_type_normal);
                const auto* tangents = attr(cgltf_attribute_type_tangent);
                const auto* uv = attr(cgltf_attribute_type_texcoord);
                const auto* colors = attr(cgltf_attribute_type_color);
                require(positions && positions->type == cgltf_type_vec3, "missing VEC3 positions");
                require((!normals || normals->type == cgltf_type_vec3) && (!tangents || tangents->type == cgltf_type_vec4) &&
                        (!uv || uv->type == cgltf_type_vec2) && (!colors || colors->type == cgltf_type_vec3 ||
                                                                 colors->type == cgltf_type_vec4), "unexpected vertex attribute shape");

                if(!uv) {
                    const auto& slots = scene.materials[matId].textureIds;
                    require(std::all_of(slots.begin(), slots.end(), [](int slot) { return slot < 0; }), "missing TEXCOORD_0");
                }

                const size_t count = positions->count;
                const size_t elements = prim.indices ? prim.indices->count : count;
                const size_t expanded = normals ? count : std::max(count, elements);
                require(elements && elements % 3 == 0 && elements <= indicesLeft && expanded <= verticesLeft,
                        "invalid triangle count or scene exceeds geometry budget");
                indicesLeft -= elements;
                verticesLeft -= expanded;

                std::vector<Vertex> vertices(count);
                auto read = [](const cgltf_accessor* a, size_t i, float* out, size_t size) {
                    require(cgltf_accessor_read_float(a, i, out, size), "invalid vertex attribute");
                    require(std::all_of(out, out + size, [](float x) { return std::isfinite(x); }), "non-finite attribute");
                };
                for(size_t i = 0; i < count; ++i) {
                    auto& v = vertices[i];
                    read(positions, i, &v.position.x, 3);
                    v.normal = {0, 1, 0};
                    v.tangent = glm::vec4(0);
                    v.texCoord = glm::vec2(0);
                    if(normals) {
                        read(normals, i, &v.normal.x, 3);
                        require(glm::dot(v.normal, v.normal) > 0, "zero vertex normal");
                        v.normal = glm::normalize(v.normal);
                    }
                    if(tangents) read(tangents, i, &v.tangent.x, 4);
                    if(uv) read(uv, i, &v.texCoord.x, 2);
                    if(colors) read(colors, i, &v.color.x, colors->type == cgltf_type_vec4 ? 4 : 3);
                }

                std::vector<uint32_t> indices(elements);
                if(prim.indices) {
                    require(cgltf_accessor_unpack_indices(prim.indices, indices.data(), sizeof(uint32_t), elements) == elements,
                            "invalid index accessor");
                }
                else std::iota(indices.begin(), indices.end(), 0u);

                std::vector<Vertex> flat;
                if(!normals) flat.reserve(elements);
                for(size_t i = 0; i < elements; i += 3) {
                    for(size_t j = 0; j < 3; ++j) require(indices[i + j] < count, "index exceeds vertex count");
                    if(!normals) {
                        auto a = vertices[indices[i]], b = vertices[indices[i + 1]], c = vertices[indices[i + 2]];
                        auto n = glm::cross(b.position - a.position, c.position - a.position);
                        a.normal = b.normal = c.normal = glm::dot(n, n) > 0 ? glm::normalize(n) : glm::vec3(0, 1, 0);
                        flat.insert(flat.end(), {a, b, c});
                    }
                }
                if(!normals) {
                    vertices.swap(flat);
                    std::iota(indices.begin(), indices.end(), 0u);
                }

                MeshAsset asset{};
                asset.vertexOffset = static_cast<int32_t>(allVertices.size());
                asset.vertexCount = static_cast<uint32_t>(vertices.size());
                asset.firstIndex = static_cast<uint32_t>(allIndices.size());
                asset.indexCount = static_cast<uint32_t>(indices.size());
                for(const auto& v : vertices) asset.bounds.include(v.position);

                allVertices.insert(allVertices.end(), vertices.begin(), vertices.end());
                allIndices.insert(allIndices.end(), indices.begin(), indices.end());

                const size_t assetId = scene.meshAssets.size();
                scene.meshAssets.push_back(asset);
                primitiveAssets.emplace(&prim, assetId);
                return assetId;
            }

            void primitive(const cgltf_primitive& prim, const glm::mat4& world, const char* name) {
                const float det = glm::determinant(glm::mat3(world));
                require(std::isfinite(det) && det != 0.0f, "singular node transform");
                const int matId = material(prim.material);
                const size_t assetId = buildPrimitiveAsset(prim, matId);

                MeshInstance inst{};
                inst.assetIndex = assetId;
                inst.materialIndex = matId;
                inst.model = world;
                inst.name = name ? name : "Mesh";
                scene.meshes.push_back(std::move(inst));
            }
        };
    }

    void loadGltf(Scene& scene, VulkanContext& ctx, const std::filesystem::path& path) {
        auto bytes = readFile(path);
        auto root = fs::canonical(path).parent_path();
        cgltf_options options{};
        cgltf_data* raw{};
        require(cgltf_parse(&options, bytes.data(), bytes.size(), &raw) == cgltf_result_success, "cannot parse asset");
        std::unique_ptr<cgltf_data, decltype(&cgltf_free)> owner(raw, cgltf_free);
        auto& data = *raw;
        if(data.extensions_required_count)
            throw std::runtime_error(std::string("Unsupported required glTF extension: ") + data.extensions_required[0]);

        std::vector<Bytes> buffers(data.buffers_count);
        size_t budget = maxFile;
        for(size_t i = 0; i < data.buffers_count; ++i) {
            auto& buffer = data.buffers[i];
            require(buffer.size <= budget, "buffer budget exceeded");
            budget -= buffer.size;
            if(buffer.uri) {
                buffers[i] = readUri(root, buffer.uri);
                require(buffers[i].size() == buffer.size, "external buffer length mismatch");
                buffer.data = buffers[i].data();
            }
            else {
                require(i == 0 && data.bin && buffer.size <= data.bin_size, "invalid GLB buffer");
                buffer.data = const_cast<void*>(data.bin);
            }
        }
        checkRanges(data);
        require(cgltf_validate(raw) == cgltf_result_success, "asset validation failed");

        Import loader{scene, ctx, data, root, {}, {}, {}, {}, {}, {}};
        std::vector<const cgltf_node*> nodes;
        const cgltf_scene* selected = data.scene ? data.scene : (data.scenes_count ? &data.scenes[0] : nullptr);
        if(selected) {
            for(size_t i = selected->nodes_count; i > 0; --i) nodes.push_back(selected->nodes[i - 1]);
        }
        else {
            for(size_t i = data.nodes_count; i > 0; --i) if(!data.nodes[i - 1].parent) nodes.push_back(&data.nodes[i - 1]);
        }

        while(!nodes.empty()) {
            const auto* node = nodes.back();
            nodes.pop_back();
            require(!node->skin && !node->has_mesh_gpu_instancing, "skinning and GPU instancing are unsupported");
            for(size_t i = node->children_count; i > 0; --i) nodes.push_back(node->children[i - 1]);
            if(!node->mesh) continue;
            glm::mat4 world;
            cgltf_node_transform_world(node, glm::value_ptr(world));
            for(size_t i = 0; i < node->mesh->primitives_count; ++i)
                loader.primitive(node->mesh->primitives[i], world, node->name ? node->name : node->mesh->name);
        }
        require(!scene.meshes.empty(), "selected scene contains no triangles");

        // Compute world bounds across all instances and normalize to studio lighting scale.
        Bounds bounds;
        for(const auto& inst : scene.meshes) {
            const auto& b = scene.meshAssets[inst.assetIndex].bounds;
            for(unsigned i = 0; i < 8; ++i) {
                const glm::vec3 corner(
                    i & 1 ? b.high.x : b.low.x,
                    i & 2 ? b.high.y : b.low.y,
                    i & 4 ? b.high.z : b.low.z);
                const glm::vec3 w = glm::vec3(inst.model * glm::vec4(corner, 1.0f));
                require(std::isfinite(w.x) && std::isfinite(w.y) && std::isfinite(w.z), "non-finite transformed position");
                bounds.include(w);
            }
        }
        auto size = bounds.high - bounds.low;
        float span = std::max({size.x, size.y, size.z});
        require(std::isfinite(span) && span > 0, "empty or invalid scene bounds");
        auto center = bounds.low + size * 0.5f;
        const float s = 3.0f / span;
        const glm::mat4 normalize = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 1.5f, 0.0f) - center * s) *
            glm::scale(glm::mat4(1.0f), glm::vec3(s));

        for(auto& inst : scene.meshes) {
            inst.setModel(normalize * inst.model);
        }

        // Parallel PNG/JPEG decoding followed by a single batched GPU texture upload.
        if(!loader.pendingTextures.empty()) {
            const uint32_t maxDim = ctx.deviceProperties.limits.maxImageDimension2D;
            std::vector<std::future<DecodedTexture>> tasks;
            tasks.reserve(loader.pendingTextures.size());
            for(const auto& p : loader.pendingTextures) {
                tasks.push_back(std::async(std::launch::async, [&, maxDim]() {
                    return TextureLoader::decodeEncoded(p.viewBytes, maxDim, p.format, p.sampling);
                }));
            }
            std::vector<DecodedTexture> decoded;
            decoded.reserve(tasks.size());
            for(auto& f : tasks) decoded.push_back(f.get());
            TextureLoader::uploadBatch(ctx, decoded, scene.textures);
        }

        // Upload all deduplicated scene geometry in one staging transfer.
        scene.uploadGeometry(ctx, loader.allVertices, loader.allIndices);
        scene.camera.orbitTarget = glm::vec3(0.0f, 1.5f, 0.0f);
        scene.addStudioLights();
        LOG_INFO("Loaded %zu instances (%zu unique primitives), %zu materials, %zu textures",
                 scene.meshes.size(), scene.meshAssets.size(), scene.materials.size(), scene.textures.size());
    }
}
