#include "renderer/environment.h"
#include "memory/buffer.h"
#include <stb_image.h>
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace vpbr {
    namespace {
        constexpr float pi = std::numbers::pi_v<float>;
        constexpr unsigned samples = 128;
        using Color = glm::vec3;

        Color direction(float u, float v) {
            const float phi = (u - .5f) * 2 * pi, theta = v * pi;
            return {std::cos(phi) * std::sin(theta), std::cos(theta), std::sin(phi) * std::sin(theta)};
        }

        struct Panorama {
            int width = 256, height = 128;
            std::vector<Color> pixels;

            explicit Panorama(const std::filesystem::path& path) {
                if(!path.empty()) {
                    std::ifstream stream(path, std::ios::binary | std::ios::ate);
                    const auto size = stream.tellg();
                    if(size <= 0 || size > 128 * 1024 * 1024) throw std::runtime_error("Missing or oversized HDR panorama");
                    std::vector<stbi_uc> bytes(static_cast<size_t>(size));
                    stream.seekg(0);
                    if(!stream.read(reinterpret_cast<char*>(bytes.data()), size)) throw std::runtime_error("Short HDR read");
                    const int n = static_cast<int>(bytes.size());
                    int channels{};
                    if(!stbi_is_hdr_from_memory(bytes.data(), n) || !stbi_info_from_memory(bytes.data(), n, &width, &height, &channels)
                       || width < 2 || height < 1 || width > 8192 || height > 4096 || width != 2 * height)
                        throw std::runtime_error("Expected a 2:1 Radiance HDR panorama, up to 8192 x 4096");
                    std::unique_ptr<float, decltype(&stbi_image_free)> decoded(
                        stbi_loadf_from_memory(bytes.data(), n, &width, &height, &channels, 3), stbi_image_free);
                    if(!decoded) throw std::runtime_error("HDR panorama decode failed");
                    pixels.resize(size_t(width) * height);
                    for(size_t i = 0; i < pixels.size(); ++i)
                        pixels[i] = glm::clamp(Color(decoded.get()[3 * i], decoded.get()[3 * i + 1], decoded.get()[3 * i + 2]),
                                               Color(0), Color(65504));
                    return;
                }
                pixels.reserve(width * height);
                const auto key = glm::normalize(Color(-1, 1, 1));
                const auto rim = glm::normalize(Color(1, .3f, -.7f));
                for(int y = 0; y < height; ++y) for(int x = 0; x < width; ++x) {
                    auto d = direction((x + .5f) / width, (y + .5f) / height);
                    auto base = glm::mix(Color(.10f, .09f, .08f), Color(.36f, .44f, .58f), d.y * .5f + .5f);
                    pixels.push_back(base + Color(6, 5.4f, 4.7f) * std::pow(std::max(0.f, glm::dot(d, key)), 32.f)
                                     + Color(2, 2.6f, 4) * std::pow(std::max(0.f, glm::dot(d, rim)), 64.f));
                }
            }

            Color sample(Color d) const {
                float x = (std::atan2(d.z, d.x) / (2 * pi) + .5f) * width - .5f;
                float y = std::acos(std::clamp(d.y, -1.f, 1.f)) / pi * height - .5f;
                int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
                auto at = [&](int u, int v) { return pixels[std::clamp(v, 0, height - 1) * width + (u + width) % width]; };
                return glm::mix(glm::mix(at(ix, iy), at(ix + 1, iy), x - ix),
                                glm::mix(at(ix, iy + 1), at(ix + 1, iy + 1), x - ix), y - iy);
            }
        };

        glm::mat3 basis(Color n) {
            Color t = glm::normalize(glm::cross(std::abs(n.y) < .99f ? Color(0, 1, 0) : Color(1, 0, 0), n));
            return {t, glm::cross(n,t), n};
        }

        // Stratify azimuth and use a base-two radical inverse for the elevation sample.
        std::array<Color, samples> directions(float roughness, bool diffuse) {
            std::array<Color, samples> result;
            for(unsigned i = 0; i < samples; ++i) {
                float v = 0, digit = .5f;
                for(unsigned bits = i; bits; bits >>= 1, digit *= .5f) v += float(bits & 1) * digit;
                float a = roughness * roughness;
                float z = diffuse ? std::sqrt(1 - v) : std::sqrt((1 - v) / (1 + (a * a - 1) * v));
                float r = std::sqrt(std::max(0.f, 1 - z * z)), phi = 2 * pi * (i + .5f) / samples;
                result[i] = {r * std::cos(phi),r * std::sin(phi),z};
            }
            return result;
        }

        struct Levels {
            int width, height;
            std::vector<uint16_t> half;
            std::vector<VkBufferImageCopy> copies;

            template<class F> void append(F evaluate) {
                const auto level = static_cast<uint32_t>(copies.size());
                int w = std::max(1, width >> level), h = std::max(1, height >> level);
                VkBufferImageCopy copy{};
                copy.bufferOffset = half.size() * sizeof(uint16_t);
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                copy.imageExtent = {uint32_t(w), uint32_t(h), 1};
                copies.push_back(copy);
                for(int y = 0; y < h; ++y) for(int x = 0; x < w; ++x) {
                    Color c = glm::clamp(evaluate((x + .5f) / w, (y + .5f) / h), Color(0), Color(65504));
                    for(float component : {c.r, c.g, c.b, 1.f}) half.push_back(glm::packHalf1x16(component));
                }
            }

            void upload(VulkanContext& ctx, Image& image, bool panorama) const {
                constexpr auto format = VK_FORMAT_R16G16B16A16_SFLOAT;
                const auto mips = static_cast<uint32_t>(copies.size());
                Buffer staging;
                staging.create(ctx.allocator, half.size() * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY);
                staging.upload(ctx.allocator, half.data(), staging.size);
                image.create(ctx.allocator, width, height, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, mips);
                image.createView(ctx.device, format, VK_IMAGE_ASPECT_COLOR_BIT, mips);
                Sampling sampling;
                sampling.u = panorama ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                sampling.v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                image.createSampler(ctx.device, sampling);
                auto cmd = ctx.beginSingleTimeCommands();
                Image::transitionLayout(cmd, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mips);
                vkCmdCopyBufferToImage(cmd, staging.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mips, copies.data());
                Image::transitionLayout(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mips);
                ctx.endSingleTimeCommands(cmd);
            }
        };
    }

    void Environment::create(VulkanContext& ctx, const std::filesystem::path& path, float intensity) {
        const Panorama sky(path);
        const auto cosine = directions(1, true);
        Levels diffuse{32,16,{},{}};
        diffuse.append([&](float u, float v) {
            auto frame = basis(direction(u, v));
            Color sum(0);
            for(auto local : cosine) sum += sky.sample(frame * local);
            return sum * (intensity / samples); // Cosine-weighted integral divided by pi.
                       });
        diffuse.upload(ctx, irradiance, true);

        constexpr unsigned mipCount = 6;
        Levels spec{128,64,{},{}};
        spec.append([&](float u, float v){ return sky.sample(direction(u, v)) * intensity; });
        for(unsigned level = 1; level < mipCount; ++level) {
            const auto ggx = directions(float(level) / (mipCount - 1), false);
            spec.append([&](float u, float v) {
                auto frame = basis(direction(u, v));
                Color sum(0);
                float total = 0;
                for(auto h : ggx) {
                    Color l = 2 * h.z * h - Color(0, 0, 1);
                    if(l.z > 0) { sum += sky.sample(frame * l) * l.z; total += l.z; }
                }
                return sum * (intensity / total);
                        });
        }
        spec.upload(ctx, reflection, true);

        Levels table{64,64,{},{}};
        // Each output row has one roughness and shares its half-vector samples.
        std::array<std::array<Color, samples>, 64> rows;
        for(size_t y = 0; y < rows.size(); ++y) rows[y] = directions((y + .5f) / rows.size(), false);
        table.append([&](float nv, float roughness) {
            Color eye(std::sqrt(1 - nv * nv), 0, nv), integral(0);
            float k = roughness * roughness * .5f;
            auto smith = [k](float x){ return x / (x * (1 - k) + k); };
            for(auto h : rows[static_cast<size_t>(roughness * rows.size())]) {
                float vh = std::max(glm::dot(eye, h), 0.f);
                float nl = 2 * vh * h.z - nv;
                if(nl <= 0) continue;
                float g = smith(nv) * smith(nl) * vh / (h.z * nv);
                float f = std::pow(1 - vh, 5.f);
                integral += Color((1 - f) * g, f * g, 0);
            }
            return integral / float(samples);
                     });
        table.upload(ctx, brdf, false);
    }

    void Environment::destroy(VulkanContext& ctx) {
        irradiance.destroy(ctx.allocator, ctx.device);
        reflection.destroy(ctx.allocator, ctx.device);
        brdf.destroy(ctx.allocator, ctx.device);
    }
}
