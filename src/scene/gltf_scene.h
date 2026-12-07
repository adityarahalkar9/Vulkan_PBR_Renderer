#pragma once

#include <filesystem>

namespace vpbr {
    class Scene;
    class VulkanContext;
    void loadGltf(Scene& scene, VulkanContext& ctx, const std::filesystem::path& path);
}
