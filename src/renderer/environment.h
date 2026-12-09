#pragma once
#include "memory/image.h"
#include "renderer/vulkancontext.h"
#include <filesystem>

namespace vpbr {
    struct Environment {
        Image envCubemap, irradiance, reflection, brdf;
        void create(VulkanContext& ctx, const std::filesystem::path& panorama, float intensity);
        void destroy(VulkanContext& ctx);
    };
}
