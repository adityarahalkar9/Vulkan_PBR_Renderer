#include "renderer/render_graph.h"
#include "core/options.h"
#include "scene/visibility.h"
#include <glm/gtc/matrix_transform.hpp>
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

        // RenderGraph compilation and barrier synthesis tests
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
            for (const auto& b : finalBarriers) {
                if (b.image == swapImg && b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                    hasSwapPresent = true;
                }
            }
            check(hasSwapPresent, "Swapchain final transition to PRESENT_SRC_KHR");
        }
    }
    catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
