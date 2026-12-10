#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include "core/options.h"
#include "core/timer.h"
#include "renderer/renderer.h"
#include "scene/gltf_scene.h"
#include "utils/logger.h"
#include "utils/scope_exit.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
    using namespace vpbr;

    int run(const Options& options) {
        if(!SDL_Init(SDL_INIT_VIDEO)) throw std::runtime_error(SDL_GetError());
        ScopeExit quit([] { SDL_Quit(); });
        SDL_Window* window = SDL_CreateWindow("Vulkan PBR Renderer", options.width, options.height,
                                              SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if(!window) throw std::runtime_error(SDL_GetError());
        ScopeExit close([&] { SDL_DestroyWindow(window); });

        VulkanContext ctx;
        {
            ScopeExit releaseContext([&] { ctx.cleanup(); });
            ctx.init(window, options.validation);
            int width{}, height{};
            if(!SDL_GetWindowSizeInPixels(window, &width, &height) || width <= 0 || height <= 0)
                throw std::runtime_error("Window has no drawable extent");
            Swapchain swapchain;
            swapchain.preferredMode = options.present;
            ScopeExit releaseSwapchain([&] { swapchain.cleanup(ctx); });
            swapchain.create(ctx, width, height);
            Scene scene;
            ScopeExit releaseScene([&] { scene.cleanup(ctx); });
            if(options.model.empty()) scene.loadDefaultScene(ctx);
            else loadGltf(scene, ctx, options.model);
            Renderer renderer;
            ScopeExit releaseRenderer([&] { renderer.cleanup(ctx); });
            renderer.init(ctx, swapchain, scene, options, window);

            Timer timer;
            timer.start();
            uint64_t frames = 0;
            unsigned intervalFrames = 0;
            float interval = 0;
            bool resized = false;
            int drawableWidth = width, drawableHeight = height;
            while(true) {
                bool closeRequested = false;
                SDL_Event event;
                while(SDL_PollEvent(&event)) {
                    if(event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
                        closeRequested = true;
                    renderer.handleInput(event, scene.camera);
                }
                if(closeRequested) {
                    if(options.frames && frames < options.frames)
                        throw std::runtime_error("Window closed before requested frame count");
                    break;
                }
                if(!SDL_GetWindowSizeInPixels(window, &width, &height))
                    throw std::runtime_error(SDL_GetError());
                if((SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) || width <= 0 || height <= 0) {
                    SDL_Delay(50);
                    timer.start();
                    continue;
                }
                if(renderer.needsResize() || width != drawableWidth || height != drawableHeight) {
                    renderer.recreateSwapchain(ctx, swapchain, width, height);
                    drawableWidth = width;
                    drawableHeight = height;
                }
                timer.tick();
                renderer.update(scene, timer.getDeltaTime());
                bool last = options.frames && frames + 1 == options.frames;
                if(!renderer.drawFrame(ctx, swapchain, scene,
                                       last && !options.capture.empty() ? &options.capture : nullptr)) continue;
                ++frames;
                ++intervalFrames;
                interval += timer.getDeltaTime();
                if(interval >= 0.5f) {
                    char title[192];
                    std::snprintf(title, sizeof(title), "Vulkan PBR | %s | EV %+.1f | %.1f fps | %u/%zu meshes",
                                  renderer.viewName(), renderer.exposureEV(), intervalFrames / interval,
                                  renderer.visibleMeshes(), scene.meshes.size());
                    const auto& gpu = renderer.gpuTiming();
                    if(gpu.hasResult) {
                        const auto used = std::char_traits<char>::length(title);
                        std::snprintf(title + used, sizeof(title) - used, " | GPU %.2f ms", gpu.totalMs());
                    }
                    SDL_SetWindowTitle(window, title);
                    intervalFrames = 0;
                    interval = 0;
                }
                if(last) break;
                if(options.resize && !resized && frames == options.resize->frame) {
                    if(!SDL_SetWindowSize(window, options.resize->width, options.resize->height) ||
                       !SDL_SyncWindow(window)) throw std::runtime_error(SDL_GetError());
                    resized = true;
                }
            }
            const auto& gpu = renderer.gpuTiming();
            if(gpu.hasResult) LOG_INFO("Last completed GPU timings: shadow %.3f ms, main %.3f ms, total %.3f ms.",
                                       gpu.shadowMs, gpu.mainMs, gpu.totalMs());
            LOG_INFO("Rendered %llu frames.", static_cast<unsigned long long>(frames));
        }
        return options.validation && ctx.validationErrors.load() ? EXIT_FAILURE : EXIT_SUCCESS;
    }
}

int main(int argc, char* argv[]) {
    try {
        auto options = vpbr::parseOptions(argc, argv);
        if(options.help) { std::fputs(vpbr::usage, stdout); return EXIT_SUCCESS; }
        return run(options);
    }
    catch(const std::exception& e) {
        LOG_ERROR("%s", e.what());
        return EXIT_FAILURE;
    }
}
