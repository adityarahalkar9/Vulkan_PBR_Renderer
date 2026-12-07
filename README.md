# Vulkan PBR Renderer

A C++20 and SDL3 desktop viewer for static glTF 2.0 scenes. The default scene uses procedural geometry and studio lighting and runs without asset downloads.

## Windows build

Install a C++ compiler with the Windows SDK, CMake 3.25 or newer, Git, vcpkg and the Vulkan SDK. Use a developer PowerShell with a 64-bit toolchain. The Vulkan SDK supplies the headers, loader import library and GLSL compiler. Set `VCPKG_ROOT` to your vcpkg checkout.

```powershell
.\build_and_run.ps1
```

The script configures into `out/native/Release`, builds, runs the CPU and CLI tests and launches the viewer. To inspect your own model and adjust lighting:

```powershell
.\build_and_run.ps1 -RendererArgs @("--model", "C:\Assets\Helmet.glb", "--environment", "C:\Assets\Studio.hdr", "--exposure", "-0.5")
```

For a Ninja build using the x64 toolchain active in your shell:

```powershell
cmake -S . -B out/release -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build out/release
ctest --test-dir out/release --output-on-failure
.\out\release\bin\Release\VulkanPBR.exe --help
```

Without an installed Vulkan SDK, vcpkg can build the shader compiler and Vulkan loader. Add `-DVCPKG_MANIFEST_FEATURES=build-tools` at configure time. Running the viewer requires a Vulkan 1.3 driver with presentation support. Install the Khronos validation layer separately to use `--require-validation`.

## Linux build

Provide SDL3, GLM, Vulkan development headers and loader, Vulkan Memory Allocator 3.2 or newer, stb, cgltf 1.15, and glslang. CMake accepts installed packages or the vcpkg manifest toolchain. For stand-alone headers, set `CGLTF_INCLUDE_DIR` and `STB_INCLUDE_DIR` to the directories containing the headers.

```sh
cmake -S . -B out/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/release
ctest --test-dir out/release --output-on-failure
./out/release/bin/Release/VulkanPBR
```

Shaders compile into the executable's adjacent `shaders/` directory, including after shader-only changes. Launch from any working directory. Model, panorama and capture paths are relative to the invoking directory. External resources in a glTF file resolve relative to that asset's directory.

## Viewer controls

| Input | Action |
|---|---|
| W, A, S, D | Move the camera |
| Space / Left Shift | Move along camera up / down |
| Left mouse drag | Look around |
| F1 | Cycle lit, albedo, world-space normal, metallic, roughness, occlusion and shadow visibility |
| F2 | Toggle directional shadows |
| [ and ] | Adjust exposure by half a stop |
| Close window | Quit |

The window title shows the active view, exposure in stops, frame rate and visible mesh count. On a graphics queue with timestamp support it also shows the last completed GPU time. The shutdown log reports the shadow and main pass intervals in milliseconds. These measurements exclude screenshot readback and presentation.

## Rendering and asset support

- Cook–Torrance metallic–roughness shading, four light slots, directional shadow mapping with 3×3 PCF, and separate sRGB color and linear data textures.
- Diffuse irradiance, GGX-prefiltered reflections and a split-sum BRDF lookup. The viewer filters a built-in studio environment or a 2:1 Radiance HDR panorama at startup. The reflection map is 128×64 with six roughness levels. Exposure is applied before Reinhard tone mapping.
- Static triangle primitives, indexed or non-indexed, node hierarchies, mirrored transforms, vertex colors, UV0, authored normals/tangents and generated flat normals when needed. Imported geometry is centered and uniformly scaled to fit the studio lighting. The default glTF scene is selected, with the first scene as fallback.
- Opaque and alpha-mask materials, double-sided shading, five material texture slots, PNG/JPEG decoding, sampler wrapping/filtering and shared GPU textures. Images may be external files, data URIs or GLB buffer views. Mip generation uses linear blits on supporting formats. Masked geometry also casts cutout shadows.
- Conservative per-mesh frustum culling for the camera pass. Shadow casters remain available outside the camera frustum. Per-frame camera/light buffers and command buffers, per-image present semaphores, and format-aware swapchain rebuilding handle resizes.
- SDR output and PPM capture. Capture uses the actual swapchain image and requires transfer-source support on the surface. The file contains the displayed RGB values.

The importer handles static poses. It rejects skinning, morph targets, sparse accessors, required extensions, alpha blending, and texture inputs that require another UV set or a UV transform. Animation tracks and optional material extensions are ignored. Local assets are limited to four million vertices and twelve million indices per scene, 256 MiB of declared geometry buffers, and texture dimensions up to the lower of 8192 and the device limit.

## Reproducible captures

```powershell
.\out\release\bin\Release\VulkanPBR.exe --model Helmet.glb --size 1280 720 --frames 60 --view roughness --capture roughness.ppm
```

`--capture` alone renders one frame and exits. With `--frames N` it writes the final frame. `--resize-at F W H` changes the logical window size after frame F. Use `--present fifo` for vsync, or request `mailbox` (default) or `immediate`; unsupported modes fall back to FIFO. Choose a power-of-two `--shadow-size` from 256 to 4096. `--env-intensity 0` isolates direct lighting. See `--help` for all switches.

## Verification

Set `VPBR_RENDER_TESTS=ON` at configure time to add the Python integration suite to CTest. It creates its own assets, exercises the real SDL/Vulkan presentation path, checks captured pixels and fails on Vulkan validation errors. It requires Python 3, the Khronos validation layer and an SDR surface that supports readback. On Linux with Mesa lavapipe and headless surface support:

```sh
cmake -S . -B out/release -DVPBR_RENDER_TESTS=ON
cmake --build out/release
SDL_VIDEO_DRIVER=offscreen ctest --test-dir out/release --output-on-failure
```

The integration test covers resizing with frames in flight, exposure, shadow differences, HDR lighting, mirrored masked geometry, embedded and external textures, equivalent glTF/GLB output, malformed input and asset-directory boundaries. CI builds the project with MSVC and runs the rendering suite on Linux software Vulkan.

## References and license

The asset reader uses [cgltf](https://github.com/jkuhlmann/cgltf). Rendering references include the [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html), the [Khronos glTF Sample Renderer](https://github.com/KhronosGroup/glTF-Sample-Renderer), the [Khronos IBL Sampler](https://github.com/KhronosGroup/glTF-IBL-Sampler) and the [Vulkan Guide on swapchain semaphore reuse](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html).

The renderer is licensed under GPL-3.0. See [LICENSE.txt](LICENSE.txt). Third-party libraries retain their respective licenses.
