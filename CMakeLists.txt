cmake_minimum_required(VERSION 3.25)
project(VulkanPBR VERSION 1.4.0 LANGUAGES CXX)

find_package(Vulkan 1.4 REQUIRED)
find_package(SDL3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(VulkanMemoryAllocator 3.2 CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_path(STB_INCLUDE_DIR stb_image.h PATH_SUFFIXES stb REQUIRED)
find_path(CGLTF_INCLUDE_DIR cgltf.h PATH_SUFFIXES cgltf REQUIRED)
find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
          "${VCPKG_INSTALLED_DIR}/${VCPKG_HOST_TRIPLET}/tools/glslang" REQUIRED)

add_executable(VulkanPBR
    src/main.cpp
    src/core/timer.cpp
    src/core/options.cpp
    src/memory/buffer.cpp
    src/memory/image.cpp
    src/renderer/bindless.cpp
    src/renderer/capture.cpp
    src/renderer/clustered_lighting.cpp
    src/renderer/csm.cpp
    src/renderer/debug_ui.cpp
    src/renderer/environment.cpp
    src/renderer/gpu_scene.cpp
    src/renderer/gpu_timer.cpp
    src/renderer/hiz.cpp
    src/renderer/mesh_loader.cpp
    src/renderer/meshlet.cpp
    src/renderer/post_process.cpp
    src/renderer/ray_tracing.cpp
    src/renderer/render_graph.cpp
    src/renderer/renderer.cpp
    src/renderer/swapchain.cpp
    src/renderer/texture_loader.cpp
    src/renderer/vulkancontext.cpp
    src/scene/gltf_scene.cpp
    src/scene/scene.cpp)
target_compile_features(VulkanPBR PRIVATE cxx_std_20)
set_target_properties(VulkanPBR PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(VulkanPBR PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE NOMINMAX)
target_compile_options(VulkanPBR PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>)
target_include_directories(VulkanPBR PRIVATE src)
target_include_directories(VulkanPBR SYSTEM PRIVATE "${STB_INCLUDE_DIR}" "${CGLTF_INCLUDE_DIR}")
target_link_libraries(VulkanPBR PRIVATE Vulkan::Vulkan SDL3::SDL3 glm::glm GPUOpen::VulkanMemoryAllocator imgui::imgui)

# Keep each configuration self-contained and make shader-only edits rebuild the runtime files.
set(runtime_dir "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
set_target_properties(VulkanPBR PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${runtime_dir}")
foreach(shader IN ITEMS
    pbr.vert pbr.frag
    gbuffer.vert gbuffer.frag
    gbuffer.task gbuffer.mesh gbuffer_mesh.frag
    deferred_lighting.vert deferred_lighting.frag
    shadow.vert shadow.frag
    skybox.vert skybox.frag
    post.vert post.frag
    hiz_reduce.comp cull_instances.comp
    cluster_build.comp cluster_cull.comp
    gtao.comp gtao_blur.comp
    taa.comp
    bloom_downsample.comp bloom_upsample.comp
    auto_exposure_hist.comp auto_exposure_adapt.comp
    rt_effects.comp
    ibl_equirect_to_cube.comp ibl_irradiance.comp ibl_prefilter.comp ibl_brdf.comp)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}")
    set(output "${runtime_dir}/shaders/${shader}.spv")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${runtime_dir}/shaders"
        COMMAND "${GLSLANG_VALIDATOR}" --target-env vulkan1.4 -V "${source}" -o "${output}"
        DEPENDS "${source}" VERBATIM)
    list(APPEND shaders "${output}")
endforeach()

add_custom_target(compile_shaders DEPENDS ${shaders})
add_dependencies(VulkanPBR compile_shaders)

include(CTest)
if(BUILD_TESTING)
    add_executable(renderer_tests tests/renderer_tests.cpp src/core/options.cpp src/renderer/render_graph.cpp src/renderer/gpu_timer.cpp)
    target_compile_features(renderer_tests PRIVATE cxx_std_20)
    target_compile_definitions(renderer_tests PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE NOMINMAX)
    target_include_directories(renderer_tests PRIVATE src)
    target_link_libraries(renderer_tests PRIVATE glm::glm Vulkan::Vulkan GPUOpen::VulkanMemoryAllocator SDL3::SDL3)
    add_test(NAME renderer_core COMMAND renderer_tests)
    add_test(NAME renderer_help COMMAND VulkanPBR --help)
    option(VPBR_RENDER_TESTS "Run Vulkan rendering tests (display or SDL offscreen driver required)" OFF)
    if(VPBR_RENDER_TESTS)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME renderer_integration COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/render_scenes.py" "$<TARGET_FILE:VulkanPBR>")
        set_tests_properties(renderer_integration PROPERTIES TIMEOUT 180)
    endif()
endif()
