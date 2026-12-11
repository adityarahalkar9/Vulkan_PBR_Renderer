#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vector>
#include <string>
#include <atomic>

namespace vpbr {

    class VulkanContext {
    public:
        void init(SDL_Window* window, bool requireValidation = false);
        std::atomic<unsigned> validationErrors{0};
        void cleanup();
        void waitIdle();

        VkInstance       instance = VK_NULL_HANDLE;
        VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
        VkDevice         device = VK_NULL_HANDLE;
        VkSurfaceKHR     surface = VK_NULL_HANDLE;

        uint32_t graphicsQueueFamily = 0;
        uint32_t presentQueueFamily = 0;
        uint32_t transferQueueFamily = 0;

        VkQueue graphicsQueue = VK_NULL_HANDLE;
        VkQueue presentQueue = VK_NULL_HANDLE;
        VkQueue transferQueue = VK_NULL_HANDLE;

        VkCommandPool graphicsCommandPool = VK_NULL_HANDLE;
        VkCommandPool transferCommandPool = VK_NULL_HANDLE;

        VmaAllocator allocator = VK_NULL_HANDLE;

        VkPhysicalDeviceProperties       deviceProperties{};
        VkPhysicalDeviceMemoryProperties memoryProperties{};
        bool depthClampEnabled = false;
        bool hostImageCopyEnabled = false;
        bool bindlessEnabled = false;
        bool indirectCountEnabled = false;
        bool rayTracingEnabled = false;
        bool meshShaderEnabled = false;
        uint32_t asScratchAlignment = 256;
        uint32_t maxBindlessTextures = 4096;
        float maxAnisotropy = 1.0f;

        // Phase 5: Dynamically loaded KHR Acceleration Structure entrypoints
        PFN_vkGetAccelerationStructureBuildSizesKHR vkGetAccelerationStructureBuildSizesKHR = nullptr;
        PFN_vkCreateAccelerationStructureKHR        vkCreateAccelerationStructureKHR = nullptr;
        PFN_vkDestroyAccelerationStructureKHR       vkDestroyAccelerationStructureKHR = nullptr;
        PFN_vkCmdBuildAccelerationStructuresKHR     vkCmdBuildAccelerationStructuresKHR = nullptr;
        PFN_vkGetAccelerationStructureDeviceAddressKHR vkGetAccelerationStructureDeviceAddressKHR = nullptr;

        // Phase 6: Dynamically loaded EXT Mesh Shader entrypoint
        PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT = nullptr;

        VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;

        VkCommandBuffer beginSingleTimeCommands(VkCommandPool pool = VK_NULL_HANDLE);
        void endSingleTimeCommands(VkCommandBuffer cmd,
                                   VkCommandPool pool = VK_NULL_HANDLE,
                                   VkQueue queue = VK_NULL_HANDLE);

    private:
        void createInstance(bool requireValidation);
        void setupDebugMessenger();
        void createSurface(SDL_Window* window);
        void pickPhysicalDevice();
        void createLogicalDevice();
        void createCommandPools();
        void createAllocator();

        bool checkValidationLayerSupport();
        std::vector<const char*> getRequiredExtensions();

        bool enableValidationLayers = true;
        std::vector<const char*> validationLayers = {"VK_LAYER_KHRONOS_validation"};
    };

} // namespace vpbr
