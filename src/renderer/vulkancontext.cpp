#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#include "renderer/vulkancontext.h"
#include "renderer/swapchain.h"
#include "utils/logger.h"
#include "utils/vulkanutils.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>

namespace vpbr {

    namespace {

        VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
            VkDebugUtilsMessageSeverityFlagBitsEXT severity,
            VkDebugUtilsMessageTypeFlagsEXT,
            const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
            void* user)
        {
            if(severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
                if(user) static_cast<VulkanContext*>(user)->validationErrors.fetch_add(1, std::memory_order_relaxed);
                LOG_ERROR("Vulkan: %s", pCallbackData->pMessage);
            }
            else if(severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
                LOG_WARN("Vulkan: %s", pCallbackData->pMessage);
            }
            return VK_FALSE;
        }

        void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& ci) {
            ci = {};
            ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            ci.pfnUserCallback = debugCallback;
        }

    } // namespace

    void VulkanContext::init(SDL_Window* window, bool requireValidation) {
        LOG_INFO("Initializing Vulkan 1.4...");
#ifdef NDEBUG
        enableValidationLayers = requireValidation;
#endif
        if(requireValidation && !checkValidationLayerSupport())
            throw std::runtime_error("VK_LAYER_KHRONOS_validation is required");
        createInstance(requireValidation);
        setupDebugMessenger();
        createSurface(window);
        pickPhysicalDevice();
        createLogicalDevice();
        createAllocator();
        createCommandPools();
        LOG_INFO("Vulkan 1.4 initialized.");
    }

    void VulkanContext::cleanup() {
        waitIdle();

        if(transferCommandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, transferCommandPool, nullptr);
            transferCommandPool = VK_NULL_HANDLE;
        }
        if(graphicsCommandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, graphicsCommandPool, nullptr);
            graphicsCommandPool = VK_NULL_HANDLE;
        }
        if(allocator != VK_NULL_HANDLE) {
            vmaDestroyAllocator(allocator);
            allocator = VK_NULL_HANDLE;
        }
        if(device != VK_NULL_HANDLE) {
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if(surface != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(instance, surface, nullptr);
            surface = VK_NULL_HANDLE;
        }
        if(debugMessenger != VK_NULL_HANDLE) {
            auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
            if(func) func(instance, debugMessenger, nullptr);
            debugMessenger = VK_NULL_HANDLE;
        }
        if(instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        LOG_INFO("Vulkan cleaned up.");
    }

    void VulkanContext::waitIdle() {
        if(device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
        }
    }

    void VulkanContext::createInstance(bool requireValidation) {
        if(enableValidationLayers && !checkValidationLayerSupport()) {
            LOG_WARN("Validation layers not available, disabling.");
            enableValidationLayers = false;
        }

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "VulkanPBR";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 4, 0);
        appInfo.pEngineName = "vpbr";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 4, 0);
        appInfo.apiVersion = VK_API_VERSION_1_4;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &appInfo;

        auto extensions = getRequiredExtensions();
        if(requireValidation) extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        uint32_t extensionCount{};
        VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr), "Instance extensions");
        std::vector<VkExtensionProperties> available(extensionCount);
        VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, available.data()), "Instance extensions");
        for(const auto& ext : available) {
            if(std::strcmp(ext.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
                if(std::none_of(extensions.begin(), extensions.end(), [](const char* name) {
                    return std::strcmp(name, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
                                })) extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
        }
        ci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        ci.ppEnabledExtensionNames = extensions.data();
        VkValidationFeatureEnableEXT sync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
        VkValidationFeaturesEXT validation{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
        validation.enabledValidationFeatureCount = 1;
        validation.pEnabledValidationFeatures = &sync;

        VkDebugUtilsMessengerCreateInfoEXT debugCI{};
        if(enableValidationLayers) {
            ci.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
            ci.ppEnabledLayerNames = validationLayers.data();
            populateDebugMessengerCreateInfo(debugCI);
            debugCI.pUserData = this;
            ci.pNext = &debugCI;
            if(requireValidation) debugCI.pNext = &validation;
        }

        VK_CHECK(vkCreateInstance(&ci, nullptr, &instance), "Failed to create Vulkan 1.4 instance");
        LOG_INFO("Vulkan 1.4 instance created.");
    }

    void VulkanContext::setupDebugMessenger() {
        if(!enableValidationLayers) return;

        VkDebugUtilsMessengerCreateInfoEXT ci{};
        populateDebugMessengerCreateInfo(ci);
        ci.pUserData = this;

        auto func = (PFN_vkCreateDebugUtilsMessengerEXT)
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
        if(func) {
            VK_CHECK(func(instance, &ci, nullptr, &debugMessenger), "Failed to setup debug messenger");
            LOG_INFO("Debug messenger initialized.");
        }
    }

    void VulkanContext::createSurface(SDL_Window* window) {
        if(!SDL_Vulkan_CreateSurface(window, instance, nullptr, &surface)) {
            throw std::runtime_error(std::string("Failed to create surface: ") + SDL_GetError());
        }
        LOG_INFO("Surface created.");
    }

    void VulkanContext::pickPhysicalDevice() {
        uint32_t deviceCount = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr), "");
        if(deviceCount == 0) throw std::runtime_error("No Vulkan GPUs found");

        std::vector<VkPhysicalDevice> devices(deviceCount);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()), "");

        VkPhysicalDevice chosen = VK_NULL_HANDLE;
        int bestScore = -1;

        for(const auto& dev : devices) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(dev, &props);

            if(props.apiVersion < VK_API_VERSION_1_4) continue;

            VkPhysicalDeviceVulkan14Features feat14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
            VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            feat13.pNext = &feat14;
            VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            feat12.pNext = &feat13;
            VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            feat2.pNext = &feat12;
            vkGetPhysicalDeviceFeatures2(dev, &feat2);

            if(!feat12.descriptorIndexing || !feat12.descriptorBindingPartiallyBound ||
               !feat12.descriptorBindingSampledImageUpdateAfterBind || !feat12.runtimeDescriptorArray ||
               !feat12.shaderSampledImageArrayNonUniformIndexing || !feat12.bufferDeviceAddress ||
               !feat12.drawIndirectCount) continue;
            if(!feat13.dynamicRendering || !feat13.synchronization2 || !feat13.shaderDemoteToHelperInvocation || !feat13.maintenance4) continue;
            if(!feat14.pushDescriptor || !feat14.maintenance5 || !feat14.dynamicRenderingLocalRead) continue;

            uint32_t qFamilyCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &qFamilyCount, nullptr);
            std::vector<VkQueueFamilyProperties> qFamilies(qFamilyCount);
            vkGetPhysicalDeviceQueueFamilyProperties(dev, &qFamilyCount, qFamilies.data());

            bool hasGraphicsCompute = false, hasPresent = false;
            for(uint32_t i = 0; i < qFamilyCount; i++) {
                if((qFamilies[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                   (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
                    hasGraphicsCompute = true;
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface, &present);
                if(present) hasPresent = true;
            }
            if(!hasGraphicsCompute || !hasPresent) continue;

            uint32_t extCount = 0;
            vkEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, nullptr);
            std::vector<VkExtensionProperties> exts(extCount);
            vkEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, exts.data());

            bool hasSwapchain = false;
            for(const auto& ext : exts) {
                if(strcmp(ext.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                    hasSwapchain = true;
                    break;
                }
            }
            if(!hasSwapchain) continue;

            uint32_t formatCount{}, modeCount{};
            VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(dev, surface, &formatCount, nullptr), "Surface formats");
            VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(dev, surface, &modeCount, nullptr), "Present modes");
            if(!formatCount || !modeCount) continue;
            std::vector<VkSurfaceFormatKHR> formats(formatCount);
            VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(dev, surface, &formatCount, formats.data()), "Surface formats");
            if(std::none_of(formats.begin(), formats.end(), Swapchain::supportsColorFormat)) continue;

            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(dev, VK_FORMAT_R16G16B16A16_SFLOAT, &fp);
            constexpr auto hdrFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
            if((fp.optimalTilingFeatures & hdrFeatures) != hdrFeatures) continue;

            int score = 10;
            if(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
            else if(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 100;

            if(score > bestScore) {
                bestScore = score;
                chosen = dev;
            }
        }

        if(chosen == VK_NULL_HANDLE) {
            throw std::runtime_error("No suitable Vulkan 1.4 GPU found");
        }

        physicalDevice = chosen;
        vkGetPhysicalDeviceProperties(physicalDevice, &deviceProperties);
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
        LOG_INFO("GPU: %s (Vulkan %u.%u.%u)", deviceProperties.deviceName,
                 VK_API_VERSION_MAJOR(deviceProperties.apiVersion),
                 VK_API_VERSION_MINOR(deviceProperties.apiVersion),
                 VK_API_VERSION_PATCH(deviceProperties.apiVersion));
    }

    void VulkanContext::createLogicalDevice() {
        uint32_t qFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> qFamilies(qFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qFamilyCount, qFamilies.data());

        int gFamily = -1, pFamily = -1, tFamily = -1;

        for(uint32_t i = 0; i < qFamilyCount; i++) {
            if((qFamilies[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
               (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) && gFamily == -1) {
                gFamily = static_cast<int>(i);
            }
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, &present);
            if(present && pFamily == -1) {
                pFamily = static_cast<int>(i);
            }
            if((qFamilies[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
               !(qFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && tFamily == -1) {
                tFamily = static_cast<int>(i);
            }
        }

        if(tFamily == -1) tFamily = gFamily;
        if(gFamily == -1 || pFamily == -1) {
            throw std::runtime_error("Failed to find queue families");
        }

        graphicsQueueFamily = static_cast<uint32_t>(gFamily);
        presentQueueFamily = static_cast<uint32_t>(pFamily);
        transferQueueFamily = static_cast<uint32_t>(tFamily);

        std::set<uint32_t> uniqueFamilies = {graphicsQueueFamily, presentQueueFamily, transferQueueFamily};

        std::vector<VkDeviceQueueCreateInfo> queueInfos;
        float priority = 1.0f;
        for(uint32_t family : uniqueFamilies) {
            VkDeviceQueueCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qi.queueFamilyIndex = family;
            qi.queueCount = 1;
            qi.pQueuePriorities = &priority;
            queueInfos.push_back(qi);
        }

        // Query supported 1.0, 1.2, and 1.4 features + descriptor indexing limits
        VkPhysicalDeviceVulkan14Features supported14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        supported12.pNext = &supported14;
        VkPhysicalDeviceFeatures2 supported2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        supported2.pNext = &supported12;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &supported2);

        VkPhysicalDeviceDescriptorIndexingProperties diProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 diProps2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        diProps2.pNext = &diProps;
        vkGetPhysicalDeviceProperties2(physicalDevice, &diProps2);
        maxBindlessTextures = std::min<uint32_t>(4096u, diProps.maxPerStageDescriptorUpdateAfterBindSampledImages);
        if(maxBindlessTextures == 0) maxBindlessTextures = 1024;

        VkPhysicalDeviceFeatures features{};
        if(supported2.features.samplerAnisotropy) {
            features.samplerAnisotropy = VK_TRUE;
            maxAnisotropy = std::min(16.0f, deviceProperties.limits.maxSamplerAnisotropy);
        }
        if(supported2.features.depthClamp) {
            features.depthClamp = VK_TRUE;
            depthClampEnabled = true;
        }
        if(supported2.features.multiDrawIndirect) {
            features.multiDrawIndirect = VK_TRUE;
        }
        if(supported2.features.drawIndirectFirstInstance) {
            features.drawIndirectFirstInstance = VK_TRUE;
        }
        if(supported2.features.independentBlend) {
            features.independentBlend = VK_TRUE;
        }
        bindlessEnabled = supported12.descriptorIndexing &&
            supported12.descriptorBindingPartiallyBound &&
            supported12.descriptorBindingSampledImageUpdateAfterBind &&
            supported12.runtimeDescriptorArray &&
            supported12.shaderSampledImageArrayNonUniformIndexing;
        indirectCountEnabled = supported12.drawIndirectCount &&
            supported2.features.multiDrawIndirect &&
            supported2.features.drawIndirectFirstInstance;

        // Verify hostImageCopy supports transitioning/copying directly to SHADER_READ_ONLY_OPTIMAL
        hostImageCopyEnabled = false;
        if(supported14.hostImageCopy) {
            VkPhysicalDeviceHostImageCopyProperties hicProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &hicProps;
            vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

            if(hicProps.copyDstLayoutCount > 0) {
                std::vector<VkImageLayout> dstLayouts(hicProps.copyDstLayoutCount);
                hicProps.pCopyDstLayouts = dstLayouts.data();
                vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
                hostImageCopyEnabled = std::find(dstLayouts.begin(), dstLayouts.end(),
                                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) != dstLayouts.end();
            }
        }

        VkPhysicalDeviceVulkan14Features feat14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        feat14.pushDescriptor = VK_TRUE;
        feat14.maintenance5 = VK_TRUE;
        feat14.dynamicRenderingLocalRead = VK_TRUE;
        feat14.hostImageCopy = hostImageCopyEnabled ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        feat13.pNext = &feat14;
        feat13.dynamicRendering = VK_TRUE;
        feat13.synchronization2 = VK_TRUE;
        feat13.shaderDemoteToHelperInvocation = VK_TRUE;
        feat13.maintenance4 = VK_TRUE;

        VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        feat12.pNext = &feat13;
        feat12.descriptorIndexing = VK_TRUE;
        feat12.descriptorBindingPartiallyBound = VK_TRUE;
        feat12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        feat12.runtimeDescriptorArray = VK_TRUE;
        feat12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        feat12.bufferDeviceAddress = VK_TRUE;
        feat12.drawIndirectCount = VK_TRUE;

        std::vector<const char*> deviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

        uint32_t extensionCount{};
        VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr), "Device extensions");
        std::vector<VkExtensionProperties> available(extensionCount);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, available.data()), "Device extensions");
        bool hasASExt = false, hasRQExt = false, hasDefHostExt = false, hasMeshShaderExt = false;
        for(const auto& ext : available) {
            if(std::strcmp(ext.extensionName, "VK_KHR_portability_subset") == 0)
                deviceExtensions.push_back("VK_KHR_portability_subset");
            if(std::strcmp(ext.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) hasASExt = true;
            if(std::strcmp(ext.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) hasRQExt = true;
            if(std::strcmp(ext.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) hasDefHostExt = true;
            if(std::strcmp(ext.extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME) == 0) hasMeshShaderExt = true;
        }

        VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAS{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR
        };
        VkPhysicalDeviceRayQueryFeaturesKHR supportedRQ{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR
        };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR enableAS{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR
        };
        VkPhysicalDeviceRayQueryFeaturesKHR enableRQ{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR
        };

        void** pNextTail = &feat14.pNext;

        rayTracingEnabled = false;
        if(hasASExt && hasRQExt && hasDefHostExt) {
            supportedAS.pNext = &supportedRQ;
            VkPhysicalDeviceFeatures2 rtFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            rtFeat2.pNext = &supportedAS;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &rtFeat2);
            if(supportedAS.accelerationStructure && supportedRQ.rayQuery) {
                rayTracingEnabled = true;
                deviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
                deviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
                deviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
                enableAS.accelerationStructure = VK_TRUE;
                enableRQ.rayQuery = VK_TRUE;
                enableAS.pNext = &enableRQ;
                *pNextTail = &enableAS;
                pNextTail = &enableRQ.pNext;

                VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR
                };
                VkPhysicalDeviceProperties2 asProps2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                asProps2.pNext = &asProps;
                vkGetPhysicalDeviceProperties2(physicalDevice, &asProps2);
                asScratchAlignment = std::max<uint32_t>(256u, asProps.minAccelerationStructureScratchOffsetAlignment);
            }
        }

        VkPhysicalDeviceMeshShaderFeaturesEXT supportedMesh{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT
        };
        VkPhysicalDeviceMeshShaderFeaturesEXT enableMesh{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT
        };
        meshShaderEnabled = false;
        if(hasMeshShaderExt) {
            VkPhysicalDeviceFeatures2 msFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            msFeat2.pNext = &supportedMesh;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &msFeat2);
            if(supportedMesh.taskShader && supportedMesh.meshShader) {
                meshShaderEnabled = true;
                deviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
                enableMesh.taskShader = VK_TRUE;
                enableMesh.meshShader = VK_TRUE;
                *pNextTail = &enableMesh;
                pNextTail = &enableMesh.pNext;
            }
        }

        VkDeviceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        ci.pNext = &feat12;
        ci.queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size());
        ci.pQueueCreateInfos = queueInfos.data();
        ci.pEnabledFeatures = &features;
        ci.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        ci.ppEnabledExtensionNames = deviceExtensions.data();

        VK_CHECK(vkCreateDevice(physicalDevice, &ci, nullptr, &device), "Failed to create Vulkan 1.4 device");

        vkGetDeviceQueue(device, graphicsQueueFamily, 0, &graphicsQueue);
        vkGetDeviceQueue(device, presentQueueFamily, 0, &presentQueue);
        vkGetDeviceQueue(device, transferQueueFamily, 0, &transferQueue);

        if(rayTracingEnabled) {
            vkGetAccelerationStructureBuildSizesKHR = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
                vkGetDeviceProcAddr(device, "vkGetAccelerationStructureBuildSizesKHR"));
            vkCreateAccelerationStructureKHR = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
                vkGetDeviceProcAddr(device, "vkCreateAccelerationStructureKHR"));
            vkDestroyAccelerationStructureKHR = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
                vkGetDeviceProcAddr(device, "vkDestroyAccelerationStructureKHR"));
            vkCmdBuildAccelerationStructuresKHR = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
                vkGetDeviceProcAddr(device, "vkCmdBuildAccelerationStructuresKHR"));
            vkGetAccelerationStructureDeviceAddressKHR = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
                vkGetDeviceProcAddr(device, "vkGetAccelerationStructureDeviceAddressKHR"));
            if(!vkGetAccelerationStructureBuildSizesKHR || !vkCreateAccelerationStructureKHR ||
               !vkDestroyAccelerationStructureKHR || !vkCmdBuildAccelerationStructuresKHR ||
               !vkGetAccelerationStructureDeviceAddressKHR) {
                rayTracingEnabled = false;
            }
        }

        if(meshShaderEnabled) {
            vkCmdDrawMeshTasksEXT = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
                vkGetDeviceProcAddr(device, "vkCmdDrawMeshTasksEXT"));
            if(!vkCmdDrawMeshTasksEXT) {
                meshShaderEnabled = false;
            }
        }

        LOG_INFO("Vulkan 1.4 device created (GQ:%u PQ:%u TQ:%u, aniso:%.0fx, pushDesc:on, localRead:on, hostImgCopy:%s, bindless:%u, indirectCount:%s, rt:%s, meshShader:%s)",
                 graphicsQueueFamily, presentQueueFamily, transferQueueFamily,
                 maxAnisotropy, hostImageCopyEnabled ? "on" : "off",
                 maxBindlessTextures, indirectCountEnabled ? "on" : "off",
                 rayTracingEnabled ? "on" : "off",
                 meshShaderEnabled ? "on" : "off");
    }

    void VulkanContext::createCommandPools() {
        VkCommandPoolCreateInfo gPool{};
        gPool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        gPool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        gPool.queueFamilyIndex = graphicsQueueFamily;

        VK_CHECK(vkCreateCommandPool(device, &gPool, nullptr, &graphicsCommandPool), "");

        VkCommandPoolCreateInfo tPool{};
        tPool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        tPool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        tPool.queueFamilyIndex = transferQueueFamily;

        VK_CHECK(vkCreateCommandPool(device, &tPool, nullptr, &transferCommandPool), "");
        LOG_INFO("Command pools created.");
    }

    void VulkanContext::createAllocator() {
        VmaAllocatorCreateInfo info{};
        info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        info.vulkanApiVersion = VK_API_VERSION_1_4;
        info.physicalDevice = physicalDevice;
        info.device = device;
        info.instance = instance;

        VK_CHECK(vmaCreateAllocator(&info, &allocator), "Failed to create VMA allocator");
        LOG_INFO("VMA allocator created.");
    }

    VkCommandBuffer VulkanContext::beginSingleTimeCommands(VkCommandPool pool) {
        if(pool == VK_NULL_HANDLE) pool = graphicsCommandPool;

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandPool = pool;
        allocInfo.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &cmd), "");

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo), "");
        return cmd;
    }

    void VulkanContext::endSingleTimeCommands(VkCommandBuffer cmd,
                                              VkCommandPool pool, VkQueue queue)
    {
        if(pool == VK_NULL_HANDLE) pool = graphicsCommandPool;
        if(queue == VK_NULL_HANDLE) queue = graphicsQueue;

        VK_CHECK(vkEndCommandBuffer(cmd), "");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;

        VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "");
        VK_CHECK(vkQueueWaitIdle(queue), "");

        vkFreeCommandBuffers(device, pool, 1, &cmd);
    }

    bool VulkanContext::checkValidationLayerSupport() {
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> layers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, layers.data());

        for(const char* name : validationLayers) {
            bool found = false;
            for(const auto& layer : layers) {
                if(strcmp(name, layer.layerName) == 0) {
                    found = true;
                    break;
                }
            }
            if(!found) return false;
        }
        return true;
    }

    std::vector<const char*> VulkanContext::getRequiredExtensions() {
        Uint32 sdlCount = 0;
        char const* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&sdlCount);

        if(!sdlExts) throw std::runtime_error(SDL_GetError());
        std::vector<const char*> extensions;
        for(Uint32 i = 0; i < sdlCount; i++) {
            extensions.push_back(sdlExts[i]);
        }

        if(enableValidationLayers) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        return extensions;
    }

} // namespace vpbr
