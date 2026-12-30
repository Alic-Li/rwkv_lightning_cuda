// The Vulkan API as the backend uses it: the headers without prototypes, and the core functions as pointers that
// load_vulkan() resolves from the system's Vulkan loader (libvulkan.so.1, vulkan-1.dll, libvulkan.1.dylib) at run time.
// So a program with the backend built in starts on a machine without Vulkan and fails only when it asks for a device.
// Extension functions come from vkGetInstanceProcAddr / vkGetDeviceProcAddr where they are used.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#if defined(__APPLE__) && !defined(VK_EXT_external_memory_metal)
#define VK_EXT_external_memory_metal 1
#define VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME "VK_EXT_external_memory_metal"
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT ((VkStructureType)1000602000)
#define VK_STRUCTURE_TYPE_MEMORY_METAL_HANDLE_PROPERTIES_EXT ((VkStructureType)1000602001)
#define VK_STRUCTURE_TYPE_MEMORY_GET_METAL_HANDLE_INFO_EXT ((VkStructureType)1000602002)
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT ((VkExternalMemoryHandleTypeFlagBits)0x10000)
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT ((VkExternalMemoryHandleTypeFlagBits)0x40000)
struct VkImportMemoryMetalHandleInfoEXT {
  VkStructureType sType;
  const void* pNext;
  VkExternalMemoryHandleTypeFlagBits handleType;
  void* handle;
};
struct VkMemoryMetalHandlePropertiesEXT {
  VkStructureType sType;
  void* pNext;
  uint32_t memoryTypeBits;
};
struct VkMemoryGetMetalHandleInfoEXT {
  VkStructureType sType;
  const void* pNext;
  VkDeviceMemory memory;
  VkExternalMemoryHandleTypeFlagBits handleType;
};
using PFN_vkGetMemoryMetalHandleEXT = VkResult (VKAPI_PTR *)(
    VkDevice, const VkMemoryGetMetalHandleInfoEXT*, void**);
using PFN_vkGetMemoryMetalHandlePropertiesEXT = VkResult (VKAPI_PTR *)(
    VkDevice, VkExternalMemoryHandleTypeFlagBits, const void*, VkMemoryMetalHandlePropertiesEXT*);
#endif

// The bundled headers cover core 1.3. Query individual promoted features
// instead of depending on the layout of VkPhysicalDeviceVulkan14Features.
#ifndef VK_API_VERSION_1_4
#define VK_API_VERSION_1_4 VK_MAKE_API_VERSION(0, 1, 4, 0)
#endif
#ifndef VK_KHR_shader_expect_assume
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR ((VkStructureType)1000544000)
typedef struct VkPhysicalDeviceShaderExpectAssumeFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 shaderExpectAssume;
} VkPhysicalDeviceShaderExpectAssumeFeaturesKHR;
#endif
#ifndef VK_KHR_shader_fma
#define VK_KHR_SHADER_FMA_EXTENSION_NAME "VK_KHR_shader_fma"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR ((VkStructureType)1000579000)
typedef struct VkPhysicalDeviceShaderFmaFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 shaderFmaFloat16;
  VkBool32 shaderFmaFloat32;
  VkBool32 shaderFmaFloat64;
} VkPhysicalDeviceShaderFmaFeaturesKHR;
#endif

#ifndef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
#define VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME "VK_NV_cooperative_matrix2"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV \
  ((VkStructureType)1000593000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV \
  ((VkStructureType)1000593002)

typedef struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV {
  VkStructureType sType;
  void* pNext;
  VkBool32 cooperativeMatrixWorkgroupScope;
  VkBool32 cooperativeMatrixFlexibleDimensions;
  VkBool32 cooperativeMatrixReductions;
  VkBool32 cooperativeMatrixConversions;
  VkBool32 cooperativeMatrixPerElementOperations;
  VkBool32 cooperativeMatrixTensorAddressing;
  VkBool32 cooperativeMatrixBlockLoads;
} VkPhysicalDeviceCooperativeMatrix2FeaturesNV;

typedef struct VkPhysicalDeviceCooperativeMatrix2PropertiesNV {
  VkStructureType sType;
  void* pNext;
  uint32_t cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
  uint32_t cooperativeMatrixFlexibleDimensionsMaxDimension;
  uint32_t cooperativeMatrixWorkgroupScopeReservedSharedMemory;
} VkPhysicalDeviceCooperativeMatrix2PropertiesNV;
#endif

#include <string>

#define MI_VK_FUNCTIONS(X)                     \
  X(vkGetInstanceProcAddr)                     \
  X(vkGetDeviceProcAddr)                       \
  X(vkCreateInstance)                          \
  X(vkDestroyInstance)                         \
  X(vkEnumeratePhysicalDevices)                \
  X(vkEnumerateDeviceExtensionProperties)      \
  X(vkGetPhysicalDeviceProperties)             \
  X(vkGetPhysicalDeviceProperties2)            \
  X(vkGetPhysicalDeviceFeatures2)              \
  X(vkGetPhysicalDeviceMemoryProperties)       \
  X(vkGetPhysicalDeviceMemoryProperties2)      \
  X(vkGetPhysicalDeviceQueueFamilyProperties)  \
  X(vkCreateDevice)                            \
  X(vkDestroyDevice)                           \
  X(vkGetDeviceQueue)                          \
  X(vkQueueSubmit)                             \
  X(vkQueueWaitIdle)                           \
  X(vkCreateCommandPool)                       \
  X(vkDestroyCommandPool)                      \
  X(vkAllocateCommandBuffers)                  \
  X(vkFreeCommandBuffers)                      \
  X(vkBeginCommandBuffer)                      \
  X(vkEndCommandBuffer)                        \
  X(vkCreateBuffer)                            \
  X(vkDestroyBuffer)                           \
  X(vkGetBufferMemoryRequirements)             \
  X(vkGetBufferDeviceAddress)                  \
  X(vkAllocateMemory)                          \
  X(vkFreeMemory)                              \
  X(vkBindBufferMemory)                        \
  X(vkMapMemory)                               \
  X(vkCreateShaderModule)                      \
  X(vkDestroyShaderModule)                     \
  X(vkCreatePipelineLayout)                    \
  X(vkDestroyPipelineLayout)                   \
  X(vkCreateComputePipelines)                  \
  X(vkDestroyPipeline)                         \
  X(vkCmdBindPipeline)                         \
  X(vkCmdPushConstants)                        \
  X(vkCmdDispatch)                             \
  X(vkCmdPipelineBarrier)                      \
  X(vkCmdCopyBuffer)                           \
  X(vkCmdFillBuffer)                           \
  X(vkCmdUpdateBuffer)                         \
  X(vkCreatePipelineCache)                     \
  X(vkDestroyPipelineCache)                    \
  X(vkCreateQueryPool)                         \
  X(vkDestroyQueryPool)                        \
  X(vkCmdResetQueryPool)                       \
  X(vkCmdWriteTimestamp)                       \
  X(vkGetQueryPoolResults)                     \
  X(vkCreateFence)                             \
  X(vkDestroyFence)                            \
  X(vkResetFences)                             \
  X(vkGetFenceStatus)                          \
  X(vkWaitForFences)                           \
  X(vkResetCommandPool)                        \
  X(vkUnmapMemory)                             \
  X(vkFlushMappedMemoryRanges)                 \
  X(vkInvalidateMappedMemoryRanges)            \
  X(vkCreateSemaphore)                         \
  X(vkDestroySemaphore)

#define MI_VK_DECLARE(name) extern PFN_##name name;
MI_VK_FUNCTIONS(MI_VK_DECLARE)
#undef MI_VK_DECLARE

namespace mi::vk {

// Opens the Vulkan loader once and resolves every function above. Returns false with a reason when the loader is
// missing or lacks one of them (a loader older than Vulkan 1.2). Thread-safe; later calls return the first result.
bool load_vulkan(std::string* error);

}  // namespace mi::vk
