#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

namespace rwkv::vk {

// Resolves whether non-DEVICE_LOCAL shared system memory heaps (such as the
// Windows WDDM Shared GPU Memory pool or Linux GTT on integrated APUs like
// AMD Radeon 780M gfx1103) may be used for device BDA allocations and memory
// capacity reporting. Defaults to true on integrated/UMA devices and false on
// discrete GPUs; overridable via RWKV_VULKAN_SHARED_MEM={0,1,off,on,false,true,auto}.
inline bool resolve_allow_shared_mem(bool discrete, const char* env_value) noexcept {
  if (env_value != nullptr && env_value[0] != '\0') {
    std::string lower;
    for (const char* p = env_value; *p != '\0'; ++p) {
      if (!std::isspace(static_cast<unsigned char>(*p))) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
      }
    }
    if (lower == "1" || lower == "true" || lower == "on") return true;
    if (lower == "0" || lower == "false" || lower == "off") return false;
  }
  return !discrete;
}

// Resolves whether .pth checkpoints stream in 32 MiB chunks instead of buffering
// the entire archive in host RAM. Explicit CLI --chunk-load always enables streaming;
// otherwise RWKV_PTH_CHUNK_LOAD={0,1,off,on,false,true,auto} overrides the !discrete default.
inline bool resolve_pth_chunk_load(bool cli_chunk_load, bool discrete, const char* env_value) noexcept {
  if (cli_chunk_load) return true;
  return resolve_allow_shared_mem(discrete, env_value);
}

// Ranks candidate Vulkan memory type indices for an allocation:
// 1. Types satisfying (required | preferred) when preferred != 0, ordered by
//    largest backing heap first.
// 2. Types satisfying required, ordered by largest backing heap first (avoiding
//    tiny 256 MiB PCIe BAR heaps when multi-GiB VRAM heaps exist) and preferring
//    non-HOST_VISIBLE VRAM on equal-sized heaps when HOST_VISIBLE is not required.
// 3. When allow_shared_fallback is enabled and DEVICE_LOCAL was requested,
//    non-DEVICE_LOCAL types satisfying the remaining required flags, ordered by
//    largest backing heap first and preferring uncached/USWC (!HOST_CACHED) over
//    HOST_CACHED on equal-sized heaps for higher GPU compute bandwidth on APUs.
inline std::vector<std::uint32_t> rank_memory_types(
    const VkPhysicalDeviceMemoryProperties& mem_props,
    std::uint32_t type_bits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred = 0,
    bool allow_shared_fallback = false) {
  // Exclude protected, lazily-allocated, and unrequested VK_AMD_device_coherent_memory
  // types (allocating DEVICE_COHERENT_BIT_AMD without enabling deviceCoherentMemory
  // violates VUID-VkMemoryAllocateInfo-memoryTypeIndex-01872, and DEVICE_UNCACHED_BIT_AMD
  // bypasses the GPU L2 cache).
  constexpr VkMemoryPropertyFlags kExcludedFlags =
      VK_MEMORY_PROPERTY_PROTECTED_BIT |
      VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
      VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
      VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

  const std::uint32_t type_count =
      std::min<std::uint32_t>(mem_props.memoryTypeCount, VK_MAX_MEMORY_TYPES);
  const std::uint32_t heap_count =
      std::min<std::uint32_t>(mem_props.memoryHeapCount, VK_MAX_MEMORY_HEAPS);

  std::vector<std::uint32_t> result;
  result.reserve(type_count);

  auto append_tier = [&](VkMemoryPropertyFlags must_have, VkMemoryPropertyFlags avoid_first) {
    std::vector<std::uint32_t> tier;
    for (std::uint32_t i = 0; i < type_count; ++i) {
      if ((type_bits & (1u << i)) == 0) continue;
      const auto& mt = mem_props.memoryTypes[i];
      if (mt.heapIndex >= heap_count) continue;
      if ((mt.propertyFlags & kExcludedFlags) != 0) continue;
      if ((mt.propertyFlags & must_have) != must_have) continue;
      if (std::find(result.begin(), result.end(), i) != result.end()) continue;
      tier.push_back(i);
    }
    std::sort(tier.begin(), tier.end(), [&](std::uint32_t a, std::uint32_t b) {
      const VkDeviceSize size_a = mem_props.memoryHeaps[mem_props.memoryTypes[a].heapIndex].size;
      const VkDeviceSize size_b = mem_props.memoryHeaps[mem_props.memoryTypes[b].heapIndex].size;
      if (size_a != size_b) return size_a > size_b;
      if (avoid_first != 0) {
        const bool clean_a = (mem_props.memoryTypes[a].propertyFlags & avoid_first) == 0;
        const bool clean_b = (mem_props.memoryTypes[b].propertyFlags & avoid_first) == 0;
        if (clean_a != clean_b) return clean_a;
      }
      return a < b;
    });
    result.insert(result.end(), tier.begin(), tier.end());
  };

  if (preferred != 0) {
    append_tier(required | preferred, 0);
  }

  const VkMemoryPropertyFlags avoid_host_vis =
      ((required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0)
          ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
          : 0;
  append_tier(required, avoid_host_vis);

  if (allow_shared_fallback && (required & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
    const VkMemoryPropertyFlags shared_required =
        required & ~static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    append_tier(shared_required, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  }

  return result;
}

// Computes total and free GPU-usable memory bytes across the primary DEVICE_LOCAL
// heap plus (when allow_shared_mem is enabled) the primary non-DEVICE_LOCAL shared
// system memory heap. Selecting at most one primary heap per class avoids
// double-counting small secondary PCIe BAR heaps while exposing the full 12-16+ GiB
// shared GPU memory pool on Windows WDDM / Linux integrated APUs whose BIOS UMA
// carveout is only 512 MiB - 2 GiB.
inline void compute_device_memory_info(
    const VkPhysicalDeviceMemoryProperties& mem_props,
    const VkPhysicalDeviceMemoryBudgetPropertiesEXT* budget,
    const std::uint64_t* heap_slab_bytes,
    bool allow_shared_mem,
    std::size_t* out_free_bytes,
    std::size_t* out_total_bytes) noexcept {
  // Exclude protected, lazily-allocated, and unrequested VK_AMD_device_coherent_memory
  // types (allocating DEVICE_COHERENT_BIT_AMD without enabling deviceCoherentMemory
  // violates VUID-VkMemoryAllocateInfo-memoryTypeIndex-01872, and DEVICE_UNCACHED_BIT_AMD
  // bypasses the GPU L2 cache).
  constexpr VkMemoryPropertyFlags kExcludedFlags =
      VK_MEMORY_PROPERTY_PROTECTED_BIT |
      VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
      VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
      VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

  const std::uint32_t type_count =
      std::min<std::uint32_t>(mem_props.memoryTypeCount, VK_MAX_MEMORY_TYPES);
  const std::uint32_t heap_count =
      std::min<std::uint32_t>(mem_props.memoryHeapCount, VK_MAX_MEMORY_HEAPS);

  bool heap_usable[VK_MAX_MEMORY_HEAPS]{};
  for (std::uint32_t t = 0; t < type_count; ++t) {
    const auto& mt = mem_props.memoryTypes[t];
    if (mt.heapIndex < heap_count && (mt.propertyFlags & kExcludedFlags) == 0) {
      heap_usable[mt.heapIndex] = true;
    }
  }

  auto heap_free = [&](std::uint32_t h) -> std::uint64_t {
    if (budget != nullptr) {
      return budget->heapBudget[h] > budget->heapUsage[h]
                 ? static_cast<std::uint64_t>(budget->heapBudget[h] - budget->heapUsage[h])
                 : 0ull;
    }
    const std::uint64_t used = (heap_slab_bytes != nullptr) ? heap_slab_bytes[h] : 0ull;
    const std::uint64_t total = static_cast<std::uint64_t>(mem_props.memoryHeaps[h].size);
    return total > used ? (total - used) : 0ull;
  };

  std::uint32_t best_local = heap_count;
  std::uint64_t local_total = 0;
  std::uint32_t best_shared = heap_count;
  std::uint64_t shared_total = 0;

  for (std::uint32_t h = 0; h < heap_count; ++h) {
    if (!heap_usable[h]) continue;
    const auto& heap = mem_props.memoryHeaps[h];
    const std::uint64_t sz = static_cast<std::uint64_t>(heap.size);
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
      if (sz > local_total) {
        local_total = sz;
        best_local = h;
      }
    } else if (allow_shared_mem) {
      if (sz > shared_total) {
        shared_total = sz;
        best_shared = h;
      }
    }
  }

  const std::uint64_t local_free = (best_local < heap_count) ? heap_free(best_local) : 0ull;
  const std::uint64_t shared_free = (best_shared < heap_count) ? heap_free(best_shared) : 0ull;

  const auto clamp_to_size_t = [](std::uint64_t a, std::uint64_t b) -> std::size_t {
    constexpr std::uint64_t kMax =
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (a >= kMax || b >= kMax - a) return std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(a + b);
  };

  if (out_free_bytes) *out_free_bytes = clamp_to_size_t(local_free, shared_free);
  if (out_total_bytes) *out_total_bytes = clamp_to_size_t(local_total, shared_total);
}

}  // namespace rwkv::vk
