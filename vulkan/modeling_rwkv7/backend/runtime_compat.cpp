#include "rwkv/vulkan/metal_matmul.hpp"
#include "rwkv/vulkan/memory_policy.hpp"
#include "rwkv/vulkan/runtime_compat.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

static const std::uint32_t kByteFillSpv[] = {
#include "byte_fill.spv.inc"
};

constexpr std::uint64_t kDefaultSlabSize = 64ull << 20;      // 64 MiB
// Keep mapped guard bytes past the logical end of every BDA slab. On Windows
// NVIDIA drivers (e.g. 581.80 / Blackwell), the SPIR-V compiler can software-
// pipeline or speculatively prefetch strided PhysicalStorageBuffer loops past
// the loop bound (observed +512 B in emb_ln0_bf16_to_f16 on exact 2 MiB-aligned
// 320 MiB buffers), faulting on an unmapped trailing GPU page.
constexpr std::uint64_t kSlabGuardBytes = 16ull << 10;       // 16 KiB
constexpr std::uint64_t kStagingBufferSize = 64ull << 20;    // 64 MiB
constexpr std::uint64_t kParamRingSize = 4ull << 20;         // 4 MiB
constexpr std::uint64_t kGraphParamSize = 4ull << 20;        // 4 MiB (lazy per graph)
constexpr std::uint64_t kAllocAlign = 256ull;
constexpr std::uint32_t kFlushDispatchThreshold = 4096u;
constexpr std::uint32_t kProfileMaxQueries = kFlushDispatchThreshold * 2u;

std::atomic<bool> g_state_alive{false};

inline std::uint64_t align_up(std::uint64_t v, std::uint64_t a) {
  return (v + a - 1ull) & ~(a - 1ull);
}

int default_device_from_env() {
  if (const char* env_dev = std::getenv("RWKV_VULKAN_DEVICE"); env_dev && env_dev[0]) {
    return std::atoi(env_dev);
  }
  return 0;
}

thread_local cudaError_t g_last_error = cudaSuccess;
thread_local int g_current_device = default_device_from_env();

cudaError_t set_err(cudaError_t err) {
  g_last_error = err;
  return err;
}

bool env_true(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && (v[0] == '1' || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0);
}

bool has_ext(VkPhysicalDevice phys, const char* name) {
  std::uint32_t count = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr);
  std::vector<VkExtensionProperties> exts(count);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data());
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, name) == 0) return true;
  }
  return false;
}

struct FreeRange {
  std::uint64_t offset = 0;
  std::uint64_t size = 0;
};

struct Slab {
#ifdef __APPLE__
  void* mtl_buffer = nullptr;
  ~Slab() { rwkv::vk::metal_release(mtl_buffer); }
#endif
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped_ptr = nullptr;
  std::uint64_t base_bda = 0;
  std::uint64_t size = 0;
  std::uint64_t backing_size = 0;
  std::uint32_t heap_index = 0;
  bool dedicated = false;
  std::vector<FreeRange> free_list;
};

struct AllocRecord {
  std::size_t slab_index = 0;
  std::uint64_t offset = 0;
  std::uint64_t size = 0;
};

struct PipelineKey {
  std::string name;
  std::uint32_t push_bytes = 0;
  bool require_sg32 = false;
  std::vector<std::uint8_t> spec_data;
  std::vector<VkSpecializationMapEntry> map_entries;
  bool operator==(const PipelineKey& o) const {
    if (name != o.name || push_bytes != o.push_bytes ||
        require_sg32 != o.require_sg32 || spec_data != o.spec_data ||
        map_entries.size() != o.map_entries.size()) {
      return false;
    }
    for (std::size_t i = 0; i < map_entries.size(); ++i) {
      if (map_entries[i].constantID != o.map_entries[i].constantID ||
          map_entries[i].offset != o.map_entries[i].offset ||
          map_entries[i].size != o.map_entries[i].size) {
        return false;
      }
    }
    return true;
  }
};

struct PipelineKeyHash {
  std::size_t operator()(const PipelineKey& k) const {
    std::size_t h = std::hash<std::string>{}(k.name);
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(k.push_bytes);
    mix(k.require_sg32 ? 1u : 0u);
    for (auto b : k.spec_data) mix(b);
    for (const auto& e : k.map_entries) {
      mix(e.constantID);
      mix(e.offset);
      mix(e.size);
    }
    return h;
  }
};

inline std::uint64_t fnv1a_bytes(const void* data, std::size_t bytes,
                                 std::uint64_t h = 14695981039346656037ULL) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

struct FastPipelineKey {
  static constexpr std::size_t kInlineSpecBytes = 64;
  static constexpr std::size_t kInlineMapEntries = 4;

  std::uintptr_t spv_ptr = 0;
  std::size_t spv_words = 0;
  std::uint32_t push_bytes = 0;
  bool require_sg32 = false;
  std::uint32_t spec_size = 0;
  std::uint32_t map_count = 0;
  std::uint64_t spec_hash = 0;
  std::uint8_t spec_data[kInlineSpecBytes]{};
  std::uint32_t map_id[kInlineMapEntries]{};
  std::uint32_t map_off[kInlineMapEntries]{};
  std::uint64_t map_size[kInlineMapEntries]{};

  bool operator==(const FastPipelineKey& o) const {
    if (spv_ptr != o.spv_ptr || spv_words != o.spv_words ||
        push_bytes != o.push_bytes || require_sg32 != o.require_sg32 ||
        spec_hash != o.spec_hash || spec_size != o.spec_size ||
        map_count != o.map_count) {
      return false;
    }
    if (spec_size > 0 && std::memcmp(spec_data, o.spec_data, spec_size) != 0) {
      return false;
    }
    for (std::uint32_t i = 0; i < map_count; ++i) {
      if (map_id[i] != o.map_id[i] || map_off[i] != o.map_off[i] ||
          map_size[i] != o.map_size[i]) {
        return false;
      }
    }
    return true;
  }
};

struct FastPipelineKeyHash {
  std::size_t operator()(const FastPipelineKey& k) const {
    std::size_t h = std::hash<std::uintptr_t>{}(k.spv_ptr);
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(k.spv_words);
    mix(k.push_bytes);
    mix(k.require_sg32 ? 1u : 0u);
    mix(k.spec_size);
    mix(k.map_count);
    mix(static_cast<std::size_t>(k.spec_hash));
    return h;
  }
};

inline bool build_fast_key(const std::uint32_t* spv_words, std::size_t spv_word_count,
                           std::uint32_t push_bytes, bool require_sg32,
                           const VkSpecializationInfo* spec_info, FastPipelineKey& out) {
  const std::size_t spec_size =
      (spec_info && spec_info->pData) ? spec_info->dataSize : 0;
  const std::uint32_t map_count =
      (spec_info && spec_info->pMapEntries) ? spec_info->mapEntryCount : 0;
  if (spec_size > FastPipelineKey::kInlineSpecBytes ||
      map_count > FastPipelineKey::kInlineMapEntries) {
    return false;
  }
  out.spv_ptr = reinterpret_cast<std::uintptr_t>(spv_words);
  out.spv_words = spv_word_count;
  out.push_bytes = push_bytes;
  out.require_sg32 = require_sg32;
  out.spec_size = static_cast<std::uint32_t>(spec_size);
  out.map_count = map_count;
  std::uint64_t h = 14695981039346656037ULL;
  if (spec_size > 0) {
    std::memcpy(out.spec_data, spec_info->pData, spec_size);
    h = fnv1a_bytes(spec_info->pData, spec_size, h);
  }
  for (std::uint32_t i = 0; i < map_count; ++i) {
    out.map_id[i] = spec_info->pMapEntries[i].constantID;
    out.map_off[i] = spec_info->pMapEntries[i].offset;
    out.map_size[i] = static_cast<std::uint64_t>(spec_info->pMapEntries[i].size);
    h = fnv1a_bytes(&out.map_id[i], sizeof(out.map_id[i]), h);
    h = fnv1a_bytes(&out.map_off[i], sizeof(out.map_off[i]), h);
    h = fnv1a_bytes(&out.map_size[i], sizeof(out.map_size[i]), h);
  }
  out.spec_hash = h;
  return true;
}

struct VkCtx;

struct PendingGraphUpdate {
  VkBuffer dst_buf = VK_NULL_HANDLE;
  std::uint64_t dst_off = 0;
  std::vector<std::uint8_t> data;
};

// Learn the duration of this specific decode graph. A change in batch, model
// or buffers gives a different graph. Always finish with the real fence wait.
struct DecodeWait {
  using Clock = std::chrono::steady_clock;
  using Us = std::chrono::microseconds;
  Us estimate{};
  Clock::time_point last{};
  bool stable = false;

  VkResult wait(VkDevice device, VkFence fence) {
    const auto start = Clock::now();
    bool missed = false;
    if (stable && start - last < Us(50000) && estimate >= Us(1500) && estimate <= Us(12000)) {
      // Allow for scheduler wakeup latency. Bound polling even on a GPU stall.
      std::this_thread::sleep_until(start + estimate - Us(110));
      const auto limit = Clock::now() + Us(100);
      missed = vkGetFenceStatus(device, fence) != VK_NOT_READY;
      if (!missed) {
        while (Clock::now() < limit && vkGetFenceStatus(device, fence) == VK_NOT_READY) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
          _mm_pause();
#elif defined(__x86_64__)
          __builtin_ia32_pause();
#endif
        }
      }
    }
    const VkResult wr = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    if (wr != VK_SUCCESS) {
      return wr;
    }
    // If the first probe was already signalled, the sleep duration says
    // nothing about GPU time. Relearn from ordinary waits after a speedup.
    last = Clock::now();
    const auto elapsed = std::chrono::duration_cast<Us>(last - start);
    const auto delta = elapsed - estimate;
    stable = !missed && delta >= Us(-120) && delta <= Us(120);
    if (missed) estimate = Us{};
    else if (stable) estimate += delta / 4;
    else estimate = elapsed;
    return VK_SUCCESS;
  }
};

struct VkGraph {
  std::uint64_t id = 0;
  VkCtx* ctx = nullptr;
  RwkvVkStream* owner_stream = nullptr;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkCommandPool prep_pool = VK_NULL_HANDLE;
  VkCommandBuffer prep_cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::atomic<bool> submitted{false};
  bool valid = false;
  bool capture_failed = false;
  std::mutex wait_mutex;
  DecodeWait decode_wait;

  VkBuffer param_buf = VK_NULL_HANDLE;
  VkDeviceMemory param_mem = VK_NULL_HANDLE;
  std::uint8_t* param_ptr = nullptr;
  std::uint64_t param_bda = 0;
  std::uint64_t param_offset = 0;

  std::vector<PendingGraphUpdate> pending_updates;
};

struct ProfileStat {
  std::uint64_t total_ns = 0;
  std::uint64_t count = 0;
};

}  // namespace

struct RwkvVkStream {
  VkCtx* ctx = nullptr;
  VkCommandPool pool[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkCommandBuffer cmd[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkFence fence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkQueryPool qp[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::uint32_t qp_used[2] = {0, 0};
  std::vector<std::string> qp_names[2];
  bool recording = false;
  bool submitted[2] = {false, false};
  int cur = 0;
  VkPipeline bound_pipeline = VK_NULL_HANDLE;
  VkGraph* capturing_graph = nullptr;
  std::uint32_t dispatches = 0;
  std::uint64_t seq = 0;
  std::uint64_t completed_seq = 0;
  std::uint64_t slot_seq[2] = {0, 0};
  std::mutex mutex;
};

struct RwkvVkEvent {
  VkCtx* ctx = nullptr;
  RwkvVkStream* stream = nullptr;
  std::uint64_t target_seq = 0;
  std::chrono::steady_clock::time_point record_time{};
  bool recorded = false;
  bool disable_timing = false;
};

namespace {

struct VkCtx {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  std::uint32_t queue_family = 0;
  VkPhysicalDeviceMemoryProperties mem_props{};
  rwkv::vk::DeviceCaps caps;
#ifdef __APPLE__
  std::unique_ptr<rwkv::vk::MetalContext, decltype(&rwkv::vk::metal_destroy)> metal{
      nullptr, rwkv::vk::metal_destroy};
  PFN_vkGetMemoryMetalHandlePropertiesEXT metal_properties = nullptr;
#endif
  bool has_memory_budget = false;
  bool has_pci_bus_info = false;
  bool allow_shared_mem = false;
  std::atomic<bool> device_lost{false};
  std::string pci_bus_id;

  void check_vk(VkResult res, const char* what) {
    if (res == VK_SUCCESS) return;
    if (res == VK_ERROR_DEVICE_LOST) {
      device_lost.store(true, std::memory_order_release);
    }
    throw std::runtime_error(std::string("rwkv-vulkan: ") + what +
                             " failed (VkResult=" + std::to_string(static_cast<int>(res)) + ")");
  }

  std::mutex queue_mutex;
  std::mutex alloc_mutex;
  std::mutex pipe_mutex;
  std::mutex staging_mutex;
  std::mutex streams_mutex;
  std::mutex param_mutex;

  std::vector<std::unique_ptr<Slab>> slabs;
  std::map<std::uint64_t, std::size_t> slabs_by_bda;
  std::unordered_map<std::uint64_t, AllocRecord> allocs;
  std::uint64_t total_allocated_bytes = 0;
  std::uint64_t total_slab_bytes = 0;
  std::uint64_t heap_slab_bytes[VK_MAX_MEMORY_HEAPS]{};

  // Persistent mapped staging buffer for H2D/D2H transfers (64 MiB ring buffer).
  VkBuffer staging_buf = VK_NULL_HANDLE;
  VkDeviceMemory staging_mem = VK_NULL_HANDLE;
  void* staging_ptr = nullptr;
  std::uint64_t staging_size = 0;
  std::uint64_t staging_offset = 0;

  // Host-visible coherent BDA ring buffer for >128B shader parameter structs.
  VkBuffer param_buf = VK_NULL_HANDLE;
  VkDeviceMemory param_mem = VK_NULL_HANDLE;
  std::uint8_t* param_ptr = nullptr;
  std::uint64_t param_bda = 0;
  std::uint64_t param_offset = 0;

  VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
  std::unordered_map<FastPipelineKey, rwkv::vk::PipelineHandle, FastPipelineKeyHash> fast_pipelines;
  std::unordered_map<PipelineKey, rwkv::vk::PipelineHandle, PipelineKeyHash> pipelines;
  std::vector<RwkvVkStream*> live_streams;
  std::unique_ptr<RwkvVkStream> default_stream;
  rwkv::vk::PipelineHandle byte_fill_pipe;

  // Profiling & diagnostics state (zero overhead when env vars are unset).
  bool profile_on = false;
  std::uint32_t profile_max_queries = kProfileMaxQueries;
  bool pipeline_stats_on = false;
  bool labels_on = false;
  bool decode_poll = false;
  bool simultaneous_use = false;
  float timestamp_period_ns = 1.0f;
  PFN_vkCmdBeginDebugUtilsLabelEXT fn_begin_label = nullptr;
  PFN_vkCmdEndDebugUtilsLabelEXT fn_end_label = nullptr;
  PFN_vkGetPipelineExecutablePropertiesKHR fn_exec_props = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR fn_exec_stats = nullptr;
  std::atomic<std::uint64_t> submit_counter{0};
  std::mutex profile_mutex;
  std::unordered_map<VkPipeline, std::string> pipeline_names;
  std::unordered_map<std::string, ProfileStat> profile_stats;
  std::atomic<std::uint64_t> profile_barriers{0};

  // Captured decode graphs (opaque IDs -> VkGraph).
  std::mutex graphs_mutex;
  std::uint64_t next_graph_id = 1;
  std::unordered_map<std::uint64_t, std::unique_ptr<VkGraph>> graphs;

#ifdef __APPLE__
  // KosmicKrisp exposes heap import, but no external buffer handle support.
  // Both APIs place their view at byte zero of the same shared heap.
  bool import_slab(Slab& slab, VkMemoryPropertyFlags& props) {
    if (!metal) return false;
    constexpr auto type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = type;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    bi.size = slab.backing_size;
    bi.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    if (vkCreateBuffer(device, &bi, nullptr, &buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkImportMemoryMetalHandleInfoEXT handle{VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT};
    handle.handleType = type;
    void* view = rwkv::vk::metal_new_buffer(metal.get(), req.size, &handle.handle);
    VkMemoryMetalHandlePropertiesEXT info{VK_STRUCTURE_TYPE_MEMORY_METAL_HANDLE_PROPERTIES_EXT};
    if (view && metal_properties(device, type, handle.handle, &info) == VK_SUCCESS) {
      constexpr auto shared = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      const auto types = rwkv::vk::rank_memory_types(mem_props, req.memoryTypeBits & info.memoryTypeBits,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, shared, allow_shared_mem);
      VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &handle};
      flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
      for (auto index : types) {
        const auto& mt = mem_props.memoryTypes[index];
        if ((mt.propertyFlags & shared) != shared) continue;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, req.size, index};
        VkDeviceMemory memory;
        if (vkAllocateMemory(device, &ai, nullptr, &memory) != VK_SUCCESS) continue;
        if (vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS) {
          VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
          slab.base_bda = vkGetBufferDeviceAddress(device, &addr);
          slab.buffer = buffer;
          slab.memory = memory;
          slab.mtl_buffer = view;
          slab.backing_size = req.size;
          slab.heap_index = mt.heapIndex;
          props = mt.propertyFlags;
          return true;
        }
        vkFreeMemory(device, memory, nullptr);
      }
    }
    vkDestroyBuffer(device, buffer, nullptr);
    rwkv::vk::metal_release(view);
    return false;
  }

  bool resolve_metal_buffer(const void* ptr, std::size_t bytes, rwkv::vk::MetalBuffer& out) {
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    auto it = slabs_by_bda.upper_bound(addr);
    if (it == slabs_by_bda.begin()) return false;
    const auto& slab = *slabs[(--it)->second];
    const auto offset = addr - slab.base_bda;
    if (!slab.mtl_buffer || offset >= slab.size || bytes > slab.size - offset) return false;
    out = {slab.mtl_buffer, offset};
    return true;
  }
#endif

  void create_buffer_bda(std::uint64_t size, VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags mem_flags, VkMemoryPropertyFlags mem_prefer,
                         VkBuffer& out_buf, VkDeviceMemory& out_mem, std::uint64_t& out_bda,
                         bool allow_shared_fallback = false,
                         std::uint32_t* out_heap_index = nullptr,
                         VkMemoryPropertyFlags* out_mem_props = nullptr) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bi, nullptr, &out_buf) != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: vkCreateBuffer failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out_buf, &req);

    const auto candidates = rwkv::vk::rank_memory_types(
        mem_props, req.memoryTypeBits, mem_flags, mem_prefer, allow_shared_fallback);
    if (candidates.empty()) {
      vkDestroyBuffer(device, out_buf, nullptr);
      out_buf = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: no suitable memory type found");
    }

    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &afi;
    ai.allocationSize = req.size;
    bool allocated = false;
    std::uint32_t chosen_type = 0;
    for (std::uint32_t mem_type : candidates) {
      ai.memoryTypeIndex = mem_type;
      if (vkAllocateMemory(device, &ai, nullptr, &out_mem) == VK_SUCCESS) {
        chosen_type = mem_type;
        allocated = true;
        break;
      }
    }
    if (!allocated) {
      vkDestroyBuffer(device, out_buf, nullptr);
      out_buf = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: vkAllocateMemory failed");
    }
    if (vkBindBufferMemory(device, out_buf, out_mem, 0) != VK_SUCCESS) {
      vkDestroyBuffer(device, out_buf, nullptr);
      vkFreeMemory(device, out_mem, nullptr);
      out_buf = VK_NULL_HANDLE;
      out_mem = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: vkBindBufferMemory failed");
    }
    if (out_heap_index != nullptr) {
      *out_heap_index = mem_props.memoryTypes[chosen_type].heapIndex;
    }
    if (out_mem_props != nullptr) {
      *out_mem_props = mem_props.memoryTypes[chosen_type].propertyFlags;
    }
    VkBufferDeviceAddressInfo bdi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdi.buffer = out_buf;
    out_bda = vkGetBufferDeviceAddress(device, &bdi);
  }

  void create_staging() {
    staging_size = kStagingBufferSize;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = staging_size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bi, nullptr, &staging_buf) != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: create staging buffer failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, staging_buf, &req);
    // Prefer HOST_CACHED coherent RAM so CPU D2H readbacks (logits, tokens, state)
    // run at cached DRAM speed instead of uncached write-combining (USWC) speed.
    const auto candidates = rwkv::vk::rank_memory_types(
        mem_props, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (candidates.empty()) {
      vkDestroyBuffer(device, staging_buf, nullptr);
      staging_buf = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: no suitable staging memory type found");
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    bool allocated = false;
    for (std::uint32_t mem_type : candidates) {
      ai.memoryTypeIndex = mem_type;
      if (vkAllocateMemory(device, &ai, nullptr, &staging_mem) == VK_SUCCESS) {
        allocated = true;
        break;
      }
    }
    if (!allocated) {
      vkDestroyBuffer(device, staging_buf, nullptr);
      staging_buf = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: allocate staging memory failed");
    }
    if (vkBindBufferMemory(device, staging_buf, staging_mem, 0) != VK_SUCCESS) {
      vkDestroyBuffer(device, staging_buf, nullptr);
      vkFreeMemory(device, staging_mem, nullptr);
      staging_buf = VK_NULL_HANDLE;
      staging_mem = VK_NULL_HANDLE;
      throw std::runtime_error("rwkv-vulkan: bind staging memory failed");
    }
    if (vkMapMemory(device, staging_mem, 0, staging_size, 0, &staging_ptr) != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: map staging memory failed");
    }
  }

  void create_param_ring() {
    create_buffer_bda(
        kParamRingSize, 0,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        param_buf, param_mem, param_bda);
    void* mapped = nullptr;
    if (vkMapMemory(device, param_mem, 0, kParamRingSize, 0, &mapped) != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: map param ring failed");
    }
    param_ptr = static_cast<std::uint8_t*>(mapped);
  }

  void destroy_stream_handles(RwkvVkStream* s) {
    if (!s) return;
    for (int i = 0; i < 2; ++i) {
      if (s->qp[i] != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device, s->qp[i], nullptr);
        s->qp[i] = VK_NULL_HANDLE;
      }
      if (s->fence[i] != VK_NULL_HANDLE) {
        vkDestroyFence(device, s->fence[i], nullptr);
        s->fence[i] = VK_NULL_HANDLE;
      }
      if (s->pool[i] != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, s->pool[i], nullptr);
        s->pool[i] = VK_NULL_HANDLE;
      }
    }
  }

  void destroy_graph_handles(VkGraph* g) {
    if (!g) return;
    std::lock_guard<std::mutex> lk(g->wait_mutex);
    if (!device_lost.load(std::memory_order_acquire) &&
        g->submitted && g->fence != VK_NULL_HANDLE) {
      const VkResult wr = vkWaitForFences(device, 1, &g->fence, VK_TRUE, UINT64_MAX);
      if (wr == VK_ERROR_DEVICE_LOST) {
        device_lost.store(true, std::memory_order_release);
      }
      g->submitted = false;
    }
    if (g->param_buf != VK_NULL_HANDLE) {
      vkDestroyBuffer(device, g->param_buf, nullptr);
      g->param_buf = VK_NULL_HANDLE;
    }
    if (g->param_mem != VK_NULL_HANDLE) {
      if (g->param_ptr != nullptr) {
        vkUnmapMemory(device, g->param_mem);
      }
      vkFreeMemory(device, g->param_mem, nullptr);
      g->param_mem = VK_NULL_HANDLE;
    }
    g->param_ptr = nullptr;
    if (g->fence != VK_NULL_HANDLE) {
      vkDestroyFence(device, g->fence, nullptr);
      g->fence = VK_NULL_HANDLE;
    }
    if (g->prep_pool != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device, g->prep_pool, nullptr);
      g->prep_pool = VK_NULL_HANDLE;
    }
    if (g->pool != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device, g->pool, nullptr);
      g->pool = VK_NULL_HANDLE;
    }
  }

  void harvest_queries_locked(RwkvVkStream* s, int slot) {
    if (!profile_on || s->qp[slot] == VK_NULL_HANDLE || s->qp_used[slot] == 0) return;
    const std::uint32_t qcount = s->qp_used[slot];
    std::vector<std::uint64_t> ts(qcount, 0);
    const VkResult res = vkGetQueryPoolResults(
        device, s->qp[slot], 0, qcount, ts.size() * sizeof(std::uint64_t), ts.data(),
        sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (res == VK_SUCCESS) {
      std::lock_guard<std::mutex> plk(profile_mutex);
      const std::size_t n = std::min<std::size_t>(s->qp_names[slot].size(), qcount / 2);
      for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t t0 = ts[i * 2];
        const std::uint64_t t1 = ts[i * 2 + 1];
        const std::uint64_t delta_ns =
            (t1 >= t0) ? static_cast<std::uint64_t>(static_cast<double>(t1 - t0) * timestamp_period_ns) : 0;
        auto& st = profile_stats[s->qp_names[slot][i]];
        st.total_ns += delta_ns;
        st.count += 1;
      }
    }
    s->qp_used[slot] = 0;
    s->qp_names[slot].clear();
  }

  void profile_dump_locked(const char* tag) {
    std::vector<std::pair<std::string, ProfileStat>> rows;
    {
      std::lock_guard<std::mutex> plk(profile_mutex);
      if (profile_stats.empty()) return;
      rows.assign(profile_stats.begin(), profile_stats.end());
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a.second.total_ns > b.second.total_ns;
    });
    std::uint64_t total_ns = 0;
    std::uint64_t total_cnt = 0;
    for (const auto& [name, st] : rows) {
      total_ns += st.total_ns;
      total_cnt += st.count;
    }
    const double total_ms = static_cast<double>(total_ns) * 1e-6;
    std::fprintf(stderr,
                 "\n[rwkv-vulkan profile%s%s] total_gpu_ms=%.3f dispatches=%llu barriers=%llu\n",
                 tag ? ":" : "", tag ? tag : "", total_ms,
                 static_cast<unsigned long long>(total_cnt),
                 static_cast<unsigned long long>(profile_barriers.load(std::memory_order_relaxed)));
    const std::size_t limit = std::min<std::size_t>(rows.size(), 30);
    for (std::size_t i = 0; i < limit; ++i) {
      const auto& [name, st] = rows[i];
      const double ms = static_cast<double>(st.total_ns) * 1e-6;
      const double pct = total_ms > 0.0 ? (100.0 * ms / total_ms) : 0.0;
      const double avg_us = st.count > 0 ? (static_cast<double>(st.total_ns) * 1e-3 / st.count) : 0.0;
      std::fprintf(stderr, "  %8.3f ms (%5.1f%%)  count=%6llu  avg=%7.2f us  %s\n",
                   ms, pct, static_cast<unsigned long long>(st.count), avg_us, name.c_str());
    }
  }

  std::unique_ptr<RwkvVkStream> create_stream() {
    auto s = std::make_unique<RwkvVkStream>();
    s->ctx = this;
    s->cur = 0;
    for (int i = 0; i < 2; ++i) {
      VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      pi.queueFamilyIndex = queue_family;
      pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      if (vkCreateCommandPool(device, &pi, nullptr, &s->pool[i]) != VK_SUCCESS) {
        destroy_stream_handles(s.get());
        throw std::runtime_error("rwkv-vulkan: vkCreateCommandPool failed");
      }
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = s->pool[i];
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      if (vkAllocateCommandBuffers(device, &ai, &s->cmd[i]) != VK_SUCCESS) {
        destroy_stream_handles(s.get());
        throw std::runtime_error("rwkv-vulkan: vkAllocateCommandBuffers failed");
      }
      VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
      if (vkCreateFence(device, &fi, nullptr, &s->fence[i]) != VK_SUCCESS) {
        destroy_stream_handles(s.get());
        throw std::runtime_error("rwkv-vulkan: vkCreateFence failed");
      }
      if (profile_on) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = profile_max_queries;
        if (vkCreateQueryPool(device, &qi, nullptr, &s->qp[i]) != VK_SUCCESS &&
            profile_max_queries > 4096u) {
          profile_max_queries = 4096u;
          qi.queryCount = profile_max_queries;
          if (vkCreateQueryPool(device, &qi, nullptr, &s->qp[i]) != VK_SUCCESS) {
            s->qp[i] = VK_NULL_HANDLE;
          }
        }
      }
    }
    std::lock_guard<std::mutex> lk(streams_mutex);
    live_streams.push_back(s.get());
    return s;
  }

  VkCommandBuffer active_cmd_locked(RwkvVkStream* s) const {
    return s->capturing_graph ? s->capturing_graph->cmd : s->cmd[s->cur];
  }

  void wait_slot_locked(RwkvVkStream* s, int slot) {
    if (!s->submitted[slot]) return;
    const VkResult wr = vkWaitForFences(device, 1, &s->fence[slot], VK_TRUE, UINT64_MAX);
    check_vk(wr, "vkWaitForFences");
    s->submitted[slot] = false;
    vkResetFences(device, 1, &s->fence[slot]);
    if (s->slot_seq[slot] > s->completed_seq) s->completed_seq = s->slot_seq[slot];
    harvest_queries_locked(s, slot);
    vkResetCommandPool(device, s->pool[slot], 0);
  }

  // The NVIDIA driver can hit multi-millisecond stalls in hot compute
  // pipelines after several seconds of replay (Wave 47). This recording
  // hint also applies to eager dispatch. Fences still serialize reuse of
  // command buffers, scratch and the graph's updated inputs.
  VkCommandBufferUsageFlags compute_usage(bool replay) const {
    if (simultaneous_use) {
      return VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    }
    return replay ? 0u : VkCommandBufferUsageFlags{VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
  }

  void ensure_recording_locked(RwkvVkStream* s) {
    if (s->capturing_graph) return;
    if (s->recording) return;
    const int slot = s->cur;
    wait_slot_locked(s, slot);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = compute_usage(/*replay=*/false);
    vkBeginCommandBuffer(s->cmd[slot], &bi);
    if (profile_on && s->qp[slot] != VK_NULL_HANDLE) {
      vkCmdResetQueryPool(s->cmd[slot], s->qp[slot], 0, profile_max_queries);
      s->qp_used[slot] = 0;
      s->qp_names[slot].clear();
    }
    s->recording = true;
    s->bound_pipeline = VK_NULL_HANDLE;
    s->dispatches = 0;
  }

  // Device entry points must never be shared between ICDs.
  PFN_vkCmdPipelineBarrier2 barrier2 = nullptr;

  void emit_compute_barrier_locked(RwkvVkStream* s) {
    if (barrier2) {
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      dep.memoryBarrierCount = 1;
      dep.pMemoryBarriers = &mb;
      barrier2(active_cmd_locked(s), &dep);
      if (profile_on) profile_barriers.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        active_cmd_locked(s),
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    if (profile_on) profile_barriers.fetch_add(1, std::memory_order_relaxed);
  }

  void emit_transfer_barrier_locked(RwkvVkStream* s) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(
        active_cmd_locked(s),
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    if (profile_on) profile_barriers.fetch_add(1, std::memory_order_relaxed);
  }

  void emit_transfer_barrier_cmd(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void submit_locked(RwkvVkStream* s, bool wait_after, bool sync_decode = false) {
    if (s->capturing_graph) return;
    if (s->recording) {
      const int slot = s->cur;
      vkEndCommandBuffer(s->cmd[slot]);
      s->recording = false;
      s->bound_pipeline = VK_NULL_HANDLE;
      s->dispatches = 0;
      s->seq += 1;
      s->slot_seq[slot] = s->seq;
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &s->cmd[slot];
      {
        std::lock_guard<std::mutex> qlk(queue_mutex);
        vkResetFences(device, 1, &s->fence[slot]);
        const std::uint64_t sid = submit_counter.fetch_add(1, std::memory_order_relaxed);
        if (labels_on) std::fprintf(stderr, "[vk-submit #%llu] eager\n", static_cast<unsigned long long>(sid));
        check_vk(vkQueueSubmit(queue, 1, &si, s->fence[slot]), "vkQueueSubmit");
      }
      s->submitted[slot] = true;
      s->cur = 1 - slot;
    }
    if (wait_after) {
      const bool predict = sync_decode && decode_poll && !s->submitted[0] && !s->submitted[1];
      const int older = s->cur;
      const int newer = 1 - s->cur;
      wait_slot_locked(s, older);
      wait_slot_locked(s, newer);
      std::vector<VkFence> pending_fences;
      std::vector<VkGraph*> pending;
      std::vector<std::unique_lock<std::mutex>> locks;
      {
        std::lock_guard<std::mutex> glk(graphs_mutex);
        for (auto& [id, g] : graphs) {
          if (g && g->owner_stream == s && g->submitted && g->fence != VK_NULL_HANDLE) {
            // Pin each graph against cache eviction until its wait succeeds or unwinds.
            locks.emplace_back(g->wait_mutex);
            pending.push_back(g.get());
            pending_fences.push_back(g->fence);
          }
        }
      }
      if (predict && pending.size() == 1) {
        check_vk(pending.front()->decode_wait.wait(device, pending_fences.front()), "decode fence wait");
      } else if (!pending_fences.empty()) {
        check_vk(vkWaitForFences(device, static_cast<std::uint32_t>(pending_fences.size()),
                                 pending_fences.data(), VK_TRUE, UINT64_MAX),
                 "vkWaitForFences");
      }
      for (auto* g : pending) g->submitted = false;
    }
  }

  void sync_stream(RwkvVkStream* s, bool sync_decode = false) {
    std::lock_guard<std::mutex> lk(s->mutex);
    submit_locked(s, true, sync_decode);
  }

  void sync_all() {
    std::vector<RwkvVkStream*> copy;
    {
      std::lock_guard<std::mutex> lk(streams_mutex);
      copy = live_streams;
    }
    for (auto* s : copy) {
      sync_stream(s);
    }
    {
      std::lock_guard<std::mutex> qlk(queue_mutex);
      check_vk(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    }
    std::lock_guard<std::mutex> glk(graphs_mutex);
    for (auto& [id, g] : graphs) {
      if (g && g->submitted) {
        check_vk(vkWaitForFences(device, 1, &g->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        g->submitted = false;
      }
    }
  }

  bool any_stream_pending() {
    {
      std::lock_guard<std::mutex> lk(streams_mutex);
      for (auto* s : live_streams) {
        std::lock_guard<std::mutex> slk(s->mutex);
        if (s->recording || s->submitted[0] || s->submitted[1]) return true;
      }
    }
    std::lock_guard<std::mutex> glk(graphs_mutex);
    for (const auto& [id, g] : graphs) {
      if (g && g->submitted) return true;
    }
    return false;
  }

  bool resolve_bda(const void* ptr, VkBuffer& out_buf, std::uint64_t& out_offset) {
    const std::uint64_t addr = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
    if (addr == 0) return false;
    std::lock_guard<std::mutex> lk(alloc_mutex);
    auto it = slabs_by_bda.upper_bound(addr);
    if (it == slabs_by_bda.begin()) return false;
    --it;
    const Slab& slab = *slabs[it->second];
    if (addr >= slab.base_bda && addr < slab.base_bda + slab.size) {
      out_buf = slab.buffer;
      out_offset = addr - slab.base_bda;
      return true;
    }
    return false;
  }

  bool resolve_host_mapped_dst(const void* ptr, std::size_t bytes, void*& out_host_ptr) {
    const std::uint64_t addr = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
    if (addr == 0) return false;
    std::lock_guard<std::mutex> lk(alloc_mutex);
    auto it = slabs_by_bda.upper_bound(addr);
    if (it == slabs_by_bda.begin()) return false;
    --it;
    const Slab& slab = *slabs[it->second];
    if (slab.mapped_ptr != nullptr && addr >= slab.base_bda && addr < slab.base_bda + slab.size) {
      const std::uint64_t off = addr - slab.base_bda;
      if (bytes <= slab.size - off) {
        out_host_ptr = static_cast<std::uint8_t*>(slab.mapped_ptr) + off;
        return true;
      }
    }
    return false;
  }

  void* alloc_device(std::size_t raw_bytes) {
    if (raw_bytes == 0) raw_bytes = kAllocAlign;
    const std::uint64_t size = align_up(static_cast<std::uint64_t>(raw_bytes), kAllocAlign);
    if (size < raw_bytes) throw std::bad_alloc();
    std::lock_guard<std::mutex> lk(alloc_mutex);
    // Try existing non-dedicated slabs first.
    if (size <= kDefaultSlabSize / 2) {
      for (std::size_t si = 0; si < slabs.size(); ++si) {
        auto& slab = slabs[si];
        if (!slab || slab->dedicated) continue;
        for (std::size_t fi = 0; fi < slab->free_list.size(); ++fi) {
          if (slab->free_list[fi].size >= size) {
            const std::uint64_t off = slab->free_list[fi].offset;
            if (slab->free_list[fi].size == size) {
              slab->free_list.erase(slab->free_list.begin() + static_cast<std::ptrdiff_t>(fi));
            } else {
              slab->free_list[fi].offset += size;
              slab->free_list[fi].size -= size;
            }
            const std::uint64_t bda = slab->base_bda + off;
            allocs[bda] = {si, off, size};
            total_allocated_bytes += size;
            return reinterpret_cast<void*>(static_cast<std::uintptr_t>(bda));
          }
        }
      }
    }
    // Allocate a new slab.
    const bool dedicated = size > kDefaultSlabSize / 2;
    const std::uint64_t slab_size = dedicated ? size : kDefaultSlabSize;
    if (slab_size > UINT64_MAX - kSlabGuardBytes) throw std::bad_alloc();
    const std::uint64_t backing_size = slab_size + kSlabGuardBytes;
    auto slab = std::make_unique<Slab>();
    slab->size = slab_size;
    slab->backing_size = backing_size;
    slab->dedicated = dedicated;
    VkMemoryPropertyFlags chosen_mem_props = 0;
#ifdef __APPLE__
    if (!import_slab(*slab, chosen_mem_props))
#endif
    {
      create_buffer_bda(
          backing_size, 0,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
          slab->buffer, slab->memory, slab->base_bda,
          allow_shared_mem, &slab->heap_index, &chosen_mem_props);
    }
    constexpr VkMemoryPropertyFlags kHostCoherentVis =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!caps.discrete && sizeof(void*) >= 8 &&
        (chosen_mem_props & kHostCoherentVis) == kHostCoherentVis) {
      if (vkMapMemory(device, slab->memory, 0, backing_size, 0, &slab->mapped_ptr) != VK_SUCCESS) {
        slab->mapped_ptr = nullptr;
      }
    }
    // Keep live slab indices stable without growing the table on every burst.
    const auto hole = std::find(slabs.begin(), slabs.end(), nullptr);
    const std::size_t si = static_cast<std::size_t>(hole - slabs.begin());
    const std::uint64_t bda = slab->base_bda;
    const std::uint32_t heap_idx = slab->heap_index;
    const auto allocated_size = slab->backing_size;
    if (slab_size > size) {
      slab->free_list.push_back({size, slab_size - size});
    }
    slabs_by_bda[bda] = si;
    if (hole == slabs.end()) {
      slabs.push_back(std::move(slab));
    } else {
      *hole = std::move(slab);
    }
    allocs[bda] = {si, 0, size};
    total_allocated_bytes += size;
    total_slab_bytes += allocated_size;
    if (heap_idx < VK_MAX_MEMORY_HEAPS) {
      heap_slab_bytes[heap_idx] += allocated_size;
    }
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(bda));
  }

  void free_device(void* ptr) {
    if (!ptr) return;
    const std::uint64_t bda = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
    if (!device_lost.load(std::memory_order_acquire) && any_stream_pending()) {
      sync_all();
    }
    std::lock_guard<std::mutex> lk(alloc_mutex);
    auto it = allocs.find(bda);
    if (it == allocs.end()) return;
    const AllocRecord rec = it->second;
    allocs.erase(it);
    total_allocated_bytes -= rec.size;
    auto& slab = slabs[rec.slab_index];
    if (!slab) return;
    if (!slab->dedicated && !return_range(*slab, rec)) return;
    slabs_by_bda.erase(slab->base_bda);
    total_slab_bytes -= slab->backing_size;
    if (slab->heap_index < VK_MAX_MEMORY_HEAPS) {
      heap_slab_bytes[slab->heap_index] =
          heap_slab_bytes[slab->heap_index] > slab->backing_size
              ? heap_slab_bytes[slab->heap_index] - slab->backing_size
              : 0;
    }
    vkDestroyBuffer(device, slab->buffer, nullptr);
    if (slab->mapped_ptr != nullptr) {
      vkUnmapMemory(device, slab->memory);
      slab->mapped_ptr = nullptr;
    }
    vkFreeMemory(device, slab->memory, nullptr);
    slab.reset();
  }

  // The guard is not allocatable. A single free range spanning the logical
  // slab means the last suballocation is gone and we can return it to Vulkan.
  static bool return_range(Slab& slab, const AllocRecord& rec) {
    // Insert into sorted free-list and coalesce neighbors.
    auto& fl = slab.free_list;
    FreeRange nr{rec.offset, rec.size};
    auto pos = std::lower_bound(fl.begin(), fl.end(), nr.offset,
                                [](const FreeRange& r, std::uint64_t off) { return r.offset < off; });
    pos = fl.insert(pos, nr);
    if (pos + 1 != fl.end() && pos->offset + pos->size == (pos + 1)->offset) {
      pos->size += (pos + 1)->size;
      fl.erase(pos + 1);
    }
    if (pos != fl.begin() && (pos - 1)->offset + (pos - 1)->size == pos->offset) {
      (pos - 1)->size += pos->size;
      fl.erase(pos);
    }
    return fl.size() == 1 && fl.front().offset == 0 && fl.front().size == slab.size;
  }

  void destroy_all() {
    if (device == VK_NULL_HANDLE) return;
    if (!device_lost.load(std::memory_order_acquire)) {
      try {
        sync_all();
      } catch (...) {
      }
      if (!device_lost.load(std::memory_order_acquire)) {
        auto wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(
            vkGetDeviceProcAddr(device, "vkDeviceWaitIdle"));
        if (!wait_idle) return;
        std::lock_guard<std::mutex> qlk(queue_mutex);
        const VkResult result = wait_idle(device);
        if (result == VK_ERROR_DEVICE_LOST) {
          device_lost.store(true, std::memory_order_release);
        } else if (result != VK_SUCCESS) {
          std::fprintf(stderr, "vkDeviceWaitIdle failed (%d), retaining Vulkan resources\n",
                       static_cast<int>(result));
          return;
        }
      }
    }
    if (profile_on) {
      profile_dump_locked("exit");
    }
    {
      std::lock_guard<std::mutex> glk(graphs_mutex);
      for (auto& [id, g] : graphs) {
        destroy_graph_handles(g.get());
      }
      graphs.clear();
    }
    {
      std::vector<RwkvVkStream*> remaining;
      {
        std::lock_guard<std::mutex> lk(streams_mutex);
        remaining = live_streams;
        live_streams.clear();
      }
      for (auto* s : remaining) {
        destroy_stream_handles(s);
        if (s != default_stream.get()) {
          s->ctx = nullptr;
        }
      }
    }
    default_stream.reset();
    for (auto& [k, p] : fast_pipelines) {
      if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, p.pipeline, nullptr);
      if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, p.layout, nullptr);
    }
    fast_pipelines.clear();
    for (auto& [k, p] : pipelines) {
      if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, p.pipeline, nullptr);
      if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, p.layout, nullptr);
    }
    pipelines.clear();
    if (pipeline_cache != VK_NULL_HANDLE) {
      vkDestroyPipelineCache(device, pipeline_cache, nullptr);
      pipeline_cache = VK_NULL_HANDLE;
    }
    if (param_buf != VK_NULL_HANDLE) {
      vkDestroyBuffer(device, param_buf, nullptr);
      param_buf = VK_NULL_HANDLE;
    }
    if (param_mem != VK_NULL_HANDLE) {
      if (param_ptr != nullptr) {
        vkUnmapMemory(device, param_mem);
        param_ptr = nullptr;
      }
      vkFreeMemory(device, param_mem, nullptr);
      param_mem = VK_NULL_HANDLE;
    }
    if (staging_buf != VK_NULL_HANDLE) {
      vkDestroyBuffer(device, staging_buf, nullptr);
      staging_buf = VK_NULL_HANDLE;
    }
    if (staging_mem != VK_NULL_HANDLE) {
      if (staging_ptr != nullptr) {
        vkUnmapMemory(device, staging_mem);
        staging_ptr = nullptr;
      }
      vkFreeMemory(device, staging_mem, nullptr);
      staging_mem = VK_NULL_HANDLE;
    }
    for (auto& slab : slabs) {
      if (!slab) continue;
      if (slab->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, slab->buffer, nullptr);
      if (slab->memory != VK_NULL_HANDLE) {
        if (slab->mapped_ptr != nullptr) {
          vkUnmapMemory(device, slab->memory);
          slab->mapped_ptr = nullptr;
        }
        vkFreeMemory(device, slab->memory, nullptr);
      }
    }
    slabs.clear();
    slabs_by_bda.clear();
    allocs.clear();
    total_allocated_bytes = 0;
    total_slab_bytes = 0;
    std::fill(std::begin(heap_slab_bytes), std::end(heap_slab_bytes), 0ull);
    vkDestroyDevice(device, nullptr);
    device = VK_NULL_HANDLE;
    // `instance` is owned by GlobalState::enum_instance (destroyed after contexts.clear()).
    instance = VK_NULL_HANDLE;
  }

  ~VkCtx() { destroy_all(); }
};

struct GlobalState {
  std::mutex mutex;
  bool initialized = false;
  VkInstance enum_instance = VK_NULL_HANDLE;
  std::vector<VkPhysicalDevice> exposed_devices;
  std::vector<std::unique_ptr<VkCtx>> contexts;

  GlobalState() { g_state_alive.store(true, std::memory_order_release); }

  void shutdown() {
    std::lock_guard<std::mutex> lk(mutex);
    g_state_alive.store(false, std::memory_order_release);
    // Keep the parent instance alive too if a device could still be busy at exit.
    for (auto& ctx : contexts) {
      if (!ctx) continue;
      ctx->destroy_all();
      if (ctx->device != VK_NULL_HANDLE) {
        ctx.release();
        enum_instance = VK_NULL_HANDLE;
      }
    }
    contexts.clear();
    if (enum_instance != VK_NULL_HANDLE) {
      vkDestroyInstance(enum_instance, nullptr);
      enum_instance = VK_NULL_HANDLE;
    }
    initialized = false;
  }

  ~GlobalState() { shutdown(); }

  std::uint32_t instance_api = VK_API_VERSION_1_2;

  void ensure_enumerated() {
    if (initialized) return;
    std::string error;
    if (!mi::vk::load_vulkan(&error)) {
      throw std::runtime_error(error);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "rwkv_lightning_vulkan";
    auto enumerate_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    std::uint32_t loader = 0;
    if (!enumerate_version || enumerate_version(&loader) != VK_SUCCESS || loader < VK_API_VERSION_1_2)
      throw std::runtime_error("rwkv-vulkan: Vulkan 1.2 or newer is required");
    if (!env_true("RWKV_VULKAN_DISABLE_VK14"))
      instance_api = std::min(loader, VK_API_VERSION_1_4);
    app.apiVersion = instance_api;
    std::vector<const char*> inst_exts;
    if (env_true("RWKV_VULKAN_LABELS")) {
      auto enum_inst_ext = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
          vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
      std::uint32_t ie_count = 0;
      if (enum_inst_ext &&
          enum_inst_ext(nullptr, &ie_count, nullptr) == VK_SUCCESS && ie_count > 0) {
        std::vector<VkExtensionProperties> ie(ie_count);
        enum_inst_ext(nullptr, &ie_count, ie.data());
        for (const auto& e : ie) {
          if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
            inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            break;
          }
        }
      }
    }
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = static_cast<std::uint32_t>(inst_exts.size());
    ci.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
    if (vkCreateInstance(&ci, nullptr, &enum_instance) != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: vkCreateInstance failed");
    }
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(enum_instance, &count, nullptr);
    std::vector<VkPhysicalDevice> all(count);
    vkEnumeratePhysicalDevices(enum_instance, &count, all.data());

    const bool allow_igpu = env_true("RWKV_VULKAN_ALLOW_INTEGRATED");
    std::vector<VkPhysicalDevice> discrete;
    std::vector<VkPhysicalDevice> usable;
    for (VkPhysicalDevice pd : all) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(pd, &props);
      if (props.apiVersion < VK_API_VERSION_1_2) continue;
#if defined(__APPLE__)
      // Explicit manifests and system-wide ICD discovery can expose several drivers.
      VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
      VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
      vkGetPhysicalDeviceProperties2(pd, &properties);
      if (std::strcmp(driver.driverName, "KosmicKrisp") != 0) continue;
#endif
      VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
      VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
      vkGetPhysicalDeviceFeatures2(pd, &f2);
      if (!v12.bufferDeviceAddress || !f2.features.shaderInt64) continue;
      usable.push_back(pd);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        discrete.push_back(pd);
      }
    }
    // Strictly prefer discrete GPUs and exclude integrated GPUs (e.g. AMD iGPU) when a discrete GPU exists.
    exposed_devices = (!allow_igpu && !discrete.empty()) ? discrete : usable;
    contexts.resize(exposed_devices.size());
    initialized = true;
  }

  VkCtx* get_ctx(int device_idx = -1) {
    std::lock_guard<std::mutex> lk(mutex);
    ensure_enumerated();
    if (exposed_devices.empty()) {
#if defined(__APPLE__)
      throw std::runtime_error("rwkv-vulkan: no usable KosmicKrisp device, check VK_DRIVER_FILES");
#else
      throw std::runtime_error("rwkv-vulkan: no usable Vulkan device with BDA + int64");
#endif
    }
    const int idx = device_idx >= 0 ? device_idx : g_current_device;
    if (idx < 0 || static_cast<std::size_t>(idx) >= exposed_devices.size()) {
      throw std::runtime_error("rwkv-vulkan: invalid device index " + std::to_string(idx));
    }
    if (contexts[idx]) return contexts[idx].get();

    auto ctx = std::make_unique<VkCtx>();
    ctx->instance = enum_instance;
    ctx->physical = exposed_devices[idx];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx->physical, &props);
    vkGetPhysicalDeviceMemoryProperties(ctx->physical, &ctx->mem_props);

    const auto api = std::min(instance_api, props.apiVersion);
    ctx->caps.vk14 = api >= VK_API_VERSION_1_4;
    ctx->caps.device_name = props.deviceName;
    ctx->caps.vendor_id = props.vendorID;
    ctx->caps.device_id = props.deviceID;
    ctx->caps.discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    ctx->allow_shared_mem = rwkv::vk::resolve_allow_shared_mem(
        ctx->caps.discrete, std::getenv("RWKV_VULKAN_SHARED_MEM"));
    ctx->caps.shared_memory_bytes = props.limits.maxComputeSharedMemorySize;
    ctx->caps.max_push_constant_size = props.limits.maxPushConstantsSize;
    ctx->caps.max_wg_size_x = std::min(props.limits.maxComputeWorkGroupSize[0],
                                       props.limits.maxComputeWorkGroupInvocations);
    for (int i = 0; i < 3; ++i) ctx->caps.max_wg_count[i] = props.limits.maxComputeWorkGroupCount[i];
    ctx->timestamp_period_ns = props.limits.timestampPeriod > 0.0f ? props.limits.timestampPeriod : 1.0f;
    ctx->profile_on = env_true("RWKV_VULKAN_PROFILE");
    // Apple AGX Metal limits MTLCounterHeap to 4096 timestamp queries.
    if (ctx->caps.vendor_id == 0x106b) {
      ctx->profile_max_queries = std::min(kProfileMaxQueries, 4096u);
    }
    ctx->pipeline_stats_on = env_true("RWKV_VULKAN_PIPELINE_STATS");
    ctx->labels_on = env_true("RWKV_VULKAN_LABELS");
    const bool nvidia_discrete = ctx->caps.discrete && ctx->caps.vendor_id == 0x10de;
    ctx->simultaneous_use = nvidia_discrete && env_true("RWKV_VULKAN_SIMULTANEOUS_USE");
#if defined(__linux__)
    ctx->decode_poll = nvidia_discrete && env_true("RWKV_VULKAN_DECODE_POLL") &&
                       !env_true("RWKV_VULKAN_DISABLE_DECODE_POLL");
#endif

    // Query queue family.
    std::uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &qf_count, qfs.data());
    std::uint32_t best_qf = qf_count;
    for (std::uint32_t i = 0; i < qf_count; ++i) {
      if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
        best_qf = i;
        break;
      }
    }
    if (best_qf == qf_count) {
      throw std::runtime_error("rwkv-vulkan: no compute queue family on " + ctx->caps.device_name);
    }
    ctx->queue_family = best_qf;

    // Query properties & features.
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceSubgroupProperties sg_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    // The promoted properties have the same layout on core 1.3 and EXT.
    const bool core13 = api >= VK_API_VERSION_1_3;
    const bool has_size_control = core13 || has_ext(ctx->physical, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    VkPhysicalDeviceSubgroupSizeControlProperties sizes{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    ctx->has_pci_bus_info = has_ext(ctx->physical, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    ctx->has_memory_budget = has_ext(ctx->physical, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    props2.pNext = &driver;
    driver.pNext = &sg_props;
    if (has_size_control) {
      sg_props.pNext = &sizes;
      if (ctx->has_pci_bus_info) sizes.pNext = &pci_props;
    } else if (ctx->has_pci_bus_info) {
      sg_props.pNext = &pci_props;
    }
    vkGetPhysicalDeviceProperties2(ctx->physical, &props2);
    ctx->caps.subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32;
    ctx->caps.subgroup_ballot =
        (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    ctx->caps.subgroup_shuffle =
        (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    ctx->caps.subgroup_arithmetic =
        (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    if (has_size_control) {
      ctx->caps.min_subgroup = sizes.minSubgroupSize;
      ctx->caps.max_subgroup = sizes.maxSubgroupSize;
    }
    if (ctx->has_pci_bus_info) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x",
                    pci_props.pciDomain, pci_props.pciBus, pci_props.pciDevice, pci_props.pciFunction);
      ctx->pci_bus_id = buf;
    }

    // Query SM / CU count when vendor shader-core property extension is exposed.
    if (has_ext(ctx->physical, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) {
      VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm_props{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
      VkPhysicalDeviceProperties2 sm_p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sm_props};
      vkGetPhysicalDeviceProperties2(ctx->physical, &sm_p2);
      ctx->caps.sm_count = sm_props.shaderSMCount;
    } else if (has_ext(ctx->physical, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) {
      VkPhysicalDeviceShaderCorePropertiesAMD amd_props{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
      VkPhysicalDeviceProperties2 amd_p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &amd_props};
      vkGetPhysicalDeviceProperties2(ctx->physical, &amd_p2);
      ctx->caps.sm_count = amd_props.shaderEngineCount * amd_props.shaderArraysPerEngineCount *
                           amd_props.computeUnitsPerShaderArray;
    }

    const bool has_coop_ext = has_ext(ctx->physical, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features q_v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features q_v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features q_v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures q_sizes{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    q_v11.pNext = &q_v12;
    if (core13) {
      q_v12.pNext = &q_v13;
      if (has_coop_ext) q_v13.pNext = &q_coop;
    } else if (has_size_control) {
      q_v12.pNext = &q_sizes;
      if (has_coop_ext) q_sizes.pNext = &q_coop;
    }
    const bool has_fma = ctx->caps.vk14 && has_ext(ctx->physical, VK_KHR_SHADER_FMA_EXTENSION_NAME);
    VkPhysicalDeviceShaderFmaFeaturesKHR fma{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR};
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR hints{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR};
    if (ctx->caps.vk14) {
      hints.pNext = q_v13.pNext;
      q_v13.pNext = &hints;
      if (has_fma) {
        fma.pNext = hints.pNext;
        hints.pNext = &fma;
      }
    }
    VkPhysicalDeviceFeatures2 q_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q_v11};
    vkGetPhysicalDeviceFeatures2(ctx->physical, &q_f2);

    ctx->caps.shader_f16 = (q_v12.shaderFloat16 != 0);
    ctx->caps.storage_16bit = (q_v11.storageBuffer16BitAccess != 0);
    ctx->caps.shader_i8 = (q_v12.shaderInt8 != 0);
    ctx->caps.storage_8bit = (q_v12.storageBuffer8BitAccess != 0);
    ctx->caps.subgroup_size_control =
        ((core13 ? q_v13.subgroupSizeControl : q_sizes.subgroupSizeControl) &&
         (core13 ? q_v13.computeFullSubgroups : q_sizes.computeFullSubgroups) &&
         sizes.minSubgroupSize <= 32 && sizes.maxSubgroupSize >= 32 &&
         (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);

    const bool disable_coop = rwkv::vk::coop_disabled_by_env();
    bool enable_coop = false;
    // Tier 2 cooperative-matrix GEMMs use up to 256 invocations (8 subgroups of 32)
    // and 30 KiB of shared memory for the baseline 64x128 / W8A16 tiles.
    if (!disable_coop && has_coop_ext && q_coop.cooperativeMatrix && ctx->caps.shader_f16 &&
        ctx->caps.storage_16bit && q_v12.vulkanMemoryModel && ctx->caps.subgroup_size_control &&
        ctx->caps.shared_memory_bytes >= 30720u && ctx->caps.max_wg_size_x >= 256u &&
        sizes.maxComputeWorkgroupSubgroups >= 8u) {
      auto query_coop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
          vkGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
      if (query_coop) {
        std::uint32_t sc = 0;
        if (query_coop(ctx->physical, &sc, nullptr) == VK_SUCCESS && sc > 0) {
          std::vector<VkCooperativeMatrixPropertiesKHR> shapes(sc);
          for (auto& s : shapes) s.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          if (query_coop(ctx->physical, &sc, shapes.data()) == VK_SUCCESS) {
            for (const auto& s : shapes) {
              if (s.MSize == 16 && s.NSize == 16 && s.scope == VK_SCOPE_SUBGROUP_KHR &&
                  !s.saturatingAccumulation) {
                if (s.KSize == 16 && s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                  ctx->caps.coop_f16 = true;
                }
                if (ctx->caps.shader_i8 && ctx->caps.storage_8bit &&
                    s.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    s.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    s.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    s.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                  if (s.KSize == 32) {
                    ctx->caps.coop_int8 = true;
                    ctx->caps.coop_int8_k = 32;
                  } else if (s.KSize == 16 && ctx->caps.coop_int8_k < 16) {
                    ctx->caps.coop_int8 = true;
                    ctx->caps.coop_int8_k = 16;
                  }
                }
              }
            }
          }
        }
      }
      enable_coop = ctx->caps.coop_f16 || ctx->caps.coop_int8;
    }

    const bool has_cm2_ext = core13 && has_ext(ctx->physical, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    bool enable_cm2 = false;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV q_cm2{};
    q_cm2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    VkPhysicalDeviceCooperativeMatrix2PropertiesNV cm2_props{};
    cm2_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV;
    if (!disable_coop && !rwkv::vk::coop2_disabled_by_env() && enable_coop && has_cm2_ext) {
      VkPhysicalDeviceFeatures2 cm2_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q_cm2};
      vkGetPhysicalDeviceFeatures2(ctx->physical, &cm2_f2);
      VkPhysicalDeviceProperties2 cm2_p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cm2_props};
      vkGetPhysicalDeviceProperties2(ctx->physical, &cm2_p2);
      if (q_cm2.cooperativeMatrixWorkgroupScope &&
          q_cm2.cooperativeMatrixFlexibleDimensions &&
          q_cm2.cooperativeMatrixConversions &&
          q_cm2.cooperativeMatrixPerElementOperations &&
          q_cm2.cooperativeMatrixTensorAddressing) {
        ctx->caps.coop_mat2 = true;
        ctx->caps.cm2_max_wg_size = cm2_props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
        ctx->caps.cm2_max_dim = cm2_props.cooperativeMatrixFlexibleDimensionsMaxDimension;
        enable_cm2 = true;
      }
    }

    // Build device create feature chain.
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV e_cm2{};
    e_cm2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR e_coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    e_coop.cooperativeMatrix = enable_coop ? VK_TRUE : VK_FALSE;
    if (enable_cm2) {
      e_cm2.cooperativeMatrixWorkgroupScope = q_cm2.cooperativeMatrixWorkgroupScope;
      e_cm2.cooperativeMatrixFlexibleDimensions = q_cm2.cooperativeMatrixFlexibleDimensions;
      e_cm2.cooperativeMatrixReductions = q_cm2.cooperativeMatrixReductions;
      e_cm2.cooperativeMatrixConversions = q_cm2.cooperativeMatrixConversions;
      e_cm2.cooperativeMatrixPerElementOperations = q_cm2.cooperativeMatrixPerElementOperations;
      e_cm2.cooperativeMatrixTensorAddressing = q_cm2.cooperativeMatrixTensorAddressing;
      e_cm2.cooperativeMatrixBlockLoads = q_cm2.cooperativeMatrixBlockLoads;
      e_coop.pNext = &e_cm2;
    }
    VkPhysicalDeviceVulkan13Features e_v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e_v13.subgroupSizeControl = ctx->caps.subgroup_size_control ? VK_TRUE : VK_FALSE;
    e_v13.computeFullSubgroups = ctx->caps.subgroup_size_control ? VK_TRUE : VK_FALSE;
    if (enable_coop) e_v13.pNext = &e_coop;

    e_v13.maintenance4 = q_v13.maintenance4;  // SPIR-V 1.6 LocalSizeId
    if (ctx->caps.vk14) {
      e_v13.synchronization2 = q_v13.synchronization2;
      ctx->caps.expect_assume = hints.shaderExpectAssume && q_v13.maintenance4;
      if (ctx->caps.expect_assume) {
        hints.pNext = e_v13.pNext;
        e_v13.pNext = &hints;
      }
      ctx->caps.fma16 = has_fma && fma.shaderFmaFloat16 && ctx->caps.shader_f16;
      if (ctx->caps.fma16) {
        fma.shaderFmaFloat32 = fma.shaderFmaFloat64 = VK_FALSE;
        fma.pNext = e_v13.pNext;
        e_v13.pNext = &fma;
      }
    }

    VkPhysicalDeviceVulkan12Features e_v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    e_v12.bufferDeviceAddress = VK_TRUE;
    e_v12.shaderFloat16 = ctx->caps.shader_f16 ? VK_TRUE : VK_FALSE;
    e_v12.shaderInt8 = ctx->caps.shader_i8 ? VK_TRUE : VK_FALSE;
    e_v12.storageBuffer8BitAccess = ctx->caps.storage_8bit ? VK_TRUE : VK_FALSE;
    e_v12.vulkanMemoryModel = q_v12.vulkanMemoryModel ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceSubgroupSizeControlFeatures e_sizes{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    if (core13) {
      e_v12.pNext = &e_v13;
    } else if (ctx->caps.subgroup_size_control) {
      e_sizes.subgroupSizeControl = e_sizes.computeFullSubgroups = VK_TRUE;
      if (enable_coop) e_sizes.pNext = &e_coop;
      e_v12.pNext = &e_sizes;
    }

    VkPhysicalDeviceVulkan11Features e_v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &e_v12};
    e_v11.storageBuffer16BitAccess = ctx->caps.storage_16bit ? VK_TRUE : VK_FALSE;

    const bool enable_pipe_stats =
        ctx->pipeline_stats_on &&
        has_ext(ctx->physical, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR e_pipe_stats{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    e_pipe_stats.pipelineExecutableInfo = VK_TRUE;

    VkPhysicalDeviceFeatures2 e_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &e_v11};
    e_f2.features.shaderInt64 = VK_TRUE;
    e_f2.features.shaderInt16 = q_f2.features.shaderInt16 ? VK_TRUE : VK_FALSE;
    if (enable_pipe_stats) {
      // Append at head of pNext chain.
      e_pipe_stats.pNext = e_f2.pNext;
      e_f2.pNext = &e_pipe_stats;
    }

    std::vector<const char*> exts;
    if (!core13 && ctx->caps.subgroup_size_control) exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    if (ctx->caps.fma16) exts.push_back(VK_KHR_SHADER_FMA_EXTENSION_NAME);
    if (enable_coop) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (enable_cm2) exts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    if (ctx->has_memory_budget) exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (ctx->has_pci_bus_info) exts.push_back(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    if (enable_pipe_stats) exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

    const char* metal_log = "0";
#ifdef __APPLE__
    const char* mode = std::getenv("RWKV_VULKAN_METAL_MATMUL_MODE");
    bool enable_metal = false;
    if (!env_true("RWKV_VULKAN_DISABLE_METAL_MATMUL") && (!mode || std::strcmp(mode, "off")) &&
        ctx->caps.apple_tier3() && has_ext(ctx->physical, VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME)) {
      auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
          vkGetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceExternalBufferProperties"));
      VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
      bi.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT;
      VkExternalBufferProperties ep{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
      if (query) query(ctx->physical, &bi, &ep);
      const auto features = ep.externalMemoryProperties.externalMemoryFeatures;
      enable_metal = (features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) &&
                     !(features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
      if (enable_metal) exts.push_back(VK_EXT_EXTERNAL_MEMORY_METAL_EXTENSION_NAME);
    }
#endif
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e_f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<std::uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    auto result = vkCreateDevice(ctx->physical, &dci, nullptr, &ctx->device);
#ifdef __APPLE__
    if (result != VK_SUCCESS && enable_metal) {
      // The optional Metal extension was appended last.
      enable_metal = false;
      --dci.enabledExtensionCount;
      result = vkCreateDevice(ctx->physical, &dci, nullptr, &ctx->device);
    }
#endif
    if (result != VK_SUCCESS) {
      throw std::runtime_error("rwkv-vulkan: vkCreateDevice failed on " + ctx->caps.device_name);
    }
#ifdef __APPLE__
    if (enable_metal) {
      ctx->metal_properties = reinterpret_cast<PFN_vkGetMemoryMetalHandlePropertiesEXT>(
          vkGetDeviceProcAddr(ctx->device, "vkGetMemoryMetalHandlePropertiesEXT"));
      if (ctx->metal_properties && vkGetDeviceProcAddr(ctx->device, "vkGetMemoryMetalHandleEXT"))
        ctx->metal.reset(rwkv::vk::metal_create(props.deviceName, mode));
      metal_log = rwkv::vk::metal_status(ctx->metal.get());
      ctx->caps.metal_rank_in = rwkv::vk::metal_has_rank_in(ctx->metal.get());
      ctx->caps.metal_min_rows = rwkv::vk::metal_min_rows(ctx->metal.get(), mode);
    }
#endif
    if (e_v13.synchronization2)
      ctx->barrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(
          vkGetDeviceProcAddr(ctx->device, "vkCmdPipelineBarrier2"));
    ctx->caps.sync2 = ctx->barrier2 != nullptr;
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    if (ctx->labels_on) {
      ctx->fn_begin_label = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
          vkGetInstanceProcAddr(ctx->instance, "vkCmdBeginDebugUtilsLabelEXT"));
      ctx->fn_end_label = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
          vkGetInstanceProcAddr(ctx->instance, "vkCmdEndDebugUtilsLabelEXT"));
    }
    if (enable_pipe_stats) {
      ctx->fn_exec_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
          vkGetDeviceProcAddr(ctx->device, "vkGetPipelineExecutablePropertiesKHR"));
      ctx->fn_exec_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
          vkGetDeviceProcAddr(ctx->device, "vkGetPipelineExecutableStatisticsKHR"));
    } else {
      ctx->pipeline_stats_on = false;
    }

    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (vkCreatePipelineCache(ctx->device, &pcci, nullptr, &ctx->pipeline_cache) != VK_SUCCESS) {
      ctx->pipeline_cache = VK_NULL_HANDLE;
    }

    ctx->create_staging();
    ctx->create_param_ring();
    ctx->default_stream = ctx->create_stream();

    if (ctx->caps.coop_mat2) {
      std::fprintf(stderr,
                   "[rwkv-vulkan] device %d: %s (discrete=%d, shared_mem=%d, sm=%u, coop_f16=%d, coop_int8=%d(k=%u), coop_mat2=1, cm2_wg=%u, cm2_dim=%u, f16=%d, i8=%d, sg=%u, smem=%u B, pci=%s, driver=%s, api=%u.%u.%u, vk14=%d, sync2=%d, fma16=%d, hints=%d, metal_matmul=%s)\n",
                   idx, ctx->caps.device_name.c_str(), ctx->caps.discrete ? 1 : 0,
                   ctx->allow_shared_mem ? 1 : 0, ctx->caps.sm_count,
                   ctx->caps.coop_f16 ? 1 : 0, ctx->caps.coop_int8 ? 1 : 0, ctx->caps.coop_int8_k,
                   ctx->caps.cm2_max_wg_size, ctx->caps.cm2_max_dim,
                   ctx->caps.shader_f16 ? 1 : 0, ctx->caps.shader_i8 ? 1 : 0,
                   ctx->caps.subgroup_size, ctx->caps.shared_memory_bytes,
                   ctx->pci_bus_id.empty() ? "n/a" : ctx->pci_bus_id.c_str(), driver.driverName,
                   VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
                   VK_API_VERSION_PATCH(props.apiVersion), ctx->caps.vk14, ctx->caps.sync2,
                   ctx->caps.fma16, ctx->caps.expect_assume, metal_log);
    } else {
      std::fprintf(stderr,
                   "[rwkv-vulkan] device %d: %s (discrete=%d, shared_mem=%d, sm=%u, coop_f16=%d, coop_int8=%d(k=%u), coop_mat2=0, f16=%d, i8=%d, sg=%u, smem=%u B, pci=%s, driver=%s, api=%u.%u.%u, vk14=%d, sync2=%d, fma16=%d, hints=%d, metal_matmul=%s)\n",
                   idx, ctx->caps.device_name.c_str(), ctx->caps.discrete ? 1 : 0,
                   ctx->allow_shared_mem ? 1 : 0, ctx->caps.sm_count,
                   ctx->caps.coop_f16 ? 1 : 0, ctx->caps.coop_int8 ? 1 : 0, ctx->caps.coop_int8_k,
                   ctx->caps.shader_f16 ? 1 : 0, ctx->caps.shader_i8 ? 1 : 0,
                   ctx->caps.subgroup_size, ctx->caps.shared_memory_bytes,
                   ctx->pci_bus_id.empty() ? "n/a" : ctx->pci_bus_id.c_str(), driver.driverName,
                   VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
                   VK_API_VERSION_PATCH(props.apiVersion), ctx->caps.vk14, ctx->caps.sync2,
                   ctx->caps.fma16, ctx->caps.expect_assume, metal_log);
    }

    contexts[idx] = std::move(ctx);
    return contexts[idx].get();
  }
};

GlobalState& g_state() {
  // Ensure the Vulkan loader & driver initialize before `s` is registered for teardown,
  // so driver cleanup never runs ahead of GlobalState::~GlobalState().
  (void)mi::vk::load_vulkan(nullptr);
  static GlobalState s;
  return s;
}

void atexit_shutdown_vulkan() {
  if (g_state_alive.load(std::memory_order_acquire)) {
    g_state().shutdown();
  }
}

#if defined(__linux__) && defined(__GLIBC__)
// NVVM may lazily register process destructors on its compiler workers
// on any tier, even after pipeline creation returns. On glibc the exiting
// thread's TLS destructors run before the process exit list. Put device
// teardown back at the front of that list so vkDestroyDevice can join the
// workers while compiler globals are still alive. Never tear down the
// process-wide device on a worker's exit.
struct LateVulkanExit {
  ~LateVulkanExit() {
    if (::syscall(SYS_gettid) == ::getpid() && g_state_alive.load(std::memory_order_acquire)) {
      std::atexit(&atexit_shutdown_vulkan);
    }
  }
};
#endif

RwkvVkStream* resolve_stream(VkCtx* ctx, cudaStream_t stream) {
  return stream ? stream : ctx->default_stream.get();
}

void record_buffer_copy_cmd(VkCtx* ctx, RwkvVkStream* s, VkBuffer src, std::uint64_t src_off,
                            VkBuffer dst, std::uint64_t dst_off, std::uint64_t size) {
  ctx->ensure_recording_locked(s);
  ctx->emit_transfer_barrier_locked(s);
  VkBufferCopy region{};
  region.srcOffset = src_off;
  region.dstOffset = dst_off;
  region.size = size;
  vkCmdCopyBuffer(ctx->active_cmd_locked(s), src, dst, 1, &region);
  ctx->emit_transfer_barrier_locked(s);
}

std::uint64_t alloc_staging_locked(VkCtx* ctx, std::uint64_t chunk) {
  const std::uint64_t aligned = align_up(chunk, 16ull);
  if (ctx->staging_offset + aligned > ctx->staging_size) {
    ctx->sync_all();
    ctx->staging_offset = 0;
  }
  const std::uint64_t off = ctx->staging_offset;
  ctx->staging_offset += aligned;
  return off;
}

}  // namespace

namespace rwkv::vk {

#ifdef __APPLE__
bool metal_matmul(cudaStream_t stream, const MetalProjection* jobs, int count) {
  VkCtx* ctx = stream ? stream->ctx : g_state().get_ctx();
  if (!ctx->metal || count < 1 || count > 7) return false;
  auto* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lock(s->mutex);
  if (s->capturing_graph) return false;
  MetalBuffer buffers[28];
  {
    std::lock_guard<std::mutex> alloc(ctx->alloc_mutex);
    for (int i = 0; i < count; ++i) {
      const auto& j = jobs[i];
      auto* b = buffers + i * 4;
      if (j.m <= 0 || j.k <= 0 || j.n <= 0) return false;
      const std::size_t m = j.m, k = j.k, n = j.n;
      if (m * k > UINT32_MAX || k * n > UINT32_MAX || m * n > UINT32_MAX ||
          !ctx->resolve_metal_buffer(j.x, 2 * m * k, b[0]) ||
          !ctx->resolve_metal_buffer(j.weight, (j.scale ? 1 : 2) * k * n, b[1]) ||
          (j.scale ? !ctx->resolve_metal_buffer(j.scale, 2 * n, b[2]) : !ctx->caps.metal_rank_in) ||
          !ctx->resolve_metal_buffer(j.y, 2 * m * n, b[3])) return false;
    }
  }
  // Fence all slots and graph submissions. Keep stream ordering through the
  // Metal completion wait, including when another host thread shares it.
  ctx->submit_locked(s, true);
  return metal_submit(ctx->metal.get(), jobs, buffers, count);
}
#endif

AllocatorStats allocator_stats() {
  VkCtx* ctx = g_state().get_ctx();
  std::lock_guard<std::mutex> lock(ctx->alloc_mutex);
  return {ctx->total_allocated_bytes, ctx->total_slab_bytes, ctx->slabs.size()};
}

bool coop_disabled_by_env() {
  return env_true("RWKV_VULKAN_DISABLE_COOP");
}

bool coop2_disabled_by_env() {
  return env_true("RWKV_VULKAN_DISABLE_COOP2") || env_true("RWKV_VULKAN_DISABLE_COOP");
}

const DeviceCaps& caps(int device) {
  return g_state().get_ctx(device)->caps;
}

PipelineHandle get_pipeline(
    const char* name,
    const std::uint32_t* spv_words,
    std::size_t spv_word_count,
    std::uint32_t push_constant_bytes,
    bool require_subgroup_32,
    const VkSpecializationInfo* spec_info,
    int device) {
  VkCtx* ctx = g_state().get_ctx(device);
#if defined(__linux__) && defined(__GLIBC__)
  thread_local LateVulkanExit late_exit;
  (void)late_exit;
#endif
  FastPipelineKey fkey;
  const bool use_fast = build_fast_key(
      spv_words, spv_word_count, push_constant_bytes, require_subgroup_32, spec_info, fkey);
  PipelineKey key;
  if (use_fast) {
    std::lock_guard<std::mutex> lk(ctx->pipe_mutex);
    auto it = ctx->fast_pipelines.find(fkey);
    if (it != ctx->fast_pipelines.end()) return it->second;
  } else {
    key.name = name;
    key.push_bytes = push_constant_bytes;
    key.require_sg32 = require_subgroup_32;
    if (spec_info && spec_info->pData && spec_info->dataSize > 0) {
      const auto* p = static_cast<const std::uint8_t*>(spec_info->pData);
      key.spec_data.assign(p, p + spec_info->dataSize);
    }
    if (spec_info && spec_info->pMapEntries && spec_info->mapEntryCount > 0) {
      key.map_entries.assign(
          spec_info->pMapEntries, spec_info->pMapEntries + spec_info->mapEntryCount);
    }
    std::lock_guard<std::mutex> lk(ctx->pipe_mutex);
    auto it = ctx->pipelines.find(key);
    if (it != ctx->pipelines.end()) return it->second;
  }

  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spv_word_count * sizeof(std::uint32_t);
  smi.pCode = spv_words;
  VkShaderModule module = VK_NULL_HANDLE;
  if (vkCreateShaderModule(ctx->device, &smi, nullptr, &module) != VK_SUCCESS) {
    throw std::runtime_error(std::string("rwkv-vulkan: vkCreateShaderModule failed for ") + name);
  }

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = push_constant_bytes;
  VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  if (push_constant_bytes > 0) {
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pcr;
  }
  VkPipelineLayout layout = VK_NULL_HANDLE;
  if (vkCreatePipelineLayout(ctx->device, &lci, nullptr, &layout) != VK_SUCCESS) {
    vkDestroyShaderModule(ctx->device, module, nullptr);
    throw std::runtime_error(std::string("rwkv-vulkan: vkCreatePipelineLayout failed for ") + name);
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sg_info.requiredSubgroupSize = 32;

  VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pci.stage.module = module;
  pci.stage.pName = "main";
  pci.stage.pSpecializationInfo = spec_info;
  if (require_subgroup_32 && ctx->caps.subgroup_size_control) {
    pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pci.stage.pNext = &sg_info;
  }
  pci.layout = layout;
  if (ctx->pipeline_stats_on) {
    pci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  }

  VkPipeline pipeline = VK_NULL_HANDLE;
  const VkResult res = vkCreateComputePipelines(
      ctx->device, ctx->pipeline_cache, 1, &pci, nullptr, &pipeline);
  vkDestroyShaderModule(ctx->device, module, nullptr);
  if (res != VK_SUCCESS) {
    vkDestroyPipelineLayout(ctx->device, layout, nullptr);
    throw std::runtime_error(std::string("rwkv-vulkan: vkCreateComputePipelines failed for ") +
                             name + " (VkResult=" + std::to_string(res) + ")");
  }
  if (ctx->pipeline_stats_on && ctx->fn_exec_props && ctx->fn_exec_stats) {
    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pinfo.pipeline = pipeline;
    std::uint32_t ecount = 0;
    if (ctx->fn_exec_props(ctx->device, &pinfo, &ecount, nullptr) == VK_SUCCESS && ecount > 0) {
      std::vector<VkPipelineExecutablePropertiesKHR> eprops(
          ecount, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
      ctx->fn_exec_props(ctx->device, &pinfo, &ecount, eprops.data());
      for (std::uint32_t ei = 0; ei < ecount; ++ei) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        einfo.pipeline = pipeline;
        einfo.executableIndex = ei;
        std::uint32_t scount = 0;
        if (ctx->fn_exec_stats(ctx->device, &einfo, &scount, nullptr) == VK_SUCCESS && scount > 0) {
          std::vector<VkPipelineExecutableStatisticKHR> estats(
              scount, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
          ctx->fn_exec_stats(ctx->device, &einfo, &scount, estats.data());
          std::fprintf(stderr, "[vk-pipe-stats] %s (spv=%zuB, sg=%u):",
                       name ? name : "unnamed", spv_word_count * 4, eprops[ei].subgroupSize);
          for (const auto& st : estats) {
            if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
              std::fprintf(stderr, " %s=%llu", st.name, static_cast<unsigned long long>(st.value.u64));
            } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
              std::fprintf(stderr, " %s=%lld", st.name, static_cast<long long>(st.value.i64));
            } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) {
              std::fprintf(stderr, " %s=%.2f", st.name, st.value.f64);
            } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) {
              std::fprintf(stderr, " %s=%u", st.name, st.value.b32);
            }
          }
          std::fprintf(stderr, "\n");
        }
      }
    }
  }
  static std::once_flag reg_atexit;
  std::call_once(reg_atexit, []() { std::atexit(&atexit_shutdown_vulkan); });
  if (name && std::strstr(name, "cm2") != nullptr) {
    static std::once_flag reg_cm2_atexit;
    std::call_once(reg_cm2_atexit, []() { std::atexit(&atexit_shutdown_vulkan); });
  }

  PipelineHandle handle{pipeline, layout};
  std::lock_guard<std::mutex> lk(ctx->pipe_mutex);
  if (use_fast) {
    auto [it, inserted] = ctx->fast_pipelines.emplace(fkey, handle);
    if (!inserted) {
      vkDestroyPipeline(ctx->device, pipeline, nullptr);
      vkDestroyPipelineLayout(ctx->device, layout, nullptr);
      return it->second;
    }
  } else {
    auto [it, inserted] = ctx->pipelines.emplace(std::move(key), handle);
    if (!inserted) {
      vkDestroyPipeline(ctx->device, pipeline, nullptr);
      vkDestroyPipelineLayout(ctx->device, layout, nullptr);
      return it->second;
    }
  }
  if (ctx->profile_on || ctx->labels_on) {
    std::lock_guard<std::mutex> plk(ctx->profile_mutex);
    ctx->pipeline_names[pipeline] = name ? name : "unnamed";
  }
  return handle;
}

static void dispatch_impl(
    cudaStream_t stream,
    const PipelineHandle& pipe,
    const void* push_data,
    std::uint32_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy,
    std::uint32_t gz,
    bool emit_barrier) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lk(s->mutex);
  ctx->ensure_recording_locked(s);
  VkCommandBuffer cmd = ctx->active_cmd_locked(s);
  if (s->bound_pipeline != pipe.pipeline) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    s->bound_pipeline = pipe.pipeline;
  }
  if (push_data && push_bytes > 0) {
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
  }
  if (!s->capturing_graph && ctx->profile_on &&
      s->qp[s->cur] != VK_NULL_HANDLE && s->qp_used[s->cur] + 2u <= ctx->profile_max_queries) {
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre_mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    pre_mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &pre_mb, 0, nullptr, 0, nullptr);
    ctx->profile_barriers.fetch_add(1, std::memory_order_relaxed);
    const std::uint32_t q0 = s->qp_used[s->cur]++;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->qp[s->cur], q0);
    vkCmdDispatch(cmd, gx, gy, gz);
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post_mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &post_mb, 0, nullptr, 0, nullptr);
    ctx->profile_barriers.fetch_add(1, std::memory_order_relaxed);
    const std::uint32_t q1 = s->qp_used[s->cur]++;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s->qp[s->cur], q1);
    std::lock_guard<std::mutex> plk(ctx->profile_mutex);
    auto it = ctx->pipeline_names.find(pipe.pipeline);
    s->qp_names[s->cur].push_back(it != ctx->pipeline_names.end() ? it->second : "unknown");
  } else {
    const bool emit_label = ctx->labels_on && ctx->fn_begin_label && ctx->fn_end_label;
    if (emit_label) {
      std::string label_name;
      {
        std::lock_guard<std::mutex> plk(ctx->profile_mutex);
        auto it = ctx->pipeline_names.find(pipe.pipeline);
        label_name = (it != ctx->pipeline_names.end()) ? it->second : "unknown";
      }
      VkDebugUtilsLabelEXT lbl{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
      lbl.pLabelName = label_name.c_str();
      ctx->fn_begin_label(cmd, &lbl);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
    if (emit_label) {
      ctx->fn_end_label(cmd);
    }
    if (emit_barrier) {
      ctx->emit_compute_barrier_locked(s);
    }
  }
  if (!s->capturing_graph) {
    s->dispatches += 1;
    if (s->dispatches >= kFlushDispatchThreshold) {
      ctx->submit_locked(s, false);
    }
  }
}

void dispatch(
    cudaStream_t stream,
    const PipelineHandle& pipe,
    const void* push_data,
    std::uint32_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy,
    std::uint32_t gz) {
  dispatch_impl(stream, pipe, push_data, push_bytes, gx, gy, gz, true);
}

void dispatch_no_barrier(
    cudaStream_t stream,
    const PipelineHandle& pipe,
    const void* push_data,
    std::uint32_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy,
    std::uint32_t gz) {
  dispatch_impl(stream, pipe, push_data, push_bytes, gx, gy, gz, false);
}

void memory_barrier(cudaStream_t stream) {
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lk(s->mutex);
  ctx->ensure_recording_locked(s);
  ctx->emit_compute_barrier_locked(s);
}

std::uint64_t upload_params(cudaStream_t stream, const void* data, std::size_t bytes) {
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  const std::uint64_t aligned = align_up(bytes, 16ull);
  if (s->capturing_graph != nullptr) {
    VkGraph* g = s->capturing_graph;
    if (g->param_buf == VK_NULL_HANDLE) {
      ctx->create_buffer_bda(
          kGraphParamSize, 0,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
          g->param_buf, g->param_mem, g->param_bda);
      void* mapped = nullptr;
      if (vkMapMemory(ctx->device, g->param_mem, 0, kGraphParamSize, 0, &mapped) != VK_SUCCESS) {
        g->capture_failed = true;
        throw std::runtime_error("rwkv-vulkan: map graph param buffer failed");
      }
      g->param_ptr = static_cast<std::uint8_t*>(mapped);
    }
    if (g->param_offset + aligned > kGraphParamSize) {
      g->capture_failed = true;
      throw std::runtime_error("rwkv-vulkan: graph param buffer overflow");
    }
    const std::uint64_t off = g->param_offset;
    std::memcpy(g->param_ptr + off, data, bytes);
    g->param_offset += aligned;
    return g->param_bda + off;
  }
  if (aligned > kParamRingSize) {
    throw std::runtime_error("rwkv-vulkan: param struct exceeds ring size");
  }
  std::lock_guard<std::mutex> lk(ctx->param_mutex);
  if (ctx->param_offset + aligned > kParamRingSize) {
    // Wrap around: wait for ALL streams so no other stream reads old ring slots.
    ctx->sync_all();
    ctx->param_offset = 0;
  }
  const std::uint64_t off = ctx->param_offset;
  std::memcpy(ctx->param_ptr + off, data, bytes);
  ctx->param_offset += aligned;
  return ctx->param_bda + off;
}

void flush_stream(cudaStream_t stream) {
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> lk(s->mutex);
  ctx->submit_locked(s, false);
}

void byte_fill(cudaStream_t stream, void* dev_ptr, std::uint8_t value, std::size_t bytes) {
  if (bytes == 0) return;
  VkCtx* ctx = g_state().get_ctx();
  if (ctx->byte_fill_pipe.pipeline == VK_NULL_HANDLE) {
    ctx->byte_fill_pipe = get_pipeline(
        "byte_fill", kByteFillSpv, sizeof(kByteFillSpv) / sizeof(std::uint32_t), 24, false);
  }
  struct PC {
    std::uint64_t dst;
    std::uint64_t count;
    std::uint32_t value;
    std::uint32_t pad;
  } pc{bda(dev_ptr), static_cast<std::uint64_t>(bytes), static_cast<std::uint32_t>(value), 0u};
  const std::uint32_t gx = static_cast<std::uint32_t>(
      std::min<std::uint64_t>((bytes + 255ull) / 256ull, 65535ull));
  dispatch(stream, ctx->byte_fill_pipe, &pc, sizeof(pc), gx, 1, 1);
}

bool profile_enabled() {
  if (!g_state_alive.load(std::memory_order_acquire)) return false;
  return env_true("RWKV_VULKAN_PROFILE");
}

void profile_reset() {
  if (!g_state_alive.load(std::memory_order_acquire)) return;
  VkCtx* ctx = g_state().get_ctx();
  if (!ctx->profile_on) return;
  ctx->sync_all();
  std::lock_guard<std::mutex> plk(ctx->profile_mutex);
  ctx->profile_stats.clear();
  ctx->profile_barriers.store(0, std::memory_order_relaxed);
}

void profile_dump(const char* tag) {
  if (!g_state_alive.load(std::memory_order_acquire)) return;
  VkCtx* ctx = g_state().get_ctx();
  if (!ctx->profile_on) return;
  ctx->sync_all();
  ctx->profile_dump_locked(tag);
}

bool graphs_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_VULKAN_GRAPHS");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
  }();
  return enabled && !env_true("RWKV_VULKAN_PROFILE");
}

bool graph_is_capturing(cudaStream_t stream) {
  if (!g_state_alive.load(std::memory_order_acquire)) return false;
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  return s->capturing_graph != nullptr;
}

bool graph_begin_capture(cudaStream_t stream, std::uint64_t* out_graph_id) {
  if (!out_graph_id || !graphs_enabled()) return false;
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> slk(s->mutex);
  if (s->capturing_graph != nullptr) return false;
  ctx->submit_locked(s, true);

  auto g = std::make_unique<VkGraph>();
  g->ctx = ctx;
  g->owner_stream = s;

  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.queueFamilyIndex = ctx->queue_family;
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  if (vkCreateCommandPool(ctx->device, &pi, nullptr, &g->pool) != VK_SUCCESS) {
    return false;
  }
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  if (vkCreateCommandPool(ctx->device, &pi, nullptr, &g->prep_pool) != VK_SUCCESS) {
    ctx->destroy_graph_handles(g.get());
    return false;
  }
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = g->pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(ctx->device, &ai, &g->cmd) != VK_SUCCESS) {
    ctx->destroy_graph_handles(g.get());
    return false;
  }
  ai.commandPool = g->prep_pool;
  if (vkAllocateCommandBuffers(ctx->device, &ai, &g->prep_cmd) != VK_SUCCESS) {
    ctx->destroy_graph_handles(g.get());
    return false;
  }
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  if (vkCreateFence(ctx->device, &fi, nullptr, &g->fence) != VK_SUCCESS) {
    ctx->destroy_graph_handles(g.get());
    return false;
  }
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = ctx->compute_usage(/*replay=*/true);
  if (vkBeginCommandBuffer(g->cmd, &bi) != VK_SUCCESS) {
    ctx->destroy_graph_handles(g.get());
    return false;
  }

  std::uint64_t id = 0;
  VkGraph* raw = g.get();
  {
    std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
    id = ctx->next_graph_id++;
    raw->id = id;
    ctx->graphs.emplace(id, std::move(g));
  }
  s->capturing_graph = raw;
  s->bound_pipeline = VK_NULL_HANDLE;
  *out_graph_id = id;
  return true;
}

bool graph_end_capture(cudaStream_t stream, std::uint64_t graph_id) {
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> slk(s->mutex);
  VkGraph* g = s->capturing_graph;
  if (!g || g->id != graph_id) return false;
  s->capturing_graph = nullptr;
  s->bound_pipeline = VK_NULL_HANDLE;
  const VkResult end_res = vkEndCommandBuffer(g->cmd);
  if (end_res != VK_SUCCESS || g->capture_failed) {
    std::unique_ptr<VkGraph> dead;
    {
      std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
      auto it = ctx->graphs.find(graph_id);
      if (it != ctx->graphs.end()) {
        dead = std::move(it->second);
        ctx->graphs.erase(it);
      }
    }
    ctx->destroy_graph_handles(dead.get());
    return false;
  }
  g->valid = true;
  return true;
}

void graph_update_buffer(
    std::uint64_t graph_id, void* dev_dst, const void* host_src, std::size_t bytes) {
  if (graph_id == 0 || !dev_dst || !host_src || bytes == 0) return;
  if (bytes > 65536u) return;
  VkCtx* ctx = g_state().get_ctx();
  VkBuffer buf = VK_NULL_HANDLE;
  std::uint64_t off = 0;
  if (!ctx->resolve_bda(dev_dst, buf, off) || ((off | bytes) & 3ull) != 0) return;
  std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
  auto it = ctx->graphs.find(graph_id);
  if (it == ctx->graphs.end() || !it->second || !it->second->valid) return;
  PendingGraphUpdate u;
  u.dst_buf = buf;
  u.dst_off = off;
  const auto* p = static_cast<const std::uint8_t*>(host_src);
  u.data.assign(p, p + bytes);
  it->second->pending_updates.push_back(std::move(u));
}

bool graph_replay(cudaStream_t stream, std::uint64_t graph_id) {
  if (graph_id == 0 || !g_state_alive.load(std::memory_order_acquire)) return false;
  VkCtx* ctx = g_state().get_ctx();
  RwkvVkStream* s = resolve_stream(ctx, stream);
  std::lock_guard<std::mutex> slk(s->mutex);
  if (s->capturing_graph != nullptr) return false;
  VkGraph* g = nullptr;
  {
    std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
    auto it = ctx->graphs.find(graph_id);
    if (it == ctx->graphs.end() || !it->second || !it->second->valid) return false;
    g = it->second.get();
  }
  // Ensure any prior commands recorded on this stream execute before the graph.
  ctx->submit_locked(s, false);

  if (g->submitted) {
    ctx->check_vk(vkWaitForFences(ctx->device, 1, &g->fence, VK_TRUE, UINT64_MAX),
                  "graph vkWaitForFences");
    g->submitted = false;
  }

  VkCommandBuffer cmds[2];
  std::uint32_t cmd_count = 0;
  if (!g->pending_updates.empty()) {
    vkResetCommandPool(ctx->device, g->prep_pool, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(g->prep_cmd, &bi);
    ctx->emit_transfer_barrier_cmd(g->prep_cmd);
    for (const auto& u : g->pending_updates) {
      vkCmdUpdateBuffer(g->prep_cmd, u.dst_buf, u.dst_off, u.data.size(), u.data.data());
    }
    ctx->emit_transfer_barrier_cmd(g->prep_cmd);
    vkEndCommandBuffer(g->prep_cmd);
    g->pending_updates.clear();
    cmds[cmd_count++] = g->prep_cmd;
  }
  cmds[cmd_count++] = g->cmd;

  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = cmd_count;
  si.pCommandBuffers = cmds;
  {
    std::lock_guard<std::mutex> qlk(ctx->queue_mutex);
    vkResetFences(ctx->device, 1, &g->fence);
    const std::uint64_t sid = ctx->submit_counter.fetch_add(1, std::memory_order_relaxed);
    if (ctx->labels_on) std::fprintf(stderr, "[vk-submit #%llu] graph\n", static_cast<unsigned long long>(sid));
    ctx->check_vk(vkQueueSubmit(ctx->queue, 1, &si, g->fence), "graph vkQueueSubmit");
  }
  g->submitted = true;
  return true;
}

void graph_destroy(std::uint64_t graph_id) {
  if (graph_id == 0 || !g_state_alive.load(std::memory_order_acquire)) return;
  VkCtx* ctx = g_state().get_ctx();
  if (!ctx || ctx->device == VK_NULL_HANDLE) return;
  std::unique_ptr<VkGraph> dead;
  {
    std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
    auto it = ctx->graphs.find(graph_id);
    if (it == ctx->graphs.end()) return;
    dead = std::move(it->second);
    ctx->graphs.erase(it);
  }
  ctx->destroy_graph_handles(dead.get());
}

}  // namespace rwkv::vk

// -----------------------------------------------------------------------------
// CUDA-compatible C API symbols
// -----------------------------------------------------------------------------

const char* cudaGetErrorString(cudaError_t error) {
  switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorNotSupported: return "operation not supported";
    default: return "unknown Vulkan backend error";
  }
}

cudaError_t cudaGetLastError() {
  cudaError_t e = g_last_error;
  g_last_error = cudaSuccess;
  return e;
}

cudaError_t cudaGetDeviceCount(int* count) {
  if (!count) return set_err(cudaErrorInvalidValue);
  try {
    std::lock_guard<std::mutex> lk(g_state().mutex);
    g_state().ensure_enumerated();
    *count = static_cast<int>(g_state().exposed_devices.size());
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaGetDevice(int* device) {
  if (!device) return set_err(cudaErrorInvalidValue);
  *device = g_current_device;
  return set_err(cudaSuccess);
}

cudaError_t cudaSetDevice(int device) {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return g_last_error;
    if (device < 0 || device >= count) return set_err(cudaErrorInvalidDevice);
    g_current_device = device;
    (void)g_state().get_ctx(device);
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaSetDevice: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaDeviceSynchronize() {
  if (!g_state_alive.load(std::memory_order_acquire)) return set_err(cudaSuccess);
  try {
    g_state().get_ctx()->sync_all();
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaDeviceSynchronize: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  if (!pciBusId || len <= 0) return set_err(cudaErrorInvalidValue);
  try {
    VkCtx* ctx = g_state().get_ctx(device);
    if (ctx->pci_bus_id.empty()) return set_err(cudaErrorNotSupported);
    std::snprintf(pciBusId, static_cast<std::size_t>(len), "%s", ctx->pci_bus_id.c_str());
    return set_err(cudaSuccess);
  } catch (...) {
    return set_err(cudaErrorInvalidDevice);
  }
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  if (!value) return set_err(cudaErrorInvalidValue);
  try {
    (void)g_state().get_ctx(device);
    if (attr == cudaDevAttrMultiProcessorCount) {
      *value = 1;
      return set_err(cudaSuccess);
    }
    if (attr == cudaDevAttrL2CacheSize) {
      *value = 0;
      return set_err(cudaSuccess);
    }
    return set_err(cudaErrorNotSupported);
  } catch (...) {
    return set_err(cudaErrorInvalidDevice);
  }
}

cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
  if (!free_bytes || !total_bytes) return set_err(cudaErrorInvalidValue);
  try {
    VkCtx* ctx = g_state().get_ctx();
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    if (ctx->has_memory_budget) mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(ctx->physical, &mp2);
    std::uint64_t slab_snapshot[VK_MAX_MEMORY_HEAPS]{};
    if (!ctx->has_memory_budget) {
      std::lock_guard<std::mutex> lk(ctx->alloc_mutex);
      std::copy(std::begin(ctx->heap_slab_bytes), std::end(ctx->heap_slab_bytes),
                std::begin(slab_snapshot));
    }
    rwkv::vk::compute_device_memory_info(
        mp2.memoryProperties,
        ctx->has_memory_budget ? &budget : nullptr,
        ctx->has_memory_budget ? nullptr : slab_snapshot,
        ctx->allow_shared_mem,
        free_bytes,
        total_bytes);
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaMemGetInfo: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaMalloc(void** devPtr, std::size_t size) {
  if (!devPtr) return set_err(cudaErrorInvalidValue);
  try {
    *devPtr = g_state().get_ctx()->alloc_device(size);
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaMalloc(%zu): %s\n", size, e.what());
    *devPtr = nullptr;
    return set_err(cudaErrorMemoryAllocation);
  }
}

cudaError_t cudaFree(void* devPtr) {
  if (!devPtr) return set_err(cudaSuccess);
  if (!g_state_alive.load(std::memory_order_acquire)) return set_err(cudaSuccess);
  try {
    VkCtx* ctx = g_state().get_ctx();
    if (ctx && ctx->device != VK_NULL_HANDLE) ctx->free_device(devPtr);
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaFree: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaHostAlloc(void** pHost, std::size_t size, unsigned int /*flags*/) {
  if (!pHost) return set_err(cudaErrorInvalidValue);
  if (size == 0) {
    *pHost = nullptr;
    return set_err(cudaSuccess);
  }
  *pHost = ::operator new(size, std::align_val_t{64}, std::nothrow);
  return set_err(*pHost ? cudaSuccess : cudaErrorMemoryAllocation);
}

cudaError_t cudaFreeHost(void* ptr) {
  ::operator delete(ptr, std::align_val_t{64});
  return set_err(cudaSuccess);
}

static cudaError_t memcpy_impl(void* dst, const void* src, std::size_t count,
                               cudaMemcpyKind kind, cudaStream_t stream, bool sync) {
  if (count == 0) return set_err(cudaSuccess);
  if (!dst || !src) return set_err(cudaErrorInvalidValue);
  if (kind == cudaMemcpyHostToHost) {
    std::memcpy(dst, src, count);
    return set_err(cudaSuccess);
  }
  try {
    VkCtx* ctx = g_state().get_ctx();
    RwkvVkStream* s = resolve_stream(ctx, stream);

    if (kind == cudaMemcpyDefault) {
      VkBuffer b;
      std::uint64_t o;
      const bool d_dev = ctx->resolve_bda(dst, b, o);
      const bool s_dev = ctx->resolve_bda(src, b, o);
      if (d_dev && s_dev) kind = cudaMemcpyDeviceToDevice;
      else if (d_dev && !s_dev) kind = cudaMemcpyHostToDevice;
      else if (!d_dev && s_dev) kind = cudaMemcpyDeviceToHost;
      else {
        std::memcpy(dst, src, count);
        return set_err(cudaSuccess);
      }
    }

    if (kind == cudaMemcpyDeviceToDevice) {
      VkBuffer sb = VK_NULL_HANDLE, db = VK_NULL_HANDLE;
      std::uint64_t so = 0, doff = 0;
      if (!ctx->resolve_bda(src, sb, so) || !ctx->resolve_bda(dst, db, doff)) {
        return set_err(cudaErrorInvalidValue);
      }
      std::lock_guard<std::mutex> lk(s->mutex);
      record_buffer_copy_cmd(ctx, s, sb, so, db, doff, count);
      if (sync) ctx->submit_locked(s, true);
      return set_err(cudaSuccess);
    }

    if (kind == cudaMemcpyHostToDevice) {
      VkBuffer db = VK_NULL_HANDLE;
      std::uint64_t doff = 0;
      if (!ctx->resolve_bda(dst, db, doff)) return set_err(cudaErrorInvalidValue);
      if (s->capturing_graph != nullptr) {
        s->capturing_graph->capture_failed = true;
      }
      if (sync && !ctx->caps.discrete && s->capturing_graph == nullptr) {
        void* host_dst = nullptr;
        if (ctx->resolve_host_mapped_dst(dst, count, host_dst)) {
          if (ctx->any_stream_pending()) ctx->sync_all();
          std::memcpy(host_dst, src, count);
          return set_err(cudaSuccess);
        }
      }
      if (!sync && count <= 65536u && ((doff | count) & 3ull) == 0) {
        std::lock_guard<std::mutex> slk(s->mutex);
        ctx->ensure_recording_locked(s);
        ctx->emit_transfer_barrier_locked(s);
        vkCmdUpdateBuffer(ctx->active_cmd_locked(s), db, doff, count, src);
        ctx->emit_transfer_barrier_locked(s);
        if (!s->capturing_graph) {
          s->dispatches += 1;
          if (s->dispatches >= kFlushDispatchThreshold) {
            ctx->submit_locked(s, false);
          }
        }
        return set_err(cudaSuccess);
      }
      std::lock_guard<std::mutex> stlk(ctx->staging_mutex);
      const auto* sp = static_cast<const std::uint8_t*>(src);
      std::size_t done = 0;
      while (done < count) {
        const std::size_t chunk = std::min<std::size_t>(count - done, ctx->staging_size);
        const std::uint64_t soff = alloc_staging_locked(ctx, chunk);
        std::memcpy(static_cast<std::uint8_t*>(ctx->staging_ptr) + soff, sp + done, chunk);
        {
          std::lock_guard<std::mutex> slk(s->mutex);
          record_buffer_copy_cmd(ctx, s, ctx->staging_buf, soff, db, doff + done, chunk);
          if (sync) ctx->submit_locked(s, true);
        }
        done += chunk;
      }
      return set_err(cudaSuccess);
    }

    if (kind == cudaMemcpyDeviceToHost) {
      VkBuffer sb = VK_NULL_HANDLE;
      std::uint64_t so = 0;
      if (!ctx->resolve_bda(src, sb, so)) return set_err(cudaErrorInvalidValue);
      if (s->capturing_graph != nullptr) {
        s->capturing_graph->capture_failed = true;
      }
      std::lock_guard<std::mutex> stlk(ctx->staging_mutex);
      auto* dp = static_cast<std::uint8_t*>(dst);
      std::size_t done = 0;
      while (done < count) {
        const std::size_t chunk = std::min<std::size_t>(count - done, ctx->staging_size);
        const std::uint64_t soff = alloc_staging_locked(ctx, chunk);
        {
          std::lock_guard<std::mutex> slk(s->mutex);
          record_buffer_copy_cmd(ctx, s, sb, so + done, ctx->staging_buf, soff, chunk);
          ctx->submit_locked(s, true);
        }
        std::memcpy(dp + done, static_cast<const std::uint8_t*>(ctx->staging_ptr) + soff, chunk);
        done += chunk;
      }
      return set_err(cudaSuccess);
    }
    return set_err(cudaErrorInvalidValue);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaMemcpy(kind=%d, bytes=%zu): %s\n", static_cast<int>(kind), count, e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind) {
  return memcpy_impl(dst, src, count, kind, nullptr, true);
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream) {
  return memcpy_impl(dst, src, count, kind, stream, false);
}

cudaError_t cudaMemcpy2DAsync(void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
                              std::size_t width, std::size_t height, cudaMemcpyKind kind,
                              cudaStream_t stream) {
  if (width == 0 || height == 0) return set_err(cudaSuccess);
  if (dpitch == width && spitch == width) {
    return cudaMemcpyAsync(dst, src, width * height, kind, stream);
  }
  const auto* s = static_cast<const std::uint8_t*>(src);
  auto* d = static_cast<std::uint8_t*>(dst);
  for (std::size_t r = 0; r < height; ++r) {
    cudaError_t e = cudaMemcpyAsync(d + r * dpitch, s + r * spitch, width, kind, stream);
    if (e != cudaSuccess) return e;
  }
  return set_err(cudaSuccess);
}

static cudaError_t memset_impl(void* devPtr, int value, std::size_t count,
                               cudaStream_t stream, bool sync) {
  if (count == 0) return set_err(cudaSuccess);
  if (!devPtr) return set_err(cudaErrorInvalidValue);
  try {
    VkCtx* ctx = g_state().get_ctx();
    VkBuffer buf = VK_NULL_HANDLE;
    std::uint64_t off = 0;
    if (!ctx->resolve_bda(devPtr, buf, off)) return set_err(cudaErrorInvalidValue);
    const std::uint8_t b = static_cast<std::uint8_t>(value & 0xff);
    const std::uint32_t word = static_cast<std::uint32_t>(b) * 0x01010101u;
    RwkvVkStream* s = resolve_stream(ctx, stream);
    if (((off | count) & 3ull) == 0) {
      std::lock_guard<std::mutex> lk(s->mutex);
      ctx->ensure_recording_locked(s);
      ctx->emit_transfer_barrier_locked(s);
      vkCmdFillBuffer(ctx->active_cmd_locked(s), buf, off, count, word);
      ctx->emit_transfer_barrier_locked(s);
      if (sync) ctx->submit_locked(s, true);
    } else {
      rwkv::vk::byte_fill(s, devPtr, b, count);
      if (sync) ctx->sync_stream(s);
    }
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaMemset(bytes=%zu): %s\n", count, e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaMemset(void* devPtr, int value, std::size_t count) {
  return memset_impl(devPtr, value, count, nullptr, true);
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, std::size_t count, cudaStream_t stream) {
  return memset_impl(devPtr, value, count, stream, false);
}

cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithFlags(pStream, cudaStreamDefault);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int /*flags*/) {
  if (!pStream) return set_err(cudaErrorInvalidValue);
  try {
    *pStream = g_state().get_ctx()->create_stream().release();
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaStreamCreate: %s\n", e.what());
    *pStream = nullptr;
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  if (!stream) return set_err(cudaSuccess);
  if (g_state_alive.load(std::memory_order_acquire)) {
    VkCtx* ctx = stream->ctx;
    if (ctx && ctx->device != VK_NULL_HANDLE) {
      if (!ctx->device_lost.load(std::memory_order_acquire)) {
        try {
          ctx->sync_stream(stream);
        } catch (...) {
          if (!ctx->device_lost.load(std::memory_order_acquire)) {
            return set_err(cudaErrorUnknown);
          }
        }
      }
      std::vector<std::unique_ptr<VkGraph>> dead_graphs;
      {
        std::lock_guard<std::mutex> glk(ctx->graphs_mutex);
        for (auto it = ctx->graphs.begin(); it != ctx->graphs.end();) {
          if (it->second && it->second->owner_stream == stream) {
            dead_graphs.push_back(std::move(it->second));
            it = ctx->graphs.erase(it);
          } else {
            ++it;
          }
        }
      }
      for (auto& g : dead_graphs) {
        ctx->destroy_graph_handles(g.get());
      }
      {
        std::lock_guard<std::mutex> lk(ctx->streams_mutex);
        auto& v = ctx->live_streams;
        v.erase(std::remove(v.begin(), v.end(), stream), v.end());
      }
      ctx->destroy_stream_handles(stream);
    }
  }
  delete stream;
  return set_err(cudaSuccess);
}

static cudaError_t synchronize_stream(cudaStream_t stream, bool sync_decode) {
  if (!g_state_alive.load(std::memory_order_acquire)) return set_err(cudaSuccess);
  try {
    VkCtx* ctx = stream ? stream->ctx : g_state().get_ctx();
    if (!ctx || ctx->device == VK_NULL_HANDLE) return set_err(cudaSuccess);
    ctx->sync_stream(resolve_stream(ctx, stream), sync_decode);
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaStreamSynchronize: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  return synchronize_stream(stream, false);
}

// Only the immediate wait in ModelBackend::forward_decode can assume
// that the entire replay is still ahead. Deferred sync_decode stays generic.
cudaError_t rwkv::vk::sync_decode_stream(cudaStream_t stream) {
  return synchronize_stream(stream, true);
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int /*flags*/) {
  if (!event || !event->recorded) return set_err(cudaSuccess);
  if (event->stream != resolve_stream(event->ctx, stream)) {
    return cudaEventSynchronize(event);
  }
  return set_err(cudaSuccess);
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  if (!event) return set_err(cudaErrorInvalidValue);
  auto* ev = new RwkvVkEvent();
  ev->disable_timing = (flags & cudaEventDisableTiming) != 0;
  *event = ev;
  return set_err(cudaSuccess);
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
  delete event;
  return set_err(cudaSuccess);
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  if (!event) return set_err(cudaErrorInvalidValue);
  try {
    VkCtx* ctx = g_state().get_ctx();
    RwkvVkStream* s = resolve_stream(ctx, stream);
    std::lock_guard<std::mutex> lk(s->mutex);
    ctx->submit_locked(s, false);
    event->ctx = ctx;
    event->stream = s;
    event->target_seq = s->seq;
    event->recorded = true;
    if (!event->disable_timing) {
      event->record_time = std::chrono::steady_clock::now();
    }
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaEventRecord: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  if (!event) return set_err(cudaErrorInvalidValue);
  if (!event->recorded || !event->ctx || !event->stream) return set_err(cudaSuccess);
  try {
    event->ctx->sync_stream(event->stream);
    if (!event->disable_timing) {
      event->record_time = std::chrono::steady_clock::now();
    }
    return set_err(cudaSuccess);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cudaEventSynchronize: %s\n", e.what());
    return set_err(cudaErrorUnknown);
  }
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (!ms || !start || !end) return set_err(cudaErrorInvalidValue);
  if (!start->recorded || !end->recorded) return set_err(cudaErrorInvalidValue);
  const auto dur = end->record_time - start->record_time;
  *ms = std::chrono::duration<float, std::milli>(dur).count();
  return set_err(cudaSuccess);
}
