#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "rwkv/vulkan/runtime_compat.hpp"
#include "rwkv/vulkan/vk_api.h"

namespace rwkv::vk {

// Device allocator only, excluding driver, staging and graph allocations.
struct AllocatorStats {
  std::uint64_t allocated_bytes;
  std::uint64_t backing_bytes;
  std::size_t slab_slots;
};

AllocatorStats allocator_stats();

struct DeviceCaps {
  bool coop_f16 = false;       // 16x16x16 f16 x f16 -> f32 coop matrix, subgroup 32
  bool coop_int8 = false;      // 16x16x{32,16} s8 x s8 -> s32 coop matrix, subgroup 32
  std::uint32_t coop_int8_k = 0;
  bool coop_mat2 = false;
  std::uint32_t cm2_max_wg_size = 0;
  std::uint32_t cm2_max_dim = 0;
  bool shader_f16 = false;
  bool storage_16bit = false;
  bool shader_i8 = false;
  bool storage_8bit = false;
  bool subgroup_arithmetic = false;
  bool subgroup_ballot = false;
  bool subgroup_shuffle = false;
  bool subgroup_size_control = false;
  std::uint32_t shared_memory_bytes = 0;
  std::uint32_t subgroup_size = 32;
  std::uint32_t min_subgroup = 32;
  std::uint32_t max_subgroup = 32;
  std::uint32_t max_push_constant_size = 128;
  std::uint32_t max_wg_size_x = 128;  // also bounded by maxComputeWorkGroupInvocations
  std::uint32_t max_wg_count[3] = {65535, 65535, 65535};
  std::string device_name;
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  std::uint32_t sm_count = 0;  // 0 when unknown (e.g. non-NV/AMD without shader core query)
  bool discrete = false;

#ifdef __APPLE__
  bool metal_rank_in = false;
  int metal_min_rows = 0;
  bool use_metal(int rows) const { return metal_min_rows && rows >= metal_min_rows; }
#endif
  bool vk14 = false;
  bool sync2 = false;
  bool fma16 = false;
  bool expect_assume = false;

  bool tiled_tier3() const {
    return !coop_f16 && !coop_mat2 && subgroup_size == 32 && shader_f16 && storage_16bit &&
           max_wg_size_x >= 128 && shared_memory_bytes >= 8192;
  }
  bool apple_tier3() const {
    return vendor_id == 0x106b && tiled_tier3();
  }
};

struct PipelineHandle {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
};

// Returns true when RWKV_VULKAN_DISABLE_COOP is enabled via environment variable.
bool coop_disabled_by_env();

// Returns true when RWKV_VULKAN_DISABLE_COOP2 or RWKV_VULKAN_DISABLE_COOP is enabled.
bool coop2_disabled_by_env();

// Returns capabilities of the currently active Vulkan device (initializes runtime on demand).
const DeviceCaps& caps(int device = -1);

// Returns a cached compute pipeline compiled from embedded SPIR-V words.
// When require_subgroup_32 is true, requires VK_EXT/1.3 subgroupSizeControl=32 + computeFullSubgroups.
PipelineHandle get_pipeline(
    const char* name,
    const std::uint32_t* spv_words,
    std::size_t spv_word_count,
    std::uint32_t push_constant_bytes,
    bool require_subgroup_32 = false,
    const VkSpecializationInfo* spec_info = nullptr,
    int device = -1);

// Records a compute dispatch + compute-only memory barrier into `stream` (nullptr = default stream).
// Automatically flushes if the stream reaches the dispatch watermark.
void dispatch(
    cudaStream_t stream,
    const PipelineHandle& pipe,
    const void* push_data,
    std::uint32_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy = 1,
    std::uint32_t gz = 1);

// Records a compute dispatch without emitting a trailing memory barrier.
void dispatch_no_barrier(
    cudaStream_t stream,
    const PipelineHandle& pipe,
    const void* push_data,
    std::uint32_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy = 1,
    std::uint32_t gz = 1);

// Emits a compute-only memory barrier (COMPUTE_SHADER_BIT write -> read|write).
void memory_barrier(cudaStream_t stream);

// Convenience helper converting a host pointer (from cudaMalloc) to its 64-bit GPU device address.
inline std::uint64_t bda(const void* p) noexcept {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p));
}

// Uploads a small transient parameter struct (e.g. when a shader needs >128 bytes of args)
// into a stream-lifetime ring buffer and returns its 64-bit GPU device address.
// Safe for back-to-back dispatches on the same stream; caller must NOT retain it across syncs.
std::uint64_t upload_params(cudaStream_t stream, const void* data, std::size_t bytes);

// Flush any queued work on `stream` without waiting on the CPU (best-effort).
void flush_stream(cudaStream_t stream);

// Record a byte-level fill using a small compute shader when offset/size aren't 4-byte aligned.
void byte_fill(cudaStream_t stream, void* dev_ptr, std::uint8_t value, std::size_t bytes);

// Per-pipeline GPU timestamp profiling (enabled via RWKV_VULKAN_PROFILE=1; zero overhead when off).
bool profile_enabled();
void profile_reset();
void profile_dump(const char* tag = nullptr);

// Minimal Vulkan command-buffer graph capture/replay for single-submit decode.
// Controlled by RWKV_VULKAN_GRAPHS (default ON when supported; set to 0 to disable).
bool graphs_enabled();
bool graph_is_capturing(cudaStream_t stream);
bool graph_begin_capture(cudaStream_t stream, std::uint64_t* out_graph_id);
bool graph_end_capture(cudaStream_t stream, std::uint64_t graph_id);
void graph_update_buffer(
    std::uint64_t graph_id, void* dev_dst, const void* host_src, std::size_t bytes);
bool graph_replay(cudaStream_t stream, std::uint64_t graph_id);
cudaError_t sync_decode_stream(cudaStream_t stream);
void graph_destroy(std::uint64_t graph_id);

}  // namespace rwkv::vk
