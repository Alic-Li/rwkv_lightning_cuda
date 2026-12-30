#pragma once

#ifdef __APPLE__
#include "rwkv/vulkan/runtime_compat.hpp"

namespace rwkv::vk {
struct MetalContext;
struct MetalBuffer {
  void* handle;
  std::size_t offset;
};
enum class RankActivation { None, Tanh, Sigmoid };
struct MetalProjection {
  int m, k, n;
  const void* x;
  const void* weight;
  const void* scale;  // Null for FP16 rank-in.
  void* y;
  bool kn = false;
  bool relu_sq = false;
  RankActivation activation = RankActivation::None;
};

MetalContext* metal_create(const char* device_name, const char* mode);
bool metal_has_rank_in(const MetalContext* ctx);
int metal_min_rows(const MetalContext* ctx, const char* mode);
void metal_destroy(MetalContext* ctx);
const char* metal_status(const MetalContext* ctx);
void* metal_new_buffer(MetalContext* ctx, std::size_t size, void** heap);
void metal_release(void* buffer);
bool metal_submit(MetalContext* ctx, const MetalProjection* jobs, const MetalBuffer* buffers, int count);

// Runtime side. Resolve every operand before submitting any work.
bool metal_matmul(cudaStream_t stream, const MetalProjection* jobs, int count);
}  // namespace rwkv::vk
#endif
