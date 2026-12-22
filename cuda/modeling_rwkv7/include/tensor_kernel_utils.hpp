#pragma once

#include "rwkv/runtime/gpu_primitives.hpp"
#include <stdint.h>
#include <cstddef>
#include <cstdint>

namespace rwkv7_tensor {

constexpr int LN_THREADS = 256;
constexpr int LN_SMALL_THREADS = 1024;
constexpr int LN_SMALL512_THREADS = 512;
constexpr int LN_SMALL_C = 4096;

using rwkv_gpu::ceil_div;
using rwkv_gpu::is_aligned16;

#if defined(__CUDACC__) || defined(__HIPCC__)
using rwkv_gpu::block_sum_t;
__device__ __forceinline__ float warp_sum(float v) {
  return rwkv_gpu::warp_sum32(v);
}
#endif

// Turing permits 1024 resident threads per SM; scope the smaller occupancy
// targets to SM75 so ptxas can honor launch bounds on every supported GPU.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
template <int Threads>
constexpr int kExactMinBlocks = Threads <= 128 ? 8 : 4;
template <int Threads>
constexpr int kNormMinBlocks = Threads <= 256 ? 4 : 1024 / Threads;
#else
template <int Threads>
constexpr int kExactMinBlocks = Threads <= 128 ? 12 : 6;
template <int Threads>
constexpr int kNormMinBlocks = Threads <= 320 ? 4 : 3;
#endif

}  // namespace rwkv7_tensor
