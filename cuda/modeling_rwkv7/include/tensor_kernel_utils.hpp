#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

namespace rwkv7_tensor {

constexpr int LN_THREADS = 256;
constexpr int LN_SMALL_THREADS = 1024;
constexpr int LN_SMALL512_THREADS = 512;
constexpr int LN_SMALL_C = 4096;

inline int64_t ceil_div(int64_t n, int64_t d) {
  return (n + d - 1) / d;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_down_sync(0xffffffffu, x, offset);
  }
  return x;
}

template <int Threads>
__device__ __forceinline__ float block_sum_t(float x) {
  __syncthreads(); // Finish readers of the previous reduction before reuse.
  __shared__ float partial[Threads / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  x = warp_sum(x);
  if (lane == 0) {
    partial[warp] = x;
  }
  __syncthreads();
  x = (threadIdx.x < (Threads / 32)) ? partial[lane] : 0.0f;
  if (warp == 0) {
    x = warp_sum(x);
  }
  if (threadIdx.x == 0) {
    partial[0] = x;
  }
  __syncthreads();
  return partial[0];
}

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
