#pragma once

#include "rwkv/runtime/gpu_primitives.hpp"
#include <stdint.h>
#include <cstddef>
#include <cstdint>

namespace rwkv7_mixing {

using dtype = half;

using rwkv_gpu::ceil_div;
using rwkv_gpu::is_aligned16;

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ inline __half2 load_h2(const dtype* ptr) {
  return *reinterpret_cast<const __half2*>(ptr);
}

__device__ inline float load_h1(const dtype* ptr) {
  return __half2float(*reinterpret_cast<const __half*>(ptr));
}

__device__ inline void store_h1(dtype* ptr, float value) {
  *reinterpret_cast<__half*>(ptr) = __float2half_rn(value);
}

__device__ inline void store_h2(dtype* ptr, float x0, float x1) {
  *reinterpret_cast<__half2*>(ptr) = __floats2half2_rn(x0, x1);
}

__device__ inline float warp_sum(float v) {
  return rwkv_gpu::warp_sum32(v);
}

using rwkv_gpu::ballot32;

__device__ inline float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace rwkv7_mixing
