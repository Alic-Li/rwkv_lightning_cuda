#pragma once

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/runtime/gpu_primitives.hpp"

namespace rwkv_bf16_training {

struct alignas(16) Bf16x8 {
  bf16 v[8];
};

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ Bf16x8 ld8(const bf16 *p) {
  union {
    uint4 u;
    Bf16x8 b;
  } r;
  r.u = *reinterpret_cast<const uint4 *>(p);
  return r.b;
}

__device__ __forceinline__ void st8(bf16 *p, Bf16x8 val) {
  union {
    uint4 u;
    Bf16x8 b;
  } r;
  r.b = val;
  *reinterpret_cast<uint4 *>(p) = r.u;
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace rwkv_bf16_training
