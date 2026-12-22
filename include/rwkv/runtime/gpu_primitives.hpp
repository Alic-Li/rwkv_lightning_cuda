#pragma once

#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace rwkv_gpu {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RWKV_GPU_HD __host__ __device__
#else
#define RWKV_GPU_HD
#endif

RWKV_GPU_HD inline int64_t ceil_div(int64_t n, int64_t d) {
  return (n + d - 1) / d;
}

RWKV_GPU_HD inline bool is_aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

#undef RWKV_GPU_HD

#if defined(__CUDACC__) || defined(__HIPCC__)

#if (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    (defined(__GFX8__) || defined(__GFX9__))
constexpr int kWaveSize = 64;
#else
constexpr int kWaveSize = 32;
#endif

template <class T>
__device__ __forceinline__ T ldg_ro(const T* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return *p;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ float shfl_down(float v, int offset, int width = kWaveSize) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __shfl_down(v, offset, width);
#else
  return __shfl_down_sync(0xffffffffu, v, offset, width);
#endif
}

__device__ __forceinline__ float shfl_xor(float v, int mask, int width = kWaveSize) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __shfl_xor(v, mask, width);
#else
  return __shfl_xor_sync(0xffffffffu, v, mask, width);
#endif
}

__device__ __forceinline__ float shfl_bcast(float v, int src_lane, int width = kWaveSize) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __shfl(v, src_lane, width);
#else
  return __shfl_sync(0xffffffffu, v, src_lane, width);
#endif
}

// 32-lane sub-warp sum (works identically on CUDA, RDNA Wave32, and CDNA Wave64).
__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += shfl_down(v, offset, 32);
  }
  return v;
}

// Full hardware-wavefront sum (lane 0 holds the total).
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = kWaveSize >> 1; offset > 0; offset >>= 1) {
    v += shfl_down(v, offset, kWaveSize);
  }
  return v;
}

// Full hardware-wavefront sum broadcast to every lane in the wavefront.
__device__ __forceinline__ float warp_sum_bcast(float v) {
#pragma unroll
  for (int mask = kWaveSize >> 1; mask > 0; mask >>= 1) {
    v += shfl_xor(v, mask, kWaveSize);
  }
  return v;
}

// 32-lane sub-warp sum broadcast to all 32 lanes (e.g. 64-elem head groups).
__device__ __forceinline__ float warp_sum32_bcast(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += shfl_xor(v, mask, 32);
  }
  return v;
}

// Full hardware-wavefront max (lane 0 holds the max).
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = kWaveSize >> 1; offset > 0; offset >>= 1) {
    v = fmaxf(v, shfl_down(v, offset, kWaveSize));
  }
  return v;
}

// Full hardware-wavefront max broadcast to every lane in the wavefront.
__device__ __forceinline__ float warp_max_bcast(float v) {
#pragma unroll
  for (int mask = kWaveSize >> 1; mask > 0; mask >>= 1) {
    v = fmaxf(v, shfl_xor(v, mask, kWaveSize));
  }
  return v;
}

// 32-lane ballot compatible with both Wave32 and Wave64 hardware.
__device__ __forceinline__ unsigned ballot32(bool predicate) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  const auto votes = __ballot(predicate);
  const unsigned wave_lane = threadIdx.x & (kWaveSize - 1);
  return static_cast<unsigned>(votes >> (wave_lane & 32u));
#else
  return __ballot_sync(0xffffffffu, predicate);
#endif
}

// 2-barrier CTA FP32 sum using caller-provided scratch of >= (blockDim.x / kWaveSize) floats
// (allocating 8 floats suffices for up to 256 threads on Wave32 and 512 threads on Wave64).
__device__ __forceinline__ float block_sum_slot(float value, float* scratch) {
  const int lane = threadIdx.x & (kWaveSize - 1);
  const int wave = threadIdx.x / kWaveSize;
  const int nwaves = blockDim.x / kWaveSize;
  value = warp_sum(value);
  if (lane == 0) {
    scratch[wave] = value;
  }
  __syncthreads();
  if (wave == 0) {
    float v = (lane < nwaves) ? scratch[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) {
      scratch[0] = v;
    }
  }
  __syncthreads();
  return scratch[0];
}

// Fused 2-barrier CTA FP32 dual sum using two disjoint scratch arrays.
__device__ __forceinline__ void block_sum2_slot(
    float a, float b, float* sa, float* sb, float& out_a, float& out_b) {
  const int lane = threadIdx.x & (kWaveSize - 1);
  const int wave = threadIdx.x / kWaveSize;
  const int nwaves = blockDim.x / kWaveSize;
  a = warp_sum(a);
  b = warp_sum(b);
  if (lane == 0) {
    sa[wave] = a;
    sb[wave] = b;
  }
  __syncthreads();
  if (wave == 0) {
    float va = (lane < nwaves) ? sa[lane] : 0.0f;
    float vb = (lane < nwaves) ? sb[lane] : 0.0f;
    va = warp_sum(va);
    vb = warp_sum(vb);
    if (lane == 0) {
      sa[0] = va;
      sb[0] = vb;
    }
  }
  __syncthreads();
  out_a = sa[0];
  out_b = sb[0];
}

// 2-barrier CTA FP32 reduction broadcast to all threads.
// Callers performing back-to-back reductions without an intervening __syncthreads()
// must pass distinct Slot template arguments so each reduction uses disjoint SMEM.
template <int Threads, int Slot = 0>
__device__ __forceinline__ float block_sum_t(float x) {
  static_assert(Threads >= 32 && (Threads % 32) == 0 && Threads <= 1024,
                "block_sum_t requires warp-multiple Threads in [32, 1024]");
  if constexpr (Threads == 32) {
    return warp_sum32_bcast(x);
  } else if constexpr (Threads <= kWaveSize) {
    return warp_sum_bcast(x);
  } else {
    constexpr int kNumWaves = Threads / kWaveSize;
    __shared__ float partial[kNumWaves];
    const int lane = threadIdx.x & (kWaveSize - 1);
    const int wave = threadIdx.x / kWaveSize;
    x = warp_sum(x);
    if (lane == 0) {
      partial[wave] = x;
    }
    __syncthreads();
    if (wave == 0) {
      float v = (lane < kNumWaves) ? partial[lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) {
        partial[0] = v;
      }
    }
    __syncthreads();
    return partial[0];
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace rwkv_gpu
