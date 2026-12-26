#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#ifdef RWKV_USE_HIP
#include "rwkv/hip/bf16.hpp"
#else
#include <cuda_bf16.h>
using bf16 = __nv_bfloat16;
__host__ __device__ inline float to_float(bf16 x) {
  return __bfloat162float(x);
}
__host__ __device__ inline bf16 to_bf16(float x) {
  return __float2bfloat16_rn(x);
}
#endif
namespace rwkv_bf16_training {
// Token position within a lane. Dense layouts pass offsets=nullptr and T rows
// per lane. Packed layouts pass device offsets[lanes + 1]: lane b owns rows
// [offsets[b], offsets[b + 1]) and may be empty; a valid row never maps to an
// empty lane.
struct LaneRow {
  int lane;
  bool first, last;
};
__host__ __device__ inline LaneRow lane_row(const int *offsets, int lanes,
                                            int T, long long row) {
  if (!offsets) {
    const int t = static_cast<int>(row % T);
    return {static_cast<int>(row / T), t == 0, t == T - 1};
  }
  int lo = 0, hi = lanes;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (offsets[mid] <= row)
      lo = mid;
    else
      hi = mid;
  }
  return {lo, offsets[lo] == row, offsets[lo + 1] == row + 1};
}
#ifdef RWKV_USE_HIP
inline bool is_wave64_device() {
  static thread_local int cached_dev = -1;
  static thread_local bool cached_w64 = false;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess)
    return false;
  if (dev != cached_dev) {
    int ws = 32;
    if (hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) !=
        hipSuccess)
      ws = 32;
    cached_dev = dev;
    cached_w64 = (ws == 64);
  }
  return cached_w64;
}
#endif
inline void gpu_check(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T> struct DeviceBuffer {
  T *p = nullptr;
  size_t n = 0;
  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (p)
      rwkv_gpu::check_cleanup(cudaFree(p), "cudaFree");
  }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer(DeviceBuffer &&b) noexcept
      : p(std::exchange(b.p, nullptr)), n(std::exchange(b.n, 0)) {}
  DeviceBuffer &operator=(DeviceBuffer &&b) noexcept {
    if (this != &b) {
      if (p)
        rwkv_gpu::check_cleanup(cudaFree(p), "cudaFree");
      p = std::exchange(b.p, nullptr);
      n = std::exchange(b.n, 0);
    }
    return *this;
  }
  void resize(size_t count, const char *name) {
    if (count == n)
      return;
    T *next = nullptr;
    if (count) {
      const auto error =
          cudaMalloc(reinterpret_cast<void **>(&next), count * sizeof(T));
      // A handled allocation failure must not surface again at the next
      // kernel launch check when the caller retries with a smaller batch.
      if (error == cudaErrorMemoryAllocation)
        (void)cudaGetLastError();
      gpu_check(error, name);
    }
    T *old = std::exchange(p, next);
    n = count;
    if (old)
      rwkv_gpu::check_cleanup(cudaFree(old), "cudaFree");
  }
  void zero(const char *name) {
    if (n) {
      gpu_check(cudaMemset(p, 0, n * sizeof(T)), name);
      // Synchronize the legacy default stream so subsequent work on
      // cudaStreamNonBlocking streams never races with this memset.
      gpu_check(cudaStreamSynchronize(nullptr), name);
    }
  }
  void zero_async(cudaStream_t stream, const char *name) {
    if (n)
      gpu_check(cudaMemsetAsync(p, 0, n * sizeof(T), stream), name);
  }
};
} // namespace rwkv_bf16_training
