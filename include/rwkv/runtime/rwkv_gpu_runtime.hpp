#pragma once

#include <cstdio>

#ifdef RWKV_USE_VULKAN
#include "rwkv/vulkan/runtime_compat.hpp"
#elif defined(RWKV_USE_HIP)
#include "rwkv/hip/runtime_compat.hpp"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace rwkv_gpu {
// Report cleanup failures without interrupting teardown or exception unwinding.
inline void check_cleanup(cudaError_t error, const char* operation) noexcept {
  if (error != cudaSuccess)
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(error));
}
}  // namespace rwkv_gpu
