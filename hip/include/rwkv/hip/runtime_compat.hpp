#pragma once

#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__)
#define RWKV_HIP_CDNA_MFMA 1
#else
#define RWKV_HIP_CDNA_MFMA 0
#endif

namespace rwkv_hip {
inline bool is_cdna_arch(const char* arch) {
  if (!arch) return false;
  return std::strncmp(arch, "gfx90a", 6) == 0 ||
         std::strncmp(arch, "gfx940", 6) == 0 ||
         std::strncmp(arch, "gfx941", 6) == 0 ||
         std::strncmp(arch, "gfx942", 6) == 0;
}

inline bool is_cdna_device() {
  static thread_local int cached_dev = -1;
  static thread_local bool cached_cdna = false;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return false;
  if (dev != cached_dev) {
    hipDeviceProp_t prop{};
    cached_cdna = (hipGetDeviceProperties(&prop, dev) == hipSuccess) &&
                  is_cdna_arch(prop.gcnArchName);
    cached_dev = dev;
  }
  return cached_cdna;
}
}  // namespace rwkv_hip

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaFreeHost hipHostFree
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
constexpr auto cudaSuccess = hipSuccess;
constexpr auto cudaErrorMemoryAllocation = hipErrorOutOfMemory;
constexpr auto cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
constexpr auto cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
constexpr auto cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;

#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaFree hipFree
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaMalloc hipMalloc
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
