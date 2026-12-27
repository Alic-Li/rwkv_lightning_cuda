#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#define RWKV_VULKAN_COMPAT 1

// Minimal IEEE-754 binary16 host type matching CUDA/HIP `half` size & layout (2 bytes).
struct __half_raw {
  std::uint16_t x;
};

namespace rwkv_vk_fp16 {

inline std::uint16_t float_to_half_bits(float f) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  std::uint32_t exp = (bits >> 23) & 0xffu;
  std::uint32_t mant = bits & 0x7fffffu;

  if (exp == 0xffu) {
    // Inf or NaN
    return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x0200u | (mant >> 13) : 0u));
  }
  const int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    mant |= 0x00800000u;
    const int shift = 14 - new_exp;
    const std::uint32_t half_mant = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    const std::uint32_t round = (rem > halfway || (rem == halfway && (half_mant & 1u))) ? 1u : 0u;
    return static_cast<std::uint16_t>(sign | (half_mant + round));
  }
  // Normal: round to nearest even
  const std::uint32_t round_bit = 0x1000u;
  const std::uint32_t rem = mant & 0x1fffu;
  const std::uint32_t half_mant = mant >> 13;
  std::uint32_t res = sign | (static_cast<std::uint32_t>(new_exp) << 10) | half_mant;
  if (rem > round_bit || (rem == round_bit && (half_mant & 1u))) {
    res += 1u;
  }
  return static_cast<std::uint16_t>(res);
}

inline float half_bits_to_float(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1fu;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffu;
      bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

}  // namespace rwkv_vk_fp16

struct alignas(2) half {
  std::uint16_t x = 0;

  constexpr half() noexcept = default;
  explicit constexpr half(__half_raw raw) noexcept : x(raw.x) {}
  explicit half(float f) noexcept : x(rwkv_vk_fp16::float_to_half_bits(f)) {}
  explicit half(double d) noexcept : x(rwkv_vk_fp16::float_to_half_bits(static_cast<float>(d))) {}
  explicit half(int i) noexcept : x(rwkv_vk_fp16::float_to_half_bits(static_cast<float>(i))) {}

  operator float() const noexcept { return rwkv_vk_fp16::half_bits_to_float(x); }
  operator __half_raw() const noexcept { return {x}; }
};
static_assert(sizeof(half) == 2, "half must be 2 bytes");

struct alignas(4) half2 {
  half x{};
  half y{};

  constexpr half2() noexcept = default;
  constexpr half2(half a, half b) noexcept : x(a), y(b) {}
};
static_assert(sizeof(half2) == 4, "half2 must be 4 bytes");

using __half = half;
using __half2 = half2;

inline half __float2half(float f) noexcept { return half(f); }
inline half __float2half_rn(float f) noexcept { return half(f); }
inline float __half2float(half h) noexcept { return rwkv_vk_fp16::half_bits_to_float(h.x); }
inline half2 __halves2half2(half a, half b) noexcept { return half2(a, b); }
inline half2 __floats2half2_rn(float a, float b) noexcept { return half2(half(a), half(b)); }
inline float __low2float(half2 v) noexcept { return __half2float(v.x); }
inline float __high2float(half2 v) noexcept { return __half2float(v.y); }
inline half __ushort_as_half(std::uint16_t u) noexcept {
  half h;
  h.x = u;
  return h;
}
inline std::uint16_t __half_as_ushort(half h) noexcept { return h.x; }

// CUDA-compatible runtime types & API implemented on top of Vulkan BDA in runtime_compat.cpp.
enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInvalidValue = 1,
  cudaErrorInvalidDevice = 10,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999,
};

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
};

constexpr unsigned int cudaHostAllocDefault = 0;
constexpr unsigned int cudaStreamDefault = 0;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDefault = 0;
constexpr unsigned int cudaEventDisableTiming = 2;

struct RwkvVkStream;
struct RwkvVkEvent;
struct RwkvVkGraph;
struct RwkvVkGraphExec;

using cudaStream_t = RwkvVkStream*;
using cudaEvent_t = RwkvVkEvent*;
using cudaGraph_t = RwkvVkGraph*;
using cudaGraphExec_t = RwkvVkGraphExec*;

enum cudaDeviceAttr {
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrL2CacheSize = 38,
};

const char* cudaGetErrorString(cudaError_t error);
cudaError_t cudaGetLastError();

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device);
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device);
cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes);

cudaError_t cudaMalloc(void** devPtr, std::size_t size);
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, std::size_t size) {
  return cudaMalloc(reinterpret_cast<void**>(devPtr), size);
}
cudaError_t cudaFree(void* devPtr);

cudaError_t cudaHostAlloc(void** pHost, std::size_t size, unsigned int flags = cudaHostAllocDefault);
cudaError_t cudaFreeHost(void* ptr);

cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream = nullptr);
cudaError_t cudaMemcpy2DAsync(void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
                              std::size_t width, std::size_t height, cudaMemcpyKind kind,
                              cudaStream_t stream = nullptr);
cudaError_t cudaMemset(void* devPtr, int value, std::size_t count);
cudaError_t cudaMemsetAsync(void* devPtr, int value, std::size_t count, cudaStream_t stream = nullptr);

cudaError_t cudaStreamCreate(cudaStream_t* pStream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0);

cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
