#pragma once
#ifdef RWKV_USE_VULKAN
#include "rwkv/vulkan/w8a16.hpp"
#elif defined(RWKV_USE_HIP)
#include "rwkv/hip/w8a16.hpp"
#else

#include <cstdint>
#include <cstddef>

#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

enum class W8BLayout {
  NK,
  KN,
  PackedNK,
};

inline constexpr int kTuneVersion = 8;

struct W8A16DeviceInfo {
  int sm_count = 1;
  int compute_major = 0;
  char name[256] = {};
};

W8A16DeviceInfo rwkv7_w8a16_device_info();
void rwkv7_w8a16_tuning_reset();
void rwkv7_w8a16_tuning_set(int K, int N, W8BLayout layout, int m_bucket, int split_k);
int rwkv7_w8a16_tuning_get(int K, int N, W8BLayout layout, int M);

void rwkv7_v4_i8_pack_launch(
    cudaStream_t stream, const std::int8_t* src_nk, std::int8_t* dst_packed, int N, int K);

// K/N must be multiples of 64. X and qweight require 16-byte alignment;
// scale/Y require 4-byte alignment. Split-K scratch requires float alignment.
// Concurrent calls may share read-only inputs, but require separate Y/scratch.
// Device information and tuning lookups use the calling thread's current GPU.
void rwkv7_w8a16_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0);

void rwkv7_w8a16_linear_relu2_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0);

// Direct FP32-output PackedNK linear (e.g. vocab head logits -> out.values.p),
// rounding through FP16 for bit-exact parity while eliminating the intermediate
// FP16 logits write/read round-trip and f16_to_f32_kernel launch. Returns false
// when unsupported so callers can fall back to FP16 + f16_to_f32.
bool rwkv7_w8a16_linear_f32_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, float* y_f32, void* workspace = nullptr,
    std::size_t workspace_bytes = 0);

// Fused 3-way PackedNK M==1 GEMV (e.g., att_receptance + att_key + att_value).
void rwkv7_w8a16_linear_3way_m1_launch(
    cudaStream_t stream, int K, int N,
    const half* x0, const half* x1, const half* x2,
    const std::int8_t* qw0, const std::int8_t* qw1, const std::int8_t* qw2,
    const half* s0, const half* s1, const half* s2,
    half* y0, half* y1, half* y2);

// General multi-batch fused 3-way PackedNK linear (M >= 1): triples CTA parallelism
// for att_r/k/v, eliminating split-K overhead and 2/3 of kernel launches.
void rwkv7_w8a16_linear_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x0, const half* x1, const half* x2,
    const std::int8_t* qw0, const std::int8_t* qw1, const std::int8_t* qw2,
    const half* s0, const half* s1, const half* s2,
    half* y0, half* y1, half* y2,
    void* workspace = nullptr, std::size_t workspace_bytes = 0);
#endif
