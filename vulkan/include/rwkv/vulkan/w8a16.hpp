#pragma once

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

// Automatic Split-K plans and the shared forward workspace use the
// same cap. Larger sparse partials or explicit dequantization grow it on demand.
inline constexpr std::size_t kW8AutoPartialBytes = std::size_t(32) << 20;

enum class W8BLayout {
  NK,
  KN,
  PackedNK,
};

// Base workgroup count for Split-K planning. Aligned NK kernels may
// subdivide these logical tiles into smaller physical workgroups.
std::uint32_t rwkv7_w8a16_base_wgs(int M, int N, W8BLayout layout);

// Automatic dense Tier 3 KN plan for the ordered sparse prefill path
// (M >= 128, K divisible by 256, N divisible by 512).
int rwkv7_w8a16_kn_prefill_splits(int M, int K, int N);

// Vulkan accepts positive K/N and raw NK/KN layouts. PackedNK is rejected.
// Concurrent launches require separate output and split-K workspace.
// With split4 requested, a nonzero return address replaces y. Its four
// contiguous FP32 planes must be consumed before workspace reuse.
void rwkv7_w8a16_linear_ex_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0,
    bool relu_sq = false, bool emit_barrier = true,
    std::uint64_t* split4 = nullptr);

void rwkv7_w8a16_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0);

// Direct FP32 output variant (e.g. W8A16 LM head logits) — avoids intermediate FP16 logits + conversion.
void rwkv7_w8a16_linear_f32_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, float* y_f32, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0);

// Deferred launches require a compute barrier before reading R, K or V.
// Fused 3-way NK launch for R/K/V projections (single dispatch on coop_f16 && M >= 16).
void rwkv7_w8a16_linear_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const std::int8_t* qr, const std::int8_t* qk, const std::int8_t* qv,
    const half* sr, const half* sk, const half* sv,
    half* r, half* k, half* v,
    void* workspace = nullptr, std::size_t workspace_bytes = 0,
    bool defer_rkv_barrier = false);

void rwkv7_w8a16_dequant_nk_launch(
    cudaStream_t stream, int K, int N,
    const std::int8_t* q, const half* s, half* out_f16);

// Lossless INT8 -> FP16 unpack (NK layout, K % 16 == 0). Every int8 value
// [-128, 127] is represented exactly in FP16 with zero rounding error.
void rwkv7_w8a16_unpack_nk_launch(
    cudaStream_t stream, int K, int N,
    const std::int8_t* q, half* out_f16);

// Per-output-channel FP32 scale epilogue:
//   out_f16[m, n] = __float2half_rn(in_f32[m, n] * __half2float(scales[n]))
void rwkv7_w8a16_scale_f32_to_f16_launch(
    cudaStream_t stream, int M, int N,
    const float* in_f32, const half* scales, half* out_f16);
