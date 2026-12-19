#pragma once

#include <cstdint>
#include <cstddef>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

enum class W8BLayout {
  NK,
  KN,
  PackedNK,
};

// HIP accepts positive K/N and raw NK/KN layouts. PackedNK is rejected.
// Concurrent launches require separate output and split-K workspace.
void rwkv7_w8a16_linear_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace = nullptr,
    std::size_t workspace_bytes = 0, int force_split_k = 0);

void rwkv7_w8a16_dequant_nk_launch(hipStream_t stream, int K, int N,
                                   const std::int8_t *q, const half *s,
                                   half *out_f16);

// Lossless INT8 -> FP16 unpack (NK layout, K % 16 == 0). Every int8 value
// [-128, 127] is represented exactly in FP16 with zero rounding error.
void rwkv7_w8a16_unpack_nk_launch(hipStream_t stream, int K, int N,
                                  const std::int8_t *q, half *out_f16);

// Per-output-channel FP32 scale epilogue:
//   out_f16[m, n] = __float2half_rn(in_f32[m, n] * __half2float(scales[n]))
void rwkv7_w8a16_scale_f32_to_f16_launch(hipStream_t stream, int M, int N,
                                         const float *in_f32, const half *scales,
                                         half *out_f16);
