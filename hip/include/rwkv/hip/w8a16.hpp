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
