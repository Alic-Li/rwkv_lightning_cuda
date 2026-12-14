#include "adapter_projection.hpp"
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstddef>

void rwkv7_cmix_sparse_one_launch(
    hipStream_t stream, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

void rwkv7_cmix_sparse_rows_launch(
    hipStream_t stream, int B, int T, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

// gfx90a 4096 x 16384 uses 64 * rows * C FP16 partials. Pass nullptr for portable kernels.
void rwkv7_cmix_sparse_multi_launch(hipStream_t stream, int rows, int C, int F,
                                    const half* preact, const half* weight, half* out, half* partials);

void rwkv7_cmix_sparse_down_relu_one_launch(
    hipStream_t stream, int C, int F, const half* preact, const half* value_fc, half* out, bool gfx90a, const rwkv7_server::modeling::ProjectionAdapter *producer=nullptr, half *partials=nullptr);

void rwkv7_cmix_sparse_down_relu_rows_launch(
    hipStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);

void rwkv7_cmix_sparse_down_relu_rows_t512_launch(
    hipStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);
