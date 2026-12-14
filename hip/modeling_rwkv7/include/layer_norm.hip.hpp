#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstddef>

void rwkv7_v3a_layer_norm_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* weight, const half* bias, half* y, float eps, bool strict_batch_parity = false);

void rwkv7_v3a_add_layer_norm_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* x_out, half* y, float eps, bool strict_batch_parity = false);

void rwkv7_v3a_add_last_layer_norm_f16_launch(
    hipStream_t stream, int B, int T, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* y, float eps, bool strict_batch_parity = false);

void rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps);

void rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps);

void rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
    hipStream_t stream, int num_outputs, int C,
    const half* x, const half* residual, const int32_t* output_tok_indices,
    const half* weight, const half* bias, half* y, float eps);

void rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps);

void rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps);
