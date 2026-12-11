#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

void rwkv7_cmix_sparse_one_launch(
    cudaStream_t stream, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

void rwkv7_cmix_sparse_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

void rwkv7_cmix_sparse_down_relu_one_launch(
    cudaStream_t stream, int C, int F, const half* preact, const half* value_fc, half* out);

void rwkv7_cmix_sparse_down_relu_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);

void rwkv7_cmix_sparse_down_relu_rows_t512_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);

void rwkv7_cmix_sparse_down_relu_one_i8_launch(
    cudaStream_t stream, int C, int F, const half* preact,
    const std::int8_t* value_i8, const half* scale, half* out);

void rwkv7_cmix_sparse_down_relu_rows_i8_launch(
    cudaStream_t stream, int B, int T, int C, int F, const half* preact,
    const std::int8_t* value_i8, const half* scale, half* out);

void rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
    cudaStream_t stream, int B, int T, int C, int F, const half* preact,
    const std::int8_t* value_i8, const half* scale, half* out);

void rwkv7_cmix_stats_relu2_launch(
    cudaStream_t stream, int rows, int F, const half* preact,
    unsigned long long* nonzero, unsigned long long* total, unsigned int* max_bits);
