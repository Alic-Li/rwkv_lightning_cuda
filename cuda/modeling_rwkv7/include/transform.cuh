#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

void rwkv7_v4_bf16_to_f16_launch(
    cudaStream_t stream, const uint16_t* src_bf16, uint16_t* dst_f16, long long elems);

void rwkv7_v4_bf16_to_f16_transpose_launch(
    cudaStream_t stream, const uint16_t* src_bf16, uint16_t* dst_f16, int rows, int cols);

void rwkv7_v4_bf16_to_f16_transpose_rows_launch(
    cudaStream_t stream,
    const uint16_t* src_bf16,
    uint16_t* dst_f16,
    int chunk_rows,
    int cols,
    int total_rows,
    int row_offset);

void rwkv7_v4_f16_transpose_launch(
    cudaStream_t stream, const uint16_t* src_f16, uint16_t* dst_f16, int rows, int cols);

void rwkv7_v4_i8_transpose_launch(
    cudaStream_t stream, const std::int8_t* src_i8, std::int8_t* dst_i8, int rows, int cols);

void rwkv7_v4_emb_ln0_bf16_to_f16_launch(
    cudaStream_t stream, int V, int C,
    const uint16_t* emb_bf16, const uint16_t* weight_bf16, const uint16_t* bias_bf16,
    uint16_t* out_f16, float eps);

void rwkv7_v3a_add_f16_launch(
    cudaStream_t stream, const half* x, const half* y, half* out, long long elems);

void rwkv7_v3a_advance_i32_launch(cudaStream_t stream, int* x, int amount, long long elems);

void rwkv7_v3a_advance_i32_indexed_launch(
    cudaStream_t stream, int* x, const int32_t* slot_indices, int amount, int count);

void rwkv7_v3a_advance_i32_varlen_launch(
    cudaStream_t stream, int* x, const int32_t* slot_indices, const int32_t* cu_seqlens, int num_seqs);

void rwkv7_v4_gather_emb_f16_launch(
    cudaStream_t stream, int rows, int C, const int32_t* token_ids,
    const half* gpu_emb_ln0, half* out_x);
