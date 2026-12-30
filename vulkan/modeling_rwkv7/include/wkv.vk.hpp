#pragma once

#include "decode_projection.hpp"
#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

void rwkv7_wkv_fp16_seq_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_seq_w0_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t, half* prefixes = nullptr,
    bool round_w_sum = false);

void rwkv7_wkv_fp16_one_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_w0_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_fused_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, const int* elapsed_t, const std::int32_t* slot_indices = nullptr,
    DecodeProjection projection = DecodeProjection::Standard);

bool rwkv7_wkv_fp16_chunk_dplr_supported(int B, int T, int H);

void rwkv7_wkv_fp16_chunk_dplr_fused_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, bool round_w_sum = false);

void rwkv7_wkv_fp16_varlen_w0_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int max_prefill_len,
    int C, int H,
    half* state, const std::int32_t* cu_seqlens, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp32io16_launch(
    cudaStream_t stream, int B, int T, int C, int H, int mode,
    float* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);

void rwkv7_wkv_fp32io16_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    float* state, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);

void rwkv7_wkv_fp32io16_varlen_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int C, int H,
    float* state, const std::int32_t* cu_seqlens, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);
