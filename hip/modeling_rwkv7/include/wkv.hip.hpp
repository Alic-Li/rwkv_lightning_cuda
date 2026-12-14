#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

void rwkv7_wkv_fp16_seq_launch(
    hipStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_seq_w0_launch(
    hipStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t, half* prefixes = nullptr);

void rwkv7_wkv_fp16_one_launch(
    hipStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_w0_indexed_launch(
    hipStream_t stream, int B, int C, int H,
    half* state, const int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_varlen_w0_launch(
    hipStream_t stream, int num_seqs, int num_decode_seqs, int max_prefill_len,
    int C, int H,
    half* state, const int32_t* cu_seqlens, const int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp32io16_launch(
    hipStream_t stream, int B, int T, int C, int H, int mode,
    float* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, bool strict_batch_parity = false);

void rwkv7_wkv_fp32io16_indexed_launch(
    hipStream_t stream, int B, int C, int H,
    float* state, const int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, bool strict_batch_parity = false);

void rwkv7_wkv_fp32io16_varlen_launch(
    hipStream_t stream, int num_seqs, int num_decode_seqs, int C, int H,
    float* state, const int32_t* cu_seqlens, const int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);
