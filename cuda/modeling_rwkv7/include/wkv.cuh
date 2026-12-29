#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

// One head's two rank-one updates and decay, after FP16 rounding.
struct alignas(16) Rwkv7WkvDelta {
  static constexpr int Width = 64;
  half w[Width], k[Width], v[Width], b[Width], sa[Width];
};

#ifdef __CUDACC__
// Keep the verifier and prefix replay on the same sequence of rounded FMAs.
__device__ __forceinline__ half2 rwkv7_apply_delta(half2 s, half2 w, half2 k, half2 v, half2 b, half2 sa) {
  return __hfma2(s, w, __hfma2(k, v, __hfma2(sa, b, s)));
}
#endif

bool rwkv7_wkv_fp16_uses_chunk_dplr(int B, int T, int H);

void rwkv7_wkv_fp16_seq_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_seq_w0_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_w0_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_varlen_w0_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int max_prefill_len,
    int C, int H,
    half* state, const int32_t* cu_seqlens, const int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t);

void rwkv7_wkv_fp16_one_fused_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state,
    const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, const int* elapsed_t, const int32_t* slot_indices = nullptr);

void rwkv7_wkv_fp16_seq_fused_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state,
    const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, const int* elapsed_t, Rwkv7WkvDelta* deltas = nullptr);

void rwkv7_wkv_fp16_varlen_fused_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int max_prefill_len,
    int C, int H,
    half* state, const int32_t* cu_seqlens, const int32_t* slot_indices,
    const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, const int* elapsed_t);

void rwkv7_wkv_fp32io16_launch(
    cudaStream_t stream, int B, int T, int C, int H, int mode,
    float* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);

void rwkv7_wkv_fp32io16_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    float* state, const int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);

void rwkv7_wkv_fp32io16_varlen_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int C, int H,
    float* state, const int32_t* cu_seqlens, const int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y);
