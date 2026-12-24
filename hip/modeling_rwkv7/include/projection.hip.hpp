#pragma once
#include "adapter_projection.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstddef>

void rwkv7_v3a_linear_t_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y);

void rwkv7_v3a_linear_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y);

void rwkv7_v3a_linear_f16_orig_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y);

void rwkv7_v3a_linear_f16_orig_f32out_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, float* y_f32);

void rwkv7_v3a_linear_wave64_f16_launch(
    hipStream_t stream, int M, int K, int N, const half* x, const half* weight, half* y,
    const rwkv7_server::modeling::ProjectionAdapter* adapter = nullptr);

void rwkv7_v3a_linear_f16_orig_lt_cfg_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, int algo_index, half* y, bool transpose_weight = true);

void rwkv7_v3a_linear_f16_orig_tuned_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y,
    bool transpose_weight = true);

void rwkv7_v3a_linear_orig_rows_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int row_tile, int out_tile, half* y);

void rwkv7_v3a_linear_orig_rows_cfg_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int row_tile, int out_tile, half* y);

void rwkv7_v3a_linear_orig_rows_exact_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int out_tile, bool use4, half* y);

void rwkv7_v3a_linear_t_act_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y);

struct PointCorrections {
  rwkv7_server::modeling::ProjectionAdapter cells[3]{};
  half *output[3]{};
};
void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, const PointCorrections *point = nullptr,
    bool gfx90a = false);

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, const PointCorrections *point = nullptr,
    bool verify4 = false, bool gfx90a = false);

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g, bool gfx90a = false);

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool wave64 = false, bool gfx90a = false);

void rwkv7_v3a_linear_t_vres_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y);

void rwkv7_batched_linear_f16_launch(hipStream_t stream, int batches, int M, int K, int N,
                                    const half* x, const half* weight, bool transpose, half* y);

// Split a four-token NK projection into independent column groups.
// All groups read the same X and write disjoint slices of each output row.
void rwkv7_mtp_linear4_launch(hipStream_t stream, int N, const half* x, const half* weight, half* y);
