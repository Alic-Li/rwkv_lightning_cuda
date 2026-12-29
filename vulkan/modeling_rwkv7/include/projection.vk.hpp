#pragma once

#include "decode_projection.hpp"
#include "adapter_projection.hpp"
#include "split_k.hpp"

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

// Dense decode can opt into Split-K independently of zero skipping.
// SkipZero requires both the per-layer sparse policy and finite weights.
enum class FfnDecode { None, Dense, SkipZero };

// Match the eligibility flag passed to the workspace-backed launch below.
std::size_t rwkv7_vk_linear_f16_splitk_bytes(
    int M, int K, int N, bool transpose_b, FfnDecode ffn = FfnDecode::None);

void rwkv7_vk_linear_f16_ws_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, SplitKResidual* deferred,
    FfnDecode ffn = FfnDecode::None);

// DeferOutput lets an independent rank-in supply the final barrier.
// DeferReduction keeps the multiply barrier even for direct stores, since
// rank-in partials recorded before RKV must be visible to their reduction.
enum class RkvBarrier { Full, DeferOutput, DeferReduction };

void rwkv7_vk_linear_f16_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const half* wr, const half* wk, const half* wv,
    half* r, half* k, half* v,
    void* workspace = nullptr, std::size_t workspace_bytes = 0, RkvBarrier barrier = RkvBarrier::Full);

void rwkv7_v3a_linear_t_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y);

void rwkv7_v3a_linear_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y);

void rwkv7_v3a_linear_f16_orig_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y);

void rwkv7_v3a_linear_f16_orig_f32out_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, float* y_f32);

void rwkv7_v3a_linear_f16_orig_tuned_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y,
    bool transpose_weight = true);

void rwkv7_v3a_linear_t_act_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y);

struct PointCorrections {
  rwkv7_server::modeling::ProjectionAdapter cells[3]{};
  half* output[3]{};
};

// A split rank-in writes FP32 partials. Only the reduction needs both
// the partial addresses and the final FP16 output addresses.
struct RankInReduceParams {
  std::uint64_t partial[4];
  std::uint64_t y[4];
  std::uint32_t R[4];
  std::uint32_t M;
  std::uint32_t splits;
};

// The caller must issue a compute barrier between the two dispatches
// and keep the independent rank-in scratch alive until finish().
struct DeferredRankIn {
  RankInReduceParams params{};
  std::uint32_t gx = 0, groups = 0;
  bool preact = false;
  bool pending() const { return gx != 0; }
  void finish(cudaStream_t stream);
};

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, const PointCorrections* point = nullptr,
    bool coop_f16 = false, bool preact = false,
    void* workspace = nullptr, std::size_t workspace_bytes = 0, DeferredRankIn* deferred = nullptr,
    DecodeProjection projection = DecodeProjection::Standard);

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, const PointCorrections* point = nullptr,
    bool verify4 = false, bool coop_f16 = false, bool preact = false,
    void* workspace = nullptr, std::size_t workspace_bytes = 0, DeferredRankIn* deferred = nullptr,
    DecodeProjection projection = DecodeProjection::Standard);

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g, bool coop_f16 = false, bool preact = false,
    DecodeProjection projection = DecodeProjection::Standard);

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool wave64 = false, bool coop_f16 = false,
    bool preact = false,
    DecodeProjection projection = DecodeProjection::Standard);

void rwkv7_v3a_linear_t_vres_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y);

void rwkv7_batched_linear_f16_launch(
    cudaStream_t stream, int batches, int M, int K, int N,
    const half* x, const half* weight, bool transpose, half* y);

void rwkv7_mtp_linear4_launch(
    cudaStream_t stream, int N, const half* x, const half* weight, half* y);
