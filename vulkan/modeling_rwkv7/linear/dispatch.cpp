#include "linear.hpp"

#include "elementwise.vk.hpp"
#include "projection.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

// Forward declaration for SB6 W4/W6 asymmetric quantization launcher (Phase 3 Subagent 5).
namespace rwkv::vk {
std::size_t rwkv7_asym_workspace_bytes(int M, int N, int splits);
void rwkv7_asym_gather_rows_launch(
    cudaStream_t stream, int rows, int K,
    const std::int32_t* ids, const std::uint8_t* q, const half2* sm, half* out, int bits);
void rwkv7_asym_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::uint8_t* q, const half2* sm, half* y, int bits,
    void* workspace = nullptr, std::size_t workspace_bytes = 0, int force_split_k = 0);
}  // namespace rwkv::vk

// Defined in projection.cpp.
void rwkv7_vk_act_f16_launch(
    cudaStream_t stream, const half* x, half* y, std::uint64_t n, int act);
std::size_t rwkv7_vk_linear_f16_splitk_bytes(int M, int K, int N, bool transpose_b);
std::uint32_t rwkv7_vk_linear_f16_base_wgs(int M, int K, int N, bool transpose_b);
std::uint32_t rwkv7_vk_linear_f16_plan_splits(
    int M, int K, int N, bool transpose_b, std::size_t workspace_bytes);
void rwkv7_vk_linear_f16_ws_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, std::uint64_t* split4);
void rwkv7_vk_linear_f16_ws_relu_sq_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y);
void rwkv7_vk_linear_f16_ws_nb_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, bool force_no_split = false);
void rwkv7_vk_linear_f16_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const half* wr, const half* wk, const half* wv,
    half* r, half* k, half* v,
    void* workspace = nullptr, std::size_t workspace_bytes = 0, bool defer_rkv_barrier = false);

namespace rwkv7_server::modeling {

namespace {

int w8a16_dequant_override_min_m() {
  static const int env_override = []() {
    const char* v = std::getenv("RWKV_W8A16_DEQUANT_MIN_M");
    if (v == nullptr || v[0] == '\0') return 0;
    const int parsed = std::atoi(v);
    return parsed > 0 ? parsed : 0;
  }();
  return env_override;
}

}  // namespace

void linear_weight_launch(
    cudaStream_t stream, bool coop_f16, LinearGroup /*group*/,
    int M, int K, int N, const half* x, const GpuTensor* w,
    DeviceBuffer<unsigned char>& workspace, half* y,
    const ProjectionAdapter* adapter, std::uint64_t* split4) {
  if (split4) *split4 = 0;
  if (w->is_quantized() && (w->shape.size() != 2 || w->shape[0] != N || w->shape[1] != K)) {
    throw std::runtime_error("quantized projection shape mismatch: " + w->name);
  }
  if (w->is_quantized() && adapter != nullptr) {
    throw std::invalid_argument("adapter latent producer is not implemented for quantized weights");
  }

  if (w->is_asym()) {
    constexpr std::size_t kSb6WorkspaceBytes = std::size_t(32) << 20;
    if (workspace.n < kSb6WorkspaceBytes) {
      workspace.resize(kSb6WorkspaceBytes, "alloc SB6 workspace");
    }
    rwkv::vk::rwkv7_asym_linear_launch(
        stream, M, K, N, x, w->planes.p,
        reinterpret_cast<const half2*>(w->scale.p), y,
        w->quant_bits, workspace.p, workspace.n);
    return;
  }

  if (w->is_int8()) {
    constexpr std::size_t kBaseW8WorkspaceBytes = static_cast<std::size_t>(128) << 20;
    const int deq_min_m = w8a16_dequant_override_min_m();
    if (deq_min_m > 0 && coop_f16 && rwkv::vk::caps().coop_f16 &&
        M >= deq_min_m && (K & 15) == 0) {
      const std::size_t fp16_bytes = static_cast<std::size_t>(K) * static_cast<std::size_t>(N) * sizeof(half);
      const std::size_t fp16_aligned = (fp16_bytes + 255u) & ~std::size_t(255u);
      const std::size_t out_f32_bytes = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
      const std::size_t out_f32_aligned = (out_f32_bytes + 255u) & ~std::size_t(255u);
      constexpr std::size_t kMaxW8DequantWorkspaceBytes = static_cast<std::size_t>(192) << 20;
      const std::size_t deq_total_bytes = fp16_aligned + out_f32_aligned;
      if (deq_total_bytes <= kMaxW8DequantWorkspaceBytes) {
        workspace.resize(std::max(kBaseW8WorkspaceBytes, deq_total_bytes), "alloc W8 workspace");
        auto* deq_w = reinterpret_cast<half*>(workspace.p);
        auto* y_f32 = reinterpret_cast<float*>(workspace.p + fp16_aligned);
        rwkv7_w8a16_unpack_nk_launch(stream, K, N, w->i8.p, deq_w);
        rwkv7_v3a_linear_f16_orig_f32out_launch(
            stream, M, K, N, x, deq_w, nullptr, 0, y_f32);
        rwkv7_w8a16_scale_f32_to_f16_launch(
            stream, M, N, y_f32, reinterpret_cast<const half*>(w->scale.p), y);
        return;
      }
    }
    if (workspace.n < kBaseW8WorkspaceBytes) {
      workspace.resize(kBaseW8WorkspaceBytes, "alloc W8 workspace");
    }
    rwkv7_w8a16_linear_ex_launch(
        stream, M, K, N, x, w->i8.p,
        reinterpret_cast<const half*>(w->scale.p), W8BLayout::NK,
        y, workspace.p, workspace.n, 0, false, true, split4);
    return;
  }

  const std::size_t need = rwkv7_vk_linear_f16_splitk_bytes(M, K, N, /*transpose_b=*/true);
  if (need > workspace.n) {
    workspace.resize(need, "alloc FP16 Split-K workspace");
  }
  rwkv7_vk_linear_f16_ws_launch(
      stream, M, K, N, x, hp(w), /*transpose_b=*/true,
      workspace.p, workspace.n, y, split4);
}

void linear_weight_relu_sq_launch(
    cudaStream_t stream, bool coop_f16, LinearGroup group,
    int M, int K, int N, const half* x, const GpuTensor* w,
    DeviceBuffer<unsigned char>& workspace, half* y,
    const ProjectionAdapter* adapter) {
  if (w->is_quantized() && (w->shape.size() != 2 || w->shape[0] != N || w->shape[1] != K)) {
    throw std::runtime_error("quantized projection shape mismatch: " + w->name);
  }
  if (w->is_quantized() && adapter != nullptr) {
    throw std::invalid_argument("adapter latent producer is not implemented for quantized weights");
  }

  if (w->is_asym()) {
    linear_weight_launch(stream, coop_f16, group, M, K, N, x, w, workspace, y, adapter);
    rwkv7_relu_square_launch(stream, y, y, static_cast<long long>(M) * static_cast<long long>(N));
    return;
  }

  if (w->is_int8()) {
    constexpr std::size_t kBaseW8WorkspaceBytes = static_cast<std::size_t>(128) << 20;
    const int deq_min_m = w8a16_dequant_override_min_m();
    if (deq_min_m > 0 && coop_f16 && rwkv::vk::caps().coop_f16 &&
        M >= deq_min_m && (K & 15) == 0) {
      linear_weight_launch(stream, coop_f16, group, M, K, N, x, w, workspace, y, adapter);
      rwkv7_relu_square_launch(stream, y, y, static_cast<long long>(M) * static_cast<long long>(N));
      return;
    }
    if (workspace.n < kBaseW8WorkspaceBytes) {
      workspace.resize(kBaseW8WorkspaceBytes, "alloc W8 workspace");
    }
    rwkv7_w8a16_linear_ex_launch(
        stream, M, K, N, x, w->i8.p,
        reinterpret_cast<const half*>(w->scale.p), W8BLayout::NK,
        y, workspace.p, workspace.n, /*force_split_k=*/0,
        /*relu_sq=*/true, /*emit_barrier=*/true);
    return;
  }

  const std::size_t need = rwkv7_vk_linear_f16_splitk_bytes(M, K, N, /*transpose_b=*/true);
  if (need > workspace.n) {
    workspace.resize(need, "alloc FP16 Split-K workspace");
  }
  rwkv7_vk_linear_f16_ws_relu_sq_launch(
      stream, M, K, N, x, hp(w), /*transpose_b=*/true,
      workspace.p, workspace.n, y);
}

void linear_rkv_weight_launch(
    cudaStream_t stream, bool coop_f16,
    int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const GpuTensor* wr, const GpuTensor* wk, const GpuTensor* wv,
    DeviceBuffer<unsigned char>& workspace,
    half* r, half* k, half* v, bool defer_rkv_barrier) {
  if (!wr->is_quantized() && !wk->is_quantized() && !wv->is_quantized()) {
    if (M >= 1 && M < 8 && K >= 16) {
      rwkv7_vk_linear_f16_3way_launch(
          stream, M, K, N, xr, xk, xv, hp(wr), hp(wk), hp(wv), r, k, v,
          nullptr, 0, defer_rkv_barrier);
      return;
    }
    if (rwkv::vk::caps().coop_mat2 && M <= 256 && K >= 16) {
      if (M >= 8 && M <= 256) {
        const std::size_t need =
            static_cast<std::size_t>(3) * static_cast<std::size_t>(3) *
            static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float) + 256u;
        if (workspace.n < need) {
          workspace.resize(need, "alloc FP16 3-way Split-K workspace");
        }
      }
      rwkv7_vk_linear_f16_3way_launch(
          stream, M, K, N, xr, xk, xv, hp(wr), hp(wk), hp(wv), r, k, v,
          workspace.p, workspace.n, defer_rkv_barrier);
      return;
    }
    if (rwkv::vk::caps().coop_f16 && M >= 16 && M <= 256 && K >= 16) {
      rwkv7_vk_linear_f16_3way_launch(
          stream, M, K, N, xr, xk, xv, hp(wr), hp(wk), hp(wv), r, k, v);
      return;
    }
    const std::uint32_t base_wgs = rwkv7_vk_linear_f16_base_wgs(M, K, N, /*transpose_b=*/true);
    if (3u * base_wgs >= 120u) {
      // Force splits=1 and run R, K, V concurrently with a single trailing barrier.
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xr, hp(wr), true, workspace.p, workspace.n, r, true);
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xk, hp(wk), true, workspace.p, workspace.n, k, true);
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xv, hp(wv), true, workspace.p, workspace.n, v, true);
      rwkv::vk::memory_barrier(stream);
      return;
    }
    const std::size_t need = rwkv7_vk_linear_f16_splitk_bytes(M, K, N, /*transpose_b=*/true);
    if (need > workspace.n) {
      workspace.resize(need, "alloc FP16 Split-K workspace");
    }
    if (rwkv7_vk_linear_f16_plan_splits(M, K, N, /*transpose_b=*/true, workspace.n) == 1u) {
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xr, hp(wr), true, workspace.p, workspace.n, r, false);
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xk, hp(wk), true, workspace.p, workspace.n, k, false);
      rwkv7_vk_linear_f16_ws_nb_launch(stream, M, K, N, xv, hp(wv), true, workspace.p, workspace.n, v, false);
      rwkv::vk::memory_barrier(stream);
      return;
    }
  } else if (wr->is_int8() && wk->is_int8() && wv->is_int8() && !w8a16_dequant_override_min_m()) {
    if (M >= 1 && M <= 256) {
      constexpr std::size_t kBaseW8WorkspaceBytes = static_cast<std::size_t>(128) << 20;
      if (workspace.n < kBaseW8WorkspaceBytes) {
        workspace.resize(kBaseW8WorkspaceBytes, "alloc W8 workspace");
      }
      rwkv7_w8a16_linear_3way_launch(
          stream, M, K, N, xr, xk, xv,
          wr->i8.p, wk->i8.p, wv->i8.p,
          reinterpret_cast<const half*>(wr->scale.p),
          reinterpret_cast<const half*>(wk->scale.p),
          reinterpret_cast<const half*>(wv->scale.p),
          r, k, v, workspace.p, workspace.n, defer_rkv_barrier);
      return;
    }
    const std::uint32_t base_wgs = rwkv7_w8a16_base_wgs(M, N, W8BLayout::NK);
    if (3u * base_wgs >= 120u) {
      constexpr std::size_t kBaseW8WorkspaceBytes = static_cast<std::size_t>(128) << 20;
      if (workspace.n < kBaseW8WorkspaceBytes) {
        workspace.resize(kBaseW8WorkspaceBytes, "alloc W8 workspace");
      }
      rwkv7_w8a16_linear_ex_launch(
          stream, M, K, N, xr, wr->i8.p, reinterpret_cast<const half*>(wr->scale.p),
          W8BLayout::NK, r, workspace.p, workspace.n, /*force_split_k=*/1,
          /*relu_sq=*/false, /*emit_barrier=*/false);
      rwkv7_w8a16_linear_ex_launch(
          stream, M, K, N, xk, wk->i8.p, reinterpret_cast<const half*>(wk->scale.p),
          W8BLayout::NK, k, workspace.p, workspace.n, /*force_split_k=*/1,
          /*relu_sq=*/false, /*emit_barrier=*/false);
      rwkv7_w8a16_linear_ex_launch(
          stream, M, K, N, xv, wv->i8.p, reinterpret_cast<const half*>(wv->scale.p),
          W8BLayout::NK, v, workspace.p, workspace.n, /*force_split_k=*/1,
          /*relu_sq=*/false, /*emit_barrier=*/false);
      rwkv::vk::memory_barrier(stream);
      return;
    }
  }
  linear_weight_launch(stream, coop_f16, LinearGroup::AttC2C, M, K, N, xr, wr, workspace, r);
  linear_weight_launch(stream, coop_f16, LinearGroup::AttC2C, M, K, N, xk, wk, workspace, k);
  linear_weight_launch(stream, coop_f16, LinearGroup::AttC2C, M, K, N, xv, wv, workspace, v);
}

void linear_ffn_value_dense_launch(
    cudaStream_t stream, bool /*coop_f16*/,
    int M, int K, int N, const half* x,
    const half* weight_kn,
    DeviceBuffer<unsigned char>& workspace,
    half* y, std::uint64_t* split4) {
  if (split4) *split4 = 0;
  const std::size_t need = rwkv7_vk_linear_f16_splitk_bytes(M, K, N, /*transpose_b=*/false);
  if (need > workspace.n) {
    workspace.resize(need, "alloc FP16 KN Split-K workspace");
  }
  rwkv7_vk_linear_f16_ws_launch(
      stream, M, K, N, x, weight_kn, /*transpose_b=*/false,
      workspace.p, workspace.n, y, split4);
}

void linear_rank_in_launch(
    cudaStream_t stream, bool /*coop_f16*/,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t, half* y) {
  if (rows <= kLowrankInRowsT && weight_t != nullptr) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else if (weight_t != nullptr) {
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_launch(
    cudaStream_t stream, bool /*coop_f16*/,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t, half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC && weight_t != nullptr) {
    rwkv7_v3a_linear_t_f16_launch(stream, rows, K, N, x, weight_t, y);
  } else if (weight_t != nullptr) {
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, x, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, x, weight, y);
  }
}

void linear_rank_out_act_launch(
    cudaStream_t stream, bool /*coop_f16*/,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t,
    int act, half* act_scratch, half* y) {
  if (rows <= kLowrankOutRowsT && N >= kLowrankFusedMinC && weight_t != nullptr) {
    rwkv7_v3a_linear_t_act_f16_launch(stream, rows, K, N, x, weight_t, act, y);
    return;
  }
  rwkv7_vk_act_f16_launch(stream, x, act_scratch,
                          static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(K), act);
  if (weight_t != nullptr) {
    rwkv7_v3a_linear_f16_orig_launch(stream, rows, K, N, act_scratch, weight_t, y);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, K, N, act_scratch, weight, y);
  }
}

}  // namespace rwkv7_server::modeling
