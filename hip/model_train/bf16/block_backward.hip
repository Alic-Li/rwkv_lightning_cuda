#include "rwkv/bf16_training/nora.hpp"
// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace rwkv_bf16_training {
namespace {

constexpr int kN = 64;
constexpr int kThreads = 256;
constexpr float kLnEps = 1.0e-5f;
constexpr float kGnEps = 64.0e-5f;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    x += __shfl_down(x, offset, 32);
  }
  return x;
}

__device__ __forceinline__ float wave64_sum(float v) {
#if defined(__GFX8__) || defined(__GFX9__)
  v += __shfl_xor(v, 32, 64);
  v += __shfl_xor(v, 16, 64);
  v += __shfl_xor(v, 8, 64);
  v += __shfl_xor(v, 4, 64);
  v += __shfl_xor(v, 2, 64);
  v += __shfl_xor(v, 1, 64);
#endif
  return v;
}

// Fused 4-Wave64 (256-thread = 4 heads/WG, 0 LDS, 0 barriers) post-WKV +
// GroupNorm(64) backward kernel for CDNA (gfx90a/gfx942). Eliminates the
// intermediate d_group_norm [rows, C] HBM round-trip while preserving exact
// BF16 rounding between post_backward and group_norm_64_backward.
__global__ __launch_bounds__(256) void post_gn_backward_kernel_w64(
    int H, int total_heads, const bf16 *__restrict__ group_norm,
    const bf16 *__restrict__ wkv_y, const bf16 *__restrict__ gn_weight,
    const bf16 *__restrict__ r, const bf16 *__restrict__ k,
    const bf16 *__restrict__ v, const bf16 *__restrict__ r_k,
    const bf16 *__restrict__ gate, const bf16 *__restrict__ dz,
    bf16 *__restrict__ d_wkv_y, bf16 *__restrict__ dr,
    bf16 *__restrict__ dk, bf16 *__restrict__ dv, bf16 *__restrict__ d_gate) {
#if defined(__GFX8__) || defined(__GFX9__)
  const int bth = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (bth >= total_heads)
    return;
  const int head = bth % H;
  const int lane = threadIdx.x & 63;
  const long long idx = static_cast<long long>(bth) * kN + lane;
  const int c = head * kN + lane;
  const float rv = to_float(r[idx]);
  const float kv = to_float(k[idx]);
  const float vv = to_float(v[idx]);
  const float gv = to_float(gate[idx]);
  const float upstream = to_float(dz[idx]);
  const float rk = to_float(r_k[c]);
  const float q = wave64_sum(rv * kv * rk);
  const float dq = wave64_sum(upstream * gv * vv);
  dr[idx] = to_bf16(dq * kv * rk);
  dk[idx] = to_bf16(dq * rv * rk);
  dv[idx] = to_bf16(upstream * gv * q);
  d_gate[idx] = to_bf16(upstream * (to_float(group_norm[idx]) + q * vv));

  // Fused GroupNorm(64) backward using exact BF16-rounded d_group_norm in reg.
  const float dgn = to_float(to_bf16(upstream * gv));
  const float xval = to_float(wkv_y[idx]);
  const float mean = wave64_sum(xval) * (1.0f / 64.0f);
  const float centered = xval - mean;
  const float rstd =
      rsqrtf(wave64_sum(centered * centered) * (1.0f / 64.0f) + kGnEps);
  const float xhat = centered * rstd;
  const float sdy = dgn * to_float(gn_weight[c]);
  const float mean_d = wave64_sum(sdy) * (1.0f / 64.0f);
  const float mean_dxh = wave64_sum(sdy * xhat) * (1.0f / 64.0f);
  d_wkv_y[idx] = to_bf16(rstd * (sdy - mean_d - xhat * mean_dxh));
#endif
}

__global__ __launch_bounds__(256) void kk_backward_kernel_w64(
    int H, int total_heads, const bf16 *__restrict__ original_k,
    const bf16 *__restrict__ alpha, const bf16 *__restrict__ neg_kk,
    const bf16 *__restrict__ k_k, const bf16 *__restrict__ k_a,
    const bf16 *__restrict__ dk_direct, const bf16 *__restrict__ d_new_k,
    const bf16 *__restrict__ d_neg_kk, const bf16 *__restrict__ d_kka,
    bf16 *__restrict__ dk, bf16 *__restrict__ d_a12) {
#if defined(__GFX8__) || defined(__GFX9__)
  const int bth = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (bth >= total_heads)
    return;
  const int head = bth % H;
  const int lane = threadIdx.x & 63;
  const long long idx = static_cast<long long>(bth) * kN + lane;
  const int c = head * kN + lane;
  const float kval = to_float(original_k[idx]);
  const float scale_k = to_float(k_k[c]);
  const float u = kval * scale_k;
  const float kk = -to_float(neg_kk[idx]);
  const float av = to_float(alpha[idx]);
  const float ka = to_float(k_a[c]);
  const float dnew = to_float(dk_direct[idx]) + to_float(d_new_k[idx]);
  const float dkk = -to_float(d_neg_kk[idx]) + to_float(d_kka[idx]) * av;
  const float norm = sqrtf(wave64_sum(u * u));
  const float inv = 1.0f / fmaxf(norm, 1.0e-12f);
  const float dot = wave64_sum(dkk * kk);
  const float du = norm > 1.0e-12f ? (dkk - kk * dot) * inv : dkk * inv;
  const float mix_scale = 1.0f - ka + av * ka;
  const float da = to_float(d_kka[idx]) * kk + dnew * kval * ka;
  dk[idx] = to_bf16(dnew * mix_scale + du * scale_k);
  d_a12[idx] = to_bf16(da * av * (1.0f - av));
#endif
}

__global__ __launch_bounds__(kN) void post_backward_kernel(
    int H, const bf16 *__restrict__ group_norm, const bf16 *__restrict__ r,
    const bf16 *__restrict__ k, const bf16 *__restrict__ v,
    const bf16 *__restrict__ r_k, const bf16 *__restrict__ gate,
    const bf16 *__restrict__ dz, bf16 *__restrict__ d_group_norm,
    bf16 *__restrict__ dr, bf16 *__restrict__ dk, bf16 *__restrict__ dv,
    bf16 *__restrict__ d_gate) {
  const int bth = blockIdx.x;
  const int head = bth % H;
  const int lane = threadIdx.x;
  const long long idx = static_cast<long long>(bth) * kN + lane;
  const int c = head * kN + lane;
  const float rv = to_float(r[idx]);
  const float kv = to_float(k[idx]);
  const float vv = to_float(v[idx]);
  const float gv = to_float(gate[idx]);
  const float upstream = to_float(dz[idx]);
  float q_piece = rv * kv * to_float(r_k[c]);
  float dq_piece = upstream * gv * vv;
  q_piece = warp_sum(q_piece);
  dq_piece = warp_sum(dq_piece);
  __shared__ float partial_q[2], partial_dq[2];
  if ((lane & 31) == 0) {
    partial_q[lane >> 5] = q_piece;
    partial_dq[lane >> 5] = dq_piece;
  }
  __syncthreads();
  const float q = partial_q[0] + partial_q[1];
  const float dq = partial_dq[0] + partial_dq[1];
  const float rk = to_float(r_k[c]);
  d_group_norm[idx] = to_bf16(upstream * gv);
  dr[idx] = to_bf16(dq * kv * rk);
  dk[idx] = to_bf16(dq * rv * rk);
  dv[idx] = to_bf16(upstream * gv * q);
  d_gate[idx] = to_bf16(upstream * (to_float(group_norm[idx]) + q * vv));
}

__global__ __launch_bounds__(kN) void kk_backward_kernel(
    int H, const bf16 *__restrict__ original_k, const bf16 *__restrict__ alpha,
    const bf16 *__restrict__ neg_kk, const bf16 *__restrict__ k_k,
    const bf16 *__restrict__ k_a, const bf16 *__restrict__ dk_direct,
    const bf16 *__restrict__ d_new_k, const bf16 *__restrict__ d_neg_kk,
    const bf16 *__restrict__ d_kka, bf16 *__restrict__ dk,
    bf16 *__restrict__ d_a12) {
  const int bth = blockIdx.x;
  const int head = bth % H;
  const int lane = threadIdx.x;
  const long long idx = static_cast<long long>(bth) * kN + lane;
  const int c = head * kN + lane;
  const float kval = to_float(original_k[idx]);
  const float scale_k = to_float(k_k[c]);
  const float u = kval * scale_k;
  const float kk = -to_float(neg_kk[idx]);
  const float av = to_float(alpha[idx]);
  const float ka = to_float(k_a[c]);
  // Both the WKV recurrence and the post-WKV rkv residual consume new_k.
  // Combine those two edges before differentiating new_k =
  // original_k * (1 - k_a + alpha * k_a).
  const float dnew = to_float(dk_direct[idx]) + to_float(d_new_k[idx]);
  const float dkk = -to_float(d_neg_kk[idx]) + to_float(d_kka[idx]) * av;
  float norm_piece = u * u;
  float dot_piece = dkk * kk;
  norm_piece = warp_sum(norm_piece);
  dot_piece = warp_sum(dot_piece);
  __shared__ float norm_part[2], dot_part[2];
  if ((lane & 31) == 0) {
    norm_part[lane >> 5] = norm_piece;
    dot_part[lane >> 5] = dot_piece;
  }
  __syncthreads();
  const float norm = sqrtf(norm_part[0] + norm_part[1]);
  const float inv = 1.0f / fmaxf(norm, 1.0e-12f);
  const float dot = dot_part[0] + dot_part[1];
  const float du = norm > 1.0e-12f ? (dkk - kk * dot) * inv : dkk * inv;
  const float mix_scale = 1.0f - ka + av * ka;
  const float da = to_float(d_kka[idx]) * kk + dnew * kval * ka;
  dk[idx] = to_bf16(dnew * mix_scale + du * scale_k);
  d_a12[idx] = to_bf16(da * av * (1.0f - av));
}

struct Bf16x8BlkBwd {
  bf16 v[8];
};
__device__ __forceinline__ Bf16x8BlkBwd ld8_bb(const bf16 *p) {
  union {
    uint4 u;
    Bf16x8BlkBwd b;
  } r;
  r.u = *reinterpret_cast<const uint4 *>(p);
  return r.b;
}
__device__ __forceinline__ void st8_bb(bf16 *p, Bf16x8BlkBwd b) {
  union {
    uint4 u;
    Bf16x8BlkBwd b;
  } r;
  r.b = b;
  *reinterpret_cast<uint4 *>(p) = r.u;
}
static inline bool aligned16_bb(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
__global__ __launch_bounds__(256) void
vres_backward_kernel_v8(const bf16 *__restrict__ v_base,
                        const bf16 *__restrict__ v_first,
                        const bf16 *__restrict__ gate,
                        const bf16 *__restrict__ dv,
                        const bf16 *__restrict__ post_dv,
                        bf16 *__restrict__ dv_base, bf16 *__restrict__ dv12,
                        bf16 *__restrict__ dv_first, std::size_t n8) {
  const std::size_t i8 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i8 >= n8)
    return;
  const Bf16x8BlkBwd gv = ld8_bb(gate + i8 * 8);
  const Bf16x8BlkBwd dvv = ld8_bb(dv + i8 * 8);
  const Bf16x8BlkBwd pdv = post_dv ? ld8_bb(post_dv + i8 * 8) : Bf16x8BlkBwd{};
  const Bf16x8BlkBwd bv = ld8_bb(v_base + i8 * 8);
  const Bf16x8BlkBwd fv = ld8_bb(v_first + i8 * 8);
  Bf16x8BlkBwd dvb, dv12v;
  if (dv_first) {
    Bf16x8BlkBwd dvf = ld8_bb(dv_first + i8 * 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float g = to_float(gv.v[k]);
      const float u =
          post_dv ? to_float(to_bf16(to_float(dvv.v[k]) + to_float(pdv.v[k])))
                  : to_float(dvv.v[k]);
      const float b = to_float(bv.v[k]);
      const float f = to_float(fv.v[k]);
      dvb.v[k] = to_bf16(u * (1.0f - g));
      dv12v.v[k] = to_bf16(u * (f - b) * g * (1.0f - g));
      dvf.v[k] = to_bf16(to_float(dvf.v[k]) + u * g);
    }
    st8_bb(dv_first + i8 * 8, dvf);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float g = to_float(gv.v[k]);
      const float u =
          post_dv ? to_float(to_bf16(to_float(dvv.v[k]) + to_float(pdv.v[k])))
                  : to_float(dvv.v[k]);
      const float b = to_float(bv.v[k]);
      const float f = to_float(fv.v[k]);
      dvb.v[k] = to_bf16(u * (1.0f - g));
      dv12v.v[k] = to_bf16(u * (f - b) * g * (1.0f - g));
    }
  }
  st8_bb(dv_base + i8 * 8, dvb);
  st8_bb(dv12 + i8 * 8, dv12v);
}

__global__ void
vres_backward_kernel(const bf16 *__restrict__ v_base,
                     const bf16 *__restrict__ v_first,
                     const bf16 *__restrict__ gate, const bf16 *__restrict__ dv,
                     bf16 *__restrict__ dv_base, bf16 *__restrict__ dv12,
                     bf16 *__restrict__ dv_first, std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float g = to_float(gate[i]);
  const float upstream = to_float(dv[i]);
  const float base = to_float(v_base[i]);
  const float first = to_float(v_first[i]);
  dv_base[i] = to_bf16(upstream * (1.0f - g));
  dv12[i] = to_bf16(upstream * (first - base) * g * (1.0f - g));
  if (dv_first) {
    dv_first[i] = to_bf16(to_float(dv_first[i]) + upstream * g);
  }
}

void copy(hipStream_t stream, const bf16 *source, bf16 *destination,
          std::size_t n) {
  if (source == destination)
    return;
  const hipError_t error = hipMemcpyAsync(
      destination, source, n * sizeof(bf16), hipMemcpyDeviceToDevice, stream);
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

void require_pointer(const void *pointer, const char *name) {
  if (!pointer) {
    throw std::invalid_argument(std::string("missing block tape/weight: ") +
                                name);
  }
}

int blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

} // namespace

std::size_t
block_backward_workspace_elements_impl(int rows, const FrozenBlockWeights &w) {
  const std::size_t row = static_cast<std::size_t>(rows);
  const std::size_t R = row * w.channels;
  const std::size_t F = row * w.ffn;
  const std::size_t main_pool =
      std::max(R * 12, R * 3 + F * 2);
  const std::size_t low_rank =
      row * static_cast<std::size_t>(std::max(
                {2 * w.rank_w, w.rank_a, 2 * w.rank_g, w.rank_v}));
  return main_pool + low_rank;
}

std::size_t
block_backward_workspace_bf16_elements(int batch, int time,
                                       const FrozenBlockWeights &w) {
  if (batch <= 0 || time <= 0 || w.channels <= 0 || w.ffn <= 0 ||
      w.heads <= 0 || w.channels != w.heads * kN || w.rank_w <= 0 ||
      w.rank_a <= 0 || w.rank_g <= 0 || w.rank_v < 0) {
    throw std::invalid_argument("invalid block backward dimensions");
  }
  return block_backward_workspace_elements_impl(batch * time, w);
}

} // namespace rwkv_bf16_training

namespace rwkv_bf16_training {

void block_backward_state_only(hipStream_t stream, const bf16 *grad_out,
                               bf16 *grad_in, BlockBackwardState state_grad,
                               const BlockTapeView &tape,
                               const FrozenBlockWeights &w, bf16 *workspace,
                               std::size_t workspace_elements,
                               bool layer_zero) {
  const int rows = tape_rows(tape);
  const std::size_t required =
      block_backward_workspace_bf16_elements(1, rows, w);
  if (!workspace || workspace_elements < required || !grad_out ||
      (!grad_in && !layer_zero) ||
      !state_grad.initial_state_grad) {
    throw std::invalid_argument("invalid block backward buffers");
  }
  if (tape.batch <= 0 || tape.time <= 0) {
    throw std::invalid_argument("invalid block tape shape");
  }
  const std::pair<const void *, const char *> required_items[] = {
      {tape.x, "x"},
      {tape.ln1, "ln1"},
      {tape.r, "r"},
      {tape.raw_w, "raw_w"},
      {tape.k, "k"},
      {tape.v_base, "v_base"},
      {tape.wkv_k, "wkv_k"},
      {tape.alpha, "alpha"},
      {tape.neg_kk, "neg_kk"},
      {tape.kka, "kka"},
      {tape.w1_tanh, "w1_tanh"},
      {tape.g1_sigmoid, "g1_sigmoid"},
      {tape.v, "v"},
      {tape.wkv_y, "wkv_y"},
      {tape.att_group_norm, "att_group_norm"},
      {tape.att_gate, "att_gate"},
      {tape.x_after_att, "x_after_att"},
      {tape.ln2, "ln2"},
      {tape.ffn_hid, "ffn_hid"},
      {w.ln1_weight, "ln1_weight"},
      {w.ln2_weight, "ln2_weight"},
      {w.receptance, "receptance"},
      {w.key, "key"},
      {w.value, "value"},
      {w.output, "output"},
      {w.w1, "w1"},
      {w.w2, "w2"},
      {w.a1, "a1"},
      {w.a2, "a2"},
      {w.g1, "g1"},
      {w.g2, "g2"},
      {w.k_k, "k_k"},
      {w.k_a, "k_a"},
      {w.r_k, "r_k"},
      {w.att_group_norm_weight, "att_group_norm_weight"},
      {w.ffn_mix, "ffn_mix"},
      {w.ffn_key, "ffn_key"},
      {w.ffn_value, "ffn_value"}};
  for (const auto &item : required_items) {
    require_pointer(item.first, item.second);
  }
  if (!layer_zero) {
    require_pointer(tape.v_first, "v_first");
    require_pointer(tape.v_gate, "v_gate");
    require_pointer(w.v1, "v1");
    require_pointer(w.v2, "v2");
    if (w.rank_v <= 0)
      throw std::invalid_argument("nonzero layer requires rank_v");
  }

  // Regenerate only this layer's WKV history just before consuming it.
  if (tape.wkv_replay_initial) {
    wkv_forward(stream, IoType::BF16,
                {tape.batch, tape.time, w.heads, kN, tape.offsets,
                 tape.doc_start, tape.doc_initial_state},
                tape.wkv_replay_initial, tape.r, tape.raw_w, tape.wkv_k, tape.v,
                tape.neg_kk, tape.kka, tape.wkv_y, tape.wkv_replay_final,
                tape.wkv);
  }

  const int C = w.channels;
  const std::size_t R = static_cast<std::size_t>(rows) * C;
  const std::size_t F = static_cast<std::size_t>(rows) * w.ffn;
  const std::size_t main_pool = std::max(R * 12, R * 3 + F * 2);
  // Lifetime-colored workspace: Stage 1 (FFN) and Stage 2 (Attention) are
  // disjoint after grad_x_after (slot 0), reducing peak scratch from 39R -> 12R.
  bf16 *const grad_x_after = workspace;
  bf16 *const d_act = workspace + R;
  bf16 *const d_hid = workspace + R + F;
  bf16 *const d_mixed = workspace + R + 2 * F;
  bf16 *const d_ln2 = workspace + 2 * R + 2 * F;

  auto slot = [&](int idx) -> bf16 * {
    return workspace + static_cast<std::size_t>(idx) * R;
  };
  bf16 *const d_post = slot(1);
  bf16 *const d_gn = slot(2);
  bf16 *const d_wkv_y = slot(3);
  bf16 *const post_dr = slot(4);
  bf16 *const post_dk = slot(5);
  bf16 *const post_dv = slot(6);
  bf16 *const d_gate = slot(7);
  bf16 *const wkv_dr = slot(1);
  bf16 *const d_w = slot(2);
  bf16 *const d_wkv_k = slot(8);
  bf16 *const d_v = slot(9);
  bf16 *const d_neg_kk = slot(10);
  bf16 *const d_kka = slot(11);
  bf16 *const d_k = slot(3);
  bf16 *const d_a12 = slot(4);
  bf16 *const d_v_base = slot(5);
  bf16 *const d_v12 = slot(8);
  bf16 *const dx_w = slot(6);
  bf16 *const dx_a = slot(9);
  bf16 *const dx_g = slot(10);
  bf16 *const dx_r = slot(11);
  bf16 *const dx_k = slot(2);
  bf16 *const dx_v = slot(4);
  bf16 *const d_ln1 = slot(1);
  bf16 *const lr_buf = workspace + main_pool;

  // ChannelMix/FFN, followed by the residual into x_after_att.
  linear_runtime_backward_input_bf16(stream, rows, w.ffn, C, grad_out,
                                     w.ffn_value, d_act);
  rwkv_bf16_nora::backward_target(stream, w, tape, 5, grad_out, d_act);
  relu_square_backward_input_bf16(stream, tape.ffn_hid, d_act, d_hid, F);
  linear_orig_backward_input_bf16(stream, rows, C, w.ffn, d_hid, w.ffn_key,
                                  d_mixed);
  rwkv_bf16_nora::backward_target(stream, w, tape, 4, d_hid, d_mixed);
  const bf16 *ffn_grads[] = {d_mixed};
  const bf16 *ffn_mixes[] = {w.ffn_mix};
  time_mix_backward_input_bf16(stream, tape.batch, tape.time, C, 1, ffn_grads,
                               ffn_mixes, d_ln2, state_grad.ffn_shift_grad,
                               tape.offsets, tape.doc_start,
                               state_grad.final_ffn_shift_grad);
  add_last_shift_gradient(stream, tape.batch, tape.time, C, d_ln2,
                          state_grad.final_ffn_shift_grad, tape.offsets);
  layer_norm_backward_input_bf16(stream, rows, C, tape.x_after_att,
                                 w.ln2_weight, d_ln2, grad_x_after, kLnEps,
                                 grad_out);

  // Attention output projection and fused post-WKV GroupNorm/rkv/gate.
  linear_orig_backward_input_bf16(stream, rows, C, C, grad_x_after, w.output,
                                  d_post);
  rwkv_bf16_nora::backward_target(stream, w, tape, 3, grad_x_after, d_post);
  if (is_wave64_device() && C == w.heads * kN) {
    post_gn_backward_kernel_w64<<<(rows * w.heads + 3) / 4, 256, 0, stream>>>(
        w.heads, rows * w.heads, tape.att_group_norm, tape.wkv_y,
        w.att_group_norm_weight, tape.r, tape.wkv_k, tape.v, w.r_k,
        tape.att_gate, d_post, d_wkv_y, post_dr, post_dk, post_dv, d_gate);
  } else {
    post_backward_kernel<<<rows * w.heads, kN, 0, stream>>>(
        w.heads, tape.att_group_norm, tape.r, tape.wkv_k, tape.v, w.r_k,
        tape.att_gate, d_post, d_gn, post_dr, post_dk, post_dv, d_gate);
    group_norm_backward_input_bf16(stream, rows, C, w.heads, tape.wkv_y,
                                   w.att_group_norm_weight, d_gn, d_wkv_y,
                                   kGnEps);
  }

  // Exact WKV reverse recurrence. The only persistent result is ds_initial.
  wkv_backward_input(stream, IoType::BF16,
                     {tape.batch, tape.time, w.heads, kN, tape.offsets,
                      tape.doc_start, tape.doc_initial_state},
                     tape.r, tape.raw_w, tape.wkv_k, tape.v, tape.neg_kk,
                     tape.kka, d_wkv_y, state_grad.final_state_grad, tape.wkv,
                     state_grad.initial_state_grad, wkv_dr, d_w, d_wkv_k, d_v,
                     d_neg_kk, d_kka, state_grad.doc_state_grad);
  if (layer_zero && !grad_in && !state_grad.att_shift_grad && !w.gate_w && !w.gate_a && !w.gate_g) {
    // The frozen-embedding executor explicitly opts out of these outputs.
    // Keep all state and adapter gradients, including the v_first edge from
    // later layers, without computing or reading unused input adjoints.
    const bool need_r = w.miss[0].gradient || w.miss[0].gradient_a;
    const bool need_k = w.miss[1].gradient || w.miss[1].gradient_a;
    const bool need_v = w.miss[2].gradient || w.miss[2].gradient_a;
    if (need_r) {
      add_inplace_bf16(stream, wkv_dr, post_dr, R);
      rwkv_bf16_nora::backward_target(stream, w, tape, 0, wkv_dr, nullptr);
    }
    if (need_k) {
      if (is_wave64_device()) {
        kk_backward_kernel_w64<<<(rows * w.heads + 3) / 4, 256, 0, stream>>>(
            w.heads, rows * w.heads, tape.k, tape.alpha, tape.neg_kk, w.k_k,
            w.k_a, post_dk, d_wkv_k, d_neg_kk, d_kka, d_k, d_a12);
      } else {
        kk_backward_kernel<<<rows * w.heads, kN, 0, stream>>>(
            w.heads, tape.k, tape.alpha, tape.neg_kk, w.k_k, w.k_a, post_dk,
            d_wkv_k, d_neg_kk, d_kka, d_k, d_a12);
      }
      rwkv_bf16_nora::backward_target(stream, w, tape, 1, d_k, nullptr);
    }
    if (need_v) {
      add_inplace_bf16(stream, d_v, post_dv, R);
      if (state_grad.v_first_grad) {
        add_inplace_bf16(stream, d_v, state_grad.v_first_grad, R);
      }
      rwkv_bf16_nora::backward_target(stream, w, tape, 2, d_v, nullptr);
    }
    return;
  }
  add_inplace_bf16(stream, wkv_dr, post_dr, R);

  if (is_wave64_device()) {
    kk_backward_kernel_w64<<<(rows * w.heads + 3) / 4, 256, 0, stream>>>(
        w.heads, rows * w.heads, tape.k, tape.alpha, tape.neg_kk, w.k_k, w.k_a,
        post_dk, d_wkv_k, d_neg_kk, d_kka, d_k, d_a12);
  } else {
    kk_backward_kernel<<<rows * w.heads, kN, 0, stream>>>(
        w.heads, tape.k, tape.alpha, tape.neg_kk, w.k_k, w.k_a, post_dk,
        d_wkv_k, d_neg_kk, d_kka, d_k, d_a12);
  }

  // v_first is a cross-layer edge. Reverse layers accumulate it until layer 0.
  if (layer_zero) {
    add_bf16(stream, d_v, post_dv, d_v_base, R);
    if (state_grad.v_first_grad)
      add_inplace_bf16(stream, d_v_base, state_grad.v_first_grad, R);
  } else {
    if ((R & 7) == 0 && aligned16_bb(tape.v_base) &&
        aligned16_bb(tape.v_first) && aligned16_bb(tape.v_gate) &&
        aligned16_bb(d_v) && aligned16_bb(post_dv) && aligned16_bb(d_v_base) &&
        aligned16_bb(d_v12) &&
        (!state_grad.v_first_grad || aligned16_bb(state_grad.v_first_grad))) {
      vres_backward_kernel_v8<<<blocks(R >> 3), kThreads, 0, stream>>>(
          tape.v_base, tape.v_first, tape.v_gate, d_v, post_dv, d_v_base, d_v12,
          state_grad.v_first_grad, R >> 3);
    } else {
      add_inplace_bf16(stream, d_v, post_dv, R);
      vres_backward_kernel<<<blocks(R), kThreads, 0, stream>>>(
          tape.v_base, tape.v_first, tape.v_gate, d_v, d_v_base, d_v12,
          state_grad.v_first_grad, R);
    }
  }

  // Accumulate selected gate gradients before reusing the adjoint buffers.
  bf16 *d_w_tanh = lr_buf;
  bf16 *d_w1 = lr_buf + static_cast<std::size_t>(rows) * w.rank_w;
  linear_runtime_backward_input_bf16(stream, rows, w.rank_w, C, d_w, w.w2,
                                     d_w_tanh);
  tanh_backward_input_bf16(stream, tape.w1_tanh, d_w_tanh, d_w1,
                           static_cast<std::size_t>(rows) * w.rank_w);
  if (w.gate_w)
    rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_w, w.mix_w, w.w1,
        tape.w1_tanh, d_w1, d_w, dx_w, w.gate_w);
  linear_runtime_backward_input_bf16(stream, rows, C, w.rank_w, d_w1, w.w1,
                                     dx_w);

  bf16 *d_a1 = lr_buf;
  linear_runtime_backward_input_bf16(stream, rows, w.rank_a, C, d_a12, w.a2,
                                     d_a1);
  if (w.gate_a)
    rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_a, w.mix_a, w.a1,
        nullptr, d_a1, d_a12, dx_a, w.gate_a);
  linear_runtime_backward_input_bf16(stream, rows, C, w.rank_a, d_a1, w.a1,
                                     dx_a);

  bf16 *d_g_sigmoid = lr_buf;
  bf16 *d_g1 = lr_buf + static_cast<std::size_t>(rows) * w.rank_g;
  linear_runtime_backward_input_bf16(stream, rows, w.rank_g, C, d_gate, w.g2,
                                     d_g_sigmoid);
  sigmoid_backward_input_bf16(stream, tape.g1_sigmoid, d_g_sigmoid, d_g1,
                              static_cast<std::size_t>(rows) * w.rank_g);
  if (w.gate_g)
    rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_g, w.mix_g, w.g1,
        tape.g1_sigmoid, d_g1, d_gate, dx_g, w.gate_g);
  linear_runtime_backward_input_bf16(stream, rows, C, w.rank_g, d_g1, w.g1,
                                     dx_g);

  // Base r/k/v projections.
  linear_orig_backward_input_bf16(stream, rows, C, C, wkv_dr, w.receptance,
                                  dx_r);
  rwkv_bf16_nora::backward_target(stream, w, tape, 0, wkv_dr, dx_r);
  linear_orig_backward_input_bf16(stream, rows, C, C, d_k, w.key, dx_k);
  rwkv_bf16_nora::backward_target(stream, w, tape, 1, d_k, dx_k);
  linear_orig_backward_input_bf16(stream, rows, C, C, d_v_base, w.value, dx_v);
  rwkv_bf16_nora::backward_target(stream, w, tape, 2, d_v_base, dx_v);
  if (!layer_zero) {
    bf16 *d_v1 = lr_buf;
    linear_runtime_backward_input_bf16(stream, rows, w.rank_v, C, d_v12, w.v2,
                                       d_v1);
    if (w.gate_v)
      rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_v, w.mix_v, w.v1,
          nullptr, d_v1, d_v12, d_ln1, w.gate_v);
    linear_runtime_backward_input_accumulate_bf16(stream, rows, C, w.rank_v,
                                                  d_v1, w.v1, dx_v);
  }

  if (layer_zero && !grad_in && !state_grad.att_shift_grad) return;
  const bf16 *tmix_grads[] = {dx_r, dx_w, dx_k, dx_v, dx_a, dx_g};
  const bf16 *tmix_weights[] = {w.mix_r, w.mix_w, w.mix_k,
                                w.mix_v, w.mix_a, w.mix_g};
  for (int i = 0; i < 6; ++i) {
    require_pointer(tmix_weights[i], "time-mix weight");
  }
  time_mix_backward_input_bf16(stream, tape.batch, tape.time, C, 6, tmix_grads,
                               tmix_weights, d_ln1, state_grad.att_shift_grad,
                               tape.offsets, tape.doc_start,
                               state_grad.final_att_shift_grad);
  if (grad_in) {
    add_last_shift_gradient(stream, tape.batch, tape.time, C, d_ln1,
                            state_grad.final_att_shift_grad, tape.offsets);
    layer_norm_backward_input_bf16(stream, rows, C, tape.x, w.ln1_weight, d_ln1,
                                   grad_in, kLnEps, grad_x_after);
  }
}

} // namespace rwkv_bf16_training
