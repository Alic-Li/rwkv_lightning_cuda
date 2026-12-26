#include "rwkv/bf16_training/nora.hpp"
// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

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
    x += __shfl_down_sync(0xffffffffu, x, offset);
  }
  return x;
}

__device__ __forceinline__ float warp_all_sum(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, mask);
  }
  return x;
}

// Single-warp fused post-WKV + GroupNorm(64) backward (2 elements/thread,
// 8 warps/block, 0 shared memory, 0 block barriers). Eliminates the [rows, C]
// d_group_norm HBM write+read round-trip while preserving exact BF16 rounding
// and FP32 warp reduction order.
__global__ __launch_bounds__(kThreads) void post_group_norm_64_backward_kernel(
    int H, std::size_t total_groups, const bf16 *__restrict__ wkv_y,
    const bf16 *__restrict__ gn_weight, const bf16 *__restrict__ group_norm,
    const bf16 *__restrict__ r, const bf16 *__restrict__ k,
    const bf16 *__restrict__ v, const bf16 *__restrict__ r_k,
    const bf16 *__restrict__ gate, const bf16 *__restrict__ dz,
    bf16 *__restrict__ d_wkv_y, bf16 *__restrict__ dr, bf16 *__restrict__ dk,
    bf16 *__restrict__ dv, bf16 *__restrict__ d_gate,
    float *__restrict__ d_r_k, float *__restrict__ d_gn_w,
    float *__restrict__ d_gn_b) {
  const std::size_t bth =
      (static_cast<std::size_t>(blockIdx.x) * (kThreads >> 5)) +
      (threadIdx.x >> 5);
  if (bth >= total_groups)
    return;
  const int head = static_cast<int>(bth % static_cast<std::size_t>(H));
  const int lane = threadIdx.x & 31;
  const std::size_t idx0 = bth * kN + lane;
  const std::size_t idx1 = idx0 + 32;
  const int c0 = head * kN + lane;
  const int c1 = c0 + 32;

  const float r0 = to_float(r[idx0]), r1 = to_float(r[idx1]);
  const float k0 = to_float(k[idx0]), k1 = to_float(k[idx1]);
  const float v0 = to_float(v[idx0]), v1 = to_float(v[idx1]);
  const float g0 = to_float(gate[idx0]), g1 = to_float(gate[idx1]);
  const float dz0 = to_float(dz[idx0]), dz1 = to_float(dz[idx1]);
  const float rk0 = to_float(r_k[c0]), rk1 = to_float(r_k[c1]);

  const float q =
      __shfl_sync(0xffffffffu, warp_sum(r0 * k0 * rk0) + warp_sum(r1 * k1 * rk1),
                  0);
  const float dq =
      __shfl_sync(0xffffffffu,
                  warp_sum(dz0 * g0 * v0) + warp_sum(dz1 * g1 * v1), 0);

  dr[idx0] = to_bf16(dq * k0 * rk0);
  dr[idx1] = to_bf16(dq * k1 * rk1);
  dk[idx0] = to_bf16(dq * r0 * rk0);
  dk[idx1] = to_bf16(dq * r1 * rk1);
  dv[idx0] = to_bf16(dz0 * g0 * q);
  dv[idx1] = to_bf16(dz1 * g1 * q);
  d_gate[idx0] = to_bf16(dz0 * (to_float(group_norm[idx0]) + q * v0));
  d_gate[idx1] = to_bf16(dz1 * (to_float(group_norm[idx1]) + q * v1));

  // Preserve exact BF16 boundary of d_group_norm before GroupNorm backward.
  const float dgn0 = to_float(to_bf16(dz0 * g0));
  const float dgn1 = to_float(to_bf16(dz1 * g1));
  const float x0 = to_float(wkv_y[idx0]), x1 = to_float(wkv_y[idx1]);
  const float sdy0 = dgn0 * to_float(gn_weight[c0]);
  const float sdy1 = dgn1 * to_float(gn_weight[c1]);
  constexpr float kInvN = 1.0f / 64.0f;
  const float mean = warp_all_sum(x0 + x1) * kInvN;
  const float d0 = x0 - mean;
  const float d1 = x1 - mean;
  const float rstd = rsqrtf(warp_all_sum(d0 * d0 + d1 * d1) * kInvN + kGnEps);
  const float xhat0 = d0 * rstd;
  const float xhat1 = d1 * rstd;
  const float mean_d = warp_all_sum(sdy0 + sdy1) * kInvN;
  const float mean_dxh = warp_all_sum(sdy0 * xhat0 + sdy1 * xhat1) * kInvN;
  d_wkv_y[idx0] = to_bf16(rstd * (sdy0 - mean_d - xhat0 * mean_dxh));
  d_wkv_y[idx1] = to_bf16(rstd * (sdy1 - mean_d - xhat1 * mean_dxh));
  if (d_r_k) {
    atomicAdd(d_r_k + c0, dq * r0 * k0);
    atomicAdd(d_r_k + c1, dq * r1 * k1);
  }
  if (d_gn_w) {
    atomicAdd(d_gn_w + c0, (dz0 * g0) * xhat0);
    atomicAdd(d_gn_w + c1, (dz1 * g1) * xhat1);
  }
  if (d_gn_b) {
    atomicAdd(d_gn_b + c0, dz0 * g0);
    atomicAdd(d_gn_b + c1, dz1 * g1);
  }
}

// Single-warp kk_backward kernel (2 elements/thread, 8 warps/block, 0 SMEM,
// 0 block barriers), preserving exact warp0 + warp1 FP32 reduction order.
__global__ __launch_bounds__(kThreads) void kk_backward_kernel(
    int H, std::size_t total_groups, const bf16 *__restrict__ original_k,
    const bf16 *__restrict__ alpha, const bf16 *__restrict__ neg_kk,
    const bf16 *__restrict__ k_k, const bf16 *__restrict__ k_a,
    const bf16 *__restrict__ dk_direct, const bf16 *__restrict__ d_new_k,
    const bf16 *__restrict__ d_neg_kk, const bf16 *__restrict__ d_kka,
    bf16 *__restrict__ dk, bf16 *__restrict__ d_a12,
    float *__restrict__ d_k_k, float *__restrict__ d_k_a) {
  const std::size_t bth =
      (static_cast<std::size_t>(blockIdx.x) * (kThreads >> 5)) +
      (threadIdx.x >> 5);
  if (bth >= total_groups)
    return;
  const int head = static_cast<int>(bth % static_cast<std::size_t>(H));
  const int lane = threadIdx.x & 31;
  const std::size_t idx0 = bth * kN + lane;
  const std::size_t idx1 = idx0 + 32;
  const int c0 = head * kN + lane;
  const int c1 = c0 + 32;

  const float kv0 = to_float(original_k[idx0]), kv1 = to_float(original_k[idx1]);
  const float sk0 = to_float(k_k[c0]), sk1 = to_float(k_k[c1]);
  const float u0 = kv0 * sk0, u1 = kv1 * sk1;
  const float norm = sqrtf(
      __shfl_sync(0xffffffffu, warp_sum(u0 * u0) + warp_sum(u1 * u1), 0));
  const float inv = 1.0f / fmaxf(norm, 1.0e-12f);
  const float kk0 = u0 * inv, kk1 = u1 * inv;
  const float ax0 = fmaxf(-40.0f, fminf(40.0f, to_float(alpha[idx0])));
  const float ax1 = fmaxf(-40.0f, fminf(40.0f, to_float(alpha[idx1])));
  const float av0 = 1.0f / (1.0f + expf(-ax0));
  const float av1 = 1.0f / (1.0f + expf(-ax1));
  const float one_minus_av0 = 1.0f / (1.0f + expf(ax0));
  const float one_minus_av1 = 1.0f / (1.0f + expf(ax1));
  const float ka0 = to_float(k_a[c0]), ka1 = to_float(k_a[c1]);

  const float dnew0 = to_float(dk_direct[idx0]) + to_float(d_new_k[idx0]);
  const float dnew1 = to_float(dk_direct[idx1]) + to_float(d_new_k[idx1]);
  const float dkka0 = to_float(d_kka[idx0]), dkka1 = to_float(d_kka[idx1]);
  const float dkk0 = -to_float(d_neg_kk[idx0]) + dkka0 * av0;
  const float dkk1 = -to_float(d_neg_kk[idx1]) + dkka1 * av1;

  const float dot =
      __shfl_sync(0xffffffffu, warp_sum(dkk0 * kk0) + warp_sum(dkk1 * kk1), 0);

  const float du0 = norm > 1.0e-12f ? (dkk0 - kk0 * dot) * inv : dkk0 * inv;
  const float du1 = norm > 1.0e-12f ? (dkk1 - kk1 * dot) * inv : dkk1 * inv;
  const float ms0 = 1.0f - ka0 + av0 * ka0;
  const float ms1 = 1.0f - ka1 + av1 * ka1;
  const float da0 = dkka0 * kk0 + dnew0 * kv0 * ka0;
  const float da1 = dkka1 * kk1 + dnew1 * kv1 * ka1;

  dk[idx0] = to_bf16(dnew0 * ms0 + du0 * sk0);
  dk[idx1] = to_bf16(dnew1 * ms1 + du1 * sk1);
  d_a12[idx0] = to_bf16(da0 * av0 * one_minus_av0);
  d_a12[idx1] = to_bf16(da1 * av1 * one_minus_av1);
  if (d_k_k) {
    atomicAdd(d_k_k + c0, du0 * kv0);
    atomicAdd(d_k_k + c1, du1 * kv1);
  }
  if (d_k_a) {
    atomicAdd(d_k_a + c0, dnew0 * kv0 * (av0 - 1.0f));
    atomicAdd(d_k_a + c1, dnew1 * kv1 * (av1 - 1.0f));
  }
}

__global__ void vres_backward_fused_kernel(
    const bf16 *__restrict__ v_base, const bf16 *__restrict__ v_first,
    const bf16 *__restrict__ gate, const bf16 *__restrict__ wkv_dv,
    const bf16 *__restrict__ post_dv, bf16 *__restrict__ dv_base,
    bf16 *__restrict__ dv12, bf16 *__restrict__ dv_first,
    std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float gx = fmaxf(-40.0f, fminf(40.0f, to_float(gate[i])));
  const float g = 1.0f / (1.0f + expf(-gx));
  const float one_minus_g = 1.0f / (1.0f + expf(gx));
  const float upstream =
      to_float(to_bf16(to_float(wkv_dv[i]) + to_float(post_dv[i])));
  const float base = to_float(v_base[i]);
  const float first = to_float(v_first[i]);
  dv_base[i] = to_bf16(upstream * one_minus_g);
  dv12[i] = to_bf16(upstream * (first - base) * g * one_minus_g);
  if (dv_first) {
    dv_first[i] = to_bf16(to_float(dv_first[i]) + upstream * g);
  }
}

__global__ void vres_backward_fused_vec8_kernel(
    const bf16 *__restrict__ v_base, const bf16 *__restrict__ v_first,
    const bf16 *__restrict__ gate, const bf16 *__restrict__ wkv_dv,
    const bf16 *__restrict__ post_dv, bf16 *__restrict__ dv_base,
    bf16 *__restrict__ dv12, bf16 *__restrict__ dv_first,
    std::size_t n_vec8) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8)
    return;
  const uint4 vb_u = reinterpret_cast<const uint4 *>(v_base)[idx];
  const uint4 vf_u = reinterpret_cast<const uint4 *>(v_first)[idx];
  const uint4 g_u = reinterpret_cast<const uint4 *>(gate)[idx];
  const uint4 wv_u = reinterpret_cast<const uint4 *>(wkv_dv)[idx];
  const uint4 pv_u = reinterpret_cast<const uint4 *>(post_dv)[idx];
  const uint4 df_u =
      dv_first ? reinterpret_cast<const uint4 *>(dv_first)[idx] : uint4{};
  const bf16 *vb = reinterpret_cast<const bf16 *>(&vb_u);
  const bf16 *vf = reinterpret_cast<const bf16 *>(&vf_u);
  const bf16 *gp = reinterpret_cast<const bf16 *>(&g_u);
  const bf16 *wv = reinterpret_cast<const bf16 *>(&wv_u);
  const bf16 *pv = reinterpret_cast<const bf16 *>(&pv_u);
  const bf16 *df = reinterpret_cast<const bf16 *>(&df_u);
  uint4 ob_u, o12_u, of_u;
  bf16 *ob = reinterpret_cast<bf16 *>(&ob_u);
  bf16 *o12 = reinterpret_cast<bf16 *>(&o12_u);
  bf16 *of = reinterpret_cast<bf16 *>(&of_u);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float gx = fmaxf(-40.0f, fminf(40.0f, to_float(gp[k])));
    const float g = 1.0f / (1.0f + expf(-gx));
    const float one_minus_g = 1.0f / (1.0f + expf(gx));
    const float upstream =
        to_float(to_bf16(to_float(wv[k]) + to_float(pv[k])));
    const float base = to_float(vb[k]);
    const float first = to_float(vf[k]);
    ob[k] = to_bf16(upstream * one_minus_g);
    o12[k] = to_bf16(upstream * (first - base) * g * one_minus_g);
    if (dv_first)
      of[k] = to_bf16(to_float(df[k]) + upstream * g);
  }
  reinterpret_cast<uint4 *>(dv_base)[idx] = ob_u;
  reinterpret_cast<uint4 *>(dv12)[idx] = o12_u;
  if (dv_first)
    reinterpret_cast<uint4 *>(dv_first)[idx] = of_u;
}

__global__ void combine_v_layer0_kernel(const bf16 *__restrict__ wkv_dv,
                                        const bf16 *__restrict__ post_dv,
                                        const bf16 *__restrict__ v_first_grad,
                                        bf16 *__restrict__ dv_base,
                                        std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const bf16 sum = to_bf16(to_float(wkv_dv[i]) + to_float(post_dv[i]));
  dv_base[i] =
      v_first_grad ? to_bf16(to_float(sum) + to_float(v_first_grad[i])) : sum;
}

__global__ void combine_v_layer0_vec8_kernel(
    const bf16 *__restrict__ wkv_dv, const bf16 *__restrict__ post_dv,
    const bf16 *__restrict__ v_first_grad, bf16 *__restrict__ dv_base,
    std::size_t n_vec8) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8)
    return;
  const uint4 wv_u = reinterpret_cast<const uint4 *>(wkv_dv)[idx];
  const uint4 pv_u = reinterpret_cast<const uint4 *>(post_dv)[idx];
  const uint4 vf_u =
      v_first_grad ? reinterpret_cast<const uint4 *>(v_first_grad)[idx]
                   : uint4{};
  const bf16 *wv = reinterpret_cast<const bf16 *>(&wv_u);
  const bf16 *pv = reinterpret_cast<const bf16 *>(&pv_u);
  const bf16 *vf = reinterpret_cast<const bf16 *>(&vf_u);
  uint4 out_u;
  bf16 *out = reinterpret_cast<bf16 *>(&out_u);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const bf16 sum = to_bf16(to_float(wv[k]) + to_float(pv[k]));
    out[k] = v_first_grad ? to_bf16(to_float(sum) + to_float(vf[k])) : sum;
  }
  reinterpret_cast<uint4 *>(dv_base)[idx] = out_u;
}

bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

int warp_blocks(std::size_t total_groups) {
  constexpr std::size_t kWarpsPerBlock = kThreads >> 5;
  return static_cast<int>((total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
}

struct Arena {
  bf16 *data;
  std::size_t size;
  std::size_t offset = 0;

  bf16 *take(std::size_t count) {
    if (offset + count > size) {
      throw std::invalid_argument("block backward workspace is too small");
    }
    bf16 *result = data + offset;
    offset += count;
    return result;
  }
};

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
  return row * w.channels * 32 + row * w.ffn * 2 +
         row * (2 * w.rank_w + w.rank_a + 2 * w.rank_g + 2 * w.rank_v);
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

void block_backward_state_only(cudaStream_t stream, const bf16 *grad_out,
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
  Arena arena{workspace, workspace_elements};
  bf16 *grad_x_after = arena.take(R);
  bf16 *d_act = arena.take(F);
  bf16 *d_hid = arena.take(F);
  bf16 *d_mixed = arena.take(R);
  bf16 *d_ln2 = arena.take(R);
  bf16 *d_post = arena.take(R);
  bf16 *d_gn = arena.take(R);
  bf16 *d_wkv_y = arena.take(R);
  bf16 *post_dr = arena.take(R);
  bf16 *post_dk = arena.take(R);
  bf16 *post_dv = arena.take(R);
  bf16 *d_gate = arena.take(R);
  bf16 *wkv_dr = arena.take(R);
  bf16 *d_w = arena.take(R);
  bf16 *d_wkv_k = arena.take(R);
  bf16 *d_v = arena.take(R);
  bf16 *d_neg_kk = arena.take(R);
  bf16 *d_kka = arena.take(R);
  bf16 *d_k = arena.take(R);
  bf16 *d_a12 = arena.take(R);
  bf16 *d_v_base = arena.take(R);
  bf16 *d_v12 = arena.take(R);
  bf16 *dx_r = arena.take(R);
  bf16 *dx_w = arena.take(R);
  bf16 *dx_k = arena.take(R);
  bf16 *dx_v = arena.take(R);
  bf16 *dx_a = arena.take(R);
  bf16 *dx_g = arena.take(R);
  bf16 *d_ln1 = arena.take(R);
  bf16 *temp0 = arena.take(R);
  bf16 *temp1 = arena.take(R);

  // ChannelMix/FFN, followed by the residual into x_after_att.
  if (w.full_grad && w.full_grad->ffn_value) {
    const bf16 *ffn_act_in = full_resolve_target_input_bf16(stream, w, tape, 5);
    full_gemm_grad_w_bf16_to_f32(stream, w.ffn, C, rows, ffn_act_in, grad_out,
                                 w.full_grad->ffn_value);
  }
  linear_runtime_backward_input_bf16(stream, rows, w.ffn, C, grad_out,
                                     w.ffn_value, d_act);
  rwkv_bf16_nora::backward_target(stream, w, tape, 5, grad_out, d_act);
  relu_square_backward_input_bf16(stream, tape.ffn_hid, d_act, d_hid, F);
  if (w.full_grad && w.full_grad->ffn_key) {
    const bf16 *ffn_mix_in = full_resolve_target_input_bf16(stream, w, tape, 4);
    full_gemm_grad_w_bf16_to_f32(stream, w.ffn, C, rows, d_hid, ffn_mix_in,
                                 w.full_grad->ffn_key);
  }
  linear_orig_backward_input_bf16(stream, rows, C, w.ffn, d_hid, w.ffn_key,
                                  d_mixed);
  rwkv_bf16_nora::backward_target(stream, w, tape, 4, d_hid, d_mixed);
  const bf16 *ffn_grads[] = {d_mixed};
  const bf16 *ffn_mixes[] = {w.ffn_mix};
  if (w.full_grad && w.full_grad->ffn_mix) {
    float *ffn_dmix[] = {w.full_grad->ffn_mix};
    full_time_mix_param_grad_bf16(stream, tape.batch, tape.time, C,
                                  tape.offsets, tape.doc_start, tape.ln2,
                                  tape.nora_ffn_shift, 1, ffn_grads, ffn_dmix);
  }
  time_mix_backward_input_bf16(stream, tape.batch, tape.time, C, 1, ffn_grads,
                               ffn_mixes, d_ln2, state_grad.ffn_shift_grad,
                               tape.offsets, tape.doc_start,
                               state_grad.final_ffn_shift_grad);
  add_last_shift_gradient(stream, tape.batch, tape.time, C, d_ln2,
                          state_grad.final_ffn_shift_grad, tape.offsets);
  if (w.full_grad && (w.full_grad->ln2_weight || w.full_grad->ln2_bias)) {
    full_layer_norm_param_grad_bf16(stream, rows, C, tape.x_after_att, d_ln2,
                                    w.full_grad->ln2_weight,
                                    w.full_grad->ln2_bias, kLnEps);
  }
  layer_norm_backward_input_bf16(stream, rows, C, tape.x_after_att,
                                 w.ln2_weight, d_ln2, grad_x_after, kLnEps,
                                 grad_out);

  // Attention output projection and fused post-WKV GroupNorm/rkv/gate backward.
  if (w.full_grad && w.full_grad->output) {
    const bf16 *att_post_in = full_resolve_target_input_bf16(stream, w, tape, 3);
    full_gemm_grad_w_bf16_to_f32(stream, C, C, rows, grad_x_after, att_post_in,
                                 w.full_grad->output);
  }
  linear_orig_backward_input_bf16(stream, rows, C, C, grad_x_after, w.output,
                                  d_post);
  rwkv_bf16_nora::backward_target(stream, w, tape, 3, grad_x_after, d_post);
  const std::size_t total_groups = static_cast<std::size_t>(rows) * w.heads;
  post_group_norm_64_backward_kernel<<<warp_blocks(total_groups), kThreads, 0,
                                       stream>>>(
      w.heads, total_groups, tape.wkv_y, w.att_group_norm_weight,
      tape.att_group_norm, tape.r, tape.wkv_k, tape.v, w.r_k, tape.att_gate,
      d_post, d_wkv_y, post_dr, post_dk, post_dv, d_gate,
      w.full_grad ? w.full_grad->r_k : nullptr,
      w.full_grad ? w.full_grad->att_group_norm_weight : nullptr,
      w.full_grad ? w.full_grad->att_group_norm_bias : nullptr);
  (void)d_gn;

  // Exact WKV reverse recurrence. The only persistent result is ds_initial.
  wkv_backward_input(stream, IoType::BF16,
                     {tape.batch, tape.time, w.heads, kN, tape.offsets,
                      tape.doc_start, tape.doc_initial_state},
                     tape.r, tape.raw_w, tape.wkv_k, tape.v, tape.neg_kk,
                     tape.kka, d_wkv_y, state_grad.final_state_grad, tape.wkv,
                     state_grad.initial_state_grad, wkv_dr, d_w, d_wkv_k, d_v,
                     d_neg_kk, d_kka, state_grad.doc_state_grad);
  auto launch_combine_v0 = [&]() {
    if ((R & 7u) == 0u && is_aligned16(d_v) && is_aligned16(post_dv) &&
        is_aligned16(d_v_base) &&
        (!state_grad.v_first_grad || is_aligned16(state_grad.v_first_grad))) {
      const std::size_t n8 = R >> 3;
      combine_v_layer0_vec8_kernel<<<blocks(n8), kThreads, 0, stream>>>(
          d_v, post_dv, state_grad.v_first_grad, d_v_base, n8);
    } else {
      combine_v_layer0_kernel<<<blocks(R), kThreads, 0, stream>>>(
          d_v, post_dv, state_grad.v_first_grad, d_v_base, R);
    }
  };
  if (layer_zero && !grad_in && !state_grad.att_shift_grad && !w.gate_w &&
      !w.gate_a && !w.gate_g && !w.full_grad) {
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
      kk_backward_kernel<<<warp_blocks(total_groups), kThreads, 0, stream>>>(
          w.heads, total_groups, tape.k, tape.alpha, tape.neg_kk, w.k_k, w.k_a,
          post_dk, d_wkv_k, d_neg_kk, d_kka, d_k, d_a12, nullptr, nullptr);
      rwkv_bf16_nora::backward_target(stream, w, tape, 1, d_k, nullptr);
    }
    if (need_v) {
      launch_combine_v0();
      rwkv_bf16_nora::backward_target(stream, w, tape, 2, d_v_base, nullptr);
    }
    return;
  }
  add_inplace_bf16(stream, wkv_dr, post_dr, R);

  kk_backward_kernel<<<warp_blocks(total_groups), kThreads, 0, stream>>>(
      w.heads, total_groups, tape.k, tape.alpha, tape.neg_kk, w.k_k, w.k_a,
      post_dk, d_wkv_k, d_neg_kk, d_kka, d_k, d_a12,
      w.full_grad ? w.full_grad->k_k : nullptr,
      w.full_grad ? w.full_grad->k_a : nullptr);

  // v_first is a cross-layer edge. Reverse layers accumulate it until layer 0.
  if (layer_zero) {
    launch_combine_v0();
  } else if ((R & 7u) == 0u && is_aligned16(tape.v_base) &&
             is_aligned16(tape.v_first) && is_aligned16(tape.v_gate) &&
             is_aligned16(d_v) && is_aligned16(post_dv) &&
             is_aligned16(d_v_base) && is_aligned16(d_v12) &&
             (!state_grad.v_first_grad ||
              is_aligned16(state_grad.v_first_grad))) {
    const std::size_t n8 = R >> 3;
    vres_backward_fused_vec8_kernel<<<blocks(n8), kThreads, 0, stream>>>(
        tape.v_base, tape.v_first, tape.v_gate, d_v, post_dv, d_v_base, d_v12,
        state_grad.v_first_grad, n8);
  } else {
    vres_backward_fused_kernel<<<blocks(R), kThreads, 0, stream>>>(
        tape.v_base, tape.v_first, tape.v_gate, d_v, post_dv, d_v_base, d_v12,
        state_grad.v_first_grad, R);
  }

  // Accumulate selected gate gradients before reusing the adjoint buffers.
  if (w.full_grad && w.full_grad->w0)
    full_row_sum_bf16_to_f32(stream, rows, C, d_w, w.full_grad->w0);
  if (w.full_grad && w.full_grad->a0)
    full_row_sum_bf16_to_f32(stream, rows, C, d_a12, w.full_grad->a0);
  if (!layer_zero && w.full_grad && w.full_grad->v0)
    full_row_sum_bf16_to_f32(stream, rows, C, d_v12, w.full_grad->v0);
  bf16 *d_w_tanh = arena.take(static_cast<std::size_t>(rows) * w.rank_w);
  bf16 *d_w1 = arena.take(static_cast<std::size_t>(rows) * w.rank_w);
  linear_runtime_backward_input_bf16(stream, rows, w.rank_w, C, d_w, w.w2,
                                     d_w_tanh);
  tanh_backward_input_bf16(stream, tape.w1_tanh, d_w_tanh, d_w1,
                           static_cast<std::size_t>(rows) * w.rank_w);
  if (w.gate_w)
    rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_w, w.mix_w, w.w1,
        tape.w1_tanh, d_w1, d_w, dx_w, w.gate_w);
  linear_runtime_backward_input_bf16(stream, rows, C, w.rank_w, d_w1, w.w1,
                                     dx_w);

  bf16 *d_a1 = arena.take(static_cast<std::size_t>(rows) * w.rank_a);
  linear_runtime_backward_input_bf16(stream, rows, w.rank_a, C, d_a12, w.a2,
                                     d_a1);
  if (w.gate_a)
    rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_a, w.mix_a, w.a1,
        nullptr, d_a1, d_a12, dx_a, w.gate_a);
  linear_runtime_backward_input_bf16(stream, rows, C, w.rank_a, d_a1, w.a1,
                                     dx_a);

  bf16 *d_g_sigmoid = arena.take(static_cast<std::size_t>(rows) * w.rank_g);
  bf16 *d_g1 = arena.take(static_cast<std::size_t>(rows) * w.rank_g);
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
  if (w.full_grad && w.full_grad->receptance) {
    const bf16 *xr_in = full_resolve_target_input_bf16(stream, w, tape, 0);
    full_gemm_grad_w_bf16_to_f32(stream, C, C, rows, wkv_dr, xr_in,
                                 w.full_grad->receptance);
  }
  linear_orig_backward_input_bf16(stream, rows, C, C, wkv_dr, w.receptance,
                                  dx_r);
  rwkv_bf16_nora::backward_target(stream, w, tape, 0, wkv_dr, dx_r);
  if (w.full_grad && w.full_grad->key) {
    const bf16 *xk_in = full_resolve_target_input_bf16(stream, w, tape, 1);
    full_gemm_grad_w_bf16_to_f32(stream, C, C, rows, d_k, xk_in,
                                 w.full_grad->key);
  }
  linear_orig_backward_input_bf16(stream, rows, C, C, d_k, w.key, dx_k);
  rwkv_bf16_nora::backward_target(stream, w, tape, 1, d_k, dx_k);
  if (w.full_grad && w.full_grad->value) {
    const bf16 *xv_in = full_resolve_target_input_bf16(stream, w, tape, 2);
    full_gemm_grad_w_bf16_to_f32(stream, C, C, rows, d_v_base, xv_in,
                                 w.full_grad->value);
  }
  linear_orig_backward_input_bf16(stream, rows, C, C, d_v_base, w.value, dx_v);
  rwkv_bf16_nora::backward_target(stream, w, tape, 2, d_v_base, dx_v);
  if (!layer_zero) {
    bf16 *d_v1 = arena.take(static_cast<std::size_t>(rows) * w.rank_v);
    linear_runtime_backward_input_bf16(stream, rows, w.rank_v, C, d_v12, w.v2,
                                       d_v1);
    if (w.gate_v)
      rwkv_bf16_nora::gate_backward(stream, tape, C, w.rank_v, w.mix_v, w.v1,
          nullptr, d_v1, d_v12, d_ln1, w.gate_v);
    linear_runtime_backward_input_accumulate_bf16(stream, rows, C, w.rank_v,
                                                  d_v1, w.v1, dx_v);
  }

  if (layer_zero && !grad_in && !state_grad.att_shift_grad && !w.full_grad)
    return;
  const bf16 *tmix_grads[] = {dx_r, dx_w, dx_k, dx_v, dx_a, dx_g};
  const bf16 *tmix_weights[] = {w.mix_r, w.mix_w, w.mix_k,
                                w.mix_v, w.mix_a, w.mix_g};
  for (int i = 0; i < 6; ++i) {
    require_pointer(tmix_weights[i], "time-mix weight");
  }
  if (w.full_grad) {
    float *tmix_dmix[] = {w.full_grad->mix_r, w.full_grad->mix_w,
                          w.full_grad->mix_k, w.full_grad->mix_v,
                          w.full_grad->mix_a, w.full_grad->mix_g};
    full_time_mix_param_grad_bf16(stream, tape.batch, tape.time, C,
                                  tape.offsets, tape.doc_start, tape.ln1,
                                  tape.nora_att_shift, 6, tmix_grads,
                                  tmix_dmix);
  }
  time_mix_backward_input_bf16(stream, tape.batch, tape.time, C, 6, tmix_grads,
                               tmix_weights, d_ln1, state_grad.att_shift_grad,
                               tape.offsets, tape.doc_start,
                               state_grad.final_att_shift_grad);
  if (grad_in || (w.full_grad && (w.full_grad->ln1_weight || w.full_grad->ln1_bias))) {
    add_last_shift_gradient(stream, tape.batch, tape.time, C, d_ln1,
                            state_grad.final_att_shift_grad, tape.offsets);
    if (w.full_grad && (w.full_grad->ln1_weight || w.full_grad->ln1_bias)) {
      full_layer_norm_param_grad_bf16(stream, rows, C, tape.x, d_ln1,
                                      w.full_grad->ln1_weight,
                                      w.full_grad->ln1_bias, kLnEps);
    }
    if (grad_in) {
      layer_norm_backward_input_bf16(stream, rows, C, tape.x, w.ln1_weight,
                                     d_ln1, grad_in, kLnEps, grad_x_after);
    }
  }
}

} // namespace rwkv_bf16_training
