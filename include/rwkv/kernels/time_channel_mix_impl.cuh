#pragma once
#include "mixing_kernel_utils.hpp"
#include <stdexcept>

namespace {

using namespace rwkv7_mixing;

constexpr int HEAD_SIZE = 64;
constexpr int WARPS_PER_BLOCK = 4;
constexpr float KK_NORMALIZE_EPS = 1.0e-12f;
constexpr float TMIX_LN_X_EPS = 64.0e-5f;

__global__ void tmix_mix6_kernel(
    int T,
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ shift_state,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }

  const int c_pairs = C >> 1;
  const int64_t bt = pair_idx / c_pairs;
  const int c = static_cast<int>(pair_idx - bt * c_pairs) << 1;
  const int b = static_cast<int>(bt / T);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * T);
  const int64_t idx = bt * C + c;

  const __half2 cur2 = load_h2(x + idx);
  __half2 prev2;
  if (t == 0) {
    prev2 = load_h2(shift_state + static_cast<int64_t>(b) * C + c);
  } else {
    prev2 = load_h2(x + idx - C);
  }

  const float2 cur = __half22float2(cur2);
  const float2 prev = __half22float2(prev2);
  const float dx0 = prev.x - cur.x;
  const float dx1 = prev.y - cur.y;

  const float2 xr = __half22float2(load_h2(x_r + c));
  const float2 xw = __half22float2(load_h2(x_w + c));
  const float2 xk = __half22float2(load_h2(x_k + c));
  const float2 xv = __half22float2(load_h2(x_v + c));
  const float2 xa = __half22float2(load_h2(x_a + c));
  const float2 xg = __half22float2(load_h2(x_g + c));

  store_h2(out_r + idx, cur.x + dx0 * xr.x, cur.y + dx1 * xr.y);
  store_h2(out_w + idx, cur.x + dx0 * xw.x, cur.y + dx1 * xw.y);
  store_h2(out_k + idx, cur.x + dx0 * xk.x, cur.y + dx1 * xk.y);
  store_h2(out_v + idx, cur.x + dx0 * xv.x, cur.y + dx1 * xv.y);
  store_h2(out_a + idx, cur.x + dx0 * xa.x, cur.y + dx1 * xa.y);
  store_h2(out_g + idx, cur.x + dx0 * xg.x, cur.y + dx1 * xg.y);
}

__global__ void update_shift_state_last_kernel(
    int T,
    int C,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }

  const int c_pairs = C >> 1;
  const int b = static_cast<int>(pair_idx / c_pairs);
  const int c = static_cast<int>(pair_idx - static_cast<int64_t>(b) * c_pairs) << 1;
  const int64_t src_idx = (static_cast<int64_t>(b) * T + (T - 1)) * C + c;
  *reinterpret_cast<__half2*>(shift_state + static_cast<int64_t>(b) * C + c) = load_h2(x + src_idx);
}

__global__ void tmix_kk_a_gate_kernel(
    int H,
    const dtype* __restrict__ k,
    const dtype* __restrict__ k_k,
    const dtype* __restrict__ a0,
    const dtype* __restrict__ a12,
    const dtype* __restrict__ k_a,
    dtype* __restrict__ new_k,
    dtype* __restrict__ neg_kk,
    dtype* __restrict__ kka,
    int64_t bth_size) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t bth = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (bth >= bth_size) {
    return;
  }

  const int64_t h = bth % H;
  const int64_t base = bth * HEAD_SIZE;
  const int64_t c = h * HEAD_SIZE + static_cast<int64_t>(lane) * 2;
  const int64_t idx = base + static_cast<int64_t>(lane) * 2;

  const float2 kv = __half22float2(load_h2(k + idx));
  const float2 kk_scale = __half22float2(load_h2(k_k + c));
  const float u0 = kv.x * kk_scale.x;
  const float u1 = kv.y * kk_scale.y;

  float sum_sq = u0 * u0 + u1 * u1;
  const float total = rwkv_gpu::warp_sum32_bcast(sum_sq);
  const float inv_d = 1.0f / fmaxf(sqrtf(total), KK_NORMALIZE_EPS);
  const float kk0 = u0 * inv_d;
  const float kk1 = u1 * inv_d;

  const float2 a0v = __half22float2(load_h2(a0 + c));
  const float2 a12v = __half22float2(load_h2(a12 + idx));
  const float av0 = sigmoid_fast(a0v.x + a12v.x);
  const float av1 = sigmoid_fast(a0v.y + a12v.y);
  const float2 ka = __half22float2(load_h2(k_a + c));
  store_h2(new_k + idx, kv.x * fmaf(av0, ka.x, 1.0f - ka.x), kv.y * fmaf(av1, ka.y, 1.0f - ka.y));
  store_h2(neg_kk + idx, -kk0, -kk1);
  store_h2(kka + idx, kk0 * av0, kk1 * av1);
}

__global__ void tmix_lnx_rkvres_xg_kernel(
    int C,
    int H,
    const dtype* __restrict__ x,
    const dtype* __restrict__ r,
    const dtype* __restrict__ k,
    const dtype* __restrict__ v,
    const dtype* __restrict__ r_k,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ g,
    dtype* __restrict__ out,
    int64_t bth_size) {
  (void)C;
  // 1 warp (32 lanes x half2 = 64 channels) per head, WARPS_PER_BLOCK warps/block:
  // zero __syncthreads(), zero SMEM, 100% coalesced half2 loads/stores.
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t bth = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (bth >= bth_size) {
    return;
  }
  const int h = static_cast<int>(bth % H);
  const int64_t idx = bth * HEAD_SIZE + static_cast<int64_t>(lane) * 2;
  const int c = h * HEAD_SIZE + lane * 2;

  const float2 xv = __half22float2(load_h2(x + idx));
  const float mean = rwkv_gpu::warp_sum32_bcast(xv.x + xv.y) * (1.0f / 64.0f);
  const float d0 = xv.x - mean;
  const float d1 = xv.y - mean;
  const float var = rwkv_gpu::warp_sum32_bcast(d0 * d0 + d1 * d1) * (1.0f / 64.0f);
  const float rstd = rsqrtf(var + TMIX_LN_X_EPS);

  const float2 rv = __half22float2(load_h2(r + idx));
  const float2 kv = __half22float2(load_h2(k + idx));
  const float2 vv = __half22float2(load_h2(v + idx));
  const float2 rkv_w = __half22float2(load_h2(r_k + c));
  const float rkv = rwkv_gpu::warp_sum32_bcast(rv.x * kv.x * rkv_w.x + rv.y * kv.y * rkv_w.y);

  const float2 w = __half22float2(load_h2(weight + c));
  const float2 b = __half22float2(load_h2(bias + c));
  const float2 gv = __half22float2(load_h2(g + idx));
  store_h2(
      out + idx,
      (d0 * rstd * w.x + b.x + rkv * vv.x) * gv.x,
      (d1 * rstd * w.y + b.y + rkv * vv.y) * gv.y);
}

__global__ void tmix_vres_gate_kernel(
    int C,
    const dtype* __restrict__ v,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    const dtype* __restrict__ v12,
    dtype* __restrict__ out,
    int64_t total) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % static_cast<int64_t>(C));
  const float vv = load_h1(v + idx);
  const float gate = sigmoid_fast(load_h1(v0 + c) + load_h1(v12 + idx));
  store_h1(out + idx, fmaf(load_h1(v_first + idx) - vv, gate, vv));
}

__global__ void cmix_mix_kernel(
    int T,
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ shift_state,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }

  const int c_pairs = C >> 1;
  const int64_t bt = pair_idx / c_pairs;
  const int c = static_cast<int>(pair_idx - bt * c_pairs) << 1;
  const int b = static_cast<int>(bt / T);
  const int t = static_cast<int>(bt - static_cast<int64_t>(b) * T);
  const int64_t idx = bt * C + c;

  const __half2 cur2 = load_h2(x + idx);
  const __half2 prev2 = (t == 0) ? load_h2(shift_state + static_cast<int64_t>(b) * C + c) : load_h2(x + idx - C);
  const float2 cur = __half22float2(cur2);
  const float2 prev = __half22float2(prev2);
  const float2 mix = __half22float2(load_h2(x_k + c));
  store_h2(out + idx, cur.x + (prev.x - cur.x) * mix.x, cur.y + (prev.y - cur.y) * mix.y);
}

__global__ void tmix_mix6_indexed_kernel(
    int C,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    const int32_t* __restrict__ slot_indices,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) return;
  const int c_pairs = C >> 1;
  const int b = static_cast<int>(pair_idx / c_pairs);
  const int c = static_cast<int>(pair_idx - static_cast<int64_t>(b) * c_pairs) << 1;
  const int64_t idx = static_cast<int64_t>(b) * C + c;
  const int slot = slot_indices[b];
  const __half2 cur2 = load_h2(x + idx);
  const __half2 prev2 = (slot >= 0) ? load_h2(shift_state + static_cast<int64_t>(slot) * C + c) : cur2;
  if (slot >= 0) {
    *reinterpret_cast<__half2*>(shift_state + static_cast<int64_t>(slot) * C + c) = cur2;
  }
  const float2 cur = __half22float2(cur2);
  const float2 prev = __half22float2(prev2);
  const float dx0 = prev.x - cur.x;
  const float dx1 = prev.y - cur.y;
  const float2 xr = __half22float2(load_h2(x_r + c));
  const float2 xw = __half22float2(load_h2(x_w + c));
  const float2 xk = __half22float2(load_h2(x_k + c));
  const float2 xv = __half22float2(load_h2(x_v + c));
  const float2 xa = __half22float2(load_h2(x_a + c));
  const float2 xg = __half22float2(load_h2(x_g + c));
  store_h2(out_r + idx, cur.x + dx0 * xr.x, cur.y + dx1 * xr.y);
  store_h2(out_w + idx, cur.x + dx0 * xw.x, cur.y + dx1 * xw.y);
  store_h2(out_k + idx, cur.x + dx0 * xk.x, cur.y + dx1 * xk.y);
  store_h2(out_v + idx, cur.x + dx0 * xv.x, cur.y + dx1 * xv.y);
  store_h2(out_a + idx, cur.x + dx0 * xa.x, cur.y + dx1 * xa.y);
  store_h2(out_g + idx, cur.x + dx0 * xg.x, cur.y + dx1 * xg.y);
}

__global__ void tmix_mix6_varlen_kernel(
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ shift_state,
    const int32_t* __restrict__ token_prev_slot,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) return;
  const int c_pairs = C >> 1;
  const int64_t tok = pair_idx / c_pairs;
  const int c = static_cast<int>(pair_idx - tok * c_pairs) << 1;
  const int64_t idx = tok * C + c;
  const __half2 cur2 = load_h2(x + idx);
  const int pslot = token_prev_slot[tok];
  const __half2 prev2 = (pslot >= 0)
      ? load_h2(shift_state + static_cast<int64_t>(pslot) * C + c)
      : load_h2(x + idx - C);
  const float2 cur = __half22float2(cur2);
  const float2 prev = __half22float2(prev2);
  const float dx0 = prev.x - cur.x;
  const float dx1 = prev.y - cur.y;
  const float2 xr = __half22float2(load_h2(x_r + c));
  const float2 xw = __half22float2(load_h2(x_w + c));
  const float2 xk = __half22float2(load_h2(x_k + c));
  const float2 xv = __half22float2(load_h2(x_v + c));
  const float2 xa = __half22float2(load_h2(x_a + c));
  const float2 xg = __half22float2(load_h2(x_g + c));
  store_h2(out_r + idx, cur.x + dx0 * xr.x, cur.y + dx1 * xr.y);
  store_h2(out_w + idx, cur.x + dx0 * xw.x, cur.y + dx1 * xw.y);
  store_h2(out_k + idx, cur.x + dx0 * xk.x, cur.y + dx1 * xk.y);
  store_h2(out_v + idx, cur.x + dx0 * xv.x, cur.y + dx1 * xv.y);
  store_h2(out_a + idx, cur.x + dx0 * xa.x, cur.y + dx1 * xa.y);
  store_h2(out_g + idx, cur.x + dx0 * xg.x, cur.y + dx1 * xg.y);
}

__global__ void cmix_mix_varlen_kernel(
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ shift_state,
    const int32_t* __restrict__ token_prev_slot,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) return;
  const int c_pairs = C >> 1;
  const int64_t tok = pair_idx / c_pairs;
  const int c = static_cast<int>(pair_idx - tok * c_pairs) << 1;
  const int64_t idx = tok * C + c;
  const __half2 cur2 = load_h2(x + idx);
  const int pslot = token_prev_slot[tok];
  const __half2 prev2 = (pslot >= 0)
      ? load_h2(shift_state + static_cast<int64_t>(pslot) * C + c)
      : load_h2(x + idx - C);
  const float2 cur = __half22float2(cur2);
  const float2 prev = __half22float2(prev2);
  const float2 mix = __half22float2(load_h2(x_k + c));
  store_h2(out + idx, cur.x + (prev.x - cur.x) * mix.x, cur.y + (prev.y - cur.y) * mix.y);
}

__device__ __forceinline__ void mix_u4_unpack(
    const uint4& cur_u4, const uint4& prev_u4, float cur[8], float dx[8]) {
  const __half2* ch = reinterpret_cast<const __half2*>(&cur_u4);
  const __half2* ph = reinterpret_cast<const __half2*>(&prev_u4);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 cf = __half22float2(ch[p]);
    const float2 pf = __half22float2(ph[p]);
    cur[2 * p] = cf.x;
    cur[2 * p + 1] = cf.y;
    dx[2 * p] = pf.x - cf.x;
    dx[2 * p + 1] = pf.y - cf.y;
  }
}

__device__ __forceinline__ uint4 mix_u4_lerp(
    const float cur[8], const float dx[8], const uint4& m_u4) {
  const __half2* mh = reinterpret_cast<const __half2*>(&m_u4);
  uint4 out_u4;
  __half2* oh = reinterpret_cast<__half2*>(&out_u4);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 mf = __half22float2(mh[p]);
    oh[p] = __floats2half2_rn(fmaf(dx[2 * p], mf.x, cur[2 * p]),
                              fmaf(dx[2 * p + 1], mf.y, cur[2 * p + 1]));
  }
  return out_u4;
}

__global__ void tmix_mix6_indexed_u4_kernel(
    int C8,
    const uint4* __restrict__ x,
    uint4* __restrict__ shift_state,
    const int32_t* __restrict__ slot_indices,
    const uint4* __restrict__ x_r,
    const uint4* __restrict__ x_w,
    const uint4* __restrict__ x_k,
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ x_a,
    const uint4* __restrict__ x_g,
    uint4* __restrict__ out_r,
    uint4* __restrict__ out_w,
    uint4* __restrict__ out_k,
    uint4* __restrict__ out_v,
    uint4* __restrict__ out_a,
    uint4* __restrict__ out_g) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int b = blockIdx.y;
  const int64_t idx = static_cast<int64_t>(b) * C8 + c8;
  const int slot = rwkv_gpu::ldg_ro(slot_indices + b);
  const uint4 cur_u4 = x[idx];
  uint4 prev_u4 = cur_u4;
  if (slot >= 0) {
    const int64_t sidx = static_cast<int64_t>(slot) * C8 + c8;
    prev_u4 = shift_state[sidx];
    shift_state[sidx] = cur_u4;
  }
  float cur[8], dx[8];
  mix_u4_unpack(cur_u4, prev_u4, cur, dx);
  out_r[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_r + c8));
  out_w[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_w + c8));
  out_k[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_k + c8));
  out_v[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_v + c8));
  out_a[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_a + c8));
  out_g[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_g + c8));
}

__global__ void tmix_mix6_varlen_u4_kernel(
    int C8,
    const uint4* __restrict__ x,
    const uint4* __restrict__ shift_state,
    const int32_t* __restrict__ token_prev_slot,
    const uint4* __restrict__ x_r,
    const uint4* __restrict__ x_w,
    const uint4* __restrict__ x_k,
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ x_a,
    const uint4* __restrict__ x_g,
    uint4* __restrict__ out_r,
    uint4* __restrict__ out_w,
    uint4* __restrict__ out_k,
    uint4* __restrict__ out_v,
    uint4* __restrict__ out_a,
    uint4* __restrict__ out_g) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int tok = blockIdx.y;
  const int64_t idx = static_cast<int64_t>(tok) * C8 + c8;
  const int pslot = rwkv_gpu::ldg_ro(token_prev_slot + tok);

  const uint4 cur_u4 = x[idx];
  const uint4 prev_u4 = (pslot >= 0)
      ? shift_state[static_cast<int64_t>(pslot) * C8 + c8]
      : x[idx - C8];
  float cur[8], dx[8];
  mix_u4_unpack(cur_u4, prev_u4, cur, dx);
  out_r[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_r + c8));
  out_w[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_w + c8));
  out_k[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_k + c8));
  out_v[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_v + c8));
  out_a[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_a + c8));
  out_g[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_g + c8));
}

__global__ void cmix_mix_varlen_u4_kernel(
    int C8,
    const uint4* __restrict__ x,
    const uint4* __restrict__ shift_state,
    const int32_t* __restrict__ token_prev_slot,
    const uint4* __restrict__ x_k,
    uint4* __restrict__ out) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int tok = blockIdx.y;
  const int64_t idx = static_cast<int64_t>(tok) * C8 + c8;
  const int pslot = rwkv_gpu::ldg_ro(token_prev_slot + tok);

  const uint4 cur_u4 = x[idx];
  const uint4 prev_u4 = (pslot >= 0)
      ? shift_state[static_cast<int64_t>(pslot) * C8 + c8]
      : x[idx - C8];
  float cur[8], dx[8];
  mix_u4_unpack(cur_u4, prev_u4, cur, dx);
  out[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_k + c8));
}

__global__ void update_shift_state_varlen_u4_kernel(
    int C8,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    const int32_t* __restrict__ seq_last_tok,
    const int32_t* __restrict__ seq_slots) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int s = blockIdx.y;
  const int slot = rwkv_gpu::ldg_ro(seq_slots + s);
  if (slot < 0) return;
  const int C = C8 << 3;
  const int c = c8 << 3;
  const int last_tok = rwkv_gpu::ldg_ro(seq_last_tok + s);
  *reinterpret_cast<uint4*>(shift_state + static_cast<int64_t>(slot) * C + c) =
      *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(last_tok) * C + c);
}

__global__ void update_shift_state_varlen_kernel(
    int C,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    const int32_t* __restrict__ seq_last_tok,
    const int32_t* __restrict__ seq_slots,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) return;
  const int c_pairs = C >> 1;
  const int s = static_cast<int>(pair_idx / c_pairs);
  const int slot = seq_slots[s];
  if (slot < 0) return;
  const int c = static_cast<int>(pair_idx - static_cast<int64_t>(s) * c_pairs) << 1;
  const int last_tok = seq_last_tok[s];
  *reinterpret_cast<__half2*>(shift_state + static_cast<int64_t>(slot) * C + c) =
      load_h2(x + static_cast<int64_t>(last_tok) * C + c);
}

template <bool UpdateShift>
__global__ void tmix_mix6_u4_kernel(
    int T,
    int C8,
    const uint4* __restrict__ x,
    uint4* __restrict__ shift_state,
    const uint4* __restrict__ x_r,
    const uint4* __restrict__ x_w,
    const uint4* __restrict__ x_k,
    const uint4* __restrict__ x_v,
    const uint4* __restrict__ x_a,
    const uint4* __restrict__ x_g,
    uint4* __restrict__ out_r,
    uint4* __restrict__ out_w,
    uint4* __restrict__ out_k,
    uint4* __restrict__ out_v,
    uint4* __restrict__ out_a,
    uint4* __restrict__ out_g) {
  const int c8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int t = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int64_t idx = (static_cast<int64_t>(b) * T + t) * C8 + c8;
  const int64_t sidx = static_cast<int64_t>(b) * C8 + c8;
  const uint4 cur_u4 = x[idx];
  const uint4 prev_u4 = (t == 0) ? shift_state[sidx] : x[idx - C8];
  float cur[8], dx[8];
  mix_u4_unpack(cur_u4, prev_u4, cur, dx);
  out_r[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_r + c8));
  out_w[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_w + c8));
  out_k[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_k + c8));
  out_v[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_v + c8));
  out_a[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_a + c8));
  out_g[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_g + c8));
  if constexpr (UpdateShift) {
    shift_state[sidx] = cur_u4;
  }
}

template <bool UpdateShift>
__global__ void cmix_mix_u4_kernel(
    int T,
    int C8,
    const uint4* __restrict__ x,
    uint4* __restrict__ shift_state,
    const uint4* __restrict__ x_k,
    uint4* __restrict__ out) {
  const int c8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int t = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int64_t idx = (static_cast<int64_t>(b) * T + t) * C8 + c8;
  const int64_t sidx = static_cast<int64_t>(b) * C8 + c8;
  const uint4 cur_u4 = x[idx];
  const uint4 prev_u4 = (t == 0) ? shift_state[sidx] : x[idx - C8];
  float cur[8], dx[8];
  mix_u4_unpack(cur_u4, prev_u4, cur, dx);
  out[idx] = mix_u4_lerp(cur, dx, rwkv_gpu::ldg_ro(x_k + c8));
  if constexpr (UpdateShift) {
    shift_state[sidx] = cur_u4;
  }
}

__global__ void update_shift_state_last_u4_kernel(
    int T,
    int C8,
    const uint4* __restrict__ x,
    uint4* __restrict__ shift_state) {
  const int c8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c8 >= C8) return;
  const int b = static_cast<int>(blockIdx.y);
  shift_state[static_cast<int64_t>(b) * C8 + c8] =
      x[(static_cast<int64_t>(b) * T + (T - 1)) * C8 + c8];
}

}  // namespace

void rwkv7_tmix_mix6_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    const half* x,
    half* shift_state,
    const half* x_r,
    const half* x_w,
    const half* x_k,
    const half* x_v,
    const half* x_a,
    const half* x_g,
    half* out_r,
    half* out_w,
    half* out_k,
    half* out_v,
    half* out_a,
    half* out_g,
    bool update_state) {
  if (B <= 0 || T <= 0 || C <= 0 || (C & 1))
    throw std::invalid_argument("time mixing requires positive dimensions and even channels");
  constexpr int threads = 256;
  if ((C % 8 == 0) && T <= 65535 && B <= 65535 &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(shift_state) |
         reinterpret_cast<std::uintptr_t>(x_r) | reinterpret_cast<std::uintptr_t>(x_w) |
         reinterpret_cast<std::uintptr_t>(x_k) | reinterpret_cast<std::uintptr_t>(x_v) |
         reinterpret_cast<std::uintptr_t>(x_a) | reinterpret_cast<std::uintptr_t>(x_g) |
         reinterpret_cast<std::uintptr_t>(out_r) | reinterpret_cast<std::uintptr_t>(out_w) |
         reinterpret_cast<std::uintptr_t>(out_k) | reinterpret_cast<std::uintptr_t>(out_v) |
         reinterpret_cast<std::uintptr_t>(out_a) | reinterpret_cast<std::uintptr_t>(out_g)) & 15u) == 0)) {
    const int C8 = C >> 3;
    const int bx = static_cast<int>(ceil_div(C8, threads));
    const bool fuse_shift =
        update_state && (T == 1) && (x != shift_state) &&
        (shift_state != out_r) && (shift_state != out_w) &&
        (shift_state != out_k) && (shift_state != out_v) &&
        (shift_state != out_a) && (shift_state != out_g);
    if (fuse_shift) {
      tmix_mix6_u4_kernel<true><<<dim3(bx, T, B), threads, 0, stream>>>(
          T, C8,
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state),
          reinterpret_cast<const uint4*>(x_r), reinterpret_cast<const uint4*>(x_w),
          reinterpret_cast<const uint4*>(x_k), reinterpret_cast<const uint4*>(x_v),
          reinterpret_cast<const uint4*>(x_a), reinterpret_cast<const uint4*>(x_g),
          reinterpret_cast<uint4*>(out_r), reinterpret_cast<uint4*>(out_w),
          reinterpret_cast<uint4*>(out_k), reinterpret_cast<uint4*>(out_v),
          reinterpret_cast<uint4*>(out_a), reinterpret_cast<uint4*>(out_g));
    } else {
      tmix_mix6_u4_kernel<false><<<dim3(bx, T, B), threads, 0, stream>>>(
          T, C8,
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state),
          reinterpret_cast<const uint4*>(x_r), reinterpret_cast<const uint4*>(x_w),
          reinterpret_cast<const uint4*>(x_k), reinterpret_cast<const uint4*>(x_v),
          reinterpret_cast<const uint4*>(x_a), reinterpret_cast<const uint4*>(x_g),
          reinterpret_cast<uint4*>(out_r), reinterpret_cast<uint4*>(out_w),
          reinterpret_cast<uint4*>(out_k), reinterpret_cast<uint4*>(out_v),
          reinterpret_cast<uint4*>(out_a), reinterpret_cast<uint4*>(out_g));
      if (update_state) {
        update_shift_state_last_u4_kernel<<<dim3(bx, B, 1), threads, 0, stream>>>(
            T, C8, reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state));
      }
    }
    return;
  }
  const int64_t total_pairs = static_cast<int64_t>(B) * T * (C / 2);
  tmix_mix6_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      T, C,
      x, shift_state, x_r, x_w, x_k, x_v, x_a, x_g,
      out_r, out_w, out_k, out_v, out_a, out_g,
      total_pairs);
  if (update_state) {
    const int64_t state_pairs = static_cast<int64_t>(B) * (C / 2);
    update_shift_state_last_kernel<<<static_cast<int>(ceil_div(state_pairs, threads)), threads, 0, stream>>>(
        T, C, x, shift_state, state_pairs);
  }
}

void rwkv7_tmix_kk_a_gate_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int H,
    const half* k,
    const half* k_k,
    const half* a0,
    const half* a12,
    const half* k_a,
    half* new_k,
    half* neg_kk,
    half* kka) {
  (void)C;
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<int64_t>(H) * HEAD_SIZE)
    throw std::invalid_argument("time mixing requires positive dimensions and 64 channels per head");
  const int64_t bth_size = static_cast<int64_t>(B) * T * H;
  const int blocks = static_cast<int>(ceil_div(bth_size, static_cast<int64_t>(WARPS_PER_BLOCK)));
  tmix_kk_a_gate_kernel<<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
      H,
      k, k_k, a0, a12, k_a, new_k, neg_kk, kka,
      bth_size);
}

void rwkv7_tmix_lnx_rkvres_xg_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int H,
    const half* x,
    const half* r,
    const half* k,
    const half* v,
    const half* r_k,
    const half* weight,
    const half* bias,
    const half* g,
    half* out) {
  (void)C;
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<int64_t>(H) * HEAD_SIZE)
    throw std::invalid_argument("time mixing requires positive dimensions and 64 channels per head");
  const int64_t bth_size = static_cast<int64_t>(B) * T * H;
  const int blocks = static_cast<int>(ceil_div(bth_size, static_cast<int64_t>(WARPS_PER_BLOCK)));
  tmix_lnx_rkvres_xg_kernel<<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
      C, H, x, r, k, v, r_k, weight, bias, g, out, bth_size);
}

void rwkv7_tmix_vres_gate_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    const half* v,
    const half* v_first,
    const half* v0,
    const half* v12,
    half* out) {
  const int64_t total = static_cast<int64_t>(B) * T * C;
  constexpr int threads = 256;
  tmix_vres_gate_kernel<<<static_cast<int>(ceil_div(total, threads)), threads, 0, stream>>>(
      C, v, v_first, v0, v12, out, total);
}

void rwkv7_cmix_mix_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    const half* x,
    half* shift_state,
    const half* x_k,
    half* out,
    bool update_state) {
  if (B <= 0 || T <= 0 || C <= 0 || (C & 1))
    throw std::invalid_argument("time mixing requires positive dimensions and even channels");
  constexpr int threads = 256;
  if ((C % 8 == 0) && T <= 65535 && B <= 65535 &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(shift_state) |
         reinterpret_cast<std::uintptr_t>(x_k) | reinterpret_cast<std::uintptr_t>(out)) & 15u) == 0)) {
    const int C8 = C >> 3;
    const int bx = static_cast<int>(ceil_div(C8, threads));
    if (update_state && T == 1 && x != shift_state && shift_state != out) {
      cmix_mix_u4_kernel<true><<<dim3(bx, T, B), threads, 0, stream>>>(
          T, C8,
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state),
          reinterpret_cast<const uint4*>(x_k), reinterpret_cast<uint4*>(out));
    } else {
      cmix_mix_u4_kernel<false><<<dim3(bx, T, B), threads, 0, stream>>>(
          T, C8,
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state),
          reinterpret_cast<const uint4*>(x_k), reinterpret_cast<uint4*>(out));
      if (update_state) {
        update_shift_state_last_u4_kernel<<<dim3(bx, B, 1), threads, 0, stream>>>(
            T, C8, reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state));
      }
    }
    return;
  }
  const int64_t total_pairs = static_cast<int64_t>(B) * T * (C / 2);
  cmix_mix_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      T, C, x, shift_state, x_k, out, total_pairs);
  if (update_state) {
    const int64_t state_pairs = static_cast<int64_t>(B) * (C / 2);
    update_shift_state_last_kernel<<<static_cast<int>(ceil_div(state_pairs, threads)), threads, 0, stream>>>(
        T, C, x, shift_state, state_pairs);
  }
}

void rwkv7_tmix_mix6_indexed_launch(
    cudaStream_t stream,
    int B,
    int C,
    const half* x,
    half* shift_state,
    const int32_t* slot_indices,
    const half* x_r,
    const half* x_w,
    const half* x_k,
    const half* x_v,
    const half* x_a,
    const half* x_g,
    half* out_r,
    half* out_w,
    half* out_k,
    half* out_v,
    half* out_a,
    half* out_g) {
  if (B <= 0 || C <= 0 || (C & 1))
    throw std::invalid_argument("indexed time mixing requires positive dimensions and even channels");
  constexpr int threads = 256;
  if ((C & 7) == 0 && B <= 65535 &&
      is_aligned16(x) && is_aligned16(shift_state) &&
      is_aligned16(x_r) && is_aligned16(x_w) && is_aligned16(x_k) &&
      is_aligned16(x_v) && is_aligned16(x_a) && is_aligned16(x_g) &&
      is_aligned16(out_r) && is_aligned16(out_w) && is_aligned16(out_k) &&
      is_aligned16(out_v) && is_aligned16(out_a) && is_aligned16(out_g)) {
    const int C8 = C >> 3;
    const dim3 grid(static_cast<unsigned>(ceil_div(C8, threads)), static_cast<unsigned>(B), 1);
    tmix_mix6_indexed_u4_kernel<<<grid, threads, 0, stream>>>(
        C8,
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(shift_state), slot_indices,
        reinterpret_cast<const uint4*>(x_r), reinterpret_cast<const uint4*>(x_w),
        reinterpret_cast<const uint4*>(x_k), reinterpret_cast<const uint4*>(x_v),
        reinterpret_cast<const uint4*>(x_a), reinterpret_cast<const uint4*>(x_g),
        reinterpret_cast<uint4*>(out_r), reinterpret_cast<uint4*>(out_w),
        reinterpret_cast<uint4*>(out_k), reinterpret_cast<uint4*>(out_v),
        reinterpret_cast<uint4*>(out_a), reinterpret_cast<uint4*>(out_g));
    return;
  }
  const int64_t total_pairs = static_cast<int64_t>(B) * (C / 2);
  tmix_mix6_indexed_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      C, x, shift_state, slot_indices, x_r, x_w, x_k, x_v, x_a, x_g,
      out_r, out_w, out_k, out_v, out_a, out_g, total_pairs);
}

void rwkv7_tmix_mix6_varlen_launch(
    cudaStream_t stream,
    int total_tokens,
    int num_seqs,
    int C,
    const half* x,
    half* shift_state,
    const int32_t* token_prev_slot,
    const int32_t* seq_last_tok,
    const int32_t* seq_slots,
    const half* x_r,
    const half* x_w,
    const half* x_k,
    const half* x_v,
    const half* x_a,
    const half* x_g,
    half* out_r,
    half* out_w,
    half* out_k,
    half* out_v,
    half* out_a,
    half* out_g) {
  if (total_tokens <= 0 || num_seqs <= 0 || C <= 0 || (C & 1))
    throw std::invalid_argument("varlen time mixing requires positive dimensions and even channels");
  constexpr int threads = 256;
  if ((C & 7) == 0 && total_tokens <= 65535 && num_seqs <= 65535 &&
      is_aligned16(x) && is_aligned16(shift_state) &&
      is_aligned16(x_r) && is_aligned16(x_w) && is_aligned16(x_k) &&
      is_aligned16(x_v) && is_aligned16(x_a) && is_aligned16(x_g) &&
      is_aligned16(out_r) && is_aligned16(out_w) && is_aligned16(out_k) &&
      is_aligned16(out_v) && is_aligned16(out_a) && is_aligned16(out_g)) {
    const int C8 = C >> 3;
    const dim3 grid(static_cast<unsigned>(ceil_div(C8, threads)), static_cast<unsigned>(total_tokens), 1);
    tmix_mix6_varlen_u4_kernel<<<grid, threads, 0, stream>>>(
        C8,
        reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(shift_state), token_prev_slot,
        reinterpret_cast<const uint4*>(x_r), reinterpret_cast<const uint4*>(x_w),
        reinterpret_cast<const uint4*>(x_k), reinterpret_cast<const uint4*>(x_v),
        reinterpret_cast<const uint4*>(x_a), reinterpret_cast<const uint4*>(x_g),
        reinterpret_cast<uint4*>(out_r), reinterpret_cast<uint4*>(out_w),
        reinterpret_cast<uint4*>(out_k), reinterpret_cast<uint4*>(out_v),
        reinterpret_cast<uint4*>(out_a), reinterpret_cast<uint4*>(out_g));
    const dim3 sgrid(static_cast<unsigned>(ceil_div(C8, threads)), static_cast<unsigned>(num_seqs), 1);
    update_shift_state_varlen_u4_kernel<<<sgrid, threads, 0, stream>>>(
        C8, x, shift_state, seq_last_tok, seq_slots);
    return;
  }
  const int64_t total_pairs = static_cast<int64_t>(total_tokens) * (C / 2);
  tmix_mix6_varlen_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      C, x, shift_state, token_prev_slot, x_r, x_w, x_k, x_v, x_a, x_g,
      out_r, out_w, out_k, out_v, out_a, out_g, total_pairs);
  const int64_t state_pairs = static_cast<int64_t>(num_seqs) * (C / 2);
  update_shift_state_varlen_kernel<<<static_cast<int>(ceil_div(state_pairs, threads)), threads, 0, stream>>>(
      C, x, shift_state, seq_last_tok, seq_slots, state_pairs);
}

void rwkv7_cmix_mix_varlen_launch(
    cudaStream_t stream,
    int total_tokens,
    int num_seqs,
    int C,
    const half* x,
    half* shift_state,
    const int32_t* token_prev_slot,
    const int32_t* seq_last_tok,
    const int32_t* seq_slots,
    const half* x_k,
    half* out) {
  if (total_tokens <= 0 || num_seqs <= 0 || C <= 0 || (C & 1))
    throw std::invalid_argument("varlen channel mixing requires positive dimensions and even channels");
  constexpr int threads = 256;
  if ((C & 7) == 0 && total_tokens <= 65535 && num_seqs <= 65535 &&
      is_aligned16(x) && is_aligned16(shift_state) &&
      is_aligned16(x_k) && is_aligned16(out)) {
    const int C8 = C >> 3;
    const dim3 grid(static_cast<unsigned>(ceil_div(C8, threads)), static_cast<unsigned>(total_tokens), 1);
    cmix_mix_varlen_u4_kernel<<<grid, threads, 0, stream>>>(
        C8,
        reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(shift_state),
        token_prev_slot, reinterpret_cast<const uint4*>(x_k), reinterpret_cast<uint4*>(out));
    const dim3 sgrid(static_cast<unsigned>(ceil_div(C8, threads)), static_cast<unsigned>(num_seqs), 1);
    update_shift_state_varlen_u4_kernel<<<sgrid, threads, 0, stream>>>(
        C8, x, shift_state, seq_last_tok, seq_slots);
    return;
  }
  const int64_t total_pairs = static_cast<int64_t>(total_tokens) * (C / 2);
  cmix_mix_varlen_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      C, x, shift_state, token_prev_slot, x_k, out, total_pairs);
  const int64_t state_pairs = static_cast<int64_t>(num_seqs) * (C / 2);
  update_shift_state_varlen_kernel<<<static_cast<int>(ceil_div(state_pairs, threads)), threads, 0, stream>>>(
      C, x, shift_state, seq_last_tok, seq_slots, state_pairs);
}
