// Training-only BF16 copies of the inference linear/norm/mix semantics.
#include "rwkv/bf16_training/ops.hpp"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <map>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
namespace rwkv_bf16_training {
namespace {
inline bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}
__device__ __forceinline__ float warp_sum_bcast(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  return v;
}
__device__ __forceinline__ float block_sum_256(float v, float *s) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) s[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < 8 ? s[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) s[0] = t;
  }
  __syncthreads();
  return s[0];
}
enum class FwdElementOp { Add, Tanh, Sigmoid, ReluSquare };
template <FwdElementOp Op>
__device__ __forceinline__ float apply_fwd_element(float v, float yv) {
  if constexpr (Op == FwdElementOp::Add) {
    return v + yv;
  } else if constexpr (Op == FwdElementOp::Tanh) {
    return tanhf(v);
  } else if constexpr (Op == FwdElementOp::Sigmoid) {
    return 1.0f / (1.0f + expf(-v));
  } else {
    const float r = fmaxf(v, 0.0f);
    return r * r;
  }
}
template <FwdElementOp Op>
__global__ void element_scalar_kernel(const bf16 *x, const bf16 *y, bf16 *z,
                                      long long n) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  const float xv = to_float(x[i]);
  const float yv = (Op == FwdElementOp::Add) ? to_float(y[i]) : 0.0f;
  z[i] = to_bf16(apply_fwd_element<Op>(xv, yv));
}
template <FwdElementOp Op>
__global__ void element_vec8_kernel(const bf16 *x, const bf16 *y, bf16 *z,
                                    long long n_vec8, long long n) {
  const long long idx =
      blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (idx < n_vec8) {
    const uint4 xu = reinterpret_cast<const uint4 *>(x)[idx];
    const uint4 yu = (Op == FwdElementOp::Add)
                         ? reinterpret_cast<const uint4 *>(y)[idx]
                         : uint4{};
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *yp = reinterpret_cast<const bf16 *>(&yu);
    uint4 zu;
    bf16 *zp = reinterpret_cast<bf16 *>(&zu);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float xv = to_float(xp[k]);
      const float yv = (Op == FwdElementOp::Add) ? to_float(yp[k]) : 0.0f;
      zp[k] = to_bf16(apply_fwd_element<Op>(xv, yv));
    }
    reinterpret_cast<uint4 *>(z)[idx] = zu;
  }
  if (idx == 0) {
    for (long long i = n_vec8 * 8; i < n; ++i) {
      const float xv = to_float(x[i]);
      const float yv = (Op == FwdElementOp::Add) ? to_float(y[i]) : 0.0f;
      z[i] = to_bf16(apply_fwd_element<Op>(xv, yv));
    }
  }
}
__global__ void add_vec_scalar_kernel(const bf16 *x, const bf16 *v, bf16 *z,
                                      long long n, int C) {
  const long long i =
      blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  z[i] = to_bf16(to_float(x[i]) + to_float(v[i % C]));
}
__global__ void add_vec_row_vec8_kernel(int C8, const bf16 *x,
                                        const bf16 *__restrict__ v, bf16 *z) {
  const size_t row_off = static_cast<size_t>(blockIdx.x) * C8;
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x) + row_off;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(v);
  uint4 *z4 = reinterpret_cast<uint4 *>(z) + row_off;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    const uint4 xu = x4[c];
    const uint4 vu = v4[c];
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *vp = reinterpret_cast<const bf16 *>(&vu);
    uint4 zu;
    bf16 *zp = reinterpret_cast<bf16 *>(&zu);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      zp[k] = to_bf16(to_float(xp[k]) + to_float(vp[k]));
    }
    z4[c] = zu;
  }
}
__global__ void norm(int C, const bf16 *x, const bf16 *w, const bf16 *b,
                     bf16 *y, float eps) {
  __shared__ float s_mean[8], s_var[8];
  size_t off = size_t(blockIdx.x) * C;
  float v = 0;
  for (int i = threadIdx.x; i < C; i += blockDim.x)
    v += to_float(x[off + i]);
  float mean = block_sum_256(v, s_mean) / C;
  v = 0;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float d = to_float(x[off + i]) - mean;
    v += d * d;
  }
  float inv = rsqrtf(block_sum_256(v, s_var) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x)
    y[off + i] = to_bf16((to_float(x[off + i]) - mean) * inv * to_float(w[i]) +
                         to_float(b[i]));
}
// Register-cached LayerNorm with optional fused residual add (sum_out = x + residual)
// for C <= 8192 (<= 32 elements per thread at blockDim=256). Bit-identical to
// separate add + norm while eliminating two extra global-memory passes over x.
__global__ void norm_cached(int C, const bf16 *__restrict__ x,
                            const bf16 *__restrict__ residual,
                            bf16 *__restrict__ sum_out,
                            const bf16 *__restrict__ w,
                            const bf16 *__restrict__ b,
                            bf16 *__restrict__ y, float eps) {
  __shared__ float s_mean[8], s_var[8];
  const size_t off = size_t(blockIdx.x) * C;
  float reg[32];
  float v = 0.0f;
  int n = 0;
  for (int i = threadIdx.x; i < C; i += 256, ++n) {
    float val = to_float(x[off + i]);
    if (residual) {
      const bf16 added = to_bf16(val + to_float(residual[off + i]));
      if (sum_out)
        sum_out[off + i] = added;
      val = to_float(added);
    }
    reg[n] = val;
    v += val;
  }
  const float mean = block_sum_256(v, s_mean) / C;
  v = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float d = reg[k] - mean;
    v += d * d;
  }
  const float inv = rsqrtf(block_sum_256(v, s_var) / C + eps);
  n = 0;
  for (int i = threadIdx.x; i < C; i += 256, ++n) {
    y[off + i] =
        to_bf16((reg[n] - mean) * inv * to_float(w[i]) + to_float(b[i]));
  }
}
// Shift is updated by a separate kernel, after all t=0 readers finish.
// Packed calls pass offsets with B lanes and T total rows.
__device__ __forceinline__ uint4 mix_branch_vec8(const float (&v)[8],
                                                 const float (&d)[8],
                                                 const uint4 wu) {
  const bf16 *wp = reinterpret_cast<const bf16 *>(&wu);
  uint4 yu;
  bf16 *yp = reinterpret_cast<bf16 *>(&yu);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    yp[k] = to_bf16(v[k] + d[k] * to_float(wp[k]));
  }
  return yu;
}
__global__ void mix_row_scalar_kernel(int B, int T, int C, const int *offsets,
                                      const std::uint8_t *doc_start,
                                      const bf16 *x, const bf16 *shift,
                                      const bf16 *w, bf16 *y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const LaneRow at = lane_row(offsets, B, T, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const bf16 *x_row = x + static_cast<size_t>(row) * C;
  const bf16 *p_row = s_prev;
  bf16 *y_row = y + static_cast<size_t>(row) * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = to_float(x_row[c]);
    const float p = p_row ? to_float(p_row[c]) : 0.0f;
    y_row[c] = to_bf16(v + (p - v) * to_float(w[c]));
  }
}
template <bool UpdateShift>
__global__ void mix_row_vec8_kernel(int B, int T, int C, int C8,
                                    const int *__restrict__ offsets,
                                    const std::uint8_t *__restrict__ doc_start,
                                    const bf16 *x, bf16 *shift,
                                    const bf16 *__restrict__ w,
                                    bf16 *__restrict__ y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const LaneRow at = lane_row(offsets, B, T, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const size_t row_off8 = static_cast<size_t>(row) * C8;
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x) + row_off8;
  const uint4 *p4 = reinterpret_cast<const uint4 *>(s_prev);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w);
  uint4 *y4 = reinterpret_cast<uint4 *>(y) + row_off8;
  uint4 *sh4 = UpdateShift ? (reinterpret_cast<uint4 *>(shift) + row_off8)
                           : nullptr;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    const uint4 xu = x4[c];
    const uint4 pu = p4 ? p4[c] : uint4{0, 0, 0, 0};
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *pp = reinterpret_cast<const bf16 *>(&pu);
    float v[8], d[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[k] = to_float(xp[k]);
      d[k] = to_float(pp[k]) - v[k];
    }
    y4[c] = mix_branch_vec8(v, d, w4[c]);
    if constexpr (UpdateShift)
      sh4[c] = xu;
  }
}
__global__ void mix6_row_scalar_kernel(
    int B, int T, int C, const int *offsets, const std::uint8_t *doc_start,
    const bf16 *x, const bf16 *shift, const bf16 *wr, const bf16 *ww,
    const bf16 *wk, const bf16 *wv, const bf16 *wa, const bf16 *wg, bf16 *yr,
    bf16 *yw, bf16 *yk, bf16 *yv, bf16 *ya, bf16 *yg) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const LaneRow at = lane_row(offsets, B, T, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const size_t row_off = static_cast<size_t>(row) * C;
  const bf16 *x_row = x + row_off;
  const bf16 *p_row = s_prev;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = to_float(x_row[c]);
    const float p = p_row ? to_float(p_row[c]) : 0.0f;
    const float d = p - v;
    yr[row_off + c] = to_bf16(v + d * to_float(wr[c]));
    yw[row_off + c] = to_bf16(v + d * to_float(ww[c]));
    yk[row_off + c] = to_bf16(v + d * to_float(wk[c]));
    yv[row_off + c] = to_bf16(v + d * to_float(wv[c]));
    ya[row_off + c] = to_bf16(v + d * to_float(wa[c]));
    yg[row_off + c] = to_bf16(v + d * to_float(wg[c]));
  }
}
template <bool UpdateShift>
__global__ void mix6_row_vec8_kernel(
    int B, int T, int C, int C8, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *x, bf16 *shift,
    const bf16 *__restrict__ wr, const bf16 *__restrict__ ww,
    const bf16 *__restrict__ wk, const bf16 *__restrict__ wv,
    const bf16 *__restrict__ wa, const bf16 *__restrict__ wg,
    bf16 *__restrict__ yr, bf16 *__restrict__ yw, bf16 *__restrict__ yk,
    bf16 *__restrict__ yv, bf16 *__restrict__ ya, bf16 *__restrict__ yg) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const LaneRow at = lane_row(offsets, B, T, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const size_t row_off8 = static_cast<size_t>(row) * C8;
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x) + row_off8;
  const uint4 *p4 = reinterpret_cast<const uint4 *>(s_prev);
  const uint4 *wr4 = reinterpret_cast<const uint4 *>(wr);
  const uint4 *ww4 = reinterpret_cast<const uint4 *>(ww);
  const uint4 *wk4 = reinterpret_cast<const uint4 *>(wk);
  const uint4 *wv4 = reinterpret_cast<const uint4 *>(wv);
  const uint4 *wa4 = reinterpret_cast<const uint4 *>(wa);
  const uint4 *wg4 = reinterpret_cast<const uint4 *>(wg);
  uint4 *yr4 = reinterpret_cast<uint4 *>(yr) + row_off8;
  uint4 *yw4 = reinterpret_cast<uint4 *>(yw) + row_off8;
  uint4 *yk4 = reinterpret_cast<uint4 *>(yk) + row_off8;
  uint4 *yv4 = reinterpret_cast<uint4 *>(yv) + row_off8;
  uint4 *ya4 = reinterpret_cast<uint4 *>(ya) + row_off8;
  uint4 *yg4 = reinterpret_cast<uint4 *>(yg) + row_off8;
  uint4 *sh4 = UpdateShift ? (reinterpret_cast<uint4 *>(shift) + row_off8)
                           : nullptr;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    const uint4 xu = x4[c];
    const uint4 pu = p4 ? p4[c] : uint4{0, 0, 0, 0};
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *pp = reinterpret_cast<const bf16 *>(&pu);
    float v[8], d[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[k] = to_float(xp[k]);
      d[k] = to_float(pp[k]) - v[k];
    }
    yr4[c] = mix_branch_vec8(v, d, wr4[c]);
    yw4[c] = mix_branch_vec8(v, d, ww4[c]);
    yk4[c] = mix_branch_vec8(v, d, wk4[c]);
    yv4[c] = mix_branch_vec8(v, d, wv4[c]);
    ya4[c] = mix_branch_vec8(v, d, wa4[c]);
    yg4[c] = mix_branch_vec8(v, d, wg4[c]);
    if constexpr (UpdateShift)
      sh4[c] = xu;
  }
}
// An empty packed lane keeps its incoming shift.
__global__ void shift_last(int B, int T, int C, const int *offsets,
                           const bf16 *x, bf16 *s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B * C)
    return;
  int b = i / C;
  if (!offsets)
    s[i] = x[(size_t(b) * T + T - 1) * C + i % C];
  else if (offsets[b + 1] > offsets[b])
    s[i] = x[(size_t(offsets[b + 1]) - 1) * C + i % C];
}
__global__ void shift_last_vec8(int T, int C8, const int *__restrict__ offsets,
                                const bf16 *__restrict__ x,
                                bf16 *__restrict__ s) {
  const int b = blockIdx.x;
  if (offsets && offsets[b + 1] <= offsets[b])
    return;
  const size_t src_row = offsets ? (static_cast<size_t>(offsets[b + 1]) - 1)
                                 : (static_cast<size_t>(b) * T + T - 1);
  const uint4 *src = reinterpret_cast<const uint4 *>(x) + src_row * C8;
  uint4 *dst = reinterpret_cast<uint4 *>(s) + static_cast<size_t>(b) * C8;
  for (int c = threadIdx.x; c < C8; c += blockDim.x)
    dst[c] = src[c];
}
// Single-warp 64-element head kernels (2 elements/thread, 8 warps/block,
// 0 shared memory, 0 block barriers), preserving exact sum64 reduction order.
__global__ __launch_bounds__(256) void kk_warp_kernel(
    int H, size_t total_heads, const bf16 *__restrict__ k,
    const bf16 *__restrict__ kw, const bf16 *__restrict__ a0,
    const bf16 *__restrict__ a12, const bf16 *__restrict__ ka,
    bf16 *__restrict__ nk, bf16 *__restrict__ neg, bf16 *__restrict__ kka,
    bf16 *__restrict__ alpha_out) {
  const size_t head =
      (static_cast<size_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
  if (head >= total_heads)
    return;
  const int lane = threadIdx.x & 31;
  const int c0 = static_cast<int>(head % static_cast<size_t>(H)) * 64 + lane;
  const int c1 = c0 + 32;
  const size_t i0 = head * 64 + lane;
  const size_t i1 = i0 + 32;
  const float v0 = to_float(k[i0]);
  const float v1 = to_float(k[i1]);
  const float u0 = v0 * to_float(kw[c0]);
  const float u1 = v1 * to_float(kw[c1]);
  const float inv =
      1.0f /
      fmaxf(sqrtf(warp_sum_bcast(
                __fadd_rn(__fmul_rn(u0, u0), __fmul_rn(u1, u1)))),
            1e-12f);
  const float a_pre0 = to_float(a0[c0]) + to_float(a12[i0]);
  const float a_pre1 = to_float(a0[c1]) + to_float(a12[i1]);
  const float av0 = 1.0f / (1.0f + expf(-a_pre0));
  const float av1 = 1.0f / (1.0f + expf(-a_pre1));
  if (alpha_out) {
    alpha_out[i0] = to_bf16(a_pre0);
    alpha_out[i1] = to_bf16(a_pre1);
  }
  const float b0 = to_float(ka[c0]);
  const float b1 = to_float(ka[c1]);
  nk[i0] = to_bf16(v0 * (1.0f - b0 + av0 * b0));
  nk[i1] = to_bf16(v1 * (1.0f - b1 + av1 * b1));
  neg[i0] = to_bf16(-u0 * inv);
  neg[i1] = to_bf16(-u1 * inv);
  kka[i0] = to_bf16(u0 * inv * av0);
  kka[i1] = to_bf16(u1 * inv * av1);
}
__global__ __launch_bounds__(256) void post_warp_kernel(
    int H, size_t total_heads, const bf16 *__restrict__ x,
    const bf16 *__restrict__ r, const bf16 *__restrict__ k,
    const bf16 *__restrict__ v, const bf16 *__restrict__ rk,
    const bf16 *__restrict__ w, const bf16 *__restrict__ b,
    const bf16 *__restrict__ g, bf16 *__restrict__ y,
    bf16 *__restrict__ gn_out) {
  const size_t head =
      (static_cast<size_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
  if (head >= total_heads)
    return;
  const int lane = threadIdx.x & 31;
  const int c0 = static_cast<int>(head % static_cast<size_t>(H)) * 64 + lane;
  const int c1 = c0 + 32;
  const size_t i0 = head * 64 + lane;
  const size_t i1 = i0 + 32;
  const float a0 = to_float(x[i0]);
  const float a1 = to_float(x[i1]);
  const float qp0 =
      __fmul_rn(__fmul_rn(to_float(r[i0]), to_float(k[i0])), to_float(rk[c0]));
  const float qp1 =
      __fmul_rn(__fmul_rn(to_float(r[i1]), to_float(k[i1])), to_float(rk[c1]));
  const float mean = warp_sum_bcast(a0 + a1) * (1.0f / 64.0f);
  const float q = warp_sum_bcast(__fadd_rn(qp0, qp1));
  const float d0 = a0 - mean;
  const float d1 = a1 - mean;
  const float inv = rsqrtf(
      warp_sum_bcast(__fadd_rn(__fmul_rn(d0, d0), __fmul_rn(d1, d1))) *
          (1.0f / 64.0f) +
      64e-5f);
  const float gn0 = d0 * inv * to_float(w[c0]) + to_float(b[c0]);
  const float gn1 = d1 * inv * to_float(w[c1]) + to_float(b[c1]);
  if (gn_out) {
    gn_out[i0] = to_bf16(gn0);
    gn_out[i1] = to_bf16(gn1);
  }
  y[i0] = to_bf16((gn0 + q * to_float(v[i0])) * to_float(g[i0]));
  y[i1] = to_bf16((gn1 + q * to_float(v[i1])) * to_float(g[i1]));
}
thread_local bool consistent_forward = false;
thread_local bool tensor_forward = false;
thread_local int pin_rows = 64;
void gemm_raw(cudaStream_t st, int M, int K, int N, const bf16 *x,
              const bf16 *w, bf16 *y, bool orig, bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct Handle {
    cublasHandle_t h = nullptr;
    DeviceBuffer<uint8_t> ws;
    cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~uintptr_t(0));
    bool has_last_mode = false;
    bool last_disallow_rpr = false;
    Handle() {
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasCreate");
      ws.resize(32 * 1024 * 1024, "BF16 cuBLAS workspace");
    }
    ~Handle() {
      if (h)
        cublasDestroy(h);
    }
  };
  static thread_local Handle h;
  if (h.last_stream != st) {
    if (cublasSetStream(h.h, st) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(h.h, h.ws.p, h.ws.n) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("BF16 cublasSetStream/Workspace");
    h.last_stream = st;
  }
  // Always disallow reduced-precision intermediate reductions for BF16 Tensor
  // Core paths (including explicit --gemm-mode auto).
  const bool disallow_rpr = !(consistent_forward && !tensor_forward);
  if (!h.has_last_mode || h.last_disallow_rpr != disallow_rpr) {
    if (cublasSetMathMode(
            h.h, disallow_rpr
                     ? CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
                     : CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("BF16 cublasSetMathMode");
    h.has_last_mode = true;
    h.last_disallow_rpr = disallow_rpr;
  }
  auto e = cublasGemmEx(
      h.h, orig ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &a, w,
      CUDA_R_16BF, orig ? K : N, x, CUDA_R_16BF, K, &b, y, CUDA_R_16BF, N,
      consistent_forward && !tensor_forward ? CUBLAS_COMPUTE_32F_PEDANTIC
                                             : CUBLAS_COMPUTE_32F,
      consistent_forward && !tensor_forward ? CUBLAS_GEMM_DEFAULT
                                             : CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("BF16 cublasGemmEx");
}
// Consistent policies pin one cuBLASLt algorithm per (K, N, layout, compute):
// chosen once at pin_rows rows, without split-K reductions. A fixed algorithm
// alone doesn't ensure that moving a row to a different lane preserves its sum.
// An algorithm that cannot run is an error, never a silent fallback.
struct LtCheck {
  void operator()(cublasStatus_t status, const char *what) const {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error(std::string("cuBLASLt ") + what + ": " +
                               std::to_string(int(status)));
  }
} lt_check;
struct LtLayouts {
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  // Row-major y[M,N] = x[M,K] W as column-major y^T = W^T x^T.
  LtLayouts(int M, int K, int N, bool orig, cudaDataType_t output) {
    lt_check(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, orig ? K : N,
                                        orig ? N : K, orig ? K : N),
             "weight layout");
    lt_check(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, M, K),
             "input layout");
    lt_check(cublasLtMatrixLayoutCreate(&c, output, N, M, N),
             "output layout");
  }
  LtLayouts(const LtLayouts &) = delete;
  LtLayouts &operator=(const LtLayouts &) = delete;
  ~LtLayouts() {
    for (auto layout : {a, b, c})
      if (layout)
        cublasLtMatrixLayoutDestroy(layout);
  }
};
struct LtGemm {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
};
void gemm_pinned(cudaStream_t st, int M, int K, int N, const bf16 *x,
                 const bf16 *w, void *y, bool orig, bool accumulate,
                 cudaDataType_t output = CUDA_R_16BF) {
  // Pinned algorithms assume 16-byte aligned rows (every model width is a
  // multiple of 8 BF16 values).
  if (K % 8 || N % 8 ||
      (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
       reinterpret_cast<std::uintptr_t>(y)) % 16)
    throw std::invalid_argument("consistent GEMM needs 16-byte aligned rows");
  struct Handle {
    cublasLtHandle_t h = nullptr;
    DeviceBuffer<unsigned char> ws;
    std::map<std::tuple<int, int, bool, bool, int, cudaDataType_t>, LtGemm>
        pinned;
    std::map<std::tuple<int, int, int, bool, cudaDataType_t>, LtLayouts>
        layouts;
    Handle() {
      lt_check(cublasLtCreate(&h), "create");
      ws.resize(32ULL << 20, "cuBLASLt pinned workspace");
    }
    const LtLayouts &get_layouts(int m, int k, int n, bool is_orig,
                                 cudaDataType_t out_type) {
      const auto key = std::make_tuple(m, k, n, is_orig, out_type);
      auto it = layouts.find(key);
      if (it == layouts.end()) {
        if (layouts.size() >= 256)
          layouts.clear();
        it = layouts.try_emplace(key, m, k, n, is_orig, out_type).first;
      }
      return it->second;
    }
    ~Handle() {
      layouts.clear();
      for (auto &item : pinned)
        cublasLtMatmulDescDestroy(item.second.desc);
      cublasLtDestroy(h);
    }
  };
  static thread_local Handle h;
  auto [it, fresh] = h.pinned.try_emplace(
      std::make_tuple(K, N, orig, tensor_forward, pin_rows, output));
  LtGemm &g = it->second;
  if (fresh) {
    try {
      lt_check(cublasLtMatmulDescCreate(&g.desc,
                                        tensor_forward
                                            ? CUBLAS_COMPUTE_32F
                                            : CUBLAS_COMPUTE_32F_PEDANTIC,
                                        CUDA_R_32F),
               "matmul descriptor");
      const cublasOperation_t ta = orig ? CUBLAS_OP_T : CUBLAS_OP_N,
                              tb = CUBLAS_OP_N;
      lt_check(cublasLtMatmulDescSetAttribute(
                   g.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta),
               "transpose A");
      lt_check(cublasLtMatmulDescSetAttribute(
                   g.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb),
               "transpose B");
      cublasLtMatmulPreference_t pref = nullptr;
      lt_check(cublasLtMatmulPreferenceCreate(&pref), "preference");
      const size_t workspace = h.ws.n;
      const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE,
                     alignment = 16;
      cublasLtMatmulHeuristicResult_t result{};
      int found = 0;
      cublasStatus_t status =
          cublasLtMatmulPreferenceSetAttribute(
              pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
              sizeof workspace);
      for (auto attribute : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
        if (status == CUBLAS_STATUS_SUCCESS)
          status = cublasLtMatmulPreferenceSetAttribute(
              pref, attribute, &alignment, sizeof alignment);
      if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
            sizeof reduction);
      if (status == CUBLAS_STATUS_SUCCESS && tensor_forward) {
        // On SM120 some kernels advertising both FP16 and BF16 inputs round
        // identical rows differently within a tile (even with split-K off).
        // Exclude that family without hard-coding toolkit-specific algo IDs.
        const uint64_t impl = ~CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F;
        status = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_IMPL_MASK, &impl, sizeof impl);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        const LtLayouts &l = h.get_layouts(pin_rows, K, N, orig, output);
        status = cublasLtMatmulAlgoGetHeuristic(h.h, g.desc, l.a, l.b, l.c,
                                                l.c, pref, 1, &result, &found);
      }
      cublasLtMatmulPreferenceDestroy(pref);
      lt_check(status, "algorithm heuristic");
      if (!found)
        throw std::runtime_error("cuBLASLt found no pinned BF16 algorithm");
      g.algo = result.algo;
    } catch (...) {
      if (g.desc)
        cublasLtMatmulDescDestroy(g.desc);
      h.pinned.erase(it);
      throw;
    }
  }
  const float one = 1, beta = accumulate ? 1.0f : 0.0f;
  const LtLayouts &l = h.get_layouts(M, K, N, orig, output);
  lt_check(cublasLtMatmul(h.h, g.desc, &one, w, l.a, x, l.b, &beta, y, l.c, y,
                          l.c, &g.algo, h.ws.p, h.ws.n, st),
           "pinned BF16 matmul");
}
// Online BF16 and strict policies make each row independent of the GEMM row
// count (CUDA: pinned cuBLASLt algorithm; HIP: fixed 32-row tiles) to keep
// prefill, decode and teacher forcing consistent. WKV always sees the true
// sequence length. The default policy lets cuBLAS choose per call.
void gemm(cudaStream_t st, int M, int K, int N, const bf16 *x, const bf16 *w,
          bf16 *y, bool orig, bool accumulate = false) {
  if (!consistent_forward) {
    gemm_raw(st, M, K, N, x, w, y, orig, accumulate);
    return;
  }
  gemm_pinned(st, M, K, N, x, w, y, orig, accumulate);
}
} // namespace
void set_consistent_forward(bool enabled, bool tensor_cores, int rows) {
  if (rows < 1)
    throw std::invalid_argument("pinned GEMM rows must be positive");
  consistent_forward = enabled;
  tensor_forward = tensor_cores;
  pin_rows = rows;
}
bool consistent_forward_enabled() { return consistent_forward; }
void linear_backward_input_accumulate_pinned(cudaStream_t st, int rows, int in,
                                             int out, const bf16 *dy,
                                             const bf16 *weight, float *dx) {
  gemm_pinned(st, rows, out, in, dy, weight, dx, false, true, CUDA_R_32F);
}
void rwkv7_v3a_linear_bf16_launch(cudaStream_t s, int M, int K, int N,
                                  const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, false);
}
void rwkv7_v3a_linear_bf16_accumulate_launch(cudaStream_t s, int M, int K,
                                             int N, const bf16 *x,
                                             const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, true);
}
void rwkv7_v3a_linear_bf16_orig_launch(cudaStream_t s, int M, int K, int N,
                                       const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, false);
}
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(cudaStream_t s, int M, int K,
                                                  int N, const bf16 *x,
                                                  const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, true);
}
void rwkv7_v3a_layer_norm_bf16_launch(cudaStream_t s, int rows, int C,
                                      const bf16 *x, const bf16 *w,
                                      const bf16 *b, bf16 *y, float eps) {
  if (C <= 8192)
    norm_cached<<<rows, 256, 0, s>>>(C, x, nullptr, nullptr, w, b, y, eps);
  else
    norm<<<rows, 256, 0, s>>>(C, x, w, b, y, eps);
}
void rwkv7_add_layer_norm_bf16_launch(cudaStream_t s, int rows, int C,
                                      const bf16 *a, const bf16 *b_in,
                                      bf16 *sum_out, const bf16 *w,
                                      const bf16 *bias, bf16 *y, float eps) {
  if (C <= 8192) {
    norm_cached<<<rows, 256, 0, s>>>(C, a, b_in, sum_out, w, bias, y, eps);
  } else {
    rwkv7_v3a_add_bf16_launch(s, a, b_in, sum_out, static_cast<long long>(rows) * C);
    norm<<<rows, 256, 0, s>>>(C, sum_out, w, bias, y, eps);
  }
}
template <FwdElementOp Op>
void launch_fwd_element(cudaStream_t s, const bf16 *x, const bf16 *y, bf16 *z,
                        long long n) {
  if (n <= 0)
    return;
  const bool aligned =
      n >= 8 && is_aligned16(x) && is_aligned16(z) &&
      (Op != FwdElementOp::Add || is_aligned16(y));
  if (aligned) {
    const long long n8 = n >> 3;
    element_vec8_kernel<Op><<<(n8 + 255) / 256, 256, 0, s>>>(x, y, z, n8, n);
  } else {
    element_scalar_kernel<Op><<<(n + 255) / 256, 256, 0, s>>>(x, y, z, n);
  }
}
void rwkv7_v3a_add_bf16_launch(cudaStream_t s, const bf16 *x, const bf16 *y,
                               bf16 *z, long long n) {
  launch_fwd_element<FwdElementOp::Add>(s, x, y, z, n);
}
void rwkv7_act_tanh_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                           long long n) {
  launch_fwd_element<FwdElementOp::Tanh>(s, x, nullptr, y, n);
}
void rwkv7_act_sigmoid_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  launch_fwd_element<FwdElementOp::Sigmoid>(s, x, nullptr, y, n);
}
void rwkv7_relu_square_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  launch_fwd_element<FwdElementOp::ReluSquare>(s, x, nullptr, y, n);
}
namespace {
__global__ __launch_bounds__(128, 4) void cmix_sparse_down_relu_bf16_kernel(
    int C, int F, const bf16 *__restrict__ preact,
    const bf16 *__restrict__ value_fc, float *__restrict__ out_f32) {
  constexpr int kThreads = 128;
  constexpr int kTile = 512;
  constexpr int kWarps = kTile / 32; // 16
  __shared__ float vec_slice[kTile];
  __shared__ int nnz_ids[kTile];
  __shared__ int warp_counts[kWarps];
  __shared__ int warp_prefix[kWarps];
  __shared__ int nnz_count;

  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * kTile;
  const bf16 *pre_row = preact + static_cast<std::size_t>(row) * F;

  for (int idx = tid; idx < kTile; idx += kThreads) {
    const int actual_f = start_f + idx;
    float v = 0.0f;
    if (actual_f < F) {
      const float x = to_float(pre_row[actual_f]);
      if (x > 0.0f)
        v = to_float(to_bf16(x * x));
    }
    vec_slice[idx] = v;
  }
  __syncthreads();

  for (int w = warp_id; w < kWarps; w += kThreads / 32) {
    const int local_f = w * 32 + lane;
    const bool nz = vec_slice[local_f] > 0.0f;
    const unsigned mask = __ballot_sync(0xffffffffu, nz);
    if (lane == 0)
      warp_counts[w] = __popc(mask);
  }
  __syncthreads();

  if (tid == 0) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      warp_prefix[w] = total;
      total += warp_counts[w];
    }
    nnz_count = total;
  }
  __syncthreads();

  if (nnz_count == 0)
    return;

  for (int w = warp_id; w < kWarps; w += kThreads / 32) {
    const int local_f = w * 32 + lane;
    const bool nz = vec_slice[local_f] > 0.0f;
    const unsigned mask = __ballot_sync(0xffffffffu, nz);
    const int pos = __popc(mask & ((1u << lane) - 1u));
    if (nz)
      nnz_ids[warp_prefix[w] + pos] = local_f;
  }
  __syncthreads();

  const int c_offset = c_block * (kThreads * 4) + tid * 4;
  if (c_offset + 3 >= C)
    return;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  int i = 0;
  for (; i + 1 < nnz_count; i += 2) {
    const int lf0 = nnz_ids[i];
    const int lf1 = nnz_ids[i + 1];
    const float v0 = vec_slice[lf0];
    const float v1 = vec_slice[lf1];
    const uint2 raw0 = *reinterpret_cast<const uint2 *>(
        value_fc + static_cast<std::size_t>(start_f + lf0) * C + c_offset);
    const uint2 raw1 = *reinterpret_cast<const uint2 *>(
        value_fc + static_cast<std::size_t>(start_f + lf1) * C + c_offset);
    const float2 w00 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw0.x));
    const float2 w01 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw0.y));
    const float2 w10 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw1.x));
    const float2 w11 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw1.y));
    acc0 = fmaf(v0, w00.x, acc0);
    acc1 = fmaf(v0, w00.y, acc1);
    acc2 = fmaf(v0, w01.x, acc2);
    acc3 = fmaf(v0, w01.y, acc3);
    acc0 = fmaf(v1, w10.x, acc0);
    acc1 = fmaf(v1, w10.y, acc1);
    acc2 = fmaf(v1, w11.x, acc2);
    acc3 = fmaf(v1, w11.y, acc3);
  }
  if (i < nnz_count) {
    const int lf = nnz_ids[i];
    const float v = vec_slice[lf];
    const uint2 raw = *reinterpret_cast<const uint2 *>(
        value_fc + static_cast<std::size_t>(start_f + lf) * C + c_offset);
    const float2 w0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 w1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    acc0 = fmaf(v, w0.x, acc0);
    acc1 = fmaf(v, w0.y, acc1);
    acc2 = fmaf(v, w1.x, acc2);
    acc3 = fmaf(v, w1.y, acc3);
  }

  float *dst = out_f32 + static_cast<std::size_t>(row) * C + c_offset;
  atomicAdd(dst + 0, acc0);
  atomicAdd(dst + 1, acc1);
  atomicAdd(dst + 2, acc2);
  atomicAdd(dst + 3, acc3);
}
} // namespace
int rl_cmix_sparse_max_rows() {
  static const int cached = []() {
    if (const char *env = std::getenv("RWKV_RL_CMIX_SPARSE_MAX_B");
        env && *env) {
      return std::max(0, std::atoi(env));
    }
    if (const char *env = std::getenv("RWKV_RL_CMIX_SPARSE"); env && *env) {
      const std::string v(env);
      if (v == "0" || v == "off" || v == "false")
        return 0;
    }
    return 12;
  }();
  return cached;
}
void rwkv7_cmix_sparse_down_relu_bf16_launch(cudaStream_t s, int rows, int C,
                                             int F, const bf16 *preact,
                                             const bf16 *value_fc, bf16 *out,
                                             float *fp32_scratch) {
  if (rows <= 0 || C <= 0 || F <= 0 || (C % 4) != 0 || !preact || !value_fc ||
      !out || !fp32_scratch)
    throw std::invalid_argument("invalid sparse BF16 CMix arguments");
  const std::size_t total = static_cast<std::size_t>(rows) * C;
  gpu_check(cudaMemsetAsync(fp32_scratch, 0, total * sizeof(float), s),
            "zero sparse CMix FP32 accumulator");
  const int f_blocks = (F + 511) / 512;
  const int c_blocks = (C + 511) / 512;
  cmix_sparse_down_relu_bf16_kernel<<<dim3(f_blocks, c_blocks, rows), 128, 0,
                                      s>>>(C, F, preact, value_fc,
                                           fp32_scratch);
  cast_f32_to_bf16(s, fp32_scratch, out, total);
}
void rwkv7_add_vec_launch(cudaStream_t s, int C, const bf16 *x, const bf16 *v,
                          bf16 *y, long long n) {
  if (n <= 0 || C <= 0)
    return;
  if ((C & 7) == 0 && (n % C) == 0 && v != y && is_aligned16(x) &&
      is_aligned16(v) && is_aligned16(y)) {
    const int rows = static_cast<int>(n / C);
    add_vec_row_vec8_kernel<<<rows, 256, 0, s>>>(C >> 3, x, v, y);
  } else {
    add_vec_scalar_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, v, y, n, C);
  }
}
void rwkv7_cmix_mix_launch(cudaStream_t s, int B, int T, int C, const bf16 *x,
                           bf16 *sh, const bf16 *w, bf16 *y,
                           const int *offsets, const std::uint8_t *doc_start) {
  const size_t total_rows = size_t(offsets ? 1 : B) * T;
  bool shift_updated = false;
  if (total_rows > 0 && C > 0) {
    if ((C & 7) == 0 && x != y && sh != y && is_aligned16(x) &&
        is_aligned16(sh) && is_aligned16(w) && is_aligned16(y)) {
      if (!offsets && T == 1 && x != sh) {
        mix_row_vec8_kernel<true>
            <<<static_cast<unsigned int>(total_rows), 256, 0, s>>>(
                B, T, C, C >> 3, offsets, doc_start, x, sh, w, y);
        shift_updated = true;
      } else {
        mix_row_vec8_kernel<false>
            <<<static_cast<unsigned int>(total_rows), 256, 0, s>>>(
                B, T, C, C >> 3, offsets, doc_start, x, sh, w, y);
      }
    } else {
      mix_row_scalar_kernel<<<static_cast<unsigned int>(total_rows), 256, 0,
                              s>>>(B, T, C, offsets, doc_start, x, sh, w, y);
    }
  }
  if (!shift_updated && B > 0 && C > 0 && (offsets || T > 0)) {
    if ((C & 7) == 0 && x != sh && is_aligned16(x) && is_aligned16(sh)) {
      shift_last_vec8<<<B, 256, 0, s>>>(T, C >> 3, offsets, x, sh);
    } else {
      shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
    }
  }
}
void rwkv7_tmix_mix6_launch(cudaStream_t s, int B, int T, int C, const bf16 *x,
                            bf16 *sh, const bf16 *wr, const bf16 *ww,
                            const bf16 *wk, const bf16 *wv, const bf16 *wa,
                            const bf16 *wg, bf16 *r, bf16 *w, bf16 *k, bf16 *v,
                            bf16 *a, bf16 *g, const int *offsets,
                            const std::uint8_t *doc_start) {
  const size_t total_rows = size_t(offsets ? 1 : B) * T;
  bool shift_updated = false;
  if (total_rows > 0 && C > 0) {
    const bool vec_ok = (C & 7) == 0 && is_aligned16(x) && is_aligned16(sh) &&
                        is_aligned16(wr) && is_aligned16(ww) &&
                        is_aligned16(wk) && is_aligned16(wv) &&
                        is_aligned16(wa) && is_aligned16(wg) &&
                        is_aligned16(r) && is_aligned16(w) &&
                        is_aligned16(k) && is_aligned16(v) &&
                        is_aligned16(a) && is_aligned16(g);
    if (vec_ok) {
      const bool can_fuse_shift = !offsets && T == 1 && x != sh && sh != r &&
                                  sh != w && sh != k && sh != v && sh != a &&
                                  sh != g;
      if (can_fuse_shift) {
        mix6_row_vec8_kernel<true>
            <<<static_cast<unsigned int>(total_rows), 256, 0, s>>>(
                B, T, C, C >> 3, offsets, doc_start, x, sh, wr, ww, wk, wv, wa,
                wg, r, w, k, v, a, g);
        shift_updated = true;
      } else {
        mix6_row_vec8_kernel<false>
            <<<static_cast<unsigned int>(total_rows), 256, 0, s>>>(
                B, T, C, C >> 3, offsets, doc_start, x, sh, wr, ww, wk, wv, wa,
                wg, r, w, k, v, a, g);
      }
    } else {
      mix6_row_scalar_kernel<<<static_cast<unsigned int>(total_rows), 256, 0,
                               s>>>(B, T, C, offsets, doc_start, x, sh, wr, ww,
                                    wk, wv, wa, wg, r, w, k, v, a, g);
    }
  }
  if (!shift_updated && B > 0 && C > 0 && (offsets || T > 0)) {
    if ((C & 7) == 0 && x != sh && is_aligned16(x) && is_aligned16(sh)) {
      shift_last_vec8<<<B, 256, 0, s>>>(T, C >> 3, offsets, x, sh);
    } else {
      shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
    }
  }
}
void rwkv7_tmix_kk_a_gate_launch(cudaStream_t s, int B, int T, int C, int H,
                                 const bf16 *k, const bf16 *kw, const bf16 *a0,
                                 const bf16 *a12, const bf16 *ka, bf16 *nk,
                                 bf16 *neg, bf16 *kka, bf16 *alpha_out) {
  const size_t total_heads = size_t(B) * T * H;
  if (total_heads == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((total_heads + 7) / 8);
  kk_warp_kernel<<<grid, 256, 0, s>>>(H, total_heads, k, kw, a0, a12, ka, nk,
                                      neg, kka, alpha_out);
}
void rwkv7_tmix_lnx_rkvres_xg_launch(cudaStream_t s, int B, int T, int C, int H,
                                     const bf16 *x, const bf16 *r,
                                     const bf16 *k, const bf16 *v,
                                     const bf16 *rk, const bf16 *w,
                                     const bf16 *b, const bf16 *g, bf16 *y,
                                     bf16 *gn_out) {
  const size_t total_heads = size_t(B) * T * H;
  if (total_heads == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((total_heads + 7) / 8);
  post_warp_kernel<<<grid, 256, 0, s>>>(H, total_heads, x, r, k, v, rk, w, b, g,
                                        y, gn_out);
}
} // namespace rwkv_bf16_training
namespace rwkv_bf16_training {
__global__ void transpose_kernel(int rows, int cols,
                                 const bf16 *__restrict__ x,
                                 bf16 *__restrict__ y) {
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ bf16 tile[kTile][kTile + 1];
  const int col = blockIdx.x * kTile + threadIdx.x;
  const int row0 = blockIdx.y * kTile + threadIdx.y;
#pragma unroll
  for (int k = 0; k < kTile; k += kBlockRows) {
    const int r = row0 + k;
    if (r < rows && col < cols)
      tile[threadIdx.y + k][threadIdx.x] =
          x[static_cast<size_t>(r) * cols + col];
  }
  __syncthreads();
  const int out_row = blockIdx.y * kTile + threadIdx.x;
  const int out_col0 = blockIdx.x * kTile + threadIdx.y;
#pragma unroll
  for (int k = 0; k < kTile; k += kBlockRows) {
    const int c = out_col0 + k;
    if (c < cols && out_row < rows)
      y[static_cast<size_t>(c) * rows + out_row] =
          tile[threadIdx.x][threadIdx.y + k];
  }
}
__global__ void gather_rows_scalar_kernel(int C, const bf16 *__restrict__ src,
                                          const int *__restrict__ row_indices,
                                          bf16 *__restrict__ dst) {
  const size_t r = blockIdx.x;
  const bf16 *s = src + static_cast<size_t>(row_indices[r]) * C;
  bf16 *d = dst + r * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    d[c] = s[c];
}
__global__ void gather_rows_vec8_kernel(int C8, const bf16 *__restrict__ src,
                                        const int *__restrict__ row_indices,
                                        bf16 *__restrict__ dst) {
  const size_t r = blockIdx.x;
  const uint4 *s = reinterpret_cast<const uint4 *>(src) +
                   static_cast<size_t>(row_indices[r]) * C8;
  uint4 *d = reinterpret_cast<uint4 *>(dst) + r * C8;
  for (int c = threadIdx.x; c < C8; c += blockDim.x)
    d[c] = s[c];
}
__global__ void scatter_rows_scalar_kernel(int C, const bf16 *__restrict__ src,
                                           const int *__restrict__ row_indices,
                                           bf16 *__restrict__ dst) {
  const size_t r = blockIdx.x;
  const bf16 *s = src + r * C;
  bf16 *d = dst + static_cast<size_t>(row_indices[r]) * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    d[c] = s[c];
}
__global__ void scatter_rows_vec8_kernel(int C8, const bf16 *__restrict__ src,
                                         const int *__restrict__ row_indices,
                                         bf16 *__restrict__ dst) {
  const size_t r = blockIdx.x;
  const uint4 *s = reinterpret_cast<const uint4 *>(src) + r * C8;
  uint4 *d = reinterpret_cast<uint4 *>(dst) +
             static_cast<size_t>(row_indices[r]) * C8;
  for (int c = threadIdx.x; c < C8; c += blockDim.x)
    d[c] = s[c];
}
void rwkv7_gather_rows_bf16_launch(cudaStream_t stream, int active_rows, int C,
                                   const bf16 *src, const int *row_indices,
                                   bf16 *dst) {
  if (active_rows <= 0 || C <= 0)
    return;
  if ((C & 7) == 0 && src != dst && is_aligned16(src) && is_aligned16(dst)) {
    gather_rows_vec8_kernel<<<active_rows, 256, 0, stream>>>(
        C >> 3, src, row_indices, dst);
  } else {
    gather_rows_scalar_kernel<<<active_rows, 256, 0, stream>>>(
        C, src, row_indices, dst);
  }
}
void rwkv7_scatter_rows_bf16_launch(cudaStream_t stream, int total_rows,
                                    int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst) {
  gpu_check(cudaMemsetAsync(dst, 0, size_t(total_rows) * C * sizeof(bf16),
                            stream),
            "zero scattered rows");
  if (active_rows <= 0 || C <= 0)
    return;
  if ((C & 7) == 0 && src != dst && is_aligned16(src) && is_aligned16(dst)) {
    scatter_rows_vec8_kernel<<<active_rows, 256, 0, stream>>>(
        C >> 3, src, row_indices, dst);
  } else {
    scatter_rows_scalar_kernel<<<active_rows, 256, 0, stream>>>(
        C, src, row_indices, dst);
  }
}
void transpose_bf16(int rows, int cols, const bf16 *x, bf16 *y) {
  if (rows <= 0 || cols <= 0)
    return;
  const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
  const dim3 block(32, 8);
  transpose_kernel<<<grid, block>>>(rows, cols, x, y);
  gpu_check(cudaDeviceSynchronize(), "transpose BF16 weight");
}
} // namespace rwkv_bf16_training
