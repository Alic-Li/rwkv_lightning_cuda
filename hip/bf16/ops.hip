// Training-only BF16 copies of the inference linear/norm/mix semantics.
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
namespace rwkv_bf16_training {
namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down(v, offset, 32);
  return v;
}
__device__ __forceinline__ float sum64(float v, float *s) {
  __syncthreads();
  int t = threadIdx.x;
  if (t >= 32)
    s[t - 32] = v;
  __syncthreads();
  if (t < 32) {
    v = warp_sum(v + s[t]);
    if (t == 0)
      s[0] = v;
  }
  __syncthreads();
  return s[0];
}
__device__ __forceinline__ float sum256(float v, float *s) {
  __syncthreads();
  int t = threadIdx.x;
  s[t] = v;
  __syncthreads();
  if (t < 128)
    s[t] += s[t + 128];
  __syncthreads();
  if (t < 64)
    s[t] += s[t + 64];
  __syncthreads();
  if (t < 32) {
    v = warp_sum(s[t] + s[t + 32]);
    if (t == 0)
      s[0] = v;
  }
  __syncthreads();
  return s[0];
}
__device__ __forceinline__ float sum256_hip(float v, float *s) {
#if defined(__GFX8__) || defined(__GFX9__)
  v += __shfl_xor(v, 32, 64);
  v += __shfl_xor(v, 16, 64);
  v += __shfl_xor(v, 8, 64);
  v += __shfl_xor(v, 4, 64);
  v += __shfl_xor(v, 2, 64);
  v += __shfl_xor(v, 1, 64);
  const int lane = threadIdx.x & 63;
  const int wid = threadIdx.x >> 6;
  if (lane == 0)
    s[wid] = v;
  __syncthreads();
  const float tot = s[0] + s[1] + s[2] + s[3];
  __syncthreads();
  return tot;
#else
  return sum256(v, s);
#endif
}
__device__ __forceinline__ float wave64_sum_ops(float v) {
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
struct alignas(16) Bf16x8Ops {
  bf16 v[8];
};
__device__ __forceinline__ Bf16x8Ops ld8_ops(const bf16 *p) {
  Bf16x8Ops out;
  *reinterpret_cast<uint4 *>(&out) = *reinterpret_cast<const uint4 *>(p);
  return out;
}
__device__ __forceinline__ void st8_ops(bf16 *p, Bf16x8Ops val) {
  *reinterpret_cast<uint4 *>(p) = *reinterpret_cast<const uint4 *>(&val);
}
static inline bool aligned16_ops(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
template <int Op>
__global__ __launch_bounds__(256) void element_v8(const bf16 *__restrict__ x,
                                                  const bf16 *__restrict__ y,
                                                  bf16 *__restrict__ z,
                                                  long long n8, int C8) {
  const long long i8 = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i8 >= n8)
    return;
  const Bf16x8Ops xv = ld8_ops(x + (i8 << 3));
  Bf16x8Ops yv;
  if constexpr (Op == 0)
    yv = ld8_ops(y + (i8 << 3));
  else if constexpr (Op == 4)
    yv = ld8_ops(y + ((i8 % C8) << 3));
  Bf16x8Ops zv;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = to_float(xv.v[k]);
    if constexpr (Op == 0 || Op == 4)
      v += to_float(yv.v[k]);
    else if constexpr (Op == 1)
      v = tanhf(v);
    else if constexpr (Op == 2)
      v = 1.0f / (1.0f + expf(-v));
    else if constexpr (Op == 3) {
      const float r = fmaxf(v, 0.0f);
      v = r * r;
    }
    zv.v[k] = to_bf16(v);
  }
  st8_ops(z + (i8 << 3), zv);
}
__global__ void element(const bf16 *x, const bf16 *y, bf16 *z, long long n,
                        int C, int op) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float v = to_float(x[i]);
  if (op == 0)
    v += to_float(y[i]);
  else if (op == 1)
    v = tanhf(v);
  else if (op == 2)
    v = 1 / (1 + expf(-v));
  else if (op == 3)
    v = fmaxf(v, 0) * fmaxf(v, 0);
  else
    v += to_float(y[i % C]);
  z[i] = to_bf16(v);
}
__global__ void norm(int C, const bf16 *x, const bf16 *w, const bf16 *b,
                     bf16 *y, float eps) {
  __shared__ float s[256];
  size_t off = size_t(blockIdx.x) * C;
  float v = 0;
  for (int i = threadIdx.x; i < C; i += blockDim.x)
    v += to_float(x[off + i]);
  float mean = sum256(v, s) / C;
  v = 0;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float d = to_float(x[off + i]) - mean;
    v += d * d;
  }
  float inv = rsqrtf(sum256(v, s) / C + eps);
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
  __shared__ float s[256];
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
  const float mean = sum256(v, s) / C;
  v = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float d = reg[k] - mean;
    v += d * d;
  }
  const float inv = rsqrtf(sum256(v, s) / C + eps);
  n = 0;
  for (int i = threadIdx.x; i < C; i += 256, ++n) {
    y[off + i] =
        to_bf16((reg[n] - mean) * inv * to_float(w[i]) + to_float(b[i]));
  }
}
// 128-bit vectorized + wave64 register-cached LayerNorm with optional fused
// residual add (sum_out = x + residual) for C <= 8192 and C % 8 == 0.
// Bit-identical to norm_cached while cutting global memory ops 8x and barriers 5->2.
__global__ __launch_bounds__(256) void norm_cached_v8(
    int C, const bf16 *__restrict__ x, const bf16 *__restrict__ residual,
    bf16 *__restrict__ sum_out, const bf16 *__restrict__ w,
    const bf16 *__restrict__ b, bf16 *__restrict__ y, float eps) {
#if defined(__GFX8__) || defined(__GFX9__)
  __shared__ float s[4];
#else
  __shared__ float s[256];
#endif
  const int C8 = C >> 3;
  const size_t off8 = static_cast<size_t>(blockIdx.x) * C8;
  float reg[32];
  float v = 0.0f;
  int n = 0;
  for (int i8 = threadIdx.x; i8 < C8; i8 += 256) {
    const Bf16x8Ops xv = ld8_ops(x + ((off8 + i8) << 3));
    if (residual) {
      const Bf16x8Ops rv = ld8_ops(residual + ((off8 + i8) << 3));
      Bf16x8Ops sv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const bf16 added = to_bf16(to_float(xv.v[k]) + to_float(rv.v[k]));
        sv.v[k] = added;
        const float val = to_float(added);
        reg[n++] = val;
        v += val;
      }
      if (sum_out)
        st8_ops(sum_out + ((off8 + i8) << 3), sv);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float val = to_float(xv.v[k]);
        reg[n++] = val;
        v += val;
      }
    }
  }
  const float mean = sum256_hip(v, s) / C;
  v = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float d = reg[k] - mean;
    v += d * d;
  }
  const float inv = rsqrtf(sum256_hip(v, s) / C + eps);
  n = 0;
  for (int i8 = threadIdx.x; i8 < C8; i8 += 256) {
    const Bf16x8Ops wv = ld8_ops(w + (static_cast<size_t>(i8) << 3));
    const Bf16x8Ops bv = ld8_ops(b + (static_cast<size_t>(i8) << 3));
    Bf16x8Ops yv;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      yv.v[k] = to_bf16((reg[n++] - mean) * inv * to_float(wv.v[k]) +
                        to_float(bv.v[k]));
    }
    st8_ops(y + ((off8 + i8) << 3), yv);
  }
}
// Shift is updated by a separate kernel, after all t=0 readers finish.
// Packed calls pass offsets with B lanes and T total rows.
__global__ __launch_bounds__(256) void mix_v8(
    int B, int T, int C, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *__restrict__ x,
    const bf16 *__restrict__ shift, const bf16 *__restrict__ w,
    bf16 *__restrict__ y) {
  const int C8 = C >> 3;
  const size_t i8 = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t total8 = static_cast<size_t>(offsets ? 1 : B) * T * C8;
  if (i8 >= total8)
    return;
  const int c8 = static_cast<int>(i8 % C8);
  const long long row = static_cast<long long>(i8 / C8);
  const LaneRow at = lane_row(offsets, B, T, row);
  const bool reset = (doc_start && doc_start[row]);
  const Bf16x8Ops xv = ld8_ops(x + (i8 << 3));
  const Bf16x8Ops wv = ld8_ops(w + (static_cast<size_t>(c8) << 3));
  Bf16x8Ops pv;
  if (!reset) {
    pv = !at.first
             ? ld8_ops(x + ((i8 - C8) << 3))
             : ld8_ops(shift + ((static_cast<size_t>(at.lane) * C8 + c8) << 3));
  }
  Bf16x8Ops yv;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = to_float(xv.v[k]);
    const float p = reset ? 0.0f : to_float(pv.v[k]);
    yv.v[k] = to_bf16(v + (p - v) * to_float(wv.v[k]));
  }
  st8_ops(y + (i8 << 3), yv);
}
__global__ __launch_bounds__(256) void mix6_v8(
    int B, int T, int C, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *__restrict__ x,
    const bf16 *__restrict__ shift, const bf16 *__restrict__ wr,
    const bf16 *__restrict__ ww, const bf16 *__restrict__ wk,
    const bf16 *__restrict__ wv, const bf16 *__restrict__ wa,
    const bf16 *__restrict__ wg, bf16 *__restrict__ yr, bf16 *__restrict__ yw,
    bf16 *__restrict__ yk, bf16 *__restrict__ yv, bf16 *__restrict__ ya,
    bf16 *__restrict__ yg) {
  const int C8 = C >> 3;
  const size_t i8 = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t total8 = static_cast<size_t>(offsets ? 1 : B) * T * C8;
  if (i8 >= total8)
    return;
  const int c8 = static_cast<int>(i8 % C8);
  const long long row = static_cast<long long>(i8 / C8);
  const LaneRow at = lane_row(offsets, B, T, row);
  const bool reset = (doc_start && doc_start[row]);
  const size_t off = i8 << 3;
  const size_t coff = static_cast<size_t>(c8) << 3;
  const Bf16x8Ops xv = ld8_ops(x + off);
  Bf16x8Ops pv;
  if (!reset) {
    pv = !at.first
             ? ld8_ops(x + ((i8 - C8) << 3))
             : ld8_ops(shift + ((static_cast<size_t>(at.lane) * C8 + c8) << 3));
  }
  const Bf16x8Ops wrv = ld8_ops(wr + coff);
  const Bf16x8Ops wwv = ld8_ops(ww + coff);
  const Bf16x8Ops wkv = ld8_ops(wk + coff);
  const Bf16x8Ops wvv = ld8_ops(wv + coff);
  const Bf16x8Ops wav = ld8_ops(wa + coff);
  const Bf16x8Ops wgv = ld8_ops(wg + coff);
  Bf16x8Ops orv, owv, okv, ovv, oav, ogv;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = to_float(xv.v[k]);
    const float p = reset ? 0.0f : to_float(pv.v[k]);
    const float d = p - v;
    orv.v[k] = to_bf16(v + d * to_float(wrv.v[k]));
    owv.v[k] = to_bf16(v + d * to_float(wwv.v[k]));
    okv.v[k] = to_bf16(v + d * to_float(wkv.v[k]));
    ovv.v[k] = to_bf16(v + d * to_float(wvv.v[k]));
    oav.v[k] = to_bf16(v + d * to_float(wav.v[k]));
    ogv.v[k] = to_bf16(v + d * to_float(wgv.v[k]));
  }
  st8_ops(yr + off, orv);
  st8_ops(yw + off, owv);
  st8_ops(yk + off, okv);
  st8_ops(yv + off, ovv);
  st8_ops(ya + off, oav);
  st8_ops(yg + off, ogv);
}
__global__ __launch_bounds__(256) void shift_last_v8(
    int B, int T, int C, const int *__restrict__ offsets,
    const bf16 *__restrict__ x, bf16 *__restrict__ s) {
  const int C8 = C >> 3;
  const int i8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i8 >= B * C8)
    return;
  const int b = i8 / C8;
  const int c8 = i8 % C8;
  if (!offsets) {
    st8_ops(s + (static_cast<size_t>(i8) << 3),
            ld8_ops(x + ((static_cast<size_t>(b) * T + T - 1) * C8 + c8) * 8));
  } else if (offsets[b + 1] > offsets[b]) {
    st8_ops(s + (static_cast<size_t>(i8) << 3),
            ld8_ops(x + ((static_cast<size_t>(offsets[b + 1]) - 1) * C8 + c8) * 8));
  }
}
__global__ void mix(int B, int T, int C, const int *offsets,
                    const std::uint8_t *doc_start, const bf16 *x,
                    const bf16 *shift, const bf16 *w, bf16 *y) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= size_t(offsets ? 1 : B) * T * C)
    return;
  int c = i % C;
  long long row = static_cast<long long>(i / C);
  LaneRow at = lane_row(offsets, B, T, row);
  float v = to_float(x[i]);
  float p = (doc_start && doc_start[row])
                ? 0.0f
                : to_float(!at.first ? x[i - C] : shift[at.lane * C + c]);
  y[i] = to_bf16(v + (p - v) * to_float(w[c]));
}
__global__ void mix6(int B, int T, int C, const int *offsets,
                     const std::uint8_t *doc_start, const bf16 *x,
                     const bf16 *shift, const bf16 *wr, const bf16 *ww,
                     const bf16 *wk, const bf16 *wv, const bf16 *wa,
                     const bf16 *wg, bf16 *yr, bf16 *yw, bf16 *yk, bf16 *yv,
                     bf16 *ya, bf16 *yg) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= size_t(offsets ? 1 : B) * T * C)
    return;
  int c = i % C;
  long long row = static_cast<long long>(i / C);
  LaneRow at = lane_row(offsets, B, T, row);
  float v = to_float(x[i]);
  float p = (doc_start && doc_start[row])
                ? 0.0f
                : to_float(!at.first ? x[i - C] : shift[at.lane * C + c]);
  float d = p - v;
  yr[i] = to_bf16(v + d * to_float(wr[c]));
  yw[i] = to_bf16(v + d * to_float(ww[c]));
  yk[i] = to_bf16(v + d * to_float(wk[c]));
  yv[i] = to_bf16(v + d * to_float(wv[c]));
  ya[i] = to_bf16(v + d * to_float(wa[c]));
  yg[i] = to_bf16(v + d * to_float(wg[c]));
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
__global__ __launch_bounds__(256) void kk_w64(
    int H, int total_heads, const bf16 *__restrict__ k,
    const bf16 *__restrict__ kw, const bf16 *__restrict__ a0,
    const bf16 *__restrict__ a12, const bf16 *__restrict__ ka,
    bf16 *__restrict__ nk, bf16 *__restrict__ neg, bf16 *__restrict__ kka,
    bf16 *__restrict__ alpha_out) {
#if defined(__GFX8__) || defined(__GFX9__)
  const int bth = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (bth >= total_heads)
    return;
  const int j = threadIdx.x & 63;
  const int c = (bth % H) * 64 + j;
  const size_t i = static_cast<size_t>(bth) * 64 + j;
  const float v = to_float(k[i]);
  const float u = v * to_float(kw[c]);
  const float inv = 1.0f / fmaxf(sqrtf(wave64_sum_ops(u * u)), 1e-12f);
  const float a = 1.0f / (1.0f + expf(-(to_float(a0[c]) + to_float(a12[i]))));
  if (alpha_out)
    alpha_out[i] = to_bf16(a);
  const float b = to_float(ka[c]);
  nk[i] = to_bf16(v * (1.0f - b + a * b));
  neg[i] = to_bf16(-u * inv);
  kka[i] = to_bf16(u * inv * a);
#endif
}
__global__ __launch_bounds__(256) void post_w64(
    int H, int total_heads, const bf16 *__restrict__ x,
    const bf16 *__restrict__ r, const bf16 *__restrict__ k,
    const bf16 *__restrict__ v, const bf16 *__restrict__ rk,
    const bf16 *__restrict__ w, const bf16 *__restrict__ b,
    const bf16 *__restrict__ g, bf16 *__restrict__ y,
    bf16 *__restrict__ gn_out) {
#if defined(__GFX8__) || defined(__GFX9__)
  const int bth = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (bth >= total_heads)
    return;
  const int j = threadIdx.x & 63;
  const int c = (bth % H) * 64 + j;
  const size_t i = static_cast<size_t>(bth) * 64 + j;
  const float a = to_float(x[i]);
  const float q_piece = to_float(r[i]) * to_float(k[i]) * to_float(rk[c]);
  const float mean = wave64_sum_ops(a) * (1.0f / 64.0f);
  const float q = wave64_sum_ops(q_piece);
  const float d = a - mean;
  const float inv = rsqrtf(wave64_sum_ops(d * d) * (1.0f / 64.0f) + 64e-5f);
  const float gn = d * inv * to_float(w[c]) + to_float(b[c]);
  if (gn_out)
    gn_out[i] = to_bf16(gn);
  y[i] = to_bf16((gn + q * to_float(v[i])) * to_float(g[i]));
#endif
}
__global__ void kk(int H, const bf16 *k, const bf16 *kw, const bf16 *a0,
                   const bf16 *a12, const bf16 *ka, bf16 *nk, bf16 *neg,
                   bf16 *kka, bf16 *alpha_out) {
  __shared__ float s[32];
  int j = threadIdx.x, c = (blockIdx.x % H) * 64 + j;
  size_t i = size_t(blockIdx.x) * 64 + j;
  float v = to_float(k[i]), u = v * to_float(kw[c]);
  float inv = 1 / fmaxf(sqrtf(sum64(u * u, s)), 1e-12f);
  float a = 1 / (1 + expf(-(to_float(a0[c]) + to_float(a12[i]))));
  if (alpha_out)
    alpha_out[i] = to_bf16(a);
  float b = to_float(ka[c]);
  nk[i] = to_bf16(v * (1 - b + a * b));
  neg[i] = to_bf16(-u * inv);
  kka[i] = to_bf16(u * inv * a);
}
__global__ void post(int H, const bf16 *x, const bf16 *r, const bf16 *k,
                     const bf16 *v, const bf16 *rk, const bf16 *w,
                     const bf16 *b, const bf16 *g, bf16 *y, bf16 *gn_out) {
  __shared__ float s[64];
  int j = threadIdx.x, c = (blockIdx.x % H) * 64 + j;
  size_t i = size_t(blockIdx.x) * 64 + j;
  float a = to_float(x[i]);
  float q_piece = to_float(r[i]) * to_float(k[i]) * to_float(rk[c]);
  if (j >= 32) {
    s[j - 32] = a;
    s[j] = q_piece;
  }
  __syncthreads();
  if (j < 32) {
    float sa = warp_sum(a + s[j]);
    float sq = warp_sum(q_piece + s[j + 32]);
    if (j == 0) {
      s[0] = sa;
      s[1] = sq;
    }
  }
  __syncthreads();
  float mean = s[0] * (1.0f / 64.0f);
  float q = s[1];
  float d = a - mean;
  float inv = rsqrtf(sum64(d * d, s) * (1.0f / 64.0f) + 64e-5f);
  float gn = d * inv * to_float(w[c]) + to_float(b[c]);
  if (gn_out)
    gn_out[i] = to_bf16(gn);
  y[i] = to_bf16((gn + q * to_float(v[i])) * to_float(g[i]));
}
thread_local bool consistent_forward = false;
thread_local bool tensor_forward = false;
thread_local int pin_rows = 64;
void gemm_raw_single(hipStream_t st, int M, int K, int N, const bf16 *x,
                     const bf16 *w, bf16 *y, bool orig,
                     bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct HipLtPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool valid = false;
    bool tuned = false;
  };
  struct Handle {
    hipblasHandle_t blas = nullptr;
    hipblasLtHandle_t lt = nullptr;
    DeviceBuffer<uint8_t> ws;
    std::map<std::tuple<int, int, int, bool, bool>, HipLtPlan> cache;
    hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));
    Handle() {
      if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasCreate");
      if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasLtCreate");
      ws.resize(64 * 1024 * 1024, "BF16 hipBLASLt workspace");
    }
    ~Handle() {
      for (auto &kv : cache) {
        if (kv.second.lc)
          hipblasLtMatrixLayoutDestroy(kv.second.lc);
        if (kv.second.lb)
          hipblasLtMatrixLayoutDestroy(kv.second.lb);
        if (kv.second.la)
          hipblasLtMatrixLayoutDestroy(kv.second.la);
        if (kv.second.desc)
          hipblasLtMatmulDescDestroy(kv.second.desc);
      }
      if (lt)
        hipblasLtDestroy(lt);
      if (blas)
        hipblasDestroy(blas);
    }
  };
  static thread_local Handle h;
  // Use cached hipBLASLt with Top-8 heuristic auto-tuning for large
  // MFMA-friendly shapes (covers backbone projections and FFN GEMMs on MI250).
  // Require M % 8 == 0 so unaligned packed tail chunks fall back to rocBLAS
  // instead of hitting vectorized Tensile GRVWB8 aperture faults on gfx90a.
  if (M >= 64 && (M % 8 == 0) && (K % 8 == 0) && (N % 8 == 0) &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    if (h.cache.size() >= 8192) {
      for (auto it_c = h.cache.begin(); it_c != h.cache.end();) {
        if (!it_c->second.tuned) {
          if (it_c->second.lc)
            hipblasLtMatrixLayoutDestroy(it_c->second.lc);
          if (it_c->second.lb)
            hipblasLtMatrixLayoutDestroy(it_c->second.lb);
          if (it_c->second.la)
            hipblasLtMatrixLayoutDestroy(it_c->second.la);
          if (it_c->second.desc)
            hipblasLtMatmulDescDestroy(it_c->second.desc);
          it_c = h.cache.erase(it_c);
        } else {
          ++it_c;
        }
      }
    }
    auto key = std::make_tuple(M, K, N, orig, accumulate);
    auto [it, fresh] = h.cache.try_emplace(key);
    HipLtPlan &plan = it->second;
    // Training-only BF16 GEMM (rwkv_bf16_training; inference backend is separate).
    // Avoid timing-dependent hipBLASLt kernel selection unless RWKV_HIP_AUTOTUNE=1
    // is set at process startup.
    static const bool allow_autotune = []() {
      const char *v = std::getenv("RWKV_HIP_AUTOTUNE");
      return v && v[0] == '1' && v[1] == '\0';
    }();
    const bool want_tune = allow_autotune && !accumulate &&
                           (K >= 2048 || N >= 2048) && M >= 512 &&
                           (M % 256 == 0);
    if (fresh || (plan.valid && !plan.tuned && want_tune)) {
      hipblasLtMatmulPreference_t pref = nullptr;
      const hipblasOperation_t ta = orig ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t tb = HIPBLAS_OP_N;
      const size_t ws_bytes = h.ws.n;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      const bool do_tune = want_tune;
      const int req = do_tune ? 8 : 1;
      bool desc_ok = !fresh;
      if (fresh) {
        desc_ok =
            hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.la, HIP_R_16BF, orig ? K : N,
                                        orig ? N : K, orig ? K : N) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lb, HIP_R_16BF, K, M, K) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lc, HIP_R_16BF, N, M, N) ==
                HIPBLAS_STATUS_SUCCESS;
      }
      bool loaded_from_cache = false;
      const rwkv_hip_gemm_cache::Key cache_key{
          0u, M, N, K, K, orig ? K : N,
          (orig ? 1u : 0u) | (accumulate ? 8u : 0u)};
      if (desc_ok && do_tune) {
        bool cached_rb = false;
        if (rwkv_hip_gemm_cache::lookup_and_restore(
                h.lt, cache_key, plan.desc, &a, plan.la, plan.lb, &b, plan.lc,
                ws_bytes, plan.algo, cached_rb) &&
            !cached_rb) {
          plan.valid = true;
          plan.tuned = true;
          loaded_from_cache = true;
        }
      }
      if (!loaded_from_cache && desc_ok &&
          hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
              sizeof(ws_bytes)) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulAlgoGetHeuristic(h.lt, plan.desc, plan.la, plan.lb,
                                          plan.lc, plan.lc, pref, req, res,
                                          &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        int best = 0;
        bool tuned_ok = true;
        bool ran_tune = false;
        float best_ms_saved = 0.0f;
        if (do_tune && found > 1) {
          float best_ms = 1e30f;
          int best_cand = -1;
          hipEvent_t e0 = nullptr, e1 = nullptr;
          if (hipEventCreate(&e0) == hipSuccess &&
              hipEventCreate(&e1) == hipSuccess) {
            for (int cand = 0; cand < found; ++cand) {
              if (hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb,
                                  &b, y, plan.lc, y, plan.lc, &res[cand].algo,
                                  h.ws.p, h.ws.n, st) != HIPBLAS_STATUS_SUCCESS)
                continue;
              (void)hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb,
                                    &b, y, plan.lc, y, plan.lc, &res[cand].algo,
                                    h.ws.p, h.ws.n, st);
              (void)hipStreamSynchronize(st);
              (void)hipEventRecord(e0, st);
              for (int it_t = 0; it_t < 5; ++it_t)
                (void)hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x,
                                      plan.lb, &b, y, plan.lc, y, plan.lc,
                                      &res[cand].algo, h.ws.p, h.ws.n, st);
              (void)hipEventRecord(e1, st);
              (void)hipEventSynchronize(e1);
              float ms = 1e30f;
              if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess &&
                  ms < best_ms) {
                best_ms = ms;
                best_cand = cand;
              }
            }
          }
          if (e0)
            (void)hipEventDestroy(e0);
          if (e1)
            (void)hipEventDestroy(e1);
          if (best_cand >= 0) {
            best = best_cand;
            best_ms_saved = best_ms / 5.0f;
            ran_tune = true;
          } else {
            tuned_ok = false;
          }
        } else if (do_tune && found == 1) {
          ran_tune = true;
        }
        if (tuned_ok) {
          plan.algo = res[best].algo;
          plan.valid = true;
          if (ran_tune) {
            plan.tuned = true;
            rwkv_hip_gemm_cache::insert(h.lt, cache_key, plan.algo, false,
                                        best_ms_saved);
          }
        }
      }
      if (pref)
        hipblasLtMatmulPreferenceDestroy(pref);
    }
    if (plan.valid) {
      auto e = hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb, &b,
                               y, plan.lc, y, plan.lc, &plan.algo, h.ws.p,
                               h.ws.n, st);
      if (e == HIPBLAS_STATUS_SUCCESS)
        return;
    }
  }
  if (h.last_stream != st) {
    hipblasSetStream(h.blas, st);
    h.last_stream = st;
  }
  auto e = hipblasGemmEx(h.blas, orig ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                         HIPBLAS_OP_N, N, M, K, &a, w, HIPBLAS_R_16B,
                         orig ? K : N, x, HIPBLAS_R_16B, K, &b, y,
                         HIPBLAS_R_16B, N, HIPBLAS_COMPUTE_32F,
                         HIPBLAS_GEMM_DEFAULT);
  if (e != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("BF16 hipblasGemmEx");
}
void gemm_raw(hipStream_t st, int M, int K, int N, const bf16 *x,
              const bf16 *w, bf16 *y, bool orig, bool accumulate = false) {
  // On gfx90a, hipBLASLt requires M % 8 == 0 to avoid vectorized Tensile
  // GRVWB8 aperture faults. For unaligned packed varlen chunks or sparse
  // LM-head active_rows (M > 64, M % 8 != 0), split zero-copy into an
  // 8-row-aligned hipBLASLt prefix and a 1..7-row rocBLAS tail. Output rows
  // are completely disjoint, preserving exact accumulation and rounding.
  const int m_tail = M & 7;
  if (M > 64 && m_tail != 0 && (K & 7) == 0 && (N & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    const int m_main = M - m_tail;
    gemm_raw_single(st, m_main, K, N, x, w, y, orig, accumulate);
    gemm_raw_single(st, m_tail, K, N, x + size_t(m_main) * K, w,
                    y + size_t(m_main) * N, orig, accumulate);
    return;
  }
  gemm_raw_single(st, M, K, N, x, w, y, orig, accumulate);
}
// Online BF16 and strict policies make each row independent of the GEMM row
// count (CUDA: pinned cuBLASLt algorithm; HIP: fixed 32-row tiles) to keep
// prefill, decode and teacher forcing consistent. WKV always sees the true
// sequence length. The default policy lets cuBLAS choose per call.
void gemm(hipStream_t st, int M, int K, int N, const bf16 *x, const bf16 *w,
          bf16 *y, bool orig, bool accumulate = false) {
  if (!consistent_forward) {
    gemm_raw(st, M, K, N, x, w, y, orig, accumulate);
    return;
  }
  constexpr int tile = 32;
  thread_local DeviceBuffer<bf16> padded_x, padded_y;
  for (int row = 0; row < M; row += tile) {
    int count = std::min(tile, M - row);
    // Reuse staging buffers sized for the largest linear width.
    if (padded_x.n < size_t(tile) * K)
      padded_x.resize(size_t(tile) * K, "BF16 fixed-tile input");
    if (padded_y.n < size_t(tile) * N)
      padded_y.resize(size_t(tile) * N, "BF16 fixed-tile output");
    gpu_check(hipMemcpyAsync(padded_x.p, x + size_t(row) * K,
                              size_t(count) * K * 2, hipMemcpyDeviceToDevice,
                              st),
              "pad GEMM input");
    if (count < tile)
      gpu_check(hipMemsetAsync(padded_x.p + size_t(count) * K, 0,
                                size_t(tile - count) * K * 2, st),
                "zero GEMM padding");
    if (accumulate) {
      gpu_check(hipMemcpyAsync(padded_y.p, y + size_t(row) * N,
                                size_t(count) * N * 2, hipMemcpyDeviceToDevice,
                                st),
                "load GEMM accum");
      if (count < tile)
        gpu_check(hipMemsetAsync(padded_y.p + size_t(count) * N, 0,
                                 size_t(tile - count) * N * 2, st),
                  "zero GEMM accum padding");
    }
    gemm_raw(st, tile, K, N, padded_x.p, w, padded_y.p, orig, accumulate);
    gpu_check(hipMemcpyAsync(y + size_t(row) * N, padded_y.p,
                              size_t(count) * N * 2, hipMemcpyDeviceToDevice,
                              st),
              "copy GEMM output");
  }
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
void rwkv7_v3a_linear_bf16_launch(hipStream_t s, int M, int K, int N,
                                  const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, false);
}
void rwkv7_v3a_linear_bf16_accumulate_launch(hipStream_t s, int M, int K,
                                             int N, const bf16 *x,
                                             const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, true);
}
void rwkv7_v3a_linear_bf16_orig_launch(hipStream_t s, int M, int K, int N,
                                       const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, false);
}
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(hipStream_t s, int M, int K,
                                                  int N, const bf16 *x,
                                                  const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, true);
}
void rwkv7_v3a_layer_norm_bf16_launch(hipStream_t s, int rows, int C,
                                      const bf16 *x, const bf16 *w,
                                      const bf16 *b, bf16 *y, float eps) {
  if (C <= 8192 && (C & 7) == 0 && aligned16_ops(x) && aligned16_ops(w) &&
      aligned16_ops(b) && aligned16_ops(y)) {
    norm_cached_v8<<<rows, 256, 0, s>>>(C, x, nullptr, nullptr, w, b, y, eps);
    return;
  }
  if (C <= 8192)
    norm_cached<<<rows, 256, 0, s>>>(C, x, nullptr, nullptr, w, b, y, eps);
  else
    norm<<<rows, 256, 0, s>>>(C, x, w, b, y, eps);
}
void rwkv7_add_layer_norm_bf16_launch(hipStream_t s, int rows, int C,
                                      const bf16 *a, const bf16 *b_in,
                                      bf16 *sum_out, const bf16 *w,
                                      const bf16 *bias, bf16 *y, float eps) {
  if (C <= 8192 && (C & 7) == 0 && aligned16_ops(a) && aligned16_ops(b_in) &&
      (!sum_out || aligned16_ops(sum_out)) && aligned16_ops(w) &&
      aligned16_ops(bias) && aligned16_ops(y)) {
    norm_cached_v8<<<rows, 256, 0, s>>>(C, a, b_in, sum_out, w, bias, y, eps);
    return;
  }
  if (C <= 8192) {
    norm_cached<<<rows, 256, 0, s>>>(C, a, b_in, sum_out, w, bias, y, eps);
  } else {
    rwkv7_v3a_add_bf16_launch(s, a, b_in, sum_out, static_cast<long long>(rows) * C);
    norm<<<rows, 256, 0, s>>>(C, sum_out, w, bias, y, eps);
  }
}
void rwkv7_v3a_add_bf16_launch(hipStream_t s, const bf16 *x, const bf16 *y,
                               bf16 *z, long long n) {
  if ((n & 7) == 0 && aligned16_ops(x) && aligned16_ops(y) && aligned16_ops(z)) {
    const long long n8 = n >> 3;
    element_v8<0><<<(n8 + 255) / 256, 256, 0, s>>>(x, y, z, n8, 0);
    return;
  }
  element<<<(n + 255) / 256, 256, 0, s>>>(x, y, z, n, 0, 0);
}
void rwkv7_act_tanh_launch(hipStream_t s, const bf16 *x, bf16 *y,
                           long long n) {
  if ((n & 7) == 0 && aligned16_ops(x) && aligned16_ops(y)) {
    const long long n8 = n >> 3;
    element_v8<1><<<(n8 + 255) / 256, 256, 0, s>>>(x, nullptr, y, n8, 0);
    return;
  }
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 1);
}
void rwkv7_act_sigmoid_launch(hipStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  if ((n & 7) == 0 && aligned16_ops(x) && aligned16_ops(y)) {
    const long long n8 = n >> 3;
    element_v8<2><<<(n8 + 255) / 256, 256, 0, s>>>(x, nullptr, y, n8, 0);
    return;
  }
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 2);
}
void rwkv7_relu_square_launch(hipStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  if ((n & 7) == 0 && aligned16_ops(x) && aligned16_ops(y)) {
    const long long n8 = n >> 3;
    element_v8<3><<<(n8 + 255) / 256, 256, 0, s>>>(x, nullptr, y, n8, 0);
    return;
  }
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 3);
}
namespace {
struct alignas(8) Bf16x4Ops {
  bf16 v[4];
};
__device__ __forceinline__ Bf16x4Ops ld4_ops(const bf16 *p) {
  Bf16x4Ops out;
  *reinterpret_cast<uint2 *>(&out) = *reinterpret_cast<const uint2 *>(p);
  return out;
}
__device__ __forceinline__ void st4_ops(bf16 *p, Bf16x4Ops val) {
  *reinterpret_cast<uint2 *>(p) = *reinterpret_cast<const uint2 *>(&val);
}

// Sparse BF16 FFN down-projection: out = relu(preact)^2 * value_fc
// Wave64/Wave32 portable compaction over 512-element F tiles with FP32 atomic
// accumulation into out_f32, followed by vectorized FP32 -> BF16 cast.
__global__ __launch_bounds__(128) void cmix_sparse_down_relu_bf16_kernel(
    int C, int F, const bf16 *__restrict__ preact,
    const bf16 *__restrict__ value_fc, float *__restrict__ out_f32) {
  constexpr int kThreads = 128;
  constexpr int kTile = 512;
#if defined(__GFX8__) || defined(__GFX9__)
  constexpr int kWaveSize = 64;
#else
  constexpr int kWaveSize = 32;
#endif
  constexpr int kWaves = kTile / kWaveSize;
  __shared__ float vec_slice[kTile];
  __shared__ int nnz_ids[kTile];
  __shared__ int wave_counts[kWaves];
  __shared__ int wave_prefix[kWaves];
  __shared__ int nnz_count;

  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & (kWaveSize - 1);
  const int wave_id = tid / kWaveSize;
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

  for (int w = wave_id; w < kWaves; w += kThreads / kWaveSize) {
    const int local_f = w * kWaveSize + lane;
    const bool nz = vec_slice[local_f] > 0.0f;
    const unsigned long long mask = __ballot(nz);
    if (lane == 0)
      wave_counts[w] = __popcll(mask);
  }
  __syncthreads();

  if (tid == 0) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      wave_prefix[w] = total;
      total += wave_counts[w];
    }
    nnz_count = total;
  }
  __syncthreads();

  if (nnz_count == 0)
    return;

  const unsigned long long lower_mask = (1ULL << lane) - 1ULL;
  for (int w = wave_id; w < kWaves; w += kThreads / kWaveSize) {
    const int local_f = w * kWaveSize + lane;
    const bool nz = vec_slice[local_f] > 0.0f;
    const unsigned long long mask = __ballot(nz);
    const int pos = __popcll(mask & lower_mask);
    if (nz)
      nnz_ids[wave_prefix[w] + pos] = local_f;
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
    const Bf16x4Ops w0 =
        ld4_ops(value_fc + static_cast<std::size_t>(start_f + lf0) * C + c_offset);
    const Bf16x4Ops w1 =
        ld4_ops(value_fc + static_cast<std::size_t>(start_f + lf1) * C + c_offset);
    acc0 = fmaf(v0, to_float(w0.v[0]), acc0);
    acc1 = fmaf(v0, to_float(w0.v[1]), acc1);
    acc2 = fmaf(v0, to_float(w0.v[2]), acc2);
    acc3 = fmaf(v0, to_float(w0.v[3]), acc3);
    acc0 = fmaf(v1, to_float(w1.v[0]), acc0);
    acc1 = fmaf(v1, to_float(w1.v[1]), acc1);
    acc2 = fmaf(v1, to_float(w1.v[2]), acc2);
    acc3 = fmaf(v1, to_float(w1.v[3]), acc3);
  }
  if (i < nnz_count) {
    const int lf = nnz_ids[i];
    const float v = vec_slice[lf];
    const Bf16x4Ops w =
        ld4_ops(value_fc + static_cast<std::size_t>(start_f + lf) * C + c_offset);
    acc0 = fmaf(v, to_float(w.v[0]), acc0);
    acc1 = fmaf(v, to_float(w.v[1]), acc1);
    acc2 = fmaf(v, to_float(w.v[2]), acc2);
    acc3 = fmaf(v, to_float(w.v[3]), acc3);
  }

  float *dst = out_f32 + static_cast<std::size_t>(row) * C + c_offset;
  atomicAdd(dst + 0, acc0);
  atomicAdd(dst + 1, acc1);
  atomicAdd(dst + 2, acc2);
  atomicAdd(dst + 3, acc3);
}

__global__ void f32_to_bf16_scalar_kernel(const float *__restrict__ src,
                                          bf16 *__restrict__ dst,
                                          std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = to_bf16(src[i]);
}

__global__ __launch_bounds__(256) void f32_to_bf16_vec4_kernel(
    const float *__restrict__ src, bf16 *__restrict__ dst, std::size_t n_vec4) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4)
    return;
  const float4 v = reinterpret_cast<const float4 *>(src)[i];
  Bf16x4Ops out;
  out.v[0] = to_bf16(v.x);
  out.v[1] = to_bf16(v.y);
  out.v[2] = to_bf16(v.z);
  out.v[3] = to_bf16(v.w);
  st4_ops(dst + (i << 2), out);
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

void rwkv7_cmix_sparse_down_relu_bf16_launch(hipStream_t s, int rows, int C,
                                             int F, const bf16 *preact,
                                             const bf16 *value_fc, bf16 *out,
                                             float *fp32_scratch) {
  if (rows <= 0 || C <= 0 || F <= 0 || (C % 4) != 0 || !preact || !value_fc ||
      !out || !fp32_scratch)
    throw std::invalid_argument("invalid sparse BF16 CMix arguments");
  const std::size_t total = static_cast<std::size_t>(rows) * C;
  gpu_check(hipMemsetAsync(fp32_scratch, 0, total * sizeof(float), s),
            "zero sparse CMix FP32 accumulator");
  const int f_blocks = (F + 511) / 512;
  const int c_blocks = (C + 511) / 512;
  cmix_sparse_down_relu_bf16_kernel<<<dim3(f_blocks, c_blocks, rows), 128, 0,
                                      s>>>(C, F, preact, value_fc,
                                           fp32_scratch);
  const bool aligned =
      ((reinterpret_cast<std::uintptr_t>(fp32_scratch) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u);
  if (aligned) {
    const std::size_t n_vec4 = total / 4;
    f32_to_bf16_vec4_kernel<<<static_cast<int>((n_vec4 + 255) / 256), 256, 0,
                              s>>>(fp32_scratch, out, n_vec4);
  } else {
    f32_to_bf16_scalar_kernel<<<static_cast<int>((total + 255) / 256), 256, 0,
                                s>>>(fp32_scratch, out, total);
  }
}

void rwkv7_add_vec_launch(hipStream_t s, int C, const bf16 *x, const bf16 *v,
                          bf16 *y, long long n) {
  if ((n & 7) == 0 && (C & 7) == 0 && aligned16_ops(x) && aligned16_ops(v) &&
      aligned16_ops(y)) {
    const long long n8 = n >> 3;
    element_v8<4><<<(n8 + 255) / 256, 256, 0, s>>>(x, v, y, n8, C >> 3);
    return;
  }
  element<<<(n + 255) / 256, 256, 0, s>>>(x, v, y, n, C, 4);
}
void rwkv7_cmix_mix_launch(hipStream_t s, int B, int T, int C, const bf16 *x,
                           bf16 *sh, const bf16 *w, bf16 *y,
                           const int *offsets, const std::uint8_t *doc_start) {
  const size_t n = size_t(offsets ? 1 : B) * T * C;
  if ((C & 7) == 0 && aligned16_ops(x) && aligned16_ops(sh) &&
      aligned16_ops(w) && aligned16_ops(y)) {
    const size_t n8 = n >> 3;
    const size_t sh8 = (static_cast<size_t>(B) * C) >> 3;
    mix_v8<<<(n8 + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh,
                                            w, y);
    shift_last_v8<<<(sh8 + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
    return;
  }
  mix<<<(n + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh, w, y);
  shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
}
void rwkv7_tmix_mix6_launch(hipStream_t s, int B, int T, int C, const bf16 *x,
                            bf16 *sh, const bf16 *wr, const bf16 *ww,
                            const bf16 *wk, const bf16 *wv, const bf16 *wa,
                            const bf16 *wg, bf16 *r, bf16 *w, bf16 *k, bf16 *v,
                            bf16 *a, bf16 *g, const int *offsets,
                            const std::uint8_t *doc_start) {
  const size_t n = size_t(offsets ? 1 : B) * T * C;
  if ((C & 7) == 0 && aligned16_ops(x) && aligned16_ops(sh) &&
      aligned16_ops(wr) && aligned16_ops(ww) && aligned16_ops(wk) &&
      aligned16_ops(wv) && aligned16_ops(wa) && aligned16_ops(wg) &&
      aligned16_ops(r) && aligned16_ops(w) && aligned16_ops(k) &&
      aligned16_ops(v) && aligned16_ops(a) && aligned16_ops(g)) {
    const size_t n8 = n >> 3;
    const size_t sh8 = (static_cast<size_t>(B) * C) >> 3;
    mix6_v8<<<(n8 + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh,
                                             wr, ww, wk, wv, wa, wg, r, w, k, v,
                                             a, g);
    shift_last_v8<<<(sh8 + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
    return;
  }
  mix6<<<(n + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh, wr,
                                       ww, wk, wv, wa, wg, r, w, k, v, a, g);
  shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
}
void rwkv7_tmix_kk_a_gate_launch(hipStream_t s, int B, int T, int C, int H,
                                 const bf16 *k, const bf16 *kw, const bf16 *a0,
                                 const bf16 *a12, const bf16 *ka, bf16 *nk,
                                 bf16 *neg, bf16 *kka, bf16 *alpha_out) {
  const int total_heads = B * T * H;
  if (is_wave64_device()) {
    kk_w64<<<(total_heads + 3) / 4, 256, 0, s>>>(
        H, total_heads, k, kw, a0, a12, ka, nk, neg, kka, alpha_out);
    return;
  }
  kk<<<total_heads, 64, 0, s>>>(H, k, kw, a0, a12, ka, nk, neg, kka, alpha_out);
}
void rwkv7_tmix_lnx_rkvres_xg_launch(hipStream_t s, int B, int T, int C, int H,
                                     const bf16 *x, const bf16 *r,
                                     const bf16 *k, const bf16 *v,
                                     const bf16 *rk, const bf16 *w,
                                     const bf16 *b, const bf16 *g, bf16 *y,
                                     bf16 *gn_out) {
  const int total_heads = B * T * H;
  if (is_wave64_device()) {
    post_w64<<<(total_heads + 3) / 4, 256, 0, s>>>(
        H, total_heads, x, r, k, v, rk, w, b, g, y, gn_out);
    return;
  }
  post<<<total_heads, 64, 0, s>>>(H, x, r, k, v, rk, w, b, g, y, gn_out);
}
} // namespace rwkv_bf16_training
namespace rwkv_bf16_training {
__global__ __launch_bounds__(256) void transpose_tiled_kernel(
    int rows, int cols, const bf16 *__restrict__ x, bf16 *__restrict__ y) {
  __shared__ bf16 tile[32][33];
  const int c = blockIdx.x * 32 + threadIdx.x;
  const int r0 = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = r0 + j;
    if (r < rows && c < cols)
      tile[threadIdx.y + j][threadIdx.x] = x[static_cast<size_t>(r) * cols + c];
  }
  __syncthreads();
  const int tc = blockIdx.y * 32 + threadIdx.x;
  const int tr0 = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int tr = tr0 + j;
    if (tr < cols && tc < rows)
      y[static_cast<size_t>(tr) * rows + tc] = tile[threadIdx.x][threadIdx.y + j];
  }
}
__global__ __launch_bounds__(256) void gather_rows_kernel_v8(
    int active_rows, int C8, const bf16 *__restrict__ src,
    const int *__restrict__ row_indices, bf16 *__restrict__ dst) {
  const size_t i8 = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i8 >= static_cast<size_t>(active_rows) * C8)
    return;
  const int r = static_cast<int>(i8 / C8);
  const int c8 = static_cast<int>(i8 % C8);
  st8_ops(dst + (i8 << 3),
          ld8_ops(src + ((static_cast<size_t>(row_indices[r]) * C8 + c8) << 3)));
}
__global__ __launch_bounds__(256) void scatter_rows_kernel_v8(
    int active_rows, int C8, const bf16 *__restrict__ src,
    const int *__restrict__ row_indices, bf16 *__restrict__ dst) {
  const size_t i8 = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i8 >= static_cast<size_t>(active_rows) * C8)
    return;
  const int r = static_cast<int>(i8 / C8);
  const int c8 = static_cast<int>(i8 % C8);
  st8_ops(dst + ((static_cast<size_t>(row_indices[r]) * C8 + c8) << 3),
          ld8_ops(src + (i8 << 3)));
}
__global__ void gather_rows_kernel(int active_rows, int C, const bf16 *src,
                                   const int *row_indices, bf16 *dst) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= size_t(active_rows) * C)
    return;
  int r = int(i / C), c = int(i % C);
  dst[i] = src[size_t(row_indices[r]) * C + c];
}
__global__ void scatter_rows_kernel(int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= size_t(active_rows) * C)
    return;
  int r = int(i / C), c = int(i % C);
  dst[size_t(row_indices[r]) * C + c] = src[i];
}
void rwkv7_gather_rows_bf16_launch(hipStream_t stream, int active_rows, int C,
                                   const bf16 *src, const int *row_indices,
                                   bf16 *dst) {
  const size_t n = size_t(active_rows) * C;
  if (n == 0)
    return;
  if ((C & 7) == 0 && aligned16_ops(src) && aligned16_ops(dst)) {
    const size_t n8 = n >> 3;
    gather_rows_kernel_v8<<<(n8 + 255) / 256, 256, 0, stream>>>(
        active_rows, C >> 3, src, row_indices, dst);
    return;
  }
  gather_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      active_rows, C, src, row_indices, dst);
}
void rwkv7_scatter_rows_bf16_launch(hipStream_t stream, int total_rows,
                                    int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst) {
  gpu_check(hipMemsetAsync(dst, 0, size_t(total_rows) * C * sizeof(bf16),
                            stream),
            "zero scattered rows");
  const size_t n = size_t(active_rows) * C;
  if (n == 0)
    return;
  if ((C & 7) == 0 && aligned16_ops(src) && aligned16_ops(dst)) {
    const size_t n8 = n >> 3;
    scatter_rows_kernel_v8<<<(n8 + 255) / 256, 256, 0, stream>>>(
        active_rows, C >> 3, src, row_indices, dst);
    return;
  }
  scatter_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      active_rows, C, src, row_indices, dst);
}
void transpose_bf16(int rows, int cols, const bf16 *x, bf16 *y) {
  if (rows <= 0 || cols <= 0)
    return;
  const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
  const dim3 block(32, 8);
  transpose_tiled_kernel<<<grid, block>>>(rows, cols, x, y);
  gpu_check(hipDeviceSynchronize(), "transpose BF16 weight");
}
} // namespace rwkv_bf16_training
