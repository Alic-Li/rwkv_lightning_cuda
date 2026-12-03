// Training-only BF16 copies of the inference linear/norm/mix semantics.
#include "rwkv/bf16_training/ops.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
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
// Shift is updated by a separate kernel, after all t=0 readers finish.
// Packed calls pass offsets with B lanes and T total rows.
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
void gemm_raw(hipStream_t st, int M, int K, int N, const bf16 *x,
              const bf16 *w, bf16 *y, bool orig, bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct HipLtPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool valid = false;
  };
  struct Handle {
    hipblasHandle_t blas = nullptr;
    hipblasLtHandle_t lt = nullptr;
    DeviceBuffer<uint8_t> ws;
    std::map<std::tuple<int, int, int, bool>, HipLtPlan> cache;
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
  // Use cached hipBLASLt with Top-16 heuristic auto-tuning for large
  // MFMA-friendly shapes (covers backbone projections and FFN GEMMs on MI250).
  if (M >= 64 && (K % 8 == 0) && (N % 8 == 0) &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    auto key = std::make_tuple(M, K, N, orig);
    auto [it, fresh] = h.cache.try_emplace(key);
    HipLtPlan &plan = it->second;
    if (fresh) {
      hipblasLtMatmulPreference_t pref = nullptr;
      const hipblasOperation_t ta = orig ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t tb = HIPBLAS_OP_N;
      const size_t ws_bytes = h.ws.n;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      const bool do_tune = !accumulate && (K >= 2048 || N >= 2048) &&
                           M >= 512 && (M % 256 == 0);
      const int req = do_tune ? 16 : 1;
      if (hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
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
              HIPBLAS_STATUS_SUCCESS &&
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
              (void)hipStreamSynchronize(st);
              (void)hipEventRecord(e0, st);
              for (int it_t = 0; it_t < 2; ++it_t)
                (void)hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x,
                                      plan.lb, &b, y, plan.lc, y, plan.lc,
                                      &res[cand].algo, h.ws.p, h.ws.n, st);
              (void)hipEventRecord(e1, st);
              (void)hipEventSynchronize(e1);
              float ms = 1e30f;
              (void)hipEventElapsedTime(&ms, e0, e1);
              if (ms < best_ms) {
                best_ms = ms;
                best_cand = cand;
              }
            }
          }
          if (e0)
            (void)hipEventDestroy(e0);
          if (e1)
            (void)hipEventDestroy(e1);
          if (best_cand >= 0)
            best = best_cand;
          else
            tuned_ok = false;
        }
        if (tuned_ok) {
          plan.algo = res[best].algo;
          plan.valid = true;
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
    if (accumulate)
      gpu_check(hipMemcpyAsync(padded_y.p, y + size_t(row) * N,
                                size_t(count) * N * 2, hipMemcpyDeviceToDevice,
                                st),
                "load GEMM accum");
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
  if (C <= 8192)
    norm_cached<<<rows, 256, 0, s>>>(C, x, nullptr, nullptr, w, b, y, eps);
  else
    norm<<<rows, 256, 0, s>>>(C, x, w, b, y, eps);
}
void rwkv7_add_layer_norm_bf16_launch(hipStream_t s, int rows, int C,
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
void rwkv7_v3a_add_bf16_launch(hipStream_t s, const bf16 *x, const bf16 *y,
                               bf16 *z, long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, y, z, n, 0, 0);
}
void rwkv7_act_tanh_launch(hipStream_t s, const bf16 *x, bf16 *y,
                           long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 1);
}
void rwkv7_act_sigmoid_launch(hipStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 2);
}
void rwkv7_relu_square_launch(hipStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 3);
}
void rwkv7_add_vec_launch(hipStream_t s, int C, const bf16 *x, const bf16 *v,
                          bf16 *y, long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, v, y, n, C, 4);
}
void rwkv7_cmix_mix_launch(hipStream_t s, int B, int T, int C, const bf16 *x,
                           bf16 *sh, const bf16 *w, bf16 *y,
                           const int *offsets, const std::uint8_t *doc_start) {
  const size_t n = size_t(offsets ? 1 : B) * T * C;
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
  mix6<<<(n + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh, wr,
                                       ww, wk, wv, wa, wg, r, w, k, v, a, g);
  shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
}
void rwkv7_tmix_kk_a_gate_launch(hipStream_t s, int B, int T, int C, int H,
                                 const bf16 *k, const bf16 *kw, const bf16 *a0,
                                 const bf16 *a12, const bf16 *ka, bf16 *nk,
                                 bf16 *neg, bf16 *kka, bf16 *alpha_out) {
  kk<<<B * T * H, 64, 0, s>>>(H, k, kw, a0, a12, ka, nk, neg, kka, alpha_out);
}
void rwkv7_tmix_lnx_rkvres_xg_launch(hipStream_t s, int B, int T, int C, int H,
                                     const bf16 *x, const bf16 *r,
                                     const bf16 *k, const bf16 *v,
                                     const bf16 *rk, const bf16 *w,
                                     const bf16 *b, const bf16 *g, bf16 *y,
                                     bf16 *gn_out) {
  post<<<B * T * H, 64, 0, s>>>(H, x, r, k, v, rk, w, b, g, y, gn_out);
}
} // namespace rwkv_bf16_training
namespace rwkv_bf16_training {
__global__ void transpose_kernel(int rows, int cols, const bf16 *x, bf16 *y) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < size_t(rows) * cols)
    y[(i % cols) * rows + i / cols] = x[i];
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
  size_t n = size_t(active_rows) * C;
  if (n > 0)
    gather_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        active_rows, C, src, row_indices, dst);
}
void rwkv7_scatter_rows_bf16_launch(hipStream_t stream, int total_rows,
                                    int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst) {
  gpu_check(hipMemsetAsync(dst, 0, size_t(total_rows) * C * sizeof(bf16),
                            stream),
            "zero scattered rows");
  size_t n = size_t(active_rows) * C;
  if (n > 0)
    scatter_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        active_rows, C, src, row_indices, dst);
}
void transpose_bf16(int rows, int cols, const bf16 *x, bf16 *y) {
  transpose_kernel<<<(size_t(rows) * cols + 255) / 256, 256>>>(rows, cols, x,
                                                               y);
  gpu_check(hipDeviceSynchronize(), "transpose BF16 weight");
}
} // namespace rwkv_bf16_training
