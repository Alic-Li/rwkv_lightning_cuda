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
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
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
    Handle() {
      lt_check(cublasLtCreate(&h), "create");
      ws.resize(32ULL << 20, "cuBLASLt pinned workspace");
    }
    ~Handle() {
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
        LtLayouts l(pin_rows, K, N, orig, output);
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
  LtLayouts l(M, K, N, orig, output);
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
void rwkv7_v3a_add_bf16_launch(cudaStream_t s, const bf16 *x, const bf16 *y,
                               bf16 *z, long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, y, z, n, 0, 0);
}
void rwkv7_act_tanh_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                           long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 1);
}
void rwkv7_act_sigmoid_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 2);
}
void rwkv7_relu_square_launch(cudaStream_t s, const bf16 *x, bf16 *y,
                              long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, y, n, 0, 3);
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
__global__ void f32_to_bf16_scalar_kernel(const float *__restrict__ src,
                                          bf16 *__restrict__ dst,
                                          std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = to_bf16(src[i]);
}
__global__ void f32_to_bf16_vec4_kernel(const float *__restrict__ src,
                                        bf16 *__restrict__ dst,
                                        std::size_t n_vec4) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4)
    return;
  const float4 v = reinterpret_cast<const float4 *>(src)[i];
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int *>(&lo);
  out.y = *reinterpret_cast<const unsigned int *>(&hi);
  reinterpret_cast<uint2 *>(dst)[i] = out;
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
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(fp32_scratch) & 15u) == 0u) &&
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
void rwkv7_add_vec_launch(cudaStream_t s, int C, const bf16 *x, const bf16 *v,
                          bf16 *y, long long n) {
  element<<<(n + 255) / 256, 256, 0, s>>>(x, v, y, n, C, 4);
}
void rwkv7_cmix_mix_launch(cudaStream_t s, int B, int T, int C, const bf16 *x,
                           bf16 *sh, const bf16 *w, bf16 *y,
                           const int *offsets, const std::uint8_t *doc_start) {
  const size_t n = size_t(offsets ? 1 : B) * T * C;
  mix<<<(n + 255) / 256, 256, 0, s>>>(B, T, C, offsets, doc_start, x, sh, w, y);
  shift_last<<<(B * C + 255) / 256, 256, 0, s>>>(B, T, C, offsets, x, sh);
}
void rwkv7_tmix_mix6_launch(cudaStream_t s, int B, int T, int C, const bf16 *x,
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
void rwkv7_tmix_kk_a_gate_launch(cudaStream_t s, int B, int T, int C, int H,
                                 const bf16 *k, const bf16 *kw, const bf16 *a0,
                                 const bf16 *a12, const bf16 *ka, bf16 *nk,
                                 bf16 *neg, bf16 *kka, bf16 *alpha_out) {
  kk<<<B * T * H, 64, 0, s>>>(H, k, kw, a0, a12, ka, nk, neg, kka, alpha_out);
}
void rwkv7_tmix_lnx_rkvres_xg_launch(cudaStream_t s, int B, int T, int C, int H,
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
void rwkv7_gather_rows_bf16_launch(cudaStream_t stream, int active_rows, int C,
                                   const bf16 *src, const int *row_indices,
                                   bf16 *dst) {
  size_t n = size_t(active_rows) * C;
  if (n > 0)
    gather_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        active_rows, C, src, row_indices, dst);
}
void rwkv7_scatter_rows_bf16_launch(cudaStream_t stream, int total_rows,
                                    int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst) {
  gpu_check(cudaMemsetAsync(dst, 0, size_t(total_rows) * C * sizeof(bf16),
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
  gpu_check(cudaDeviceSynchronize(), "transpose BF16 weight");
}
} // namespace rwkv_bf16_training
