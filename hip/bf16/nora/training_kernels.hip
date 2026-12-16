#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include "rwkv/hip/nora_gemm.hpp"
#include "training_gemm.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>
namespace rwkv_bf16_nora {
namespace {
thread_local bool fast_bf16_mode = false;
thread_local std::uint64_t g_scratch_generation = 0;
void validate(int rows, const rwkv_bf16_miss::Linear &w) {
  if (!w.a || !w.d || rows < 1 || rows > 65535 || w.in < 1 || w.out < 1 ||
      w.rank < 1 || w.rank > 1024 || !std::isfinite(w.scale))
    throw std::invalid_argument("invalid NoRA shape/weights");
}
void checked() {
  rwkv_bf16_training::gpu_check(hipGetLastError(), "NoRA kernel");
}
// Tensor-core path, used when the thread's GEMM policy is not consistent
// (--gemm-mode auto): hipBLASLt/hipBLAS BF16 products with FP32 accumulation
// instead of the FP32 SIMT kernels. An FP32 latent (or its adjoint) enters a
// product as the exact BF16 pair hi + lo (~16 mantissa bits), so results stay
// within ~1e-5 of the FP32 kernels.
struct alignas(8) Bf16x4Nora {
  bf16 v[4];
};
struct alignas(16) Bf16x8Nora {
  bf16 v[8];
};
__device__ __forceinline__ Bf16x8Nora ld8_nora(const bf16 *p) {
  Bf16x8Nora out;
  *reinterpret_cast<uint4 *>(&out) = *reinterpret_cast<const uint4 *>(p);
  return out;
}
__device__ __forceinline__ void st8_nora(bf16 *p, Bf16x8Nora val) {
  *reinterpret_cast<uint4 *>(p) = *reinterpret_cast<const uint4 *>(&val);
}
__device__ __forceinline__ void st4_nora(bf16 *p, Bf16x4Nora val) {
  *reinterpret_cast<uint2 *>(p) = *reinterpret_cast<const uint2 *>(&val);
}
static inline bool aligned16_nora(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
__global__ __launch_bounds__(256) void split_latent_vec4(
    size_t n4, int rank4, const float4 *__restrict__ x4,
    bf16 *__restrict__ y) {
  const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= n4)
    return;
  const size_t row = i4 / rank4;
  const size_t j4 = i4 % rank4;
  const float4 xv = x4[i4];
  Bf16x4Nora hi, lo;
  hi.v[0] = to_bf16(xv.x);
  hi.v[1] = to_bf16(xv.y);
  hi.v[2] = to_bf16(xv.z);
  hi.v[3] = to_bf16(xv.w);
  lo.v[0] = to_bf16(xv.x - to_float(hi.v[0]));
  lo.v[1] = to_bf16(xv.y - to_float(hi.v[1]));
  lo.v[2] = to_bf16(xv.z - to_float(hi.v[2]));
  lo.v[3] = to_bf16(xv.w - to_float(hi.v[3]));
  const size_t base = (row * 2 * size_t(rank4) + j4) << 2;
  st4_nora(y + base, hi);
  st4_nora(y + base + (size_t(rank4) << 2), lo);
}
__global__ void split_latent(size_t n, int rank, const float *x, bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t row = i / rank, j = i % rank;
  const bf16 hi = to_bf16(x[i]);
  y[row * 2 * rank + j] = hi;
  y[row * 2 * rank + rank + j] = to_bf16(x[i] - to_float(hi));
}
__global__ __launch_bounds__(256) void repeat_weight_kernel_v8(
    size_t total8, int r, int c8, bool side, const bf16 *__restrict__ w,
    bf16 *__restrict__ y) {
  const size_t i8 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i8 >= total8)
    return;
  if (side) {
    const size_t row = i8 / (2 * size_t(c8));
    const size_t col8 = i8 % size_t(c8);
    st8_nora(y + (i8 << 3), ld8_nora(w + ((row * size_t(c8) + col8) << 3)));
  } else {
    const size_t src8 = i8 % (size_t(r) * c8);
    st8_nora(y + (i8 << 3), ld8_nora(w + (src8 << 3)));
  }
}
__global__ void repeat_weight_kernel(size_t total, int r, int c, bool side,
                                     const bf16 *__restrict__ w,
                                     bf16 *__restrict__ y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  if (side) {
    const size_t row = i / (2 * size_t(c));
    const size_t col = i % size_t(c);
    y[i] = w[row * size_t(c) + col];
  } else {
    y[i] = w[i % (size_t(r) * c)];
  }
}
__global__ __launch_bounds__(256) void accum_grad_b_pair_vec4(
    size_t total4, int rank4, const float4 *__restrict__ gp4,
    float4 *__restrict__ dst4) {
  const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= total4)
    return;
  const size_t row = i4 / rank4;
  const size_t j4 = i4 % rank4;
  const size_t base = row * 2 * size_t(rank4) + j4;
  const float4 a = gp4[base];
  const float4 b = gp4[base + size_t(rank4)];
  float4 d = dst4[i4];
  d.x += a.x + b.x;
  d.y += a.y + b.y;
  d.z += a.z + b.z;
  d.w += a.w + b.w;
  dst4[i4] = d;
}
__global__ void accum_grad_b_pair(int out, int rank,
                                  const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(out) * rank;
  if (i >= total)
    return;
  const size_t row = i / rank, j = i % rank;
  dst[i] += gp[row * 2 * rank + j] + gp[row * 2 * rank + rank + j];
}
__global__ void accum_grad_a_pair(int rank, int in,
                                  const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(rank) * in;
  if (i >= total)
    return;
  dst[i] += gp[i] + gp[total + i];
}
__global__ void accum_grad_a_pair_vec4(size_t total4,
                                       const float4 *__restrict__ gp4,
                                       float4 *__restrict__ dst4) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total4)
    return;
  const float4 a = gp4[idx];
  const float4 b = gp4[total4 + idx];
  float4 d = dst4[idx];
  d.x += a.x + b.x;
  d.y += a.y + b.y;
  d.z += a.z + b.z;
  d.w += a.w + b.w;
  dst4[idx] = d;
}
struct NoraHipLtPlan {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  bool valid = false;
  bool tuned = false;
  bool tune_skipped = false;
  bool use_rocblas = false;
};
struct Blas {
  hipblasHandle_t h = nullptr;
  hipblasLtHandle_t lt = nullptr;
  std::map<std::tuple<int, int, int, int, int, bool, bool, bool, bool>,
           NoraHipLtPlan>
      lt_cache;
  rwkv_bf16_training::DeviceBuffer<uint8_t> ws;
  rwkv_bf16_training::DeviceBuffer<float> latent, grad_pair;
  rwkv_bf16_training::DeviceBuffer<bf16> pair, twice;
  Blas() {
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasCreate");
    if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasLtCreate");
    ws.resize(32 * 1024 * 1024, "NoRA hipBLASLt workspace");
  }
  ~Blas() {
    for (auto &kv : lt_cache) {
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
    if (h)
      hipblasDestroy(h);
  }
  hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));
  template <class T>
  T *grow(rwkv_bf16_training::DeviceBuffer<T> &b, size_t n) {
    if (b.n < n) {
      b.resize(n, "NoRA tensor-core scratch");
      ++g_scratch_generation;
    }
    return b.p;
  }
};
Blas &blas(hipStream_t stream) {
  static thread_local Blas b;
  if (b.last_stream != stream) {
    if (hipblasSetStream(b.h, stream) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasSetStream");
    b.last_stream = stream;
  }
  return b;
}
bool tensor_cores(const rwkv_bf16_miss::Linear &w) {
  return !rwkv_bf16_training::consistent_forward_enabled() && w.in >= 64 &&
         (w.in & 63) == 0 && w.out >= 64 && (w.out & 63) == 0 &&
         (w.rank & 7) == 0;
}
// Row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (leading dimensions
// lda, ldb in elements), on column-major BLAS as C^T = op(B)^T op(A)^T.
template <class C>
void product_single(hipStream_t stream, Blas &bl, bool ta, bool tb, int M,
                    int N, int K, float alpha, const bf16 *a, int lda,
                    const bf16 *b, int ldb, float beta, C *c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  if (M >= 16 && N >= 16 && K >= 16 && (M & 7) == 0 && (N & 7) == 0 &&
      (K & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0) {
    if (bl.lt_cache.size() >= 8192) {
      for (auto it_c = bl.lt_cache.begin(); it_c != bl.lt_cache.end();) {
        if (!it_c->second.tuned) {
          if (it_c->second.lc)
            hipblasLtMatrixLayoutDestroy(it_c->second.lc);
          if (it_c->second.lb)
            hipblasLtMatrixLayoutDestroy(it_c->second.lb);
          if (it_c->second.la)
            hipblasLtMatrixLayoutDestroy(it_c->second.la);
          if (it_c->second.desc)
            hipblasLtMatmulDescDestroy(it_c->second.desc);
          it_c = bl.lt_cache.erase(it_c);
        } else {
          ++it_c;
        }
      }
    }
    const bool beta_nz = (beta != 0.0f);
    auto key = std::make_tuple(M, N, K, lda, ldb, ta, tb, out_f32, beta_nz);
    auto [it, fresh] = bl.lt_cache.try_emplace(key);
    NoraHipLtPlan &plan = it->second;
    const size_t out_elems = size_t(M) * size_t(N);
    const size_t out_bytes = out_elems * (out_f32 ? sizeof(float) : sizeof(bf16));
    const bool can_scratch_tune =
        out_f32 && (beta != 0.0f) && out_bytes <= (128ULL << 20);
    // Only auto-tune when the variable batch-row dimension (K for ta=true
    // dA/dB GEMMs, M for ta=false forward/ds/dx GEMMs) is a multiple of 256,
    // avoiding inline tuning stalls on arbitrary packed tail chunk row counts.
    const int var_dim = ta ? K : M;
    // Avoid timing-dependent hipBLASLt kernel selection during BF16 training
    // unless RWKV_HIP_AUTOTUNE=1 is set at process startup.
    static const bool allow_autotune = []() {
      const char *v = std::getenv("RWKV_HIP_AUTOTUNE");
      return v && v[0] == '1' && v[1] == '\0';
    }();
    const bool want_tune =
        allow_autotune && ((beta == 0.0f) || can_scratch_tune) &&
        (var_dim >= 512 && (var_dim % 256 == 0)) &&
        (M >= 256 || N >= 256 || K >= 256);
    if (fresh || (plan.valid && !plan.tuned && !plan.tune_skipped && want_tune)) {
      hipblasLtMatmulPreference_t pref = nullptr;
      const hipblasOperation_t op_b = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t op_a = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipDataType c_type = out_f32 ? HIP_R_32F : HIP_R_16BF;
      const size_t ws_bytes = bl.ws.n;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      const bool do_tune = want_tune;
      // Top-8 heuristic cap matches ops.hip stability on gfx90a Tensile kernels.
      const int req = do_tune ? 8 : 1;
      const uint64_t b_rows = tb ? K : N, b_cols = tb ? N : K;
      const uint64_t a_rows = ta ? M : K, a_cols = ta ? K : M;
      bool desc_ok = !fresh;
      if (fresh) {
        desc_ok =
            hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.la, HIP_R_16BF, b_rows, b_cols,
                                        ldb) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lb, HIP_R_16BF, a_rows, a_cols,
                                        lda) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lc, c_type, N, M, N) ==
                HIPBLAS_STATUS_SUCCESS;
      }
      bool loaded_from_cache = false;
      const rwkv_hip_gemm_cache::Key cache_key{
          1u, M, N, K, lda, ldb,
          (ta ? 1u : 0u) | (tb ? 2u : 0u) | (out_f32 ? 4u : 0u) |
              (beta_nz ? 8u : 0u)};
      if (desc_ok && do_tune) {
        if (rwkv_hip_gemm_cache::lookup_and_restore(
                bl.lt, cache_key, plan.desc, &alpha, plan.la, plan.lb, &beta,
                plan.lc, ws_bytes, plan.algo, plan.use_rocblas)) {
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
          hipblasLtMatmulAlgoGetHeuristic(bl.lt, plan.desc, plan.la, plan.lb,
                                          plan.lc, plan.lc, pref, req, res,
                                          &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        int best = 0;
        bool tuned_ok = true;
        bool ran_tune = false;
        bool pick_rocblas = false;
        float best_ms_saved = 0.0f;
        if (do_tune && found >= 1) {
          // When beta != 0 (e.g. y += s*B^T, dx += ds*A, or FP32 grad accum),
          // benchmark into a temporary scratch buffer so `c` is untouched.
          rwkv_bf16_training::DeviceBuffer<uint8_t> temp_c;
          void *c_tune = nullptr;
          if (!beta_nz) {
            c_tune = static_cast<void *>(c);
          } else {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                free_b > out_bytes + (256ULL << 20)) {
              // Free memory can change between the query and allocation.
              const auto status = hipMalloc(&temp_c.p, out_bytes);
              if (status == hipErrorOutOfMemory) {
                (void)hipGetLastError();
              } else {
                rwkv_bf16_training::gpu_check(status, "NoRA auto-tune scratch");
                temp_c.n = out_bytes;
                rwkv_bf16_training::gpu_check(
                    hipMemsetAsync(temp_c.p, 0, out_bytes, stream),
                    "zero NoRA auto-tune scratch");
                c_tune = temp_c.p;
              }
            }
          }
          if (c_tune) {
            const float tune_beta = beta_nz ? beta : 0.0f;
            float best_ms = 1e30f;
            int best_cand = -1;
            const auto rb_type = out_f32 ? HIPBLAS_R_32F : HIPBLAS_R_16B;
            hipEvent_t e0 = nullptr, e1 = nullptr;
            if (hipEventCreate(&e0) == hipSuccess &&
                hipEventCreate(&e1) == hipSuccess) {
              // Benchmark rocBLAS (hipblasGemmEx) alongside hipBLASLt for FP32
              // outputs only: on gfx90a, rocBLAS is 1.5x-2.1x faster on FP32
              // dA/dB/ds GEMMs, while hipBLASLt wins on BF16 outputs.
              if constexpr (out_f32) {
                if (hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                  HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda,
                                  &tune_beta, c_tune, rb_type, N,
                                  HIPBLAS_COMPUTE_32F,
                                  HIPBLAS_GEMM_DEFAULT) ==
                    HIPBLAS_STATUS_SUCCESS) {
                  (void)hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                      HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda,
                                      &tune_beta, c_tune, rb_type, N,
                                      HIPBLAS_COMPUTE_32F,
                                      HIPBLAS_GEMM_DEFAULT);
                  (void)hipStreamSynchronize(stream);
                  (void)hipEventRecord(e0, stream);
                  for (int it_t = 0; it_t < 5; ++it_t)
                    (void)hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                        HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B,
                                        lda, &tune_beta, c_tune, rb_type, N,
                                        HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_GEMM_DEFAULT);
                  (void)hipEventRecord(e1, stream);
                  (void)hipEventSynchronize(e1);
                  float rb_ms = 1e30f;
                  if (hipEventElapsedTime(&rb_ms, e0, e1) == hipSuccess &&
                      rb_ms < best_ms) {
                    best_ms = rb_ms;
                    pick_rocblas = true;
                  }
                }
              }
              for (int cand = 0; cand < found; ++cand) {
                if (hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                    plan.lb, &tune_beta, c_tune, plan.lc,
                                    c_tune, plan.lc, &res[cand].algo, bl.ws.p,
                                    bl.ws.n, stream) != HIPBLAS_STATUS_SUCCESS)
                  continue;
                (void)hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                      plan.lb, &tune_beta, c_tune, plan.lc,
                                      c_tune, plan.lc, &res[cand].algo, bl.ws.p,
                                      bl.ws.n, stream);
                (void)hipStreamSynchronize(stream);
                (void)hipEventRecord(e0, stream);
                for (int it_t = 0; it_t < 5; ++it_t)
                  (void)hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                        plan.lb, &tune_beta, c_tune, plan.lc,
                                        c_tune, plan.lc, &res[cand].algo,
                                        bl.ws.p, bl.ws.n, stream);
                (void)hipEventRecord(e1, stream);
                (void)hipEventSynchronize(e1);
                float ms = 1e30f;
                if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess &&
                    ms < best_ms) {
                  best_ms = ms;
                  best_cand = cand;
                  pick_rocblas = false;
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
            } else if (pick_rocblas) {
              best_ms_saved = best_ms / 5.0f;
              ran_tune = true;
            } else {
              tuned_ok = false;
            }
          } else {
            // Insufficient free VRAM for temporary scratch: fall back cleanly
            // without marking the plan as tuned so future caches know, and
            // avoid re-querying heuristics on every call.
            tuned_ok = true;
            plan.tune_skipped = true;
          }
        }
        if (tuned_ok) {
          plan.algo = res[best].algo;
          plan.use_rocblas = pick_rocblas;
          plan.valid = true;
          if (ran_tune) {
            plan.tuned = true;
            rwkv_hip_gemm_cache::insert(bl.lt, cache_key, plan.algo,
                                        plan.use_rocblas, best_ms_saved);
          }
        }
      }
      if (pref)
        hipblasLtMatmulPreferenceDestroy(pref);
    }
    if (plan.valid && !plan.use_rocblas &&
        hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a, plan.lb, &beta,
                        c, plan.lc, c, plan.lc, &plan.algo, bl.ws.p, bl.ws.n,
                        stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  const auto type = out_f32 ? HIPBLAS_R_32F : HIPBLAS_R_16B;
  if (hipblasGemmEx(bl.h, tb ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                    ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, N, M, K, &alpha, b,
                    HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda, &beta, c, type,
                    N, HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("NoRA hipblasGemmEx");
}
template <class C>
void product(hipStream_t stream, Blas &bl, bool ta, bool tb, int M, int N,
             int K, float alpha, const bf16 *a, int lda, const bf16 *b, int ldb,
             float beta, C *c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0;
  // Zero-copy 8-aligned split for unaligned packed varlen row counts (> 64)
  // so the bulk of forward/dx/ds (M = rows) and FP32 dA/dB (K = rows) stays
  // on hipBLASLt instead of falling back to rocBLAS.
  if (!ta && M > 64 && (M & 7) != 0 && N >= 16 && K >= 16 && (N & 7) == 0 &&
      (K & 7) == 0 && aligned16) {
    const int m_main = M & ~7;
    const int m_tail = M - m_main;
    product_single(stream, bl, false, tb, m_main, N, K, alpha, a, lda, b, ldb,
                   beta, c);
    product_single(stream, bl, false, tb, m_tail, N, K, alpha,
                   a + size_t(m_main) * lda, lda, b, ldb, beta,
                   c + size_t(m_main) * N);
    return;
  }
  if (ta && !tb && out_f32 && K > 64 && (K & 7) != 0 && M >= 16 && N >= 16 &&
      (M & 7) == 0 && (N & 7) == 0 && aligned16) {
    const int k_main = K & ~7;
    const int k_tail = K - k_main;
    product_single(stream, bl, true, false, M, N, k_main, alpha, a, lda, b, ldb,
                   beta, c);
    product_single(stream, bl, true, false, M, N, k_tail, alpha,
                   a + size_t(k_main) * lda, lda, b + size_t(k_main) * ldb, ldb,
                   1.0f, c);
    return;
  }
  product_single(stream, bl, ta, tb, M, N, K, alpha, a, lda, b, ldb, beta, c);
}
// [hi|lo] rows x 2*rank.
const bf16 *pair(hipStream_t stream, Blas &b, const float *x, int rows,
                 int rank) {
  const size_t n = size_t(rows) * rank;
  bf16 *y = b.grow(b.pair, 2 * n);
  if ((rank & 3) == 0 && aligned16_nora(x) && aligned16_nora(y)) {
    const size_t n4 = n >> 2;
    split_latent_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>(
        n4, rank >> 2, reinterpret_cast<const float4 *>(x), y);
    return y;
  }
  split_latent<<<(n + 255) / 256, 256, 0, stream>>>(n, rank, x, y);
  return y;
}
// Row-major w[r, c] copied as [w|w] (r x 2c) when side, else [w;w] (2r x c).
const bf16 *twice(hipStream_t stream, Blas &b, const bf16 *w, int r, int c,
                  bool side) {
  const size_t total = 2 * size_t(r) * c;
  bf16 *y = b.grow(b.twice, total);
  if ((c & 7) == 0 && aligned16_nora(w) && aligned16_nora(y)) {
    const size_t total8 = total >> 3;
    repeat_weight_kernel_v8<<<(total8 + 255) / 256, 256, 0, stream>>>(
        total8, r, c >> 3, side, w, y);
    return y;
  }
  repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(total, r, c,
                                                                side, w, y);
  return y;
}
// s = x A^T (FP32; the tape when s is given); y += scale s B^T.
void forward_tensor(hipStream_t stream, int rows,
                    const rwkv_bf16_miss::Linear &w, const bf16 *x, bf16 *y,
                    float *s) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    if (!s) {
      if (!y)
        return;
      bf16 *s_bf16 = b.grow(b.pair, n);
      product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in,
              0.f, s_bf16);
      product(stream, b, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d,
              r, 1.f, y);
      return;
    }
    product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f,
            s);
    if (!y)
      return;
    bf16 *s_bf16 = b.grow(b.pair, n);
    rwkv_bf16_training::cast_f32_to_bf16(stream, s, s_bf16, n);
    product(stream, b, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d, r,
            1.f, y);
    return;
  }
  if (!s)
    s = b.grow(b.latent, size_t(rows) * r);
  product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f,
          s);
  if (!y)
    return;
  const bf16 *d_rep =
      w.d_twice ? w.d_twice : twice(stream, b, w.d, w.out, r, true);
  product(stream, b, false, true, rows, w.out, 2 * r, w.scale,
          pair(stream, b, s, rows, r), 2 * r, d_rep, 2 * r, 1.f, y);
}
// dB += scale g^T s; ds = scale g B; dA += ds^T x; dx += ds A.
void backward_tensor(hipStream_t stream, int rows,
                     const rwkv_bf16_miss::Linear &w, const bf16 *x,
                     const float *s, const bf16 *g, bf16 *dx, float *ds) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    bf16 *buf = b.grow(b.pair, n);
    if (w.gradient) {
      rwkv_bf16_training::cast_f32_to_bf16(stream, s, buf, n);
      product(stream, b, true, false, w.out, r, rows, w.scale, g, w.out, buf, r,
              1.f, w.gradient);
    }
    product(stream, b, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r,
            0.f, buf);
    if (w.gradient_a) {
      product(stream, b, true, false, r, w.in, rows, 1.f, buf, r, x, w.in, 1.f,
              w.gradient_a);
    }
    if (dx) {
      product(stream, b, false, false, rows, w.in, r, 1.f, buf, r, w.a, w.in,
              1.f, dx);
    }
    return;
  }
  if (w.gradient) {
    const bf16 *sp = pair(stream, b, s, rows, r);
    float *gp = b.grow(b.grad_pair, size_t(w.out) * 2 * r);
    product(stream, b, true, false, w.out, 2 * r, rows, w.scale, g, w.out, sp,
            2 * r, 0.f, gp);
    const size_t total_b = size_t(w.out) * r;
    if ((r & 3) == 0 && aligned16_nora(gp) && aligned16_nora(w.gradient)) {
      const size_t total_b4 = total_b >> 2;
      accum_grad_b_pair_vec4<<<(total_b4 + 255) / 256, 256, 0, stream>>>(
          total_b4, r >> 2, reinterpret_cast<const float4 *>(gp),
          reinterpret_cast<float4 *>(w.gradient));
    } else {
      accum_grad_b_pair<<<(total_b + 255) / 256, 256, 0, stream>>>(
          w.out, r, gp, w.gradient);
    }
  }
  product(stream, b, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r,
          0.f, ds);
  const bf16 *dp = pair(stream, b, ds, rows, r);
  if (w.gradient_a) {
    float *gp = b.grow(b.grad_pair, 2 * size_t(r) * w.in);
    product(stream, b, true, false, 2 * r, w.in, rows, 1.f, dp, 2 * r, x, w.in,
            0.f, gp);
    const size_t total_a = size_t(r) * w.in;
    if ((total_a & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(gp) |
          reinterpret_cast<uintptr_t>(w.gradient_a)) &
         15u) == 0) {
      const size_t total_a4 = total_a >> 2;
      accum_grad_a_pair_vec4<<<(total_a4 + 255) / 256, 256, 0, stream>>>(
          total_a4, reinterpret_cast<const float4 *>(gp),
          reinterpret_cast<float4 *>(w.gradient_a));
    } else {
      accum_grad_a_pair<<<(total_a + 255) / 256, 256, 0, stream>>>(
          r, w.in, gp, w.gradient_a);
    }
  }
  if (dx) {
    const bf16 *a_rep =
        w.a_twice ? w.a_twice : twice(stream, b, w.a, r, w.in, false);
    product(stream, b, false, false, rows, w.in, 2 * r, 1.f, dp, 2 * r, a_rep,
            w.in, 1.f, dx);
  }
}
__global__ __launch_bounds__(256) void replay_mix_v8(
    int lanes, int time, int C, int rows, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *__restrict__ x,
    const bf16 *__restrict__ shift, const bf16 *__restrict__ mix,
    bf16 *__restrict__ y) {
  const int C8 = C >> 3;
  const size_t i8 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i8 >= size_t(rows) * C8)
    return;
  const int c8 = static_cast<int>(i8 % C8);
  const long long row = static_cast<long long>(i8 / C8);
  const auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
  const bool reset = (doc_start && doc_start[row]);
  const Bf16x8Nora xv = ld8_nora(x + (i8 << 3));
  const Bf16x8Nora mv = ld8_nora(mix + (static_cast<size_t>(c8) << 3));
  Bf16x8Nora pv;
  if (!reset) {
    pv = !at.first
             ? ld8_nora(x + ((i8 - C8) << 3))
             : ld8_nora(shift + ((static_cast<size_t>(at.lane) * C8 + c8) << 3));
  }
  Bf16x8Nora yv;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = to_float(xv.v[k]);
    const float p = reset ? 0.0f : to_float(pv.v[k]);
    yv.v[k] = to_bf16(v + (p - v) * to_float(mv.v[k]));
  }
  st8_nora(y + (i8 << 3), yv);
}
__global__ void replay_mix(int lanes, int time, int C, int rows,
                           const int *offsets, const std::uint8_t *doc_start,
                           const bf16 *x, const bf16 *shift, const bf16 *mix,
                           bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * C)
    return;
  int c = i % C;
  long long row = static_cast<long long>(i / C);
  auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
  float v = to_float(x[i]),
        p = (doc_start && doc_start[row])
                ? 0.0f
                : to_float(!at.first ? x[i - C] : shift[at.lane * C + c]);
  y[i] = to_bf16(v + (p - v) * to_float(mix[c]));
}
} // namespace
void set_fast_bf16(bool enabled) { fast_bf16_mode = enabled; }
bool fast_bf16_enabled() { return fast_bf16_mode; }
std::uint64_t scratch_generation() { return g_scratch_generation; }
void forward(hipStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
             const bf16 *x, bf16 *y, float *s) {
  validate(rows, w);
  if (!x || (!y && !s))
    throw std::invalid_argument("null NoRA forward input");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    forward_tensor(stream, rows, w, x, y, s);
    checked();
    return;
  }
  if (s) {
    detail::projection<true>(stream, rows, w.rank, w.in, x, w.a, s);
    if (y)
      detail::expansion<true>(stream, rows, w.out, w.rank, s, w.d, y, w.scale);
  } else if (rows >= 512 && w.rank == 16 && w.out >= 2048) {
    // Long prefills have enough independent rows to reuse the same FP32
    // projection across eight output tiles without changing either reduction.
    constexpr int threads = 256, tiles = 8;
    fused<bf16, tiles><<<dim3((w.out + threads * tiles - 1) / (threads * tiles),
                              rows), threads, w.rank * sizeof(float), stream>>>(
        w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  } else {
    fused<<<dim3((w.out + 255) / 256, rows), 256, w.rank * sizeof(float),
            stream>>>(w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  }
  checked();
}
void backward(hipStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
              const bf16 *x, const float *s, const bf16 *g, bf16 *dx,
              float *ds) {
  validate(rows, w);
  if (!g || !ds || (w.gradient && !s) || (w.gradient_a && !x))
    throw std::invalid_argument("null NoRA backward input/tape");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    backward_tensor(stream, rows, w, x, s, g, dx, ds);
    checked();
    return;
  }
  if (w.gradient)
    detail::grad_weight(stream, w.out, w.rank, rows, g, s, w.gradient, w.scale);
  detail::projection<false>(stream, rows, w.rank, w.out, g, w.d, ds, w.scale);
  if (w.gradient_a)
    detail::grad_weight(stream, w.rank, w.in, rows, ds, x, w.gradient_a);
  if (dx)
    detail::expansion<false>(stream, rows, w.in, w.rank, ds, w.a, dx);
  checked();
}
void refresh_weight_twice(hipStream_t stream, int rows, int cols, bool side,
                          const bf16 *src, bf16 *dst) {
  if (!src || !dst || rows < 1 || cols < 1)
    throw std::invalid_argument("invalid NoRA repeated weight buffer");
  const size_t total = 2 * size_t(rows) * cols;
  if ((cols & 7) == 0 && aligned16_nora(src) && aligned16_nora(dst)) {
    const size_t total8 = total >> 3;
    repeat_weight_kernel_v8<<<(total8 + 255) / 256, 256, 0, stream>>>(
        total8, rows, cols >> 3, side, src, dst);
  } else {
    repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        total, rows, cols, side, src, dst);
  }
  checked();
}
// Native matrices are [in, out]. Replay X once and accumulate X^T dH and H^T dY.
void gate_backward(cudaStream_t stream, const rwkv_bf16_training::BlockTapeView &t,
                   int C, int r, const bf16 *mix, const bf16 *first,
                   const bf16 *hidden, const bf16 *dh, const bf16 *dy,
                   bf16 *scratch, float *grad) {
  using namespace rwkv_bf16_training;
  const int rows = tape_rows(t);
  if (!t.nora_input || !t.nora_att_shift || !grad)
    throw std::invalid_argument("missing native gate scratch");
  auto *x = t.nora_input;
  replay_mix<<<(size_t(rows)*C+255)/256,256,0,stream>>>(
      t.batch,t.time,C,rows,t.offsets,t.doc_start,t.ln1,t.nora_att_shift,mix,x);
  checked();
  if (!hidden) {
    rwkv7_v3a_linear_bf16_launch(stream, rows, C, r, x, first, scratch);
    hidden = scratch;
  }
  product(stream, blas(stream), true,false,C,r,rows,1.f,x,C,dh,r,1.f,grad);
  product(stream, blas(stream), true,false,r,C,rows,1.f,hidden,r,dy,C,1.f,grad+size_t(C)*r);
}

void backward_target(hipStream_t stream,
                     const rwkv_bf16_training::FrozenBlockWeights &w,
                     const rwkv_bf16_training::BlockTapeView &t, int target,
                     const bf16 *g, bf16 *dx) {
  const auto &a = w.miss[target];
  if (!a.a) {
    rwkv_bf16_miss::backward(stream, rwkv_bf16_training::tape_rows(t), a,
                             t.miss_reduced[target], g, dx);
    return;
  }
  int rows = rwkv_bf16_training::tape_rows(t), C = w.channels;
  const bf16 *cached_in = target == 0   ? t.xr
                          : target == 1 ? t.xk
                          : target == 2 ? t.xv
                          : target == 3 ? t.att_post
                          : target == 4 ? t.ffn_mixed
                          : target == 5 ? t.ffn_act
                                        : nullptr;
  const bf16 *x_in = cached_in;
  if (!t.nora_ds || (a.gradient_a && !x_in && !t.nora_input))
    throw std::invalid_argument("missing NoRA replay scratch");
  if (a.gradient_a && !x_in) {
    bf16 *x = t.nora_input;
    using namespace rwkv_bf16_training;
    if (target == 5)
      rwkv7_relu_square_launch(stream, t.ffn_hid, x, size_t(rows) * w.ffn);
    else if (target == 3)
      rwkv7_tmix_lnx_rkvres_xg_launch(
          stream, 1, rows, C, w.heads, t.wkv_y, t.r, t.wkv_k, t.v, w.r_k,
          w.att_group_norm_weight, w.att_group_norm_bias, t.att_gate, x);
    else {
      const bf16 *mix = target == 0   ? w.mix_r
                        : target == 1 ? w.mix_k
                        : target == 2 ? w.mix_v
                                      : w.ffn_mix;
      const bf16 *shift = target == 4 ? t.nora_ffn_shift : t.nora_att_shift;
      if (!shift)
        throw std::invalid_argument("missing NoRA incoming shift");
      const bf16 *src_x = target == 4 ? t.ln2 : t.ln1;
      if ((C & 7) == 0 && aligned16_nora(src_x) && aligned16_nora(shift) &&
          aligned16_nora(mix) && aligned16_nora(x)) {
        const size_t n8 = (size_t(rows) * C) >> 3;
        replay_mix_v8<<<(n8 + 255) / 256, 256, 0, stream>>>(
            t.batch, t.time, C, rows, t.offsets, t.doc_start, src_x, shift, mix,
            x);
      } else {
        replay_mix<<<(size_t(rows) * C + 255) / 256, 256, 0, stream>>>(
            t.batch, t.time, C, rows, t.offsets, t.doc_start, src_x, shift, mix,
            x);
      }
    }
    x_in = x;
  }
  backward(stream, rows, a, x_in, t.miss_reduced[target], g, dx, t.nora_ds);
}
} // namespace rwkv_bf16_nora
