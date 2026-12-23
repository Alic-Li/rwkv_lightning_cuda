#pragma once

// Shared RAII hipBLASLt plan cache and Top-8 autotune engine for HIP BF16 & NoRA training.

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace rwkv_hip_lt {

struct Plan {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t la = nullptr;
  hipblasLtMatrixLayout_t lb = nullptr;
  hipblasLtMatrixLayout_t lc = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  bool valid = false;
  bool tuned = false;
  bool tune_skipped = false;
  bool use_rocblas = false;

  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  ~Plan() {
    if (lc) hipblasLtMatrixLayoutDestroy(lc);
    if (lb) hipblasLtMatrixLayoutDestroy(lb);
    if (la) hipblasLtMatrixLayoutDestroy(la);
    if (desc) hipblasLtMatmulDescDestroy(desc);
  }
};

// Avoid timing-dependent hipBLASLt kernel selection during BF16 training
// unless RWKV_HIP_AUTOTUNE=1 is set at process startup.
inline bool autotune_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_HIP_AUTOTUNE");
    return v && v[0] == '1' && v[1] == '\0';
  }();
  return enabled;
}

template <class CacheMap>
inline void evict_untuned_if_full(CacheMap& cache, std::size_t max_entries = 8192) {
  if (cache.size() < max_entries) return;
  for (auto it = cache.begin(); it != cache.end();) {
    if (!it->second.tuned) {
      it = cache.erase(it);
    } else {
      ++it;
    }
  }
}

inline bool init_plan_descs(
    Plan& plan,
    hipblasOperation_t op_a,
    hipblasOperation_t op_b,
    hipDataType a_type,
    std::uint64_t a_rows,
    std::uint64_t a_cols,
    std::int64_t lda,
    hipDataType b_type,
    std::uint64_t b_rows,
    std::uint64_t b_cols,
    std::int64_t ldb,
    hipDataType c_type,
    std::uint64_t c_rows,
    std::uint64_t c_cols,
    std::int64_t ldc) {
  return hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&plan.la, a_type, a_rows, a_cols, lda) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&plan.lb, b_type, b_rows, b_cols, ldb) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&plan.lc, c_type, c_rows, c_cols, ldc) == HIPBLAS_STATUS_SUCCESS;
}

template <class RunFn>
inline float benchmark_5x(hipStream_t stream, hipEvent_t e0, hipEvent_t e1, RunFn&& run_once) {
  if (run_once() != HIPBLAS_STATUS_SUCCESS) return 1e30f;
  if (run_once() != HIPBLAS_STATUS_SUCCESS) return 1e30f;
  if (hipStreamSynchronize(stream) != hipSuccess) return 1e30f;
  if (hipEventRecord(e0, stream) != hipSuccess) return 1e30f;
  for (int it = 0; it < 5; ++it) {
    if (run_once() != HIPBLAS_STATUS_SUCCESS) return 1e30f;
  }
  if (hipEventRecord(e1, stream) != hipSuccess) return 1e30f;
  if (hipEventSynchronize(e1) != hipSuccess) return 1e30f;
  float ms = 1e30f;
  return hipEventElapsedTime(&ms, e0, e1) == hipSuccess ? ms : 1e30f;
}

struct PrepareConfig {
  hipblasLtHandle_t lt = nullptr;
  hipStream_t stream = nullptr;
  rwkv_hip_gemm_cache::Key cache_key{};
  hipblasOperation_t op_a = HIPBLAS_OP_N;
  hipblasOperation_t op_b = HIPBLAS_OP_N;
  hipDataType a_type = HIP_R_16BF;
  std::uint64_t a_rows = 0, a_cols = 0;
  std::int64_t lda = 0;
  hipDataType b_type = HIP_R_16BF;
  std::uint64_t b_rows = 0, b_cols = 0;
  std::int64_t ldb = 0;
  hipDataType c_type = HIP_R_16BF;
  std::uint64_t c_rows = 0, c_cols = 0;
  std::int64_t ldc = 0;
  float alpha = 1.0f;
  float beta = 0.0f;
  const void* a_ptr = nullptr;
  const void* b_ptr = nullptr;
  void* c_ptr = nullptr;
  void* ws_ptr = nullptr;
  std::size_t ws_bytes = 0;
  bool fresh = false;
  bool want_tune = false;
  bool allow_rocblas = false;
  bool tune_with_scratch = false;
  std::size_t scratch_bytes = 0;
};

template <class RocblasFn>
inline void prepare_plan(Plan& plan, const PrepareConfig& cfg, RocblasFn&& run_rocblas) {
  bool desc_ok = !cfg.fresh;
  if (cfg.fresh) {
    desc_ok = init_plan_descs(
        plan, cfg.op_a, cfg.op_b,
        cfg.a_type, cfg.a_rows, cfg.a_cols, cfg.lda,
        cfg.b_type, cfg.b_rows, cfg.b_cols, cfg.ldb,
        cfg.c_type, cfg.c_rows, cfg.c_cols, cfg.ldc);
  }
  if (!desc_ok) return;

  hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
  const bool capturing =
      (hipStreamIsCapturing(cfg.stream, &cap_status) != hipSuccess ||
       cap_status != hipStreamCaptureStatusNone);
  if (capturing) (void)hipGetLastError();
  if (!cfg.fresh && capturing) return;
  const bool effective_want_tune = cfg.want_tune && !capturing;

  if (effective_want_tune) {
    bool cached_rb = false;
    if (rwkv_hip_gemm_cache::lookup_and_restore(
            cfg.lt, cfg.cache_key, plan.desc, &cfg.alpha, plan.la, plan.lb, &cfg.beta,
            plan.lc, cfg.ws_bytes, plan.algo, cached_rb) &&
        (cfg.allow_rocblas || !cached_rb)) {
      plan.use_rocblas = cfg.allow_rocblas ? cached_rb : false;
      plan.valid = true;
      plan.tuned = true;
      return;
    }
  }

  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulHeuristicResult_t res[16]{};
  int found = 0;
  const int req = effective_want_tune ? 8 : 1;
  if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
      hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
          &cfg.ws_bytes, sizeof(cfg.ws_bytes)) == HIPBLAS_STATUS_SUCCESS &&
      hipblasLtMatmulAlgoGetHeuristic(
          cfg.lt, plan.desc, plan.la, plan.lb, plan.lc, plan.lc,
          pref, req, res, &found) == HIPBLAS_STATUS_SUCCESS &&
      found > 0) {
    int valid_idx[16]{};
    int valid_found = 0;
    for (int cand = 0; cand < found && cand < 16; ++cand) {
      if (res[cand].state == HIPBLAS_STATUS_SUCCESS &&
          res[cand].workspaceSize <= cfg.ws_bytes &&
          (res[cand].workspaceSize == 0 || cfg.ws_ptr != nullptr)) {
        valid_idx[valid_found++] = cand;
      }
    }
    if (valid_found > 0) {
      int best = valid_idx[0];
      bool tuned_ok = true;
      bool ran_tune = false;
      bool pick_rocblas = false;
      float best_ms_saved = 0.0f;

      const bool should_bench =
          effective_want_tune &&
          (cfg.allow_rocblas ? (valid_found >= 1) : (valid_found > 1));
      if (should_bench) {
        rwkv_bf16_training::DeviceBuffer<std::uint8_t> temp_c;
        void* c_tune = nullptr;
        if (!cfg.tune_with_scratch) {
          c_tune = cfg.c_ptr;
        } else {
          std::size_t free_b = 0, total_b = 0;
          if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
              free_b > cfg.scratch_bytes + (256ULL << 20)) {
            const auto status = hipMalloc(&temp_c.p, cfg.scratch_bytes);
            if (status == hipErrorOutOfMemory) {
              (void)hipGetLastError();
            } else {
              rwkv_bf16_training::gpu_check(status, "hipBLASLt auto-tune scratch");
              temp_c.n = cfg.scratch_bytes;
              rwkv_bf16_training::gpu_check(
                  hipMemsetAsync(temp_c.p, 0, cfg.scratch_bytes, cfg.stream),
                  "zero hipBLASLt auto-tune scratch");
              c_tune = temp_c.p;
            }
          }
        }

        if (c_tune) {
          const float tune_beta = cfg.tune_with_scratch ? cfg.beta : 0.0f;
          float best_ms = 1e30f;
          int best_cand = -1;
          hipEvent_t e0 = nullptr, e1 = nullptr;
          if (hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
            if (cfg.allow_rocblas) {
              const float rb_ms = benchmark_5x(cfg.stream, e0, e1, [&]() {
                return run_rocblas(tune_beta, c_tune);
              });
              if (rb_ms < best_ms) {
                best_ms = rb_ms;
                pick_rocblas = true;
              }
            }
            for (int vi = 0; vi < valid_found; ++vi) {
              const int cand = valid_idx[vi];
              const float ms = benchmark_5x(cfg.stream, e0, e1, [&]() {
                return hipblasLtMatmul(
                    cfg.lt, plan.desc, &cfg.alpha, cfg.a_ptr, plan.la, cfg.b_ptr, plan.lb,
                    &tune_beta, c_tune, plan.lc, c_tune, plan.lc, &res[cand].algo,
                    cfg.ws_ptr, cfg.ws_bytes, cfg.stream);
              });
              if (ms < best_ms) {
                best_ms = ms;
                best_cand = cand;
                pick_rocblas = false;
              }
            }
          }
          if (e0) (void)hipEventDestroy(e0);
          if (e1) (void)hipEventDestroy(e1);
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
          tuned_ok = true;
          plan.tune_skipped = true;
        }
      } else if (effective_want_tune && valid_found == 1) {
        ran_tune = true;
      }

      if (tuned_ok) {
        plan.algo = res[best].algo;
        plan.use_rocblas = pick_rocblas;
        plan.valid = true;
        if (ran_tune) {
          plan.tuned = true;
          rwkv_hip_gemm_cache::insert(
              cfg.lt, cfg.cache_key, plan.algo, plan.use_rocblas, best_ms_saved);
        }
      }
    }
  }
  if (pref) hipblasLtMatmulPreferenceDestroy(pref);
}

}  // namespace rwkv_hip_lt
