#include "projection.cuh"
#include <assert.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <stdexcept>
#include "tensor_kernel_utils.hpp"

namespace {

using dtype = half;
using namespace rwkv7_tensor;

inline void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "%s failed with cublas status %d\n", what, static_cast<int>(status));
    abort();
  }
}

struct LtPlanKey {
  int M;
  int K;
  int N;
  std::size_t workspace_bytes;
  int algo_index;
  bool operator<(const LtPlanKey& o) const {
    if (M != o.M) return M < o.M;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (workspace_bytes != o.workspace_bytes) return workspace_bytes < o.workspace_bytes;
    return algo_index < o.algo_index;
  }
};

struct LtBestKey {
  int M;
  int K;
  int N;
  std::size_t workspace_bytes;
  bool trans_a;
  bool operator<(const LtBestKey& o) const {
    if (M != o.M) return M < o.M;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (workspace_bytes != o.workspace_bytes) return workspace_bytes < o.workspace_bytes;
    return trans_a < o.trans_a;
  }
};

struct LtPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::size_t required_workspace = 0;
  bool use_gemm_ex = false;
  bool use_custom_nn_mma = false;
  int custom_split_k = 1;
};

// BLAS stream selection is mutable state: one handle per host thread/device.
struct ThreadBlasHandles {
  cublasHandle_t blas = nullptr;
  cublasLtHandle_t lt = nullptr;
  cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~std::uintptr_t(0));
  std::map<LtPlanKey, LtPlan> lt_plans;
  std::map<LtBestKey, LtPlan> lt_best_plans;
  std::map<LtBestKey, bool> f16_relu2_mma_wins;
  ThreadBlasHandles() {
    check_cublas(cublasCreate(&blas), "cublasCreate");
    check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
  }
  static void destroy_plan(LtPlan& p) {
    if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
    if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
    if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
    if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
  }
  ~ThreadBlasHandles() {
    for (auto& kv : lt_plans) destroy_plan(kv.second);
    for (auto& kv : lt_best_plans) destroy_plan(kv.second);
    cublasLtDestroy(lt);
    cublasDestroy(blas);
  }
  ThreadBlasHandles(const ThreadBlasHandles&) = delete;
  ThreadBlasHandles& operator=(const ThreadBlasHandles&) = delete;
};

inline ThreadBlasHandles& thread_blas_handles() {
  int device;
  const auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  thread_local std::map<int, ThreadBlasHandles> handles;
  return handles.try_emplace(device).first->second;
}

inline cublasHandle_t blas_handle(cudaStream_t stream, const char* what) {
  ThreadBlasHandles& h = thread_blas_handles();
  if (h.last_stream != stream) {
    check_cublas(cublasSetStream(h.blas, stream), what);
    h.last_stream = stream;
  }
  return h.blas;
}

__device__ __forceinline__ half2 load_pair(const half* p) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0)
    return *reinterpret_cast<const half2*>(p);
  return __halves2half2(p[0], p[1]);
}

template <int Act>
__device__ __forceinline__ float apply_act(float x) {
  if constexpr (Act == 1) {
    return tanhf(x);
  } else {
    return 1.0f / (1.0f + expf(-x));
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 2) void linear_t_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
    dtype* __restrict__ y) {
  const int n = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M || n >= N) {
    return;
  }
  float acc = 0.0f;
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  const dtype* w_row = weight_t + static_cast<int64_t>(n) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const float2 xv = __half22float2(load_pair(x_row + (k2 << 1)));
    const float2 wv = __half22float2(load_pair(w_row + (k2 << 1)));
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
  }
  if ((K & 1) && threadIdx.x == 0) {
    acc = fmaf(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)),
               __half2float(*reinterpret_cast<const __half*>(w_row + K - 1)),
               acc);
  }
  acc = block_sum_t<Threads>(acc);
  if (threadIdx.x == 0) {
    *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(acc);
  }
}

// Mode: 0 = plain linear, 1 = tanh(x), 2 = sigmoid(x), 3 = fused vres epilogue.
template <int Threads, int OutTile, int Mode, bool ScalarX>
__global__ __launch_bounds__(Threads, 2) void linear_t_ntile_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
    const dtype* __restrict__ v,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  const int m = blockIdx.y;
  if (m >= M) {
    return;
  }
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  auto act_x = [](float val) -> float {
    if constexpr (Mode == 1 || Mode == 2) {
      return apply_act<Mode>(val);
    } else {
      return val;
    }
  };
  if constexpr (ScalarX) {
    for (int k = threadIdx.x; k < K; k += Threads) {
      const float xv = act_x(__half2float(*reinterpret_cast<const __half*>(x_row + k)));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + k)), acc[j]);
        }
      }
    }
  } else {
    const int K2 = K >> 1;
    for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
      const int k = k2 << 1;
      float2 xv = __half22float2(load_pair(x_row + k));
      xv.x = act_x(xv.x);
      xv.y = act_x(xv.y);
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          const float2 wv = __half22float2(load_pair(weight_t + static_cast<int64_t>(n) * K + k));
          acc[j] = fmaf(xv.x, wv.x, acc[j]);
          acc[j] = fmaf(xv.y, wv.y, acc[j]);
        }
      }
    }
    if ((K & 1) && threadIdx.x == 0) {
      const float xv = act_x(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + K - 1)), acc[j]);
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = warp_sum(acc[j]);
    if (lane == 0) {
      partial[warp][j] = acc[j];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      const int n = n0 + j;
      if (n < N) {
        const int64_t idx = static_cast<int64_t>(m) * N + n;
        if constexpr (Mode == 3) {
          const float vv = __half2float(*reinterpret_cast<const __half*>(v + idx));
          const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + idx));
          const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
          *reinterpret_cast<__half*>(y + idx) = __float2half_rn(vv + (vf - vv) * gate);
        } else {
          *reinterpret_cast<__half*>(y + idx) = __float2half_rn(sum);
        }
      }
    }
  }
}

template <int Threads, int RowTile, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_rows_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  const int m0 = blockIdx.y * RowTile;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      acc[r][j] = 0.0f;
    }
  }
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    float2 wv[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      wv[j] = (n < N)
          ? __half22float2(load_pair(weight_orig + static_cast<int64_t>(n) * K + k))
          : make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      const int m = m0 + r;
      if (m < M) {
        const float2 xv = __half22float2(load_pair(x + static_cast<int64_t>(m) * K + k));
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          acc[r][j] = fmaf(xv.x, wv[j].x, acc[r][j]);
          acc[r][j] = fmaf(xv.y, wv[j].y, acc[r][j]);
        }
      }
    }
  }
  if ((K & 1) && threadIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        const float wv = __half2float(*reinterpret_cast<const __half*>(weight_orig + static_cast<int64_t>(n) * K + K - 1));
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          const int m = m0 + r;
          if (m < M) {
            const float xv = __half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + K - 1));
            acc[r][j] = fmaf(xv, wv, acc[r][j]);
          }
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const float v = warp_sum(acc[r][j]);
      if (lane == 0) {
        partial[warp][r][j] = v;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      const int m = m0 + r;
      if (m < M) {
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          const int n = n0 + j;
          if (n < N) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < Threads / 32; ++w) {
              sum += partial[w][r][j];
            }
            *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ float fma_u4_h2(uint4 xv, uint4 wv, float acc) {
  const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
  const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
  const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
  acc = fmaf(x0.x, w0.x, acc);
  acc = fmaf(x0.y, w0.y, acc);
  acc = fmaf(x1.x, w1.x, acc);
  acc = fmaf(x1.y, w1.y, acc);
  acc = fmaf(x2.x, w2.x, acc);
  acc = fmaf(x2.y, w2.y, acc);
  acc = fmaf(x3.x, w3.x, acc);
  acc = fmaf(x3.y, w3.y, acc);
  return acc;
}

template <int Threads, int RowTile, int OutTile, bool Use4, bool FuseRelu2 = false>
__global__ __launch_bounds__(Threads, kExactMinBlocks<Threads>) void linear_orig_exact_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      acc[rt][j] = 0.0f;
    }
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    // Coalesced 16B (LDG.128) streaming loads eliminate the 50% sector waste of strided half2 loads.
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      uint4 xv[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        xv[rt] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(rt) * K + k));
      }
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = __ldcs(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fma_u4_h2(xv[rt], wv[j], acc[rt][j]);
        }
      }
    }
  } else if constexpr (Use4) {
    // Coalesced 8B (LDG.64) loads when K is a multiple of 4 but not 8.
    for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
      float2 x0[RowTile], x1[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + static_cast<int64_t>(rt) * K + k));
        x0[rt] = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        x1[rt] = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const uint2 wv = __ldcs(reinterpret_cast<const uint2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fmaf(x0[rt].x, w0.x, acc[rt][j]);
          acc[rt][j] = fmaf(x0[rt].y, w0.y, acc[rt][j]);
          acc[rt][j] = fmaf(x1[rt].x, w1.x, acc[rt][j]);
          acc[rt][j] = fmaf(x1[rt].y, w1.y, acc[rt][j]);
        }
      }
    }
  } else {
    for (int k2 = threadIdx.x; k2 < (K >> 1); k2 += Threads) {
      const int k = k2 << 1;
      float2 xv[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        xv[rt] = __half22float2(*reinterpret_cast<const __half2*>(x + static_cast<int64_t>(rt) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fmaf(xv[rt].x, wv.x, acc[rt][j]);
          acc[rt][j] = fmaf(xv[rt].y, wv.y, acc[rt][j]);
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const float v = warp_sum(acc[rt][j]);
      if (lane == 0) {
        partial[warp][rt][j] = v;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sums[RowTile][OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) {
          sum += partial[w][rt][j];
        }
        sums[rt][j] = sum;
      }
    }
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      dtype* y_row = y + static_cast<int64_t>(rt) * N + n0;
      if constexpr (OutTile == 2) {
        if constexpr (FuseRelu2) {
          const float r0 = fmaxf(sums[rt][0], 0.0f);
          const float r1 = fmaxf(sums[rt][1], 0.0f);
          *reinterpret_cast<__half2*>(y_row) = __floats2half2_rn(r0 * r0, r1 * r1);
        } else {
          *reinterpret_cast<__half2*>(y_row) = __floats2half2_rn(sums[rt][0], sums[rt][1]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          if constexpr (FuseRelu2) {
            const float rv = fmaxf(sums[rt][j], 0.0f);
            y_row[j] = __float2half_rn(rv * rv);
          } else {
            y_row[j] = __float2half_rn(sums[rt][j]);
          }
        }
      }
    }
  }
}

// Unified fallback low-rank input projection for Groups=3 (WAG) and Groups=4 (WAGV),
// covering both single-row (RowTile=1) and multi-row register-tiled paths.
template <int Groups, int Threads, int RowTile, bool PreAct = false>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_in_fallback_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    int Rmax,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
  const int r = blockIdx.x;
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  const int group = blockIdx.z;
  int R = Rw;
  const dtype* x = xw;
  const dtype* wt = w1_t;
  dtype* y = w1;
  if (group == 1) {
    R = Ra;
    x = xa;
    wt = a1_t;
    y = a1;
  } else if (group == 2) {
    R = Rg;
    x = xg;
    wt = g1_t;
    y = g1;
  } else if constexpr (Groups == 4) {
    if (group == 3) {
      R = Rv;
      x = xv;
      wt = v1_t;
      y = v1;
    }
  }
  if (m0 >= M || r >= R || r >= Rmax) {
    return;
  }
  float acc[RowTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) acc[rt] = 0.0f;
  const dtype* w_row = wt + static_cast<int64_t>(r) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 wv = __half22float2(load_pair(w_row + k));
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      if (m < M) {
        const float2 xv2 = __half22float2(load_pair(x + static_cast<int64_t>(m) * K + k));
        acc[rt] = fmaf(xv2.x, wv.x, acc[rt]);
        acc[rt] = fmaf(xv2.y, wv.y, acc[rt]);
      }
    }
  }
  if ((K & 1) && threadIdx.x == 0) {
    const float wv = __half2float(*reinterpret_cast<const __half*>(w_row + K - 1));
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      if (m < M) {
        acc[rt] = fmaf(__half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + K - 1)),
                       wv, acc[rt]);
      }
    }
  }
  if constexpr (RowTile == 1) {
    float sum = block_sum_t<Threads>(acc[0]);
    if (threadIdx.x == 0) {
      if constexpr (PreAct) {
        if (group == 0) sum = tanhf(sum);
        else if (group == 2) sum = 1.0f / (1.0f + expf(-sum));
      }
      *reinterpret_cast<__half*>(y + static_cast<int64_t>(m0) * R + r) = __float2half_rn(sum);
    }
  } else {
    __shared__ float partial[Threads / 32][RowTile];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const float s = warp_sum(acc[rt]);
      if (lane == 0) partial[warp][rt] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < RowTile) {
      const int m = m0 + lane;
      if (m < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) sum += partial[w][lane];
        if constexpr (PreAct) {
          if (group == 0) sum = tanhf(sum);
          else if (group == 2) sum = 1.0f / (1.0f + expf(-sum));
        }
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(sum);
      }
    }
  }
}

// Unified fallback low-rank output projection for Groups=3 (WAG) and Groups=4 (WAGV),
// covering both single-row (RowTile=1) and multi-row register-tiled paths.
template <int Groups, int Threads, int RowTile, int OutTile, int MinBlocks, bool PreAct = false>
__global__ __launch_bounds__(Threads, MinBlocks) void linear_wagv_rank_out_fallback_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    int Kv,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w,
    dtype* __restrict__ a,
    dtype* __restrict__ g,
    dtype* __restrict__ v_out) {
  const int n0 = blockIdx.x * OutTile;
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  const int group = blockIdx.z;
  int K = Kw;
  const dtype* x = w1;
  const dtype* wt = w2_t;
  dtype* y = w;
  if (group == 1) {
    K = Ka;
    x = a1;
    wt = a2_t;
    y = a;
  } else if (group == 2) {
    K = Kg;
    x = g1;
    wt = g2_t;
    y = g;
  } else if constexpr (Groups == 4) {
    if (group == 3) {
      K = Kv;
      x = v1;
      wt = v2_t;
      y = v_out;
    }
  }
  if (m0 >= M) return;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt)
#pragma unroll
    for (int j = 0; j < OutTile; ++j) acc[rt][j] = 0.0f;
  for (int k = threadIdx.x; k < K; k += Threads) {
    float xv[RowTile];
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      float val = 0.0f;
      if (m < M) {
        val = __half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + k));
        if constexpr (!PreAct) {
          if (group == 0) val = tanhf(val);
          else if (group == 2) val = 1.0f / (1.0f + expf(-val));
        }
      }
      xv[rt] = val;
    }
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < C) {
        const float wv = __half2float(*reinterpret_cast<const __half*>(wt + static_cast<int64_t>(n) * K + k));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) acc[rt][j] = fmaf(xv[rt], wv, acc[rt][j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const float s = warp_sum(acc[rt][j]);
      if (lane == 0) partial[warp][rt][j] = s;
    }
  }
  __syncthreads();
  const int total_out = RowTile * OutTile;
  for (int idx = threadIdx.x; idx < total_out; idx += Threads) {
    const int rt = idx / OutTile;
    const int j = idx - rt * OutTile;
    const int m = m0 + rt;
    const int n = n0 + j;
    if (m < M && n < C) {
      float sum = 0.0f;
#pragma unroll
      for (int u = 0; u < Threads / 32; ++u) sum += partial[u][rt][j];
      const int64_t out_idx = static_cast<int64_t>(m) * C + n;
      if constexpr (Groups == 4) {
        if (group == 3) {
          const float vv = __half2float(*reinterpret_cast<const __half*>(v + out_idx));
          const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + out_idx));
          const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
          *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(vv + (vf - vv) * gate);
          continue;
        }
      }
      *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(sum);
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void lr_cp_async_16_z(
    void* shared_ptr, const void* global_ptr, int src_bytes) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;"
      :: "r"(shared_address), "l"(global_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void lr_cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Wait>
__device__ __forceinline__ void lr_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(Wait) : "memory");
}

__device__ __forceinline__ void lr_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* shared_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(shared_address));
}

__device__ __forceinline__ void lr_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* shared_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(shared_address));
}

__device__ __forceinline__ void lr_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

template <int BK>
__device__ __forceinline__ __half* lr_smem_addr(__half* stage, int row, int chunk) {
  if constexpr (BK == 64) {
    return stage + row * 64 + (chunk ^ (row & 7)) * 8;
  } else {
    return stage + row * 32 + (chunk ^ ((row >> 1) & 3)) * 8;
  }
}
#endif

// Fused multi-group Tensor Core low-rank input projection:
//   Y_g[M, R_g] = X_g[M, K] @ W_g_t^T[R_g, K],  g in [0, Groups)
// Zero wasted CTAs: active N-tiles across all groups are packed contiguously into blockIdx.x.
// WARP_K > 1 splits K across warps within each CTA to saturate DRAM bandwidth when grid.x is small.
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_N, int WARP_K, int STAGES, int MIN_BLOCKS, bool PreAct = false>
__global__ __launch_bounds__(WARP_M * WARP_N * WARP_K * 32, MIN_BLOCKS)
void linear_wagv_rank_in_mma_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * WARP_K * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);  // always 2 -> 1 ldmatrix.x4 loads both B frags
  static_assert(N_SUBS == 2, "N_SUBS must be 2");
  constexpr int K_PARTS = BK / 16;
  constexpr int CHUNKS = BK / 8;

  const int nw = (Rw + BN - 1) / BN;
  const int na = (Ra + BN - 1) / BN;
  const int ng = (Rg + BN - 1) / BN;
  const int bid = static_cast<int>(blockIdx.x);

  int R = Rw;
  int tile_n = bid;
  int grp = 0;
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (bid < nw) {
    // group 0
  } else if (bid < nw + na) {
    grp = 1;
    tile_n = bid - nw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || bid < nw + na + ng) {
    grp = 2;
    tile_n = bid - nw - na;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
    grp = 3;
    tile_n = bid - nw - na - ng;
    R = Rv;
    x_ptr = xv;
    wt_ptr = v1_t;
    y_ptr = v1;
  }

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = tile_n * BN;
  if (block_m >= M || block_n >= R) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_k = (WARP_K == 1) ? 0 : (warp / (WARP_M * WARP_N));
  const int warp_mn = (WARP_K == 1) ? warp : (warp - warp_k * (WARP_M * WARP_N));
  const int warp_m = (WARP_N == 1) ? warp_mn : (warp_mn >> 1);
  const int warp_n = (WARP_N == 1) ? 0 : (warp_mn & 1);

  union Smem {
    struct {
      __align__(128) __half x[STAGES][WARP_K][BM * BK];
      __align__(128) __half w[STAGES][WARP_K][BN * BK];
    } pipes;
    __align__(128) float red[WARP_K][BM][BN];
  };
  __shared__ Smem smem;

  float acc[M_SUBS][2][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = K / BK;
  const int k_steps = (k_tiles + WARP_K - 1) / WARP_K;
  auto fetch_stage = [&](int stage, int step, bool pred) {
    if (pred) {
      constexpr int x_per_wk = BM * CHUNKS;
      constexpr int x_segs = WARP_K * x_per_wk;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / x_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * x_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool valid_tile = (WARP_K == 1) || (tile < k_tiles);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        const int safe_k_base = valid_tile ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.x[stage][wk], row, ch),
            x_ptr + static_cast<int64_t>(safe_r) * K + safe_k_base + ch * 8,
            (valid_tile && gr < M) ? 16 : 0);
      }
      constexpr int w_per_wk = BN * CHUNKS;
      constexpr int w_segs = WARP_K * w_per_wk;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / w_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * w_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool valid_tile = (WARP_K == 1) || (tile < k_tiles);
        const int gn = block_n + row;
        const int safe_n = (gn < R) ? gn : (R - 1);
        const int safe_k_base = valid_tile ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.w[stage][wk], row, ch),
            wt_ptr + static_cast<int64_t>(safe_n) * K + safe_k_base + ch * 8,
            (valid_tile && gn < R) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[4]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(smem.pipes.x[stage][warp_k], row, ch));
    }
    const int n_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(smem.pipes.w[stage][warp_k], n_row, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_steps);
  }

  if (k_steps > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][4];

    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int step = 0; step < k_steps; ++step) {
      const int stage = step % STAGES;
      const int write_stage = (step + STAGES - 1) % STAGES;
      const int next_step = step + STAGES - 1;

#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_step, next_step < k_steps);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][0], b_buf[cur][1]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (step + 1 < k_steps) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((step + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][2], b_buf[cur][3]);
        }
      }
    }
  }
  lr_cp_async_wait<0>();

  auto maybe_act = [&](float v) -> float {
    if constexpr (PreAct) {
      if (grp == 0) return tanhf(v);
      if (grp == 2) return 1.0f / (1.0f + expf(-v));
    }
    return v;
  };
  const int g = lane >> 2;
  const int r = lane & 3;
  if constexpr (WARP_K == 1) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
      const int row1 = row0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int col = block_n + (warp_n * 2 + ns) * 8 + 2 * r;
        if (col < R) {
          if (row0 < M) {
            *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row0) * R + col) =
                __floats2half2_rn(maybe_act(acc[m][ns][0]), maybe_act(acc[m][ns][1]));
          }
          if (row1 < M) {
            *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row1) * R + col) =
                __floats2half2_rn(maybe_act(acc[m][ns][2]), maybe_act(acc[m][ns][3]));
          }
        }
      }
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int lc = (warp_n * 2 + ns) * 8 + 2 * r;
        smem.red[warp_k][lr0][lc] = acc[m][ns][0];
        smem.red[warp_k][lr0][lc + 1] = acc[m][ns][1];
        smem.red[warp_k][lr1][lc] = acc[m][ns][2];
        smem.red[warp_k][lr1][lc + 1] = acc[m][ns][3];
      }
    }
    __syncthreads();
    constexpr int out_pairs = BM * (BN / 2);
    for (int idx = tid; idx < out_pairs; idx += THREADS) {
      const int rm = idx / (BN / 2);
      const int lc = (idx - rm * (BN / 2)) * 2;
      const int row = block_m + rm;
      const int col = block_n + lc;
      if (row < M && col < R) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int wk = 0; wk < WARP_K; ++wk) {
          s0 += smem.red[wk][rm][lc];
          s1 += smem.red[wk][rm][lc + 1];
        }
        *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row) * R + col) =
            __floats2half2_rn(maybe_act(s0), maybe_act(s1));
      }
    }
  }
#else
  (void)M; (void)K; (void)Rw; (void)Ra; (void)Rg; (void)Rv;
  (void)xw; (void)xa; (void)xg; (void)xv;
  (void)w1_t; (void)a1_t; (void)g1_t; (void)v1_t;
  (void)w1; (void)a1; (void)g1; (void)v1;
#endif
}

// Fused multi-group Tensor Core low-rank output projection:
//   group 0: w12   = tanh(w1) @ w2_t^T (or w1 @ w2_t^T when PreAct=true)
//   group 1: a12   = a1       @ a2_t^T
//   group 2: g     = sigmoid(g1) @ g2_t^T (or g1 @ g2_t^T when PreAct=true)
//   group 3: v_out = lerp(v_base, v_first, sigmoid(v0 + v1 @ v2_t^T))
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_N, int STAGES, int MIN_BLOCKS, bool PreAct = false>
__global__ __launch_bounds__(WARP_M * WARP_N * 32, MIN_BLOCKS)
void linear_wagv_rank_out_mma_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    int Kv,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v_base,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w_out,
    dtype* __restrict__ a_out,
    dtype* __restrict__ g_out,
    dtype* __restrict__ v_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);
  static_assert((N_SUBS == 2 || N_SUBS == 4) && (BK == 32 || BK == 64),
                "expected 16 or 32 cols/warp (N_SUBS in {2,4}), BK in {32,64}");
  constexpr int K_PARTS = BK / 16;  // 2 or 4
  constexpr int CHUNKS = BK / 8;    // 4 or 8

  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int group = static_cast<int>(blockIdx.z);
  if (block_m >= M || block_n >= C) return;

  int K = Kw;
  const dtype* x_ptr = w1;
  const dtype* wt_ptr = w2_t;
  dtype* y_ptr = w_out;
  if (group == 1) {
    K = Ka;
    x_ptr = a1;
    wt_ptr = a2_t;
    y_ptr = a_out;
  } else if (group == 2) {
    K = Kg;
    x_ptr = g1;
    wt_ptr = g2_t;
    y_ptr = g_out;
  } else if (Groups == 4 && group == 3) {
    K = Kv;
    x_ptr = v1;
    wt_ptr = v2_t;
    y_ptr = v_out;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (WARP_M == 1) ? 0 : (warp / WARP_N);
  const int warp_n = (WARP_M == 1) ? warp : (warp % WARP_N);

  constexpr int kOutStride = BN + 8;
  union Smem {
    struct {
      __align__(128) __half x[STAGES][BM * BK];
      __align__(128) __half w[STAGES][BN * BK];
    } pipes;
    __align__(128) float out_f32[BM][kOutStride];
    __align__(128) __half out_h16[BM][kOutStride];
  };
  __shared__ Smem smem;
  auto& x_shared = smem.pipes.x;
  auto& w_shared = smem.pipes.w;

  float acc[M_SUBS][N_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_SUBS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = (K + BK - 1) / BK;
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = tile * BK;
      // Load W_t[block_n..block_n+BN-1, k_base..k_base+BK-1] via cp.async.16 (zero-pad K tail)
      constexpr int w_segs = BN * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        const int gk = k_base + ch * 8;
        const bool vk = gk < K;
        const int safe_k = vk ? gk : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wt_ptr + static_cast<int64_t>(block_n + row) * K + safe_k,
            vk ? 16 : 0);
      }
      // Load X[block_m..block_m+BM-1, k_base..k_base+BK-1]
      constexpr int x_segs = BM * CHUNKS;
      if (!PreAct && (group == 0 || group == 2)) {
#pragma unroll
        for (int idx = tid; idx < x_segs; idx += THREADS) {
          const int row = idx / CHUNKS;
          const int ch = idx & (CHUNKS - 1);
          const int gr = block_m + row;
          const int gk = k_base + ch * 8;
          uint4 out_v = make_uint4(0, 0, 0, 0);
          if (gr < M && gk < K) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x_ptr + static_cast<int64_t>(gr) * K + gk);
            const __half2* in_h2 = reinterpret_cast<const __half2*>(&raw);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float2 f = __half22float2(in_h2[p]);
              if (group == 0) {
                dst_h2[p] = __floats2half2_rn(tanhf(f.x), tanhf(f.y));
              } else {
                dst_h2[p] = __floats2half2_rn(1.0f / (1.0f + expf(-f.x)),
                                              1.0f / (1.0f + expf(-f.y)));
              }
            }
          }
          *reinterpret_cast<uint4*>(lr_smem_addr<BK>(x_shared[stage], row, ch)) = out_v;
        }
      } else {
#pragma unroll
        for (int idx = tid; idx < x_segs; idx += THREADS) {
          const int row = idx / CHUNKS;
          const int ch = idx & (CHUNKS - 1);
          const int gr = block_m + row;
          const int gk = k_base + ch * 8;
          const bool vk = gk < K;
          const int safe_r = (gr < M) ? gr : (M - 1);
          const int safe_k = vk ? gk : 0;
          lr_cp_async_16_z(
              lr_smem_addr<BK>(x_shared[stage], row, ch),
              x_ptr + static_cast<int64_t>(safe_r) * K + safe_k,
              (gr < M && vk) ? 16 : 0);
        }
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[N_SUBS * 2]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(x_shared[stage], row, ch));
    }
    const int n_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
#pragma unroll
    for (int ns = 0; ns < N_SUBS / 2; ++ns) {
      lr_ldmatrix_x4(b[ns * 4 + 0], b[ns * 4 + 1], b[ns * 4 + 2], b[ns * 4 + 3],
                     lr_smem_addr<BK>(w_shared[stage], (warp_n * (N_SUBS / 2) + ns) * 16 + n_off, k_ch));
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }

  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][N_SUBS * 2];

    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;

#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_tile, next_tile < k_tiles);
        }
#pragma unroll
        for (int ns = 0; ns < N_SUBS / 2; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int ns = N_SUBS / 2; ns < N_SUBS; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
      }
    }
  }
  lr_cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int r = lane & 3;
  if (Groups == 4 && group == 3) {
    // Stage FP32 accumulators through dead pipes SMEM (0-BC stride BN+8) so v0/v_base/v_first
    // loads and v_out stores are all 100% coalesced 128B/warp (32.0/32 B sector efficiency).
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * r;
        *reinterpret_cast<float2*>(&smem.out_f32[lr0][lc]) = make_float2(acc[m][ns][0], acc[m][ns][1]);
        *reinterpret_cast<float2*>(&smem.out_f32[lr1][lc]) = make_float2(acc[m][ns][2], acc[m][ns][3]);
      }
    }
    __syncthreads();
    constexpr int kOutPairs = BM * (BN / 2);
    for (int idx = tid; idx < kOutPairs; idx += THREADS) {
      const int lr = idx / (BN / 2);
      const int lc = (idx - lr * (BN / 2)) << 1;
      const int gr = block_m + lr;
      const int col = block_n + lc;
      if (gr < M && col < C) {
        const int64_t off = static_cast<int64_t>(gr) * C + col;
        const float2 av = *reinterpret_cast<const float2*>(&smem.out_f32[lr][lc]);
        const float2 v0v = __half22float2(__ldg(reinterpret_cast<const __half2*>(v0 + col)));
        const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off));
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off));
        const float g0 = 1.0f / (1.0f + expf(-(v0v.x + av.x)));
        const float g1 = 1.0f / (1.0f + expf(-(v0v.y + av.y)));
        *reinterpret_cast<__half2*>(y_ptr + off) =
            __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
      }
    }
  } else {
    // Stage FP16 outputs through dead pipes SMEM (0-BC stride BN+8) for coalesced global stores.
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * r;
        *reinterpret_cast<__half2*>(&smem.out_h16[lr0][lc]) =
            __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
        *reinterpret_cast<__half2*>(&smem.out_h16[lr1][lc]) =
            __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
      }
    }
    __syncthreads();
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(y_ptr) | (static_cast<std::uintptr_t>(C) * sizeof(__half))) & 15u) == 0;
    if (aligned16) {
      constexpr int kOutVec4 = BM * (BN / 8);
      for (int idx = tid; idx < kOutVec4; idx += THREADS) {
        const int lr = idx / (BN / 8);
        const int lc = (idx - lr * (BN / 8)) << 3;
        const int gr = block_m + lr;
        const int col = block_n + lc;
        if (gr < M && col < C) {
          *reinterpret_cast<uint4*>(y_ptr + static_cast<int64_t>(gr) * C + col) =
              *reinterpret_cast<const uint4*>(&smem.out_h16[lr][lc]);
        }
      }
    } else {
      constexpr int kOutPairs = BM * (BN / 2);
      for (int idx = tid; idx < kOutPairs; idx += THREADS) {
        const int lr = idx / (BN / 2);
        const int lc = (idx - lr * (BN / 2)) << 1;
        const int gr = block_m + lr;
        const int col = block_n + lc;
        if (gr < M && col < C) {
          *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(gr) * C + col) =
              *reinterpret_cast<const __half2*>(&smem.out_h16[lr][lc]);
        }
      }
    }
  }
#else
  (void)M; (void)C; (void)Kw; (void)Ka; (void)Kg; (void)Kv;
  (void)w1; (void)a1; (void)g1; (void)v1;
  (void)w2_t; (void)a2_t; (void)g2_t; (void)v2_t;
  (void)v_base; (void)v_first; (void)v0;
  (void)w_out; (void)a_out; (void)g_out; (void)v_out;
#endif
}

// Vectorized 16B uint4 compact Warp-GEMV for small-batch (M = 1..8) low-rank input
// projection: zero wasted CTAs (active channels packed contiguously across groups),
// zero shared memory, zero __syncthreads(), 100% coalesced 512B/warp loads.
template <int Groups, int Rows, bool PreAct = false>
__global__ __launch_bounds__(128, 6) void linear_wagv_rank_in_vec_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = static_cast<int>(blockIdx.x) * 4 + warp;
  const int total_r = Rw + Ra + Rg + (Groups == 4 ? Rv : 0);
  if (gw >= total_r) return;

  int r = gw;
  int R = Rw;
  int grp = 0;
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (gw < Rw) {
    // group 0
  } else if (gw < Rw + Ra) {
    grp = 1;
    r = gw - Rw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || gw < Rw + Ra + Rg) {
    grp = 2;
    r = gw - Rw - Ra;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
    grp = 3;
    r = gw - Rw - Ra - Rg;
    R = Rv;
    x_ptr = xv;
    wt_ptr = v1_t;
    y_ptr = v1;
  }

  float acc[Rows];
#pragma unroll
  for (int m = 0; m < Rows; ++m) acc[m] = 0.0f;

  const int K8 = K >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(r) * K);
  for (int k8 = lane; k8 < K8; k8 += 32) {
    const uint4 wv = __ldcs(w_u4 + k8);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    float2 wf[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) wf[p] = __half22float2(wh[p]);
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
      if (Rows == 1 || m < M) {
        const uint4 xv4 = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(xh[p]);
          acc[m] = fmaf(xf.x, wf[p].x, acc[m]);
          acc[m] = fmaf(xf.y, wf[p].y, acc[m]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    if (Rows == 1 || m < M) {
      float s = warp_sum(acc[m]);
      if (lane == 0) {
        if constexpr (PreAct) {
          if (grp == 0) s = tanhf(s);
          else if (grp == 2) s = 1.0f / (1.0f + expf(-s));
        }
        *reinterpret_cast<__half*>(y_ptr + static_cast<int64_t>(m) * R + r) = __float2half_rn(s);
      }
    }
  }
}

// 2-warp-per-row K-split vectorized low-rank input GEMV for M == 1:
// doubles CTA count (total_r/2 vs total_r/4) to raise SM occupancy on small total_r,
// and coalesces 2-element stores per CTA without extra kernel launches or workspace.
template <int Groups, bool PreAct = false>
__global__ __launch_bounds__(128, 8) void linear_wagv_rank_in_vec_k2_m1_kernel(
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_cta = warp >> 1;  // 0 or 1
  const int k_warp = warp & 1;       // 0 or 1
  const int gw = static_cast<int>(blockIdx.x) * 2 + row_in_cta;
  const int total_r = Rw + Ra + Rg + (Groups == 4 ? Rv : 0);

  __shared__ float partial[2][2];
  int r = 0;
  int grp = 0;
  dtype* y_ptr = w1;
  float acc = 0.0f;
  const bool valid = gw < total_r;
  if (valid) {
    const dtype* x_ptr = xw;
    const dtype* wt_ptr = w1_t;
    r = gw;
    if (gw < Rw) {
      // group 0
    } else if (gw < Rw + Ra) {
      grp = 1;
      r = gw - Rw;
      x_ptr = xa;
      wt_ptr = a1_t;
      y_ptr = a1;
    } else if (Groups == 3 || gw < Rw + Ra + Rg) {
      grp = 2;
      r = gw - Rw - Ra;
      x_ptr = xg;
      wt_ptr = g1_t;
      y_ptr = g1;
    } else {
      grp = 3;
      r = gw - Rw - Ra - Rg;
      x_ptr = xv;
      wt_ptr = v1_t;
      y_ptr = v1;
    }
    const int K8 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(r) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
    for (int k8 = k_warp * 32 + lane; k8 < K8; k8 += 64) {
      const uint4 wv = __ldcs(w_u4 + k8);
      const uint4 xv4 = __ldg(x_u4 + k8);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv4);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 wf = __half22float2(wh[p]);
        const float2 xf = __half22float2(xh[p]);
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
      }
    }
    const float s = warp_sum(acc);
    if (lane == 0) partial[row_in_cta][k_warp] = s;
  }
  __syncthreads();
  if (valid && k_warp == 0 && lane == 0) {
    float s = partial[row_in_cta][0] + partial[row_in_cta][1];
    if constexpr (PreAct) {
      if (grp == 0) s = tanhf(s);
      else if (grp == 2) s = 1.0f / (1.0f + expf(-s));
    }
    *reinterpret_cast<__half*>(y_ptr + r) = __float2half_rn(s);
  }
}

// Vectorized 16B uint4 8-lane sub-warp GEMV for small-batch (M = 1..8) low-rank output
// projection with fused tanh (group 0), sigmoid (group 2), and vres_gate (group 3).
// Cooperatively stages activated FP32 x into SMEM once per CTA (16x fewer tanh/sigmoid
// SFU ops and L1 loads across the 16 sub-warps) and converts weights once across Rows.
template <int Groups, int Rows, bool PreAct = false>
__global__ __launch_bounds__(128, 6) void linear_wagv_rank_out_vec_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    int Kv,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v_base,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w_out,
    dtype* __restrict__ a_out,
    dtype* __restrict__ g_out,
    dtype* __restrict__ v_out) {
  const int sub = threadIdx.x >> 3;  // 0..15
  const int sl = threadIdx.x & 7;    // 0..7
  const int n0 = static_cast<int>(blockIdx.x) * 32 + sub * 2;
  const int group = static_cast<int>(blockIdx.z);
  const bool active = (n0 + 1 < C);

  int K = Kw;
  const dtype* x_ptr = w1;
  const dtype* wt_ptr = w2_t;
  dtype* y_ptr = w_out;
  if (group == 1) {
    K = Ka;
    x_ptr = a1;
    wt_ptr = a2_t;
    y_ptr = a_out;
  } else if (group == 2) {
    K = Kg;
    x_ptr = g1;
    wt_ptr = g2_t;
    y_ptr = g_out;
  } else if (Groups == 4 && group == 3) {
    K = Kv;
    x_ptr = v1;
    wt_ptr = v2_t;
    y_ptr = v_out;
  }

  float acc0[Rows];
  float acc1[Rows];
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  if constexpr (Rows <= 2) {
    // M = 1..2: zero-SMEM, zero-barrier direct streaming so DRAM weight loads start immediately.
    if (!active) return;
    const int K8 = K >> 3;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0) * K);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0 + 1) * K);
    for (int k8 = sl; k8 < K8; k8 += 8) {
      const uint4 wv0 = __ldcs(w0_u4 + k8);
      const uint4 wv1 = __ldcs(w1_u4 + k8);
      const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
      const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
      float2 w0f[4], w1f[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        w0f[p] = __half22float2(wh0[p]);
        w1f[p] = __half22float2(wh1[p]);
      }
#pragma unroll
      for (int m = 0; m < Rows; ++m) {
        if (Rows == 1 || m < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(xh[p]);
            if constexpr (!PreAct) {
              if (group == 0) {
                xf.x = tanhf(xf.x);
                xf.y = tanhf(xf.y);
              } else if (group == 2) {
                xf.x = 1.0f / (1.0f + expf(-xf.x));
                xf.y = 1.0f / (1.0f + expf(-xf.y));
              }
            }
            acc0[m] = fmaf(xf.x, w0f[p].x, acc0[m]);
            acc0[m] = fmaf(xf.y, w0f[p].y, acc0[m]);
            acc1[m] = fmaf(xf.x, w1f[p].x, acc1[m]);
            acc1[m] = fmaf(xf.y, w1f[p].y, acc1[m]);
          }
        }
      }
    }
  } else {
    constexpr int kChunk = (Rows <= 4) ? 512 : 256;
    __shared__ __align__(16) float xs[Rows][kChunk];

    for (int k0 = 0; k0 < K; k0 += kChunk) {
      const int k_len = min(kChunk, K - k0);
      const int half_pairs = k_len >> 1;
      const int total_pairs = Rows * half_pairs;
      for (int idx = threadIdx.x; idx < total_pairs; idx += 128) {
        const int m = idx / half_pairs;
        if (m < M) {
          const int kp = (idx - m * half_pairs) << 1;
          float2 xf = __half22float2(__ldg(
              reinterpret_cast<const __half2*>(x_ptr + static_cast<int64_t>(m) * K + k0 + kp)));
          if constexpr (!PreAct) {
            if (group == 0) {
              xf.x = tanhf(xf.x);
              xf.y = tanhf(xf.y);
            } else if (group == 2) {
              xf.x = 1.0f / (1.0f + expf(-xf.x));
              xf.y = 1.0f / (1.0f + expf(-xf.y));
            }
          }
          *reinterpret_cast<float2*>(&xs[m][kp]) = xf;
        }
      }
      __syncthreads();

      if (active) {
        const int k8_end = k_len >> 3;
        const uint4* w0_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0) * K + k0);
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0 + 1) * K + k0);
        for (int k8 = sl; k8 < k8_end; k8 += 8) {
          const uint4 wv0 = __ldcs(w0_u4 + k8);
          const uint4 wv1 = __ldcs(w1_u4 + k8);
          const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
          const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
          float2 w0f[4], w1f[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            w0f[p] = __half22float2(wh0[p]);
            w1f[p] = __half22float2(wh1[p]);
          }
#pragma unroll
          for (int m = 0; m < Rows; ++m) {
            if (m < M) {
              const float4 xlo = *reinterpret_cast<const float4*>(&xs[m][k8 * 8]);
              const float4 xhi = *reinterpret_cast<const float4*>(&xs[m][k8 * 8 + 4]);
              acc0[m] = fmaf(xlo.x, w0f[0].x, acc0[m]);
              acc0[m] = fmaf(xlo.y, w0f[0].y, acc0[m]);
              acc0[m] = fmaf(xlo.z, w0f[1].x, acc0[m]);
              acc0[m] = fmaf(xlo.w, w0f[1].y, acc0[m]);
              acc0[m] = fmaf(xhi.x, w0f[2].x, acc0[m]);
              acc0[m] = fmaf(xhi.y, w0f[2].y, acc0[m]);
              acc0[m] = fmaf(xhi.z, w0f[3].x, acc0[m]);
              acc0[m] = fmaf(xhi.w, w0f[3].y, acc0[m]);
              acc1[m] = fmaf(xlo.x, w1f[0].x, acc1[m]);
              acc1[m] = fmaf(xlo.y, w1f[0].y, acc1[m]);
              acc1[m] = fmaf(xlo.z, w1f[1].x, acc1[m]);
              acc1[m] = fmaf(xlo.w, w1f[1].y, acc1[m]);
              acc1[m] = fmaf(xhi.x, w1f[2].x, acc1[m]);
              acc1[m] = fmaf(xhi.y, w1f[2].y, acc1[m]);
              acc1[m] = fmaf(xhi.z, w1f[3].x, acc1[m]);
              acc1[m] = fmaf(xhi.w, w1f[3].y, acc1[m]);
            }
          }
        }
      }
      if (k0 + kChunk < K) __syncthreads();
    }
    if (!active) return;
  }

  float2 v0v = make_float2(0.0f, 0.0f);
  if (Groups == 4 && group == 3 && sl == 0) {
    v0v = __half22float2(__ldg(reinterpret_cast<const __half2*>(v0 + n0)));
  }
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    if (Rows == 1 || m < M) {
      float s0 = acc0[m];
      float s1 = acc1[m];
      s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
      if (sl == 0) {
        const int64_t off = static_cast<int64_t>(m) * C + n0;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off));
          const float g0 = 1.0f / (1.0f + expf(-(v0v.x + s0)));
          const float g1 = 1.0f / (1.0f + expf(-(v0v.y + s1)));
          *reinterpret_cast<__half2*>(y_ptr + off) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off) = __floats2half2_rn(s0, s1);
        }
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
constexpr int kWarpU4MinBlocks = 4;
#else
constexpr int kWarpU4MinBlocks = 8;
#endif

// Warp-per-output-row 16B vectorized GEMV for 1-way (att_output / ffn_key / head) and
// 3-way fused (att_receptance/key/value) projections at M = 1..4, with 2x K-unrolling
// for RowTile=1, optional fused ReLU^2, and 32B SMEM staging for coalesced uint2 stores.
template <int Groups, int RowTile, bool FuseRelu2 = false>
__global__ __launch_bounds__(128, kWarpU4MinBlocks) void linear_orig_warp_u4_nway_kernel(
    int M, int K, int N,
    const dtype* __restrict__ x0, const dtype* __restrict__ x1, const dtype* __restrict__ x2,
    const dtype* __restrict__ w0, const dtype* __restrict__ w1, const dtype* __restrict__ w2,
    dtype* __restrict__ y0, dtype* __restrict__ y1, dtype* __restrict__ y2) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = static_cast<int>(blockIdx.x) * 4;
  const int n = n0 + warp;
  const int g = (Groups == 1) ? 0 : static_cast<int>(blockIdx.y);
  const dtype* x_ptr = (g == 0) ? x0 : ((g == 1) ? x1 : x2);
  const dtype* w_ptr = (g == 0) ? w0 : ((g == 1) ? w1 : w2);

  float acc[RowTile];
#pragma unroll
  for (int r = 0; r < RowTile; ++r) acc[r] = 0.0f;

  if (n < N) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_ptr + static_cast<int64_t>(n) * K);
    const int K8 = K >> 3;
    if constexpr (RowTile == 1) {
      const uint4* x_u4 = reinterpret_cast<const uint4*>(x_ptr);
      int k8 = lane;
      for (; k8 + 32 < K8; k8 += 64) {
        const uint4 wv0 = __ldcs(w_u4 + k8);
        const uint4 wv1 = __ldcs(w_u4 + k8 + 32);
        const uint4 xv0 = __ldg(x_u4 + k8);
        const uint4 xv1 = __ldg(x_u4 + k8 + 32);
        acc[0] = fma_u4_h2(xv0, wv0, acc[0]);
        acc[0] = fma_u4_h2(xv1, wv1, acc[0]);
      }
      if (k8 < K8) {
        acc[0] = fma_u4_h2(__ldg(x_u4 + k8), __ldcs(w_u4 + k8), acc[0]);
      }
    } else {
      for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 wv = __ldcs(w_u4 + k8);
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          if (r < M) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(r) * K) + k8);
            acc[r] = fma_u4_h2(xv, wv, acc[r]);
          }
        }
      }
    }
  }
  __shared__ __align__(8) __half out_s[RowTile][4];
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
    if (RowTile == 1 || r < M) {
      float s = warp_sum(acc[r]);
      if (lane == 0) {
        if constexpr (FuseRelu2) {
          s = fmaxf(s, 0.0f);
          s = s * s;
        }
        out_s[r][warp] = __float2half_rn(s);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    dtype* y_ptr = (g == 0) ? y0 : ((g == 1) ? y1 : y2);
    const bool full4 = (n0 + 4 <= N);
    const bool aligned8 =
        full4 && (((reinterpret_cast<std::uintptr_t>(y_ptr) |
                    (static_cast<std::uintptr_t>(N) * sizeof(__half))) & 7u) == 0);
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      if (RowTile == 1 || r < M) {
        dtype* dst = y_ptr + static_cast<int64_t>(r) * N + n0;
        if (aligned8) {
          *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out_s[r]);
        } else {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (n0 + w < N) dst[w] = out_s[r][w];
          }
        }
      }
    }
  }
}

// 1-way Tensor Core MMA with intra-CTA WARP_K split for AttC2C (att_output) at M = 4..64.
// Single kernel, zero workspace, high SM occupancy on narrow N (BN=16 -> N/16 CTAs x 4 warps).
template <int BM, int BN, int BK, int WARP_M, int WARP_N, int WARP_K, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(WARP_M * WARP_N * WARP_K * 32, MIN_BLOCKS)
void linear_orig_1way_wk_mma_kernel(
    int M, int K, int N,
    const dtype* __restrict__ xp,
    const dtype* __restrict__ wp,
    dtype* __restrict__ yp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * WARP_K * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);
  static_assert(N_SUBS == 2 && BK == 64, "1-way WK MMA requires N_SUBS=2, BK=64");
  constexpr int K_PARTS = BK / 16;
  constexpr int CHUNKS = BK / 8;

  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  if (block_m >= M || block_n >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_k = (WARP_K == 1) ? 0 : (warp / (WARP_M * WARP_N));
  const int warp_mn = (WARP_K == 1) ? warp : (warp - warp_k * (WARP_M * WARP_N));
  const int warp_m = (WARP_N == 1) ? warp_mn : (warp_mn / WARP_N);
  const int warp_n = (WARP_N == 1) ? 0 : (warp_mn % WARP_N);

  union Smem {
    struct {
      __align__(128) __half x[STAGES][WARP_K][BM * BK];
      __align__(128) __half w[STAGES][WARP_K][BN * BK];
    } pipes;
    __align__(128) float red[WARP_K][BM][BN];
  };
  __shared__ Smem smem;

  float acc[M_SUBS][2][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

  const int k_tiles = K / BK;
  const int k_steps = (k_tiles + WARP_K - 1) / WARP_K;

  auto fetch_stage = [&](int stage, int step, bool pred) {
    if (pred) {
      constexpr int x_per_wk = BM * CHUNKS;
      constexpr int x_segs = WARP_K * x_per_wk;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / x_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * x_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool vt = (WARP_K == 1) || (tile < k_tiles);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        const int kb = vt ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.x[stage][wk], row, ch),
            xp + static_cast<int64_t>(safe_r) * K + kb + ch * 8,
            (vt && gr < M) ? 16 : 0);
      }
      constexpr int w_per_wk = BN * CHUNKS;
      constexpr int w_segs = WARP_K * w_per_wk;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / w_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * w_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool vt = (WARP_K == 1) || (tile < k_tiles);
        const int gn = block_n + row;
        const int safe_n = (gn < N) ? gn : (N - 1);
        const int kb = vt ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.w[stage][wk], row, ch),
            wp + static_cast<int64_t>(safe_n) * K + kb + ch * 8,
            (vt && gn < N) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[4]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(smem.pipes.x[stage][warp_k], row, ch));
    }
    const int n_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(smem.pipes.w[stage][warp_k], n_row, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_steps);
  }
  if (k_steps > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][4];
    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);
    for (int step = 0; step < k_steps; ++step) {
      const int stage = step % STAGES;
      const int write_stage = (step + STAGES - 1) % STAGES;
      const int next_step = step + STAGES - 1;
#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_step, next_step < k_steps);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][0], b_buf[cur][1]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (step + 1 < k_steps) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((step + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][2], b_buf[cur][3]);
        }
      }
    }
  }
  lr_cp_async_wait<0>();

  const int gl = lane >> 2;
  const int rl = lane & 3;
  __syncthreads();
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
    const int lr1 = lr0 + 8;
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int lc = (warp_n * 2 + ns) * 8 + 2 * rl;
      // 1-bit XOR swizzle + float2 store eliminates 4-way SMEM bank conflicts on BN=16.
      const int lc0 = lc ^ ((lr0 & 2) << 2);
      const int lc1 = lc ^ ((lr1 & 2) << 2);
      *reinterpret_cast<float2*>(&smem.red[warp_k][lr0][lc0]) =
          make_float2(acc[m][ns][0], acc[m][ns][1]);
      *reinterpret_cast<float2*>(&smem.red[warp_k][lr1][lc1]) =
          make_float2(acc[m][ns][2], acc[m][ns][3]);
    }
  }
  __syncthreads();
  constexpr int out_pairs = BM * (BN / 2);
  for (int idx = tid; idx < out_pairs; idx += THREADS) {
    const int rm = idx / (BN / 2);
    const int lc = (idx - rm * (BN / 2)) * 2;
    const int lc_swz = lc ^ ((rm & 2) << 2);
    const int row = block_m + rm;
    const int col = block_n + lc;
    if (row < M && col < N) {
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int wk = 0; wk < WARP_K; ++wk) {
        const float2 v = *reinterpret_cast<const float2*>(&smem.red[wk][rm][lc_swz]);
        s0 += v.x;
        s1 += v.y;
      }
      *reinterpret_cast<__half2*>(yp + static_cast<int64_t>(row) * N + col) =
          __floats2half2_rn(s0, s1);
    }
  }
#else
  (void)M; (void)K; (void)N; (void)xp; (void)wp; (void)yp;
#endif
}

// Fused 1-way / 3-way Tensor Core MMA (M = 3..128+, optional fused ReLU^2 epilogue):
//   Y_g[M, N] = act(X_g[M, K] @ W_g[N, K]^T)
template <int BM, int BN, int BK, int WARP_M, int WARP_N, int STAGES, int MIN_BLOCKS,
          bool FuseRelu2 = false, bool SingleWay = false>
__global__ __launch_bounds__(WARP_M * WARP_N * 32, MIN_BLOCKS)
void linear_orig_3way_mma_kernel(
    int M, int K, int N,
    const dtype* __restrict__ x0, const dtype* __restrict__ x1, const dtype* __restrict__ x2,
    const dtype* __restrict__ w0, const dtype* __restrict__ w1, const dtype* __restrict__ w2,
    dtype* __restrict__ y0, dtype* __restrict__ y1, dtype* __restrict__ y2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);
  static_assert((N_SUBS == 2 || N_SUBS == 4) && BK == 64, "3-way MMA requires N_SUBS in {2,4}, BK=64");
  constexpr int K_PARTS = BK / 16;
  constexpr int CHUNKS = BK / 8;

  const dtype* xp = SingleWay ? x0 : ((static_cast<int>(blockIdx.z) == 0) ? x0 : ((static_cast<int>(blockIdx.z) == 1) ? x1 : x2));
  const dtype* wp = SingleWay ? w0 : ((static_cast<int>(blockIdx.z) == 0) ? w0 : ((static_cast<int>(blockIdx.z) == 1) ? w1 : w2));
  dtype* yp       = SingleWay ? y0 : ((static_cast<int>(blockIdx.z) == 0) ? y0 : ((static_cast<int>(blockIdx.z) == 1) ? y1 : y2));

  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  if (block_m >= M || block_n >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (WARP_M == 1) ? 0 : (warp / WARP_N);
  const int warp_n = (WARP_M == 1) ? warp : (warp % WARP_N);

  constexpr int kOutStride = BN + 8;
  union Smem {
    struct {
      __align__(128) __half x[STAGES][BM * BK];
      __align__(128) __half w[STAGES][BN * BK];
    } pipes;
    __align__(128) float out_f32[BM][kOutStride];
    __align__(128) __half out_h16[BM][kOutStride];
  };
  __shared__ Smem smem;
  auto& x_shared = smem.pipes.x;
  auto& w_shared = smem.pipes.w;

  float acc[M_SUBS][N_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_SUBS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = K / BK;
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = tile * BK;
      constexpr int x_segs = BM * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(x_shared[stage], row, ch),
            xp + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
            (gr < M) ? 16 : 0);
      }
      constexpr int w_segs = BN * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        const int gn = block_n + row;
        const int safe_n = (gn < N) ? gn : (N - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wp + static_cast<int64_t>(safe_n) * K + k_base + ch * 8,
            (gn < N) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[N_SUBS * 2]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(x_shared[stage], row, ch));
    }
    const int n_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
#pragma unroll
    for (int ns = 0; ns < N_SUBS / 2; ++ns) {
      lr_ldmatrix_x4(b[ns * 4 + 0], b[ns * 4 + 1], b[ns * 4 + 2], b[ns * 4 + 3],
                     lr_smem_addr<BK>(w_shared[stage], (warp_n * (N_SUBS / 2) + ns) * 16 + n_off, k_ch));
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }
  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][N_SUBS * 2];
    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;
#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_tile, next_tile < k_tiles);
        }
#pragma unroll
        for (int ns = 0; ns < N_SUBS / 2; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int ns = N_SUBS / 2; ns < N_SUBS; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
      }
    }
  }
  lr_cp_async_wait<0>();
  __syncthreads();

  const int gl = lane >> 2;
  const int rl = lane & 3;
  auto pack_out_h2 = [](float a, float b) -> __half2 {
    if constexpr (FuseRelu2) {
      const float ra = fmaxf(a, 0.0f);
      const float rb = fmaxf(b, 0.0f);
      return __floats2half2_rn(ra * ra, rb * rb);
    } else {
      return __floats2half2_rn(a, b);
    }
  };
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
    const int lr1 = lr0 + 8;
#pragma unroll
    for (int ns = 0; ns < N_SUBS; ++ns) {
      const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * rl;
      *reinterpret_cast<__half2*>(&smem.out_h16[lr0][lc]) =
          pack_out_h2(acc[m][ns][0], acc[m][ns][1]);
      *reinterpret_cast<__half2*>(&smem.out_h16[lr1][lc]) =
          pack_out_h2(acc[m][ns][2], acc[m][ns][3]);
    }
  }
  __syncthreads();
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(yp) | (static_cast<std::uintptr_t>(N) * sizeof(__half))) & 15u) == 0;
  if (aligned16) {
    constexpr int kOutVec4 = BM * (BN / 8);
    for (int idx = tid; idx < kOutVec4; idx += THREADS) {
      const int lr = idx / (BN / 8);
      const int lc = (idx - lr * (BN / 8)) << 3;
      const int gr = block_m + lr;
      const int col = block_n + lc;
      if (gr < M && col < N) {
        *reinterpret_cast<uint4*>(yp + static_cast<int64_t>(gr) * N + col) =
            *reinterpret_cast<const uint4*>(&smem.out_h16[lr][lc]);
      }
    }
  } else {
    constexpr int kOutPairs = BM * (BN / 2);
    for (int idx = tid; idx < kOutPairs; idx += THREADS) {
      const int lr = idx / (BN / 2);
      const int lc = (idx - lr * (BN / 2)) << 1;
      const int gr = block_m + lr;
      const int col = block_n + lc;
      if (gr < M && col < N) {
        *reinterpret_cast<__half2*>(yp + static_cast<int64_t>(gr) * N + col) =
            *reinterpret_cast<const __half2*>(&smem.out_h16[lr][lc]);
      }
    }
  }
#else
  (void)M; (void)K; (void)N;
  (void)x0; (void)x1; (void)x2;
  (void)w0; (void)w1; (void)w2;
  (void)y0; (void)y1; (void)y2;
#endif
}

// 8-warp (2x4 warp grid) FP16 TN Tensor Core MMA (BM in {32,64}, BN=128, BK=64, 2 stages):
//   Y[M, N] = act(X[M, K] @ W[N, K]^T)
// - Fits <= 48 KiB SMEM (40 KiB for BM=32, 48 KiB for BM=64) -> 2 CTAs/SM = 16 warps/SM (33.3% occ).
// - 128B/row XOR-swizzled X and W tiles give 0% LDGSTS shared-wavefront excess and 0% ldmatrix BC.
// - L2 Group-M CTA swizzling + fused ReLU^2 in dead-SMEM staged uint4 epilogue eliminates the
//   separate f16_relu2_inplace global round-trip (671 MB on 2.9B T=512).
template <int BM, int STAGES, int MIN_BLOCKS, bool FuseRelu2 = false>
__global__ __launch_bounds__(256, MIN_BLOCKS)
void linear_orig_8w_bn128_bk64_kernel(
    int M, int K, int N,
    const dtype* __restrict__ xp,
    const dtype* __restrict__ wp,
    dtype* __restrict__ yp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64) && STAGES >= 2, "BM must be 32 or 64, STAGES >= 2");
  constexpr int THREADS = 256;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int WARP_M = 2;
  constexpr int WARP_N = 4;
  constexpr int M_SUBS = BM / (WARP_M * 16);  // 1 or 2
  constexpr int N_SUBS = 4;                   // 32 cols/warp -> 2 ldmatrix.x4
  constexpr int K_PARTS = 4;
  constexpr int CHUNKS = 8;
  constexpr int GROUP_M = 8;

  const int m_tiles = static_cast<int>(gridDim.x);
  const int n_tiles = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * m_tiles + static_cast<int>(blockIdx.x);
  const int group_size = GROUP_M * n_tiles;
  const int group_id = linear / group_size;
  const int first_m = group_id * GROUP_M;
  const int cur_group_m = min(m_tiles - first_m, GROUP_M);
  const int tile_in_group = linear - group_id * group_size;
  const int tile_m = first_m + (tile_in_group % cur_group_m);
  const int tile_n = tile_in_group / cur_group_m;
  const int block_m = tile_m * BM;
  const int block_n = tile_n * BN;
  if (block_m >= M || block_n >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;

  constexpr int kOutStride = BN + 8;
  union Smem {
    struct {
      __align__(128) __half x[STAGES][BM * BK];
      __align__(128) __half w[STAGES][BN * BK];
    } pipes;
    __align__(128) __half out_h16[BM][kOutStride];
  };
  __shared__ Smem smem;
  auto& x_shared = smem.pipes.x;
  auto& w_shared = smem.pipes.w;

  float acc[M_SUBS][N_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_SUBS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = K / BK;
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = tile * BK;
      constexpr int x_segs = BM * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int row = idx >> 3;
        const int ch = idx & 7;
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(x_shared[stage], row, ch),
            xp + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
            (gr < M) ? 16 : 0);
      }
      constexpr int w_segs = BN * CHUNKS;  // 1024 (4 per thread)
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx >> 3;
        const int ch = idx & 7;
        const int gn = block_n + row;
        const int safe_n = (gn < N) ? gn : (N - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wp + static_cast<int64_t>(safe_n) * K + k_base + ch * 8,
            (gn < N) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[8]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(x_shared[stage], row, ch));
    }
    const int n_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      lr_ldmatrix_x4(b[ns * 4 + 0], b[ns * 4 + 1], b[ns * 4 + 2], b[ns * 4 + 3],
                     lr_smem_addr<BK>(w_shared[stage], (warp_n * 2 + ns) * 16 + n_off, k_ch));
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }
  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][8];
    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;
#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_tile, next_tile < k_tiles);
        }
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int ns = 2; ns < 4; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
      }
    }
  }
  lr_cp_async_wait<0>();
  __syncthreads();

  const int gl = lane >> 2;
  const int rl = lane & 3;
  auto pack_out_h2 = [](float a, float b) -> __half2 {
    if constexpr (FuseRelu2) {
      const float ra = fmaxf(a, 0.0f);
      const float rb = fmaxf(b, 0.0f);
      return __floats2half2_rn(ra * ra, rb * rb);
    } else {
      return __floats2half2_rn(a, b);
    }
  };
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
    const int lr1 = lr0 + 8;
#pragma unroll
    for (int ns = 0; ns < N_SUBS; ++ns) {
      const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * rl;
      *reinterpret_cast<__half2*>(&smem.out_h16[lr0][lc]) =
          pack_out_h2(acc[m][ns][0], acc[m][ns][1]);
      *reinterpret_cast<__half2*>(&smem.out_h16[lr1][lc]) =
          pack_out_h2(acc[m][ns][2], acc[m][ns][3]);
    }
  }
  __syncthreads();
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(yp) | (static_cast<std::uintptr_t>(N) * sizeof(__half))) & 15u) == 0;
  if (aligned16) {
    constexpr int kOutVec4 = BM * (BN / 8);
#pragma unroll
    for (int idx = tid; idx < kOutVec4; idx += THREADS) {
      const int lr = idx >> 4;
      const int lc = (idx & 15) << 3;
      const int gr = block_m + lr;
      const int col = block_n + lc;
      if (gr < M && col < N) {
        *reinterpret_cast<uint4*>(yp + static_cast<int64_t>(gr) * N + col) =
            *reinterpret_cast<const uint4*>(&smem.out_h16[lr][lc]);
      }
    }
  } else {
    constexpr int kOutPairs = BM * (BN / 2);
    for (int idx = tid; idx < kOutPairs; idx += THREADS) {
      const int lr = idx >> 6;
      const int lc = (idx & 63) << 1;
      const int gr = block_m + lr;
      const int col = block_n + lc;
      if (gr < M && col < N) {
        *reinterpret_cast<__half2*>(yp + static_cast<int64_t>(gr) * N + col) =
            *reinterpret_cast<const __half2*>(&smem.out_h16[lr][lc]);
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)xp; (void)wp; (void)yp;
#endif
}

// 4-warp FP16 NN Split-K Tensor Core MMA (Y[M, N] = X[M, K] @ W[K, N]) for tall-K skinny-N
// decode projections (e.g. ffn_value at M=16..128 where cuBLASLt underfills SMs at 8.4% occ):
// - Both X[BM,64] and W[64,64] are 128B/row XOR-swizzled -> 0% LDGSTS excess, 0% ldmatrix.trans BC.
// - Dynamic SMEM enables 3-stage true async overlap (36 KiB BM=32 / 48 KiB BM=64 -> 2 CTAs/SM).
// - Zero-BC out_f32 stride (BN+4) + non-atomic FP32 split-K partials avoid memset and atomics.
template <int BM, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void linear_nn_f16_mma_kernel(
    int M, int K, int N,
    const dtype* __restrict__ xp,
    const dtype* __restrict__ wp,
    dtype* __restrict__ yp,
    float* __restrict__ partial) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64) && STAGES >= 2, "BM must be 32 or 64, STAGES >= 2");
  constexpr int THREADS = 128;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int WARP_M = 2;
  constexpr int WARP_N = 2;
  constexpr int M_SUBS = BM / (WARP_M * 16);  // 1 or 2
  constexpr int N_SUBS = 4;                   // 32 cols/warp -> 2 ldmatrix.x4.trans
  constexpr int K_PARTS = 4;
  constexpr int CHUNKS = 8;

  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int sk = static_cast<int>(blockIdx.z);
  const int split_k = static_cast<int>(gridDim.z);
  if (block_m >= M || block_n >= N) return;

  const int k_tiles_total = K / BK;
  const int tiles_per_split = (k_tiles_total + split_k - 1) / split_k;
  const int local_k_begin = sk * tiles_per_split;
  const int local_k_end = min(k_tiles_total, local_k_begin + tiles_per_split);
  const int k_tiles = max(0, local_k_end - local_k_begin);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  constexpr int kOutF32Stride = BN + 4;  // (64+4)%32==4 -> 0% BC on float2 stores
  constexpr int kOutH16Stride = BN + 8;
  extern __shared__ unsigned char dyn_smem[];
  __half* x_shared = reinterpret_cast<__half*>(dyn_smem);
  __half* w_shared = x_shared + STAGES * BM * BK;
  float* out_f32 = reinterpret_cast<float*>(dyn_smem);
  __half* out_h16 = reinterpret_cast<__half*>(dyn_smem);

  float acc[M_SUBS][N_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_SUBS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = (local_k_begin + tile) * BK;
      __half* x_stage = x_shared + stage * (BM * BK);
      __half* w_stage = w_shared + stage * (BK * BN);
      constexpr int x_segs = BM * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int row = idx >> 3;
        const int ch = idx & 7;
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(x_stage, row, ch),
            xp + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
            (gr < M) ? 16 : 0);
      }
      constexpr int w_segs = BK * CHUNKS;  // 512 (4 per thread)
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx >> 3;  // local K
        const int ch = idx & 7;    // local N chunk (8 halves)
        const int gk = k_base + row;
        const int gn = block_n + ch * 8;
        lr_cp_async_16_z(
            lr_smem_addr<BN>(w_stage, row, ch),
            wp + static_cast<int64_t>(gk) * N + gn,
            16);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[8]) {
    __half* x_stage = x_shared + stage * (BM * BK);
    __half* w_stage = w_shared + stage * (BK * BN);
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(x_stage, row, ch));
    }
    const int k_row = kp * 16 + (lane & 15);
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int n_ch = warp_n * 4 + ns * 2 + (lane >> 4);
      lr_ldmatrix_x4_trans(b[ns * 4 + 0], b[ns * 4 + 1], b[ns * 4 + 2], b[ns * 4 + 3],
                           lr_smem_addr<BN>(w_stage, k_row, n_ch));
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }
  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][8];
    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;
#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_tile, next_tile < k_tiles);
        }
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int ns = 2; ns < 4; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
      }
    }
  }
  lr_cp_async_wait<0>();
  __syncthreads();

  const int gl = lane >> 2;
  const int rl = lane & 3;
  if (partial != nullptr) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * rl;
        *reinterpret_cast<float2*>(out_f32 + lr0 * kOutF32Stride + lc) = make_float2(acc[m][ns][0], acc[m][ns][1]);
        *reinterpret_cast<float2*>(out_f32 + lr1 * kOutF32Stride + lc) = make_float2(acc[m][ns][2], acc[m][ns][3]);
      }
    }
    __syncthreads();
    float* dst_sk = partial + static_cast<int64_t>(sk) * M * N;
    constexpr int kOutF4 = BM * (BN / 4);
#pragma unroll
    for (int idx = tid; idx < kOutF4; idx += THREADS) {
      const int lr = idx >> 4;
      const int lc = (idx & 15) << 2;
      const int gr = block_m + lr;
      if (gr < M) {
        *reinterpret_cast<float4*>(dst_sk + static_cast<int64_t>(gr) * N + block_n + lc) =
            *reinterpret_cast<const float4*>(out_f32 + lr * kOutF32Stride + lc);
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < N_SUBS; ++ns) {
        const int lc = (warp_n * N_SUBS + ns) * 8 + 2 * rl;
        *reinterpret_cast<__half2*>(out_h16 + lr0 * kOutH16Stride + lc) =
            __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
        *reinterpret_cast<__half2*>(out_h16 + lr1 * kOutH16Stride + lc) =
            __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
      }
    }
    __syncthreads();
    constexpr int kOutVec4 = BM * (BN / 8);
#pragma unroll
    for (int idx = tid; idx < kOutVec4; idx += THREADS) {
      const int lr = idx >> 3;
      const int lc = (idx & 7) << 3;
      const int gr = block_m + lr;
      if (gr < M) {
        *reinterpret_cast<uint4*>(yp + static_cast<int64_t>(gr) * N + block_n + lc) =
            *reinterpret_cast<const uint4*>(out_h16 + lr * kOutH16Stride + lc);
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)xp; (void)wp; (void)yp; (void)partial;
#endif
}

__global__ void linear_nn_f16_splitk_reduce_kernel(
    std::size_t vec4_count, int split_k, const float* __restrict__ partial, dtype* __restrict__ y) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vec4_count) return;
  const float4* p4 = reinterpret_cast<const float4*>(partial);
  float4 acc = p4[idx];
  for (int sk = 1; sk < split_k; ++sk) {
    const float4 v = p4[static_cast<std::size_t>(sk) * vec4_count + idx];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  const __half2 h0 = __floats2half2_rn(acc.x, acc.y);
  const __half2 h1 = __floats2half2_rn(acc.z, acc.w);
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  reinterpret_cast<uint2*>(y)[idx] = out;
}

// Grid-level Split-K Tensor Core MMA for low-rank input projection (fills high-SM GPUs).
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_K, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(WARP_M * WARP_K * 32, MIN_BLOCKS)
void linear_wagv_rank_in_splitk_mma_kernel(
    int M, int K, int Rw, int Ra, int Rg, int Rv, int split_k, int total_r,
    const dtype* __restrict__ xw, const dtype* __restrict__ xa,
    const dtype* __restrict__ xg, const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t, const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t, const dtype* __restrict__ v1_t,
    float* __restrict__ partial) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_K * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int K_PARTS = BK / 16;
  constexpr int CHUNKS = BK / 8;

  const int nw = (Rw + BN - 1) / BN;
  const int na = (Ra + BN - 1) / BN;
  const int ng = (Rg + BN - 1) / BN;
  const int bid = static_cast<int>(blockIdx.x);

  int R = Rw, tile_n = bid, r_off = 0;
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  if (bid < nw) {
  } else if (bid < nw + na) {
    tile_n = bid - nw; R = Ra; r_off = Rw; x_ptr = xa; wt_ptr = a1_t;
  } else if (Groups == 3 || bid < nw + na + ng) {
    tile_n = bid - nw - na; R = Rg; r_off = Rw + Ra; x_ptr = xg; wt_ptr = g1_t;
  } else {
    tile_n = bid - nw - na - ng; R = Rv; r_off = Rw + Ra + Rg; x_ptr = xv; wt_ptr = v1_t;
  }

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = tile_n * BN;
  const int sk = static_cast<int>(blockIdx.z);
  if (block_m >= M || block_n >= R) return;

  const int k_tiles_total = K / BK;
  const int t0 = (k_tiles_total * sk) / split_k;
  const int t1 = (k_tiles_total * (sk + 1)) / split_k;
  const int n_tiles = t1 - t0;
  const int k_steps = (n_tiles + WARP_K - 1) / WARP_K;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_k = (WARP_K == 1) ? 0 : (warp / WARP_M);
  const int warp_m = (WARP_K == 1) ? warp : (warp - warp_k * WARP_M);

  union Smem {
    struct {
      __align__(128) __half x[STAGES][WARP_K][BM * BK];
      __align__(128) __half w[STAGES][WARP_K][BN * BK];
    } pipes;
    __align__(128) float red[WARP_K][BM][BN];
  };
  __shared__ Smem smem;

  float acc[M_SUBS][2][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;

  auto fetch_stage = [&](int stage, int step, bool pred) {
    if (pred) {
      constexpr int x_per_wk = BM * CHUNKS;
      constexpr int x_segs = WARP_K * x_per_wk;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / x_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * x_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int lt = step * WARP_K + wk;
        const bool vt = (WARP_K == 1) || (lt < n_tiles);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        const int safe_k_base = vt ? ((t0 + lt) * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.x[stage][wk], row, ch),
            x_ptr + static_cast<int64_t>(safe_r) * K + safe_k_base + ch * 8,
            (vt && gr < M) ? 16 : 0);
      }
      constexpr int w_per_wk = BN * CHUNKS;
      constexpr int w_segs = WARP_K * w_per_wk;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / w_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * w_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int lt = step * WARP_K + wk;
        const bool vt = (WARP_K == 1) || (lt < n_tiles);
        const int gn = block_n + row;
        const int safe_n = (gn < R) ? gn : (R - 1);
        const int safe_k_base = vt ? ((t0 + lt) * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.w[stage][wk], row, ch),
            wt_ptr + static_cast<int64_t>(safe_n) * K + safe_k_base + ch * 8,
            (vt && gn < R) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[4]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(smem.pipes.x[stage][warp_k], row, ch));
    }
    const int n_row = ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(smem.pipes.w[stage][warp_k], n_row, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_steps);
  }
  if (k_steps > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][4];
    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);
    for (int step = 0; step < k_steps; ++step) {
      const int stage = step % STAGES;
      const int write_stage = (step + STAGES - 1) % STAGES;
      const int next_step = step + STAGES - 1;
#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_step, next_step < k_steps);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][0], b_buf[cur][1]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (step + 1 < k_steps) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((step + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][2], b_buf[cur][3]);
        }
      }
    }
  }
  lr_cp_async_wait<0>();

  float* dst_sk = partial + static_cast<int64_t>(sk) * M * total_r;
  const int gl = lane >> 2;
  const int rl = lane & 3;
  if constexpr (WARP_K == 1) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + gl;
      const int row1 = row0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int col = block_n + ns * 8 + 2 * rl;
        if (col < R) {
          if (row0 < M) {
            *reinterpret_cast<float2*>(dst_sk + static_cast<int64_t>(row0) * total_r + r_off + col) =
                make_float2(acc[m][ns][0], acc[m][ns][1]);
          }
          if (row1 < M) {
            *reinterpret_cast<float2*>(dst_sk + static_cast<int64_t>(row1) * total_r + r_off + col) =
                make_float2(acc[m][ns][2], acc[m][ns][3]);
          }
        }
      }
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + gl;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int lc = ns * 8 + 2 * rl;
        // 1-bit XOR swizzle + float2 store eliminates 4-way SMEM bank conflicts on BN=16.
        const int lc0 = lc ^ ((lr0 & 2) << 2);
        const int lc1 = lc ^ ((lr1 & 2) << 2);
        *reinterpret_cast<float2*>(&smem.red[warp_k][lr0][lc0]) =
            make_float2(acc[m][ns][0], acc[m][ns][1]);
        *reinterpret_cast<float2*>(&smem.red[warp_k][lr1][lc1]) =
            make_float2(acc[m][ns][2], acc[m][ns][3]);
      }
    }
    __syncthreads();
    constexpr int out_pairs = BM * (BN / 2);
    for (int idx = tid; idx < out_pairs; idx += THREADS) {
      const int rm = idx / (BN / 2);
      const int lc = (idx - rm * (BN / 2)) * 2;
      const int lc_swz = lc ^ ((rm & 2) << 2);
      const int row = block_m + rm;
      const int col = block_n + lc;
      if (row < M && col < R) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int wk = 0; wk < WARP_K; ++wk) {
          const float2 v = *reinterpret_cast<const float2*>(&smem.red[wk][rm][lc_swz]);
          s0 += v.x;
          s1 += v.y;
        }
        *reinterpret_cast<float2*>(dst_sk + static_cast<int64_t>(row) * total_r + r_off + col) =
            make_float2(s0, s1);
      }
    }
  }
#else
  (void)M; (void)K; (void)Rw; (void)Ra; (void)Rg; (void)Rv; (void)split_k; (void)total_r;
  (void)xw; (void)xa; (void)xg; (void)xv;
  (void)w1_t; (void)a1_t; (void)g1_t; (void)v1_t;
  (void)partial;
#endif
}

template <int Groups, bool PreAct>
__global__ void linear_wagv_rank_in_splitk_reduce_kernel(
    int M, int Rw, int Ra, int Rg, int Rv, int split_k, int total_r,
    const float* __restrict__ partial,
    dtype* __restrict__ w1, dtype* __restrict__ a1,
    dtype* __restrict__ g1, dtype* __restrict__ v1) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_pairs = static_cast<int64_t>(M) * (total_r >> 1);
  if (idx >= total_pairs) return;
  const int r_pairs = total_r >> 1;
  const int m = static_cast<int>(idx / r_pairs);
  const int r2 = static_cast<int>(idx - static_cast<int64_t>(m) * r_pairs) << 1;
  const int64_t stride = static_cast<int64_t>(M) * total_r;
  const int64_t base = static_cast<int64_t>(m) * total_r + r2;
  float s0 = 0.0f, s1 = 0.0f;
  for (int sk = 0; sk < split_k; ++sk) {
    const float2 v = *reinterpret_cast<const float2*>(partial + sk * stride + base);
    s0 += v.x;
    s1 += v.y;
  }
  dtype* dst = w1;
  int r_local = r2;
  int R = Rw;
  int grp = 0;
  if (r2 < Rw) {
    grp = 0;
  } else if (r2 < Rw + Ra) {
    grp = 1; dst = a1; r_local = r2 - Rw; R = Ra;
  } else if (Groups == 3 || r2 < Rw + Ra + Rg) {
    grp = 2; dst = g1; r_local = r2 - Rw - Ra; R = Rg;
  } else {
    grp = 3; dst = v1; r_local = r2 - Rw - Ra - Rg; R = Rv;
  }
  if constexpr (PreAct) {
    if (grp == 0) {
      s0 = tanhf(s0);
      s1 = tanhf(s1);
    } else if (grp == 2) {
      s0 = 1.0f / (1.0f + expf(-s0));
      s1 = 1.0f / (1.0f + expf(-s1));
    }
  }
  *reinterpret_cast<__half2*>(dst + static_cast<int64_t>(m) * R + r_local) =
      __floats2half2_rn(s0, s1);
}

inline int current_device_sm_count() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 80;
  thread_local std::map<int, int> sm_cache;
  auto it = sm_cache.find(dev);
  if (it != sm_cache.end()) return it->second;
  int count = 80;
  cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
  if (count <= 0) count = 80;
  sm_cache.emplace(dev, count);
  return count;
}

}  // namespace

void rwkv7_v3a_linear_t_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y) {
  if (K <= 512 && N >= 1024 && M <= 4) {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 0, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 0, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  } else if (K >= 1024) {
    linear_t_f16_kernel<256><<<dim3(N, M, 1), 256, 0, stream>>>(M, K, N, x, weight_t, y);
  } else {
    linear_t_f16_kernel<128><<<dim3(N, M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
  }
}

void rwkv7_v3a_linear_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasHandle_t handle = blas_handle(stream, "linear_f16 cublasSetStream");
  // Row-major y[M,N] = x[M,K] @ weight[K,N] is column-major
  // y^T[N,M] = weight^T[N,K] @ x^T[K,M].
  check_cublas(cublasGemmEx(
      handle,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight,
      CUDA_R_16F,
      N,
      x,
      CUDA_R_16F,
      K,
      &beta,
      y,
      CUDA_R_16F,
      N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "linear_f16 cublasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasHandle_t handle = blas_handle(stream, "linear_f16_orig cublasSetStream");
  // weight_orig is row-major [N,K], i.e. column-major [K,N].
  // y[M,N] = x[M,K] @ weight_orig[N,K]^T.
  check_cublas(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      CUDA_R_16F,
      K,
      x,
      CUDA_R_16F,
      K,
      &beta,
      y,
      CUDA_R_16F,
      N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "linear_f16_orig cublasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_lt_cfg_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, int algo_index, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }

  ThreadBlasHandles& handles = thread_blas_handles();
  cublasLtHandle_t handle = handles.lt;
  const LtPlanKey key{M, K, N, workspace_bytes, algo_index};
  auto it = handles.lt_plans.find(key);
  if (it == handles.lt_plans.end()) {
    LtPlan plan{};
    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "linear_f16_orig_lt desc");
    const cublasOperation_t transa = CUBLAS_OP_T;
    const cublasOperation_t transb = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "linear_f16_orig_lt transa");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "linear_f16_orig_lt transb");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, K, N, K), "linear_f16_orig_lt a layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16F, K, M, K), "linear_f16_orig_lt b layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16F, N, M, N), "linear_f16_orig_lt c layout");
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "linear_f16_orig_lt preference");
    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                 "linear_f16_orig_lt workspace");

    cublasLtMatmulHeuristicResult_t heuristics[64];
    int returned = 0;
    check_cublas(cublasLtMatmulAlgoGetHeuristic(
        handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref,
        64, heuristics, &returned), "linear_f16_orig_lt heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (returned <= 0) {
      fprintf(stderr, "linear_f16_orig_lt found no algorithm\n");
      abort();
    }
    const int selected_algo = (algo_index >= 0 && algo_index < returned) ? algo_index : 0;
    plan.algo = heuristics[selected_algo].algo;
    it = handles.lt_plans.emplace(key, plan).first;
  }

  const LtPlan& plan = it->second;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasLtMatmul(
      handle,
      plan.op_desc,
      &alpha,
      weight_orig,
      plan.a_desc,
      x,
      plan.b_desc,
      &beta,
      y,
      plan.c_desc,
      y,
      plan.c_desc,
      &plan.algo,
      workspace,
      workspace_bytes,
      stream),
      "linear_f16_orig_lt matmul");
}

bool rwkv7_v3a_lt_autotune_enabled() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_LT_AUTOTUNE")) {
      if (env[0] == '0' && env[1] == '\0') return false;
      if (std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return false;
    }
    return true;
  }();
  return enabled;
}

namespace {

inline bool is_lt_autotune_bucket(int M) {
  switch (M) {
    case 1:
    case 2:
    case 3:
    case 4:
    case 6:
    case 8:
    case 12:
    case 16:
    case 24:
    case 32:
    case 48:
    case 64:
    case 96:
    case 128:
    case 192:
    case 256:
    case 384:
    case 512:
    case 1024:
    case 2048:
    case 4096:
    case 8192:
      return true;
    default:
      return false;
  }
}

inline void launch_f16_nn_mma(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight,
    void* workspace, std::size_t workspace_bytes, int split_k, half* y) {
  const int sk = std::max(1, split_k);
  float* partial = (sk > 1) ? reinterpret_cast<float*>(workspace) : nullptr;
  (void)workspace_bytes;
  if (M <= 32) {
    constexpr std::size_t smem32 = 3u * (32u * 64u + 64u * 64u) * sizeof(half);  // 36 KiB
    linear_nn_f16_mma_kernel<32, 3, 2>
        <<<dim3(N / 64, ceil_div(M, 32), sk), 128, smem32, stream>>>(M, K, N, x, weight, y, partial);
  } else {
    constexpr std::size_t smem64 = 3u * (64u * 64u + 64u * 64u) * sizeof(half);  // 48 KiB
    static bool attr_set = false;
    if (!attr_set) {
      (void)cudaFuncSetAttribute(
          linear_nn_f16_mma_kernel<64, 3, 2>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem64));
      attr_set = true;
    }
    linear_nn_f16_mma_kernel<64, 3, 2>
        <<<dim3(N / 64, ceil_div(M, 64), sk), 128, smem64, stream>>>(M, K, N, x, weight, y, partial);
  }
  if (sk > 1) {
    const std::size_t vec4_count = (static_cast<std::size_t>(M) * N) >> 2;
    constexpr int threads = 256;
    linear_nn_f16_splitk_reduce_kernel<<<static_cast<int>((vec4_count + threads - 1) / threads), threads, 0, stream>>>(
        vec4_count, sk, partial, y);
  }
}

void linear_f16_lt_best_impl(
    cudaStream_t stream, int M, int K, int N, bool trans_a,
    const half* x, const half* weight,
    void* workspace, std::size_t workspace_bytes, half* y) {
  if (M == 0 || N == 0 || K == 0) return;

  const std::size_t cap_ws = std::min<std::size_t>(workspace_bytes, static_cast<std::size_t>(128) << 20);
  ThreadBlasHandles& handles = thread_blas_handles();
  const LtBestKey key{M, K, N, cap_ws, trans_a};
  auto it = handles.lt_best_plans.find(key);

  if (it == handles.lt_best_plans.end()) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    if (capturing) {
      // Cold miss inside CUDA Graph capture: never initialize cuBLASLt plans,
      // sync, or poison the cache; fall back cleanly to capturable cublasGemmEx.
      if (trans_a) {
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
      }
      return;
    }
    // Only run the one-time micro-benchmark on fixed decode/prefill bucket sizes;
    // arbitrary variable-length hybrid token counts must NEVER synchronize the GPU!
    const bool allow_bench = is_lt_autotune_bucket(M);

    LtPlan plan{};
    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "lt_best desc");
    const cublasOperation_t transa = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t transb = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "lt_best transa");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "lt_best transb");
    if (trans_a) {
      check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, K, N, K), "lt_best a layout");
    } else {
      check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, N, K, N), "lt_best a layout");
    }
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16F, K, M, K), "lt_best b layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16F, N, M, N), "lt_best c layout");
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "lt_best pref");
    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap_ws, sizeof(cap_ws)), "lt_best ws");

    constexpr int kMaxHeuristics = 32;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeuristics];
    int returned = 0;
    const cublasStatus_t hstat = cublasLtMatmulAlgoGetHeuristic(
        handles.lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        pref, kMaxHeuristics, heuristics, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (hstat != CUBLAS_STATUS_SUCCESS || returned <= 0) {
      ThreadBlasHandles::destroy_plan(plan);
      plan = LtPlan{};
      plan.use_gemm_ex = true;
      it = handles.lt_best_plans.emplace(key, plan).first;
    } else if (!allow_bench) {
      // Never synchronize during CUDA Graph capture or arbitrary varlen M; pick top heuristic directly.
      plan.algo = heuristics[0].algo;
      plan.required_workspace = heuristics[0].workspaceSize;
      it = handles.lt_best_plans.emplace(key, plan).first;
    } else {
      // One-time micro-benchmark across top cuBLASLt heuristics and cublasGemmEx.
      // Safe because beta=0 overwrites y unconditionally and happens once per (M,K,N).
      const float alpha = 1.0f;
      const float beta = 0.0f;
      auto run_ex_once = [&]() {
        if (trans_a) {
          rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
        } else {
          rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
        }
      };
      // Warm up GPU clocks before timing so cublasGemmEx is never measured cold.
      for (int w = 0; w < 8; ++w) run_ex_once();
      (void)cudaStreamSynchronize(stream);

      cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
      cudaEventCreate(&ev_start);
      cudaEventCreate(&ev_stop);
      auto time_gemm_ex = [&]() -> float {
        run_ex_once();
        run_ex_once();
        float min_ms = 1e30f;
        for (int burst = 0; burst < 3; ++burst) {
          cudaEventRecord(ev_start, stream);
          for (int it_b = 0; it_b < 8; ++it_b) run_ex_once();
          cudaEventRecord(ev_stop, stream);
          if (cudaEventSynchronize(ev_stop) != cudaSuccess) return 1e30f;
          float ms = 1e30f;
          cudaEventElapsedTime(&ms, ev_start, ev_stop);
          if (ms < min_ms) min_ms = ms;
        }
        return min_ms;
      };

      const float ex_ms_before = time_gemm_ex();
      float best_ms = 1e30f;
      int best_idx = -1;  // -1 => cublasGemmEx
      const int n_eval = std::min(returned, 24);
      for (int i = 0; i < n_eval; ++i) {
        if (heuristics[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (heuristics[i].workspaceSize > cap_ws) continue;
        auto run_lt = [&]() -> cublasStatus_t {
          return cublasLtMatmul(
              handles.lt, plan.op_desc, &alpha, weight, plan.a_desc,
              x, plan.b_desc, &beta, y, plan.c_desc, y, plan.c_desc,
              &heuristics[i].algo, workspace, cap_ws, stream);
        };
        if (run_lt() != CUBLAS_STATUS_SUCCESS) continue;
        if (run_lt() != CUBLAS_STATUS_SUCCESS) continue;
        float min_ms = 1e30f;
        cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        for (int burst = 0; burst < 3 && st == CUBLAS_STATUS_SUCCESS; ++burst) {
          cudaEventRecord(ev_start, stream);
          for (int it_b = 0; it_b < 8 && st == CUBLAS_STATUS_SUCCESS; ++it_b) st = run_lt();
          cudaEventRecord(ev_stop, stream);
          if (st != CUBLAS_STATUS_SUCCESS || cudaEventSynchronize(ev_stop) != cudaSuccess) {
            (void)cudaGetLastError();
            min_ms = 1e30f;
            break;
          }
          float ms = 1e30f;
          cudaEventElapsedTime(&ms, ev_start, ev_stop);
          if (ms < min_ms) min_ms = ms;
        }
        if (min_ms < best_ms) {
          best_ms = min_ms;
          best_idx = i;
        }
      }
      // Interleaved head-to-head tie-break between top cuBLASLt heuristic and cublasGemmEx
      // so dynamic GPU clock drift during the heuristic sweep never mis-selects cublasGemmEx.
      float ex_ms = ex_ms_before;
      if (best_idx >= 0) {
        auto run_best_lt = [&]() {
          cublasLtMatmul(
              handles.lt, plan.op_desc, &alpha, weight, plan.a_desc,
              x, plan.b_desc, &beta, y, plan.c_desc, y, plan.c_desc,
              &heuristics[best_idx].algo, workspace, cap_ws, stream);
        };
        auto burst_one = [&](auto&& fn) -> float {
          cudaEventRecord(ev_start, stream);
          for (int it_b = 0; it_b < 8; ++it_b) fn();
          cudaEventRecord(ev_stop, stream);
          if (cudaEventSynchronize(ev_stop) != cudaSuccess) return 1e30f;
          float ms = 1e30f;
          cudaEventElapsedTime(&ms, ev_start, ev_stop);
          return ms;
        };
        float lt_s[5], ex_s[5];
        for (int rep = 0; rep < 5; ++rep) {
          ex_s[rep] = burst_one(run_ex_once);
          lt_s[rep] = burst_one(run_best_lt);
        }
        std::sort(ex_s, ex_s + 5);
        std::sort(lt_s, lt_s + 5);
        ex_ms = ex_s[2];
        best_ms = lt_s[2];
      }
      cudaEventDestroy(ev_start);
      cudaEventDestroy(ev_stop);

      // Require >=1% margin over cublasGemmEx under interleaved median timing.
      if (best_idx < 0 || !(best_ms < ex_ms * 0.99f)) {
        best_idx = -1;
        ThreadBlasHandles::destroy_plan(plan);
        plan = LtPlan{};
        plan.use_gemm_ex = true;
      } else {
        plan.algo = heuristics[best_idx].algo;
        plan.required_workspace = heuristics[best_idx].workspaceSize;
        plan.use_gemm_ex = false;
      }

      // For tall-K skinny-N NN Decode GEMMs (e.g. ffn_value at M=16..128 where cuBLASLt often
      // selects 40-CTA / 99 KiB SMEM 8.3%-occ kernels), run an interleaved head-to-head check
      // against our 0-BC ldmatrix.trans Split-K MMA kernel and adopt it only if strictly faster.
      const bool custom_nn_ok =
          !trans_a && M >= 16 && M <= 128 && rwkv7_v3a_lowrank_mma_supported() &&
          (K % 64 == 0) && (N % 64 == 0) && K >= 4096 &&
          (((reinterpret_cast<std::uintptr_t>(x) |
             reinterpret_cast<std::uintptr_t>(weight) |
             reinterpret_cast<std::uintptr_t>(y)) & 15u) == 0);
      if (custom_nn_ok) {
        const int max_sk = std::min(4, std::max(1, (K / 64) / 4));
        int cand_sk[4];
        int num_cands = 0;
        for (int sk : {1, 2, 3, 4}) {
          if (sk > max_sk) continue;
          const std::size_t need = (sk > 1) ? (static_cast<std::size_t>(sk) * M * N * sizeof(float)) : 0;
          if (need <= cap_ws && (sk == 1 || workspace != nullptr)) {
            cand_sk[num_cands++] = sk;
          }
        }
        if (num_cands > 0) {
          auto run_blas_winner = [&]() {
            if (plan.use_gemm_ex) {
              rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
            } else {
              cublasLtMatmul(
                  handles.lt, plan.op_desc, &alpha, weight, plan.a_desc,
                  x, plan.b_desc, &beta, y, plan.c_desc, y, plan.c_desc,
                  &plan.algo, workspace, cap_ws, stream);
            }
          };
          for (int ci = 0; ci < num_cands; ++ci) {
            launch_f16_nn_mma(stream, M, K, N, x, weight, workspace, cap_ws, cand_sk[ci], y);
          }
          run_blas_winner();
          (void)cudaStreamSynchronize(stream);

          cudaEvent_t c0 = nullptr, c1 = nullptr;
          cudaEventCreate(&c0);
          cudaEventCreate(&c1);
          auto burst_ms = [&](auto&& fn) -> float {
            cudaEventRecord(c0, stream);
            for (int r = 0; r < 8; ++r) fn();
            cudaEventRecord(c1, stream);
            if (cudaEventSynchronize(c1) != cudaSuccess) return 1e30f;
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, c0, c1);
            return ms;
          };
          float blas_samples[5];
          float mma_samples[4][5];
          for (int rep = 0; rep < 5; ++rep) {
            blas_samples[rep] = burst_ms(run_blas_winner);
            for (int ci = 0; ci < num_cands; ++ci) {
              const int sk = cand_sk[ci];
              mma_samples[ci][rep] = burst_ms([&]() {
                launch_f16_nn_mma(stream, M, K, N, x, weight, workspace, cap_ws, sk, y);
              });
            }
          }
          cudaEventDestroy(c0);
          cudaEventDestroy(c1);
          std::sort(blas_samples, blas_samples + 5);
          const float blas_med = blas_samples[2];
          float best_custom_ms = 1e30f;
          int best_sk = 0;
          for (int ci = 0; ci < num_cands; ++ci) {
            std::sort(mma_samples[ci], mma_samples[ci] + 5);
            if (mma_samples[ci][2] < best_custom_ms) {
              best_custom_ms = mma_samples[ci][2];
              best_sk = cand_sk[ci];
            }
          }
          if (best_sk > 0 && best_custom_ms < blas_med * 0.98f) {
            ThreadBlasHandles::destroy_plan(plan);
            plan = LtPlan{};
            plan.use_custom_nn_mma = true;
            plan.custom_split_k = best_sk;
            best_ms = best_custom_ms;
          }
        }
      }

      static const bool lt_debug = []() {
        const char* env = std::getenv("RWKV_LT_DEBUG");
        return env && env[0] == '1' && env[1] == '\0';
      }();
      if (lt_debug) {
        fprintf(stderr, "[lt_best] M=%d K=%d N=%d trans_a=%d ex_ms=%.6f best_idx=%d custom_nn_sk=%d best_ms=%.6f\n",
                M, K, N, trans_a ? 1 : 0, ex_ms, best_idx,
                plan.use_custom_nn_mma ? plan.custom_split_k : 0,
                (best_idx < 0 && !plan.use_custom_nn_mma) ? ex_ms : best_ms);
      }
      it = handles.lt_best_plans.emplace(key, plan).first;
    }
  }

  const LtPlan& plan = it->second;
  if (plan.use_custom_nn_mma) {
    launch_f16_nn_mma(stream, M, K, N, x, weight, workspace, cap_ws, plan.custom_split_k, y);
    return;
  }
  if (plan.use_gemm_ex) {
    if (trans_a) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
    } else {
      rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
    }
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasLtMatmul(
      handles.lt,
      plan.op_desc,
      &alpha,
      weight,
      plan.a_desc,
      x,
      plan.b_desc,
      &beta,
      y,
      plan.c_desc,
      y,
      plan.c_desc,
      &plan.algo,
      workspace,
      cap_ws,
      stream),
      "linear_f16_lt_best matmul");
}

}  // namespace

__global__ void f16_relu2_inplace_u4_kernel(half* __restrict__ y, std::size_t vec4_count) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vec4_count) return;
  uint4 v = reinterpret_cast<const uint4*>(y)[idx];
  half2* h2 = reinterpret_cast<half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h2[i]);
    const float r0 = fmaxf(f.x, 0.0f);
    const float r1 = fmaxf(f.y, 0.0f);
    h2[i] = __floats2half2_rn(r0 * r0, r1 * r1);
  }
  reinterpret_cast<uint4*>(y)[idx] = v;
}

__global__ void f16_relu2_inplace_kernel(half* __restrict__ y, std::size_t pairs) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  const float2 f = __half22float2(reinterpret_cast<const half2*>(y)[idx]);
  const float r0 = fmaxf(f.x, 0.0f);
  const float r1 = fmaxf(f.y, 0.0f);
  reinterpret_cast<half2*>(y)[idx] = __floats2half2_rn(r0 * r0, r1 * r1);
}

void launch_f16_relu2_inplace(cudaStream_t stream, half* y, int M, int N) {
  const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  if (elems < 2) return;
  constexpr int threads = 256;
  if ((elems & 7u) == 0 && (reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) {
    const std::size_t vec4_count = elems >> 3;
    f16_relu2_inplace_u4_kernel<<<static_cast<int>((vec4_count + threads - 1) / threads), threads, 0, stream>>>(
        y, vec4_count);
    return;
  }
  const std::size_t pairs = elems >> 1;
  f16_relu2_inplace_kernel<<<static_cast<int>((pairs + threads - 1) / threads), threads, 0, stream>>>(y, pairs);
}

void launch_f16_orig_relu2_mma(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M <= 16) {
    linear_orig_3way_mma_kernel<16, 64, 64, 1, 2, 3, 4, true, true>
        <<<dim3(N / 64, 1, 1), 64, 0, stream>>>(
            M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
  } else if (M <= 32) {
    if ((N % 128) == 0) {
      linear_orig_8w_bn128_bk64_kernel<32, 2, 2, true>
          <<<dim3(1, N / 128, 1), 256, 0, stream>>>(M, K, N, x, weight_orig, y);
    } else {
      linear_orig_3way_mma_kernel<32, 64, 64, 2, 2, 3, 2, true, true>
          <<<dim3(N / 64, 1, 1), 128, 0, stream>>>(
              M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    }
  } else if ((N % 128) == 0) {
    linear_orig_8w_bn128_bk64_kernel<64, 2, 2, true>
        <<<dim3(ceil_div(M, 64), N / 128, 1), 256, 0, stream>>>(M, K, N, x, weight_orig, y);
  } else {
    linear_orig_3way_mma_kernel<64, 64, 64, 2, 2, 3, 2, true, true>
        <<<dim3(N / 64, ceil_div(M, 64), 1), 128, 0, stream>>>(
            M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
  }
}

void rwkv7_v3a_linear_f16_orig_relu2_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig);
  const std::uintptr_t out_align_mask = reinterpret_cast<std::uintptr_t>(y);
  // M=1: warp-per-row 16B vectorized GEMV + fused ReLU^2 eliminates the 2.5-iter K-tail
  // barrier stall of exact_f16<128,1,2> on K=2560; M=2 keeps exact_f16 fused GEMV.
  if (M == 1 && (K % 8 == 0) && (align_mask & 15u) == 0 && K >= 1024) {
    const int blocks = static_cast<int>(ceil_div(N, 4));
    linear_orig_warp_u4_nway_kernel<1, 1, true><<<dim3(blocks, 1, 1), 128, 0, stream>>>(
        M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    return;
  }
  if ((M == 1 || M == 2) && (N % 2 == 0) && (K % 4 == 0) && (out_align_mask & 3u) == 0) {
    if (M == 1) {
      linear_orig_exact_f16_kernel<128, 1, 2, true, true><<<N / 2, 128, 0, stream>>>(
          K, N, x, weight_orig, y);
    } else {
      linear_orig_exact_f16_kernel<128, 2, 2, false, true><<<N / 2, 128, 0, stream>>>(
          K, N, x, weight_orig, y);
    }
    return;
  }
  const bool mma_ok =
      M >= 3 && rwkv7_v3a_lowrank_mma_supported() &&
      (K % 64 == 0) && (N % 64 == 0) &&
      (align_mask & 15u) == 0 && (out_align_mask & 3u) == 0;
  if (mma_ok) {
    const std::size_t cap_ws = std::min<std::size_t>(workspace_bytes, static_cast<std::size_t>(128) << 20);
    ThreadBlasHandles& handles = thread_blas_handles();
    const LtBestKey key{M, K, N, cap_ws, true};
    auto it = handles.f16_relu2_mma_wins.find(key);
    if (it != handles.f16_relu2_mma_wins.end()) {
      if (it->second) {
        launch_f16_orig_relu2_mma(stream, M, K, N, x, weight_orig, y);
        return;
      }
    } else {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      const bool capturing =
          (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
           cap_status != cudaStreamCaptureStatusNone);
      if (!capturing && is_lt_autotune_bucket(M) && rwkv7_v3a_lt_autotune_enabled()) {
        // Warm up cuBLASLt plan first (also caches lt_best_plans[key]).
        auto run_lt_relu = [&]() {
          rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x, weight_orig, workspace, workspace_bytes, y);
          launch_f16_relu2_inplace(stream, y, M, N);
        };
        auto run_mma = [&]() {
          launch_f16_orig_relu2_mma(stream, M, K, N, x, weight_orig, y);
        };
        run_lt_relu();
        run_mma();
        (void)cudaStreamSynchronize(stream);
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        auto burst_fn = [&](auto&& fn) -> float {
          cudaEventRecord(ev0, stream);
          for (int r = 0; r < 6; ++r) fn();
          cudaEventRecord(ev1, stream);
          if (cudaEventSynchronize(ev1) != cudaSuccess) return 1e30f;
          float ms = 1e30f;
          cudaEventElapsedTime(&ms, ev0, ev1);
          return ms;
        };
        // Interleave lt+relu and fused MMA bursts so dynamic GPU clock drift affects both equally.
        float lt_samples[5];
        float mma_samples[5];
        for (int rep = 0; rep < 5; ++rep) {
          lt_samples[rep] = burst_fn(run_lt_relu);
          mma_samples[rep] = burst_fn(run_mma);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        std::sort(lt_samples, lt_samples + 5);
        std::sort(mma_samples, mma_samples + 5);
        const float lt_ms = lt_samples[2];
        const float mma_ms = mma_samples[2];
        const bool mma_wins = (mma_ms < lt_ms * 0.995f);
        handles.f16_relu2_mma_wins.emplace(key, mma_wins);
        static const bool lt_debug = []() {
          const char* env = std::getenv("RWKV_LT_DEBUG");
          return env && env[0] == '1' && env[1] == '\0';
        }();
        if (lt_debug) {
          fprintf(stderr, "[f16_relu2] M=%d K=%d N=%d lt+relu=%.6f mma_fused=%.6f -> %s\n",
                  M, K, N, lt_ms, mma_ms, mma_wins ? "mma_fused" : "lt+relu");
        }
        if (mma_wins) {
          launch_f16_orig_relu2_mma(stream, M, K, N, x, weight_orig, y);
          return;
        }
      }
    }
  }
  if (rwkv7_v3a_lt_autotune_enabled() && workspace != nullptr && workspace_bytes > 0) {
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x, weight_orig, workspace, workspace_bytes, y);
  } else {
    rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
  }
  launch_f16_relu2_inplace(stream, y, M, N);
}

void rwkv7_v3a_linear_f16_orig_lt_best_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y) {
  linear_f16_lt_best_impl(stream, M, K, N, true, x, weight_orig, workspace, workspace_bytes, y);
}

void rwkv7_v3a_linear_f16_lt_best_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight,
    void* workspace, std::size_t workspace_bytes, half* y) {
  linear_f16_lt_best_impl(stream, M, K, N, false, x, weight, workspace, workspace_bytes, y);
}

template <int RowTile, int OutTile>
void linear_orig_rows_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<128, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), 128, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

template <int Threads, int RowTile, int OutTile>
void linear_orig_rows_cfg_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<Threads, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), Threads, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_orig_rows_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int row_tile, int out_tile, half* y) {
  if (row_tile == 1 && out_tile == 2) return linear_orig_rows_launch_impl<1, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 4) return linear_orig_rows_launch_impl<1, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 8) return linear_orig_rows_launch_impl<1, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 16) return linear_orig_rows_launch_impl<1, 16>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 2) return linear_orig_rows_launch_impl<2, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 4) return linear_orig_rows_launch_impl<2, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 8) return linear_orig_rows_launch_impl<2, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 2) return linear_orig_rows_launch_impl<3, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 4) return linear_orig_rows_launch_impl<3, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 8) return linear_orig_rows_launch_impl<3, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 2) return linear_orig_rows_launch_impl<4, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 4) return linear_orig_rows_launch_impl<4, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 8) return linear_orig_rows_launch_impl<4, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 8 && out_tile == 2) return linear_orig_rows_launch_impl<8, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 8 && out_tile == 4) return linear_orig_rows_launch_impl<8, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 1) return linear_orig_rows_launch_impl<16, 1>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 2) return linear_orig_rows_launch_impl<16, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 4) return linear_orig_rows_launch_impl<16, 4>(stream, M, K, N, x, weight_orig, y);
  throw std::invalid_argument("unsupported linear_orig_rows_f16 row_tile/out_tile");
}

void rwkv7_v3a_linear_orig_rows_cfg_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int row_tile, int out_tile, half* y) {
  if (threads == 64 && row_tile == 1 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 1, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 1 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 1, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 128 && row_tile == 1 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<128, 1, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 256 && row_tile == 1 && out_tile == 1) return linear_orig_rows_cfg_launch_impl<256, 1, 1>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 96 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<96, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 4 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<32, 4, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 4 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 4, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 8 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 8, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 8 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 8, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 2 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 2, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 2 && out_tile == 2) return linear_orig_rows_cfg_launch_impl<64, 2, 2>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 2 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 2, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 96 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<96, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 3 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<32, 3, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 3 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 3, 8>(stream, M, K, N, x, weight_orig, y);
  throw std::invalid_argument("unsupported linear_orig_rows_cfg_f16 threads/row_tile/out_tile");
}

template <int Threads, int RowTile, int OutTile, bool Use4>
void linear_orig_exact_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == RowTile);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  // A sliced output may only be half-aligned; the tiled kernel stores scalars.
  if (OutTile == 2 && (reinterpret_cast<std::uintptr_t>(y) & 3u)) {
    return linear_orig_rows_cfg_launch_impl<Threads, RowTile, OutTile>(stream, M, K, N, x, weight_orig, y);
  }
  linear_orig_exact_f16_kernel<Threads, RowTile, OutTile, Use4><<<N / OutTile, Threads, 0, stream>>>(
      K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_orig_rows_exact_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int out_tile, bool use4, half* y) {
  if (M == 1) {
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 1, 2, false>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 1, 2, true>(stream, M, K, N, x, weight_orig, y);
  }
  if (M == 2) {
    if (use4 && threads == 64 && out_tile == 2) return linear_orig_exact_launch_impl<64, 2, 2, true>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 256 && out_tile == 1) return linear_orig_exact_launch_impl<256, 2, 1, true>(stream, M, K, N, x, weight_orig, y);
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 2, 2, false>(stream, M, K, N, x, weight_orig, y);
  }
  throw std::invalid_argument("unsupported linear_orig_rows_exact_f16 rows/threads/out_tile/use4");
}

void rwkv7_v3a_linear_orig_warp_u4_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig);
  if (M >= 1 && M <= 4 && (K % 8 == 0) && (align_mask & 15u) == 0) {
    const int blocks = static_cast<int>(ceil_div(N, 4));
    if (M == 1) {
      linear_orig_warp_u4_nway_kernel<1, 1><<<dim3(blocks, 1, 1), 128, 0, stream>>>(
          M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    } else if (M == 2) {
      linear_orig_warp_u4_nway_kernel<1, 2><<<dim3(blocks, 1, 1), 128, 0, stream>>>(
          M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    } else {
      linear_orig_warp_u4_nway_kernel<1, 4><<<dim3(blocks, 1, 1), 128, 0, stream>>>(
          M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    }
    return;
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_orig_1way_mma_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig);
  const std::uintptr_t out_align_mask = reinterpret_cast<std::uintptr_t>(y);
  if (M >= 3 && M <= 64 && rwkv7_v3a_lowrank_mma_supported() &&
      (K % 64 == 0) && (N % 16 == 0) &&
      (align_mask & 15u) == 0 && (out_align_mask & 3u) == 0) {
    if (M <= 16) {
      linear_orig_1way_wk_mma_kernel<16, 16, 64, 1, 1, 4, 2, 3>
          <<<dim3(N / 16, 1, 1), 128, 0, stream>>>(M, K, N, x, weight_orig, y);
    } else if (M <= 32 && (N % 32 == 0)) {
      // Single-way BN=32 BK=64 MMA uses half the SMEM (24.6 KiB vs 50.2 KiB) and 2x the
      // occupancy (33% vs 15.5%) of 1way_wk<32,16>, raising DRAM throughput from 58% to 73%+.
      linear_orig_3way_mma_kernel<32, 32, 64, 2, 2, 3, 3, false, true>
          <<<dim3(N / 32, 1, 1), 128, 0, stream>>>(
              M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    } else if (N % 32 == 0) {
      linear_orig_3way_mma_kernel<64, 32, 64, 2, 2, 3, 2, false, true>
          <<<dim3(N / 32, ceil_div(M, 64), 1), 128, 0, stream>>>(
              M, K, N, x, x, x, weight_orig, weight_orig, weight_orig, y, y, y);
    } else {
      linear_orig_1way_wk_mma_kernel<32, 16, 64, 1, 1, 4, 2, 2>
          <<<dim3(N / 16, ceil_div(M, 32), 1), 128, 0, stream>>>(M, K, N, x, weight_orig, y);
    }
    return;
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_orig_3way_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x0, const half* x1, const half* x2,
    const half* w0, const half* w1, const half* w2,
    half* y0, half* y1, half* y2,
    void* workspace, std::size_t workspace_bytes) {
  if (M == 0 || N == 0 || K == 0) return;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x0) | reinterpret_cast<std::uintptr_t>(x1) |
      reinterpret_cast<std::uintptr_t>(x2) | reinterpret_cast<std::uintptr_t>(w0) |
      reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(w2);
  const std::uintptr_t out_align_mask =
      reinterpret_cast<std::uintptr_t>(y0) | reinterpret_cast<std::uintptr_t>(y1) |
      reinterpret_cast<std::uintptr_t>(y2);
  if ((align_mask & 15u) == 0 && (K % 8 == 0)) {
    if (M <= 2) {
      const int blocks = static_cast<int>(ceil_div(N, 4));
      if (M == 1) {
        linear_orig_warp_u4_nway_kernel<3, 1><<<dim3(blocks, 3, 1), 128, 0, stream>>>(
            M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      } else {
        linear_orig_warp_u4_nway_kernel<3, 2><<<dim3(blocks, 3, 1), 128, 0, stream>>>(
            M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      }
      return;
    }
    if (M <= 128 && rwkv7_v3a_lowrank_mma_supported() &&
        (K % 64 == 0) && (N % 64 == 0) && (out_align_mask & 3u) == 0) {
      if (M <= 16) {
        linear_orig_3way_mma_kernel<16, 32, 64, 1, 2, 3, 4>
            <<<dim3(N / 32, 1, 3), 64, 0, stream>>>(M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      } else if (M <= 32) {
        linear_orig_3way_mma_kernel<32, 32, 64, 2, 2, 3, 3>
            <<<dim3(N / 32, 1, 3), 128, 0, stream>>>(M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      } else if (M <= 64) {
        linear_orig_3way_mma_kernel<64, 32, 64, 2, 2, 3, 2>
            <<<dim3(N / 32, 1, 3), 128, 0, stream>>>(M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      } else {
        linear_orig_3way_mma_kernel<64, 64, 64, 2, 2, 3, 2>
            <<<dim3(N / 64, ceil_div(M, 64), 3), 128, 0, stream>>>(
                M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      }
      return;
    }
    if (M <= 4) {
      const int blocks = static_cast<int>(ceil_div(N, 4));
      linear_orig_warp_u4_nway_kernel<3, 4><<<dim3(blocks, 3, 1), 128, 0, stream>>>(
          M, K, N, x0, x1, x2, w0, w1, w2, y0, y1, y2);
      return;
    }
  }
  if (rwkv7_v3a_lt_autotune_enabled() && workspace != nullptr && workspace_bytes > 0) {
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x0, w0, workspace, workspace_bytes, y0);
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x1, w1, workspace, workspace_bytes, y1);
    rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, M, K, N, x2, w2, workspace, workspace_bytes, y2);
  } else {
    rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x0, w0, y0);
    rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x1, w1, y1);
    rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x2, w2, y2);
  }
}

void rwkv7_v3a_linear_t_act_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y) {
  if (act == 1) {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 1, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 1, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  } else {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 2, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 2, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  }
}

bool rwkv7_v3a_lowrank_mma_supported() {
  static const bool supported = []() {
    if (const char* env = std::getenv("RWKV_LOWRANK_MMA")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 8;
  }();
  return supported;
}

namespace {

template <int Groups, bool PreAct>
void linear_wagv_rank_in_launch_impl(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1,
    void* workspace = nullptr, std::size_t workspace_bytes = 0) {
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(xw) | reinterpret_cast<std::uintptr_t>(xa) |
      reinterpret_cast<std::uintptr_t>(xg) | reinterpret_cast<std::uintptr_t>(w1_t) |
      reinterpret_cast<std::uintptr_t>(a1_t) | reinterpret_cast<std::uintptr_t>(g1_t) |
      (Groups == 4 ? (reinterpret_cast<std::uintptr_t>(xv) | reinterpret_cast<std::uintptr_t>(v1_t)) : 0u);
  const std::uintptr_t out_align_mask =
      reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(a1) |
      reinterpret_cast<std::uintptr_t>(g1) |
      (Groups == 4 ? reinterpret_cast<std::uintptr_t>(v1) : 0u);
  const bool ranks_mma_ok = (Rw % 16 == 0) && (Ra % 16 == 0) && (Rg % 16 == 0) &&
                            (Groups < 4 || (Rv % 16 == 0));
  const int total_r = Rw + Ra + Rg + (Groups == 4 ? Rv : 0);
  const bool splitk_out_ok = (total_r % 2 == 0) && (Rw % 2 == 0) && (Ra % 2 == 0) &&
                             (Rg % 2 == 0) && (Groups < 4 || (Rv % 2 == 0)) &&
                             ((out_align_mask & 3u) == 0);

  if (M >= 3 && rwkv7_v3a_lowrank_mma_supported() && (K % 64 == 0) && ranks_mma_ok &&
      (align_mask & 15u) == 0 && (out_align_mask & 3u) == 0) {
    const int n_tiles_16 = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16) +
                           (Groups == 4 ? ceil_div(Rv, 16) : 0);
    const int sm_count = current_device_sm_count();
    const int k_tiles = K / 64;
    // For M <= 32, non-split-K already uses WARP_K >= 2 so Split-K only helps when
    // n_tiles_16 < sm_count; for M in [33..64], non-split-K drops to WARP_K == 1 (Occ ~9.7%),
    // so enabling Split-K up to n_tiles_16 < sm_count * 2 rescues 7.2B (52 tiles on 46 SMs).
    const int splitk_tile_limit = (M > 32) ? (sm_count * 2) : sm_count;
    if (M <= 64 && workspace != nullptr && splitk_out_ok && n_tiles_16 < splitk_tile_limit) {
      const int wk = (M <= 32) ? 2 : 1;
      const int max_sk = std::max(1, k_tiles / (wk * 2));
      const int target_sk = static_cast<int>(ceil_div(3 * sm_count, n_tiles_16));
      const int sk = std::min(max_sk, std::max(1, target_sk));
      const std::size_t need_bytes = static_cast<std::size_t>(sk) * M * total_r * sizeof(float);
      if (sk > 1 && need_bytes <= workspace_bytes) {
        float* partial = reinterpret_cast<float*>(workspace);
        if (M <= 16) {
          linear_wagv_rank_in_splitk_mma_kernel<Groups, 16, 16, 64, 1, 2, 2, 4>
              <<<dim3(n_tiles_16, 1, sk), 64, 0, stream>>>(
                  M, K, Rw, Ra, Rg, Rv, sk, total_r, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, partial);
        } else if (M <= 32) {
          linear_wagv_rank_in_splitk_mma_kernel<Groups, 32, 16, 64, 2, 2, 2, 3>
              <<<dim3(n_tiles_16, 1, sk), 128, 0, stream>>>(
                  M, K, Rw, Ra, Rg, Rv, sk, total_r, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, partial);
        } else {
          linear_wagv_rank_in_splitk_mma_kernel<Groups, 64, 16, 64, 4, 1, 2, 3>
              <<<dim3(n_tiles_16, 1, sk), 128, 0, stream>>>(
                  M, K, Rw, Ra, Rg, Rv, sk, total_r, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, partial);
        }
        const int64_t total_pairs = static_cast<int64_t>(M) * (total_r >> 1);
        linear_wagv_rank_in_splitk_reduce_kernel<Groups, PreAct>
            <<<static_cast<int>(ceil_div(total_pairs, 256)), 256, 0, stream>>>(
                M, Rw, Ra, Rg, Rv, sk, total_r, partial, w1, a1, g1, v1);
        return;
      }
    }
    if (M <= 16) {
      linear_wagv_rank_in_mma_kernel<Groups, 16, 16, 64, 1, 1, 4, 2, 3, PreAct>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 32) {
      linear_wagv_rank_in_mma_kernel<Groups, 32, 16, 64, 2, 1, 2, 3, 2, PreAct>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 64) {
      linear_wagv_rank_in_mma_kernel<Groups, 64, 16, 64, 4, 1, 1, 3, 3, PreAct>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      const int n_tiles_32 = ceil_div(Rw, 32) + ceil_div(Ra, 32) + ceil_div(Rg, 32) +
                             (Groups == 4 ? ceil_div(Rv, 32) : 0);
      linear_wagv_rank_in_mma_kernel<Groups, 64, 32, 64, 2, 2, 1, 3, 2, PreAct>
          <<<dim3(n_tiles_32, ceil_div(M, 64), 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  if (M >= 1 && M <= 8 && (K % 8 == 0) && (align_mask & 15u) == 0) {
    if (M == 1 && (K % 16 == 0) && total_r < current_device_sm_count() * 24) {
      const int blocks_k2 = static_cast<int>(ceil_div(total_r, 2));
      linear_wagv_rank_in_vec_k2_m1_kernel<Groups, PreAct><<<blocks_k2, 128, 0, stream>>>(
          K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
      return;
    }
    const int blocks = static_cast<int>(ceil_div(total_r, 4));
    if (M == 1) {
      linear_wagv_rank_in_vec_kernel<Groups, 1, PreAct><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 2) {
      linear_wagv_rank_in_vec_kernel<Groups, 2, PreAct><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 4) {
      linear_wagv_rank_in_vec_kernel<Groups, 4, PreAct><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      linear_wagv_rank_in_vec_kernel<Groups, 8, PreAct><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  const int Rmax = Groups == 4 ? std::max(std::max(Rw, Ra), std::max(Rg, Rv))
                               : std::max(Rw, std::max(Ra, Rg));
  if (M <= 1) {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 1, PreAct><<<dim3(Rmax, M, Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else if (M <= 4) {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 4, PreAct><<<dim3(Rmax, ceil_div(M, 4), Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 8, PreAct><<<dim3(Rmax, ceil_div(M, 8), Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  }
}

template <int Groups, bool PreAct>
void linear_wagv_rank_out_launch_impl(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(a1) |
      reinterpret_cast<std::uintptr_t>(g1) | reinterpret_cast<std::uintptr_t>(w2_t) |
      reinterpret_cast<std::uintptr_t>(a2_t) | reinterpret_cast<std::uintptr_t>(g2_t) |
      (Groups == 4 ? (reinterpret_cast<std::uintptr_t>(v1) | reinterpret_cast<std::uintptr_t>(v2_t)) : 0u);
  const std::uintptr_t out_align_mask =
      reinterpret_cast<std::uintptr_t>(w) | reinterpret_cast<std::uintptr_t>(a) |
      reinterpret_cast<std::uintptr_t>(g) |
      (Groups == 4 ? (reinterpret_cast<std::uintptr_t>(v) | reinterpret_cast<std::uintptr_t>(v_first) |
                      reinterpret_cast<std::uintptr_t>(v0) | reinterpret_cast<std::uintptr_t>(v_out))
                   : 0u);
  const bool k_mma_ok = (Kw % 32 == 0) && (Ka % 32 == 0) && (Kg % 32 == 0) &&
                        (Groups < 4 || (Kv % 32 == 0));
  const bool k_mma64_ok = (Kw % 64 == 0) && (Ka % 64 == 0) && (Kg % 64 == 0) &&
                          (Groups < 4 || (Kv % 64 == 0));
  if (M >= 3 && rwkv7_v3a_lowrank_mma_supported() && (C % 64 == 0) && k_mma_ok &&
      (align_mask & 15u) == 0 && (out_align_mask & 3u) == 0) {
    // Use BK=64 (128B/row, 0 excessive LDGSTS wavefronts) when all ranks are multiples of 64,
    // or for Decode (M <= 64) where zero-padded K-tail beats BK=32; for Prefill (M > 64) with
    // non-64 ranks (e.g. Kw=96), BK=32 avoids 33% K-tail padding waste and preserves 5 CTAs/SM.
    const bool use_bn32 = PreAct && (C / 32 <= current_device_sm_count());
    if (k_mma64_ok || M <= 64) {
      if (use_bn32 && M <= 16) {
        linear_wagv_rank_out_mma_kernel<Groups, 16, 32, 64, 1, 2, 2, 4, PreAct>
            <<<dim3(C / 32, 1, Groups), 64, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      } else if (use_bn32 && M <= 64) {
        linear_wagv_rank_out_mma_kernel<Groups, 32, 32, 64, 2, 2, 2, 3, PreAct>
            <<<dim3(C / 32, ceil_div(M, 32), Groups), 128, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      } else if (M <= 16) {
        linear_wagv_rank_out_mma_kernel<Groups, 16, 64, 64, 1, 2, 2, 4, PreAct>
            <<<dim3(C / 64, 1, Groups), 64, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      } else {
        linear_wagv_rank_out_mma_kernel<Groups, 32, 64, 64, 2, 2, 2, 3, PreAct>
            <<<dim3(C / 64, ceil_div(M, 32), Groups), 128, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      }
    } else if (use_bn32 && M <= 16) {
      linear_wagv_rank_out_mma_kernel<Groups, 16, 32, 32, 1, 2, 3, 6, PreAct>
          <<<dim3(C / 32, 1, Groups), 64, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    } else if (use_bn32 && M <= 64) {
      linear_wagv_rank_out_mma_kernel<Groups, 32, 32, 32, 2, 2, 3, 4, PreAct>
          <<<dim3(C / 32, ceil_div(M, 32), Groups), 128, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    } else if (M <= 16) {
      linear_wagv_rank_out_mma_kernel<Groups, 16, 64, 32, 1, 2, 3, 8, PreAct>
          <<<dim3(C / 64, 1, Groups), 64, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    } else {
      linear_wagv_rank_out_mma_kernel<Groups, 32, 64, 32, 2, 2, 3, 5, PreAct>
          <<<dim3(C / 64, ceil_div(M, 32), Groups), 128, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    }
    return;
  }
  const bool k_vec_ok = (Kw % 8 == 0) && (Ka % 8 == 0) && (Kg % 8 == 0) &&
                        (Groups < 4 || (Kv % 8 == 0));
  if (M >= 1 && M <= 8 && (C % 32 == 0) && k_vec_ok &&
      (align_mask & 15u) == 0 && (out_align_mask & 3u) == 0) {
    const dim3 grid(static_cast<unsigned>(C / 32), 1, Groups);
    if (M == 1) {
      linear_wagv_rank_out_vec_kernel<Groups, 1, PreAct><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 2) {
      linear_wagv_rank_out_vec_kernel<Groups, 2, PreAct><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 4) {
      linear_wagv_rank_out_vec_kernel<Groups, 4, PreAct><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else {
      linear_wagv_rank_out_vec_kernel<Groups, 8, PreAct><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    }
    return;
  }
  if (M <= 1) {
    linear_wagv_rank_out_fallback_kernel<Groups, 128, 1, 4, 2, PreAct><<<dim3(ceil_div(C, 4), M, Groups), 128, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else if (M <= 4) {
    linear_wagv_rank_out_fallback_kernel<Groups, 64, 4, 4, 4, PreAct><<<dim3(ceil_div(C, 4), ceil_div(M, 4), Groups), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else {
    linear_wagv_rank_out_fallback_kernel<Groups, 64, 8, 4, 4, PreAct><<<dim3(ceil_div(C, 4), ceil_div(M, 8), Groups), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  }
}

}  // namespace

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1) {
  linear_wagv_rank_in_launch_impl<3, false>(
      stream, M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1) {
  linear_wagv_rank_in_launch_impl<4, false>(
      stream, M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
}

void rwkv7_v3a_linear_wag_rank_in_preact_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1,
    void* workspace, std::size_t workspace_bytes) {
  linear_wagv_rank_in_launch_impl<3, true>(
      stream, M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr,
      w1, a1, g1, nullptr, workspace, workspace_bytes);
}

void rwkv7_v3a_linear_wagv_rank_in_preact_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1,
    void* workspace, std::size_t workspace_bytes) {
  linear_wagv_rank_in_launch_impl<4, true>(
      stream, M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t,
      w1, a1, g1, v1, workspace, workspace_bytes);
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g) {
  linear_wagv_rank_out_launch_impl<3, false>(
      stream, M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
      nullptr, nullptr, nullptr, w, a, g, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  linear_wagv_rank_out_launch_impl<4, false>(
      stream, M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
      v, v_first, v0, w, a, g, v_out);
}

void rwkv7_v3a_linear_wag_rank_out_preact_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g) {
  linear_wagv_rank_out_launch_impl<3, true>(
      stream, M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
      nullptr, nullptr, nullptr, w, a, g, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_out_preact_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  linear_wagv_rank_out_launch_impl<4, true>(
      stream, M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
      v, v_first, v0, w, a, g, v_out);
}

void rwkv7_v3a_linear_t_vres_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y) {
  if (M == 1) {
    linear_t_ntile_f16_kernel<128, 2, 3, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  } else {
    linear_t_ntile_f16_kernel<128, 4, 3, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  }
}

void rwkv7_batched_linear_f16_launch(cudaStream_t stream, int batches, int M, int K, int N,
                                    const half* x, const half* weight, bool transpose, half* y) {
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "batched linear stream");
  check_cublas(cublasGemmStridedBatchedEx(
      handle, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
      &alpha, weight, CUDA_R_16F, transpose ? K : N, int64_t(K) * N,
      x, CUDA_R_16F, K, int64_t(M) * K,
      &beta, y, CUDA_R_16F, N, int64_t(M) * N, batches,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "batched linear");
}
