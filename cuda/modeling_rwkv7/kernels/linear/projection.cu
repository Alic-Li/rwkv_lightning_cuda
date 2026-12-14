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
};

// BLAS stream selection is mutable state: one handle per host thread/device.
struct ThreadBlasHandles {
  cublasHandle_t blas = nullptr;
  cublasLtHandle_t lt = nullptr;
  std::map<LtPlanKey, LtPlan> lt_plans;
  std::map<LtBestKey, LtPlan> lt_best_plans;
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

inline cublasHandle_t blas_handle() { return thread_blas_handles().blas; }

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

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_t_f16_ntile_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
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
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 xv = __half22float2(load_pair(x_row + k));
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
    const float xv = __half2float(*reinterpret_cast<const __half*>(x_row + K - 1));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + K - 1)), acc[j]);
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
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_t_f16_ntile_scalar_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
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
  for (int k = threadIdx.x; k < K; k += Threads) {
    const float xv = __half2float(*reinterpret_cast<const __half*>(x_row + k));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + k)), acc[j]);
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
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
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

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, kExactMinBlocks<Threads>) void linear_orig_row1_exact_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + k));
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = __ldcs(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        acc[j] = fma_u4_h2(xv, wv[j], acc[j]);
      }
    }
  } else {
    for (int k2 = threadIdx.x; k2 < (K >> 1); k2 += Threads) {
      const int k = k2 << 1;
      const float2 xv = __half22float2(*reinterpret_cast<const __half2*>(x + k));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        acc[j] = fmaf(xv.x, wv.x, acc[j]);
        acc[j] = fmaf(xv.y, wv.y, acc[j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    const float v = warp_sum(acc[j]);
    if (lane == 0) {
      partial[warp][j] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sums[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      sums[j] = sum;
    }
    if constexpr (OutTile == 2) {
      *reinterpret_cast<__half2*>(y + n0) = __floats2half2_rn(sums[0], sums[1]);
    } else {
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        y[n0 + j] = __float2half_rn(sums[j]);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, kExactMinBlocks<Threads>) void linear_orig_row1_exact4_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    // Coalesced 16B (LDG.128) streaming loads eliminate the 50% sector waste of strided half2 loads.
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + k));
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = __ldcs(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        acc[j] = fma_u4_h2(xv, wv[j], acc[j]);
      }
    }
  } else {
    // Coalesced 8B (LDG.64) loads when K is a multiple of 4 but not 8.
    for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
      const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + k));
      const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const uint2 wv = __ldcs(reinterpret_cast<const uint2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        acc[j] = fmaf(x0.x, w0.x, acc[j]);
        acc[j] = fmaf(x0.y, w0.y, acc[j]);
        acc[j] = fmaf(x1.x, w1.x, acc[j]);
        acc[j] = fmaf(x1.y, w1.y, acc[j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    const float v = warp_sum(acc[j]);
    if (lane == 0) {
      partial[warp][j] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sums[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      sums[j] = sum;
    }
    if constexpr (OutTile == 2) {
      *reinterpret_cast<__half2*>(y + n0) = __floats2half2_rn(sums[0], sums[1]);
    } else {
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        y[n0 + j] = __float2half_rn(sums[j]);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, kExactMinBlocks<Threads>) void linear_orig_row2_exact_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc0[OutTile];
  float acc1[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc0[j] = 0.0f;
    acc1[j] = 0.0f;
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x + k));
      const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x + K + k));
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = __ldcs(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        acc0[j] = fma_u4_h2(x0, wv[j], acc0[j]);
        acc1[j] = fma_u4_h2(x1, wv[j], acc1[j]);
      }
    }
  } else {
    for (int k2 = threadIdx.x; k2 < (K >> 1); k2 += Threads) {
      const int k = k2 << 1;
      const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(x + k));
      const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(x + K + k));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        acc0[j] = fmaf(x0.x, wv.x, acc0[j]);
        acc0[j] = fmaf(x0.y, wv.y, acc0[j]);
        acc1[j] = fmaf(x1.x, wv.x, acc1[j]);
        acc1[j] = fmaf(x1.y, wv.y, acc1[j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][2][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    const float v0 = warp_sum(acc0[j]);
    const float v1 = warp_sum(acc1[j]);
    if (lane == 0) {
      partial[warp][0][j] = v0;
      partial[warp][1][j] = v1;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float s0[OutTile];
    float s1[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum0 = 0.0f;
      float sum1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum0 += partial[w][0][j];
        sum1 += partial[w][1][j];
      }
      s0[j] = sum0;
      s1[j] = sum1;
    }
    if constexpr (OutTile == 2) {
      *reinterpret_cast<__half2*>(y + n0) = __floats2half2_rn(s0[0], s0[1]);
      *reinterpret_cast<__half2*>(y + N + n0) = __floats2half2_rn(s1[0], s1[1]);
    } else {
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        y[n] = __float2half_rn(s0[j]);
        y[N + n] = __float2half_rn(s1[j]);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, kExactMinBlocks<Threads>) void linear_orig_row2_exact4_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc0[OutTile];
  float acc1[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc0[j] = 0.0f;
    acc1[j] = 0.0f;
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x + k));
      const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x + K + k));
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = __ldcs(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        acc0[j] = fma_u4_h2(x0, wv[j], acc0[j]);
        acc1[j] = fma_u4_h2(x1, wv[j], acc1[j]);
      }
    }
  } else {
    for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
      const uint2 x0 = __ldg(reinterpret_cast<const uint2*>(x + k));
      const uint2 x1 = __ldg(reinterpret_cast<const uint2*>(x + K + k));
      const float2 x00 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
      const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
      const float2 x10 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
      const float2 x11 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const uint2 wv = __ldcs(reinterpret_cast<const uint2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        acc0[j] = fmaf(x00.x, w0.x, acc0[j]);
        acc0[j] = fmaf(x00.y, w0.y, acc0[j]);
        acc0[j] = fmaf(x01.x, w1.x, acc0[j]);
        acc0[j] = fmaf(x01.y, w1.y, acc0[j]);
        acc1[j] = fmaf(x10.x, w0.x, acc1[j]);
        acc1[j] = fmaf(x10.y, w0.y, acc1[j]);
        acc1[j] = fmaf(x11.x, w1.x, acc1[j]);
        acc1[j] = fmaf(x11.y, w1.y, acc1[j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][2][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    const float v0 = warp_sum(acc0[j]);
    const float v1 = warp_sum(acc1[j]);
    if (lane == 0) {
      partial[warp][0][j] = v0;
      partial[warp][1][j] = v1;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float s0[OutTile];
    float s1[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum0 = 0.0f;
      float sum1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum0 += partial[w][0][j];
        sum1 += partial[w][1][j];
      }
      s0[j] = sum0;
      s1[j] = sum1;
    }
    if constexpr (OutTile == 2) {
      *reinterpret_cast<__half2*>(y + n0) = __floats2half2_rn(s0[0], s0[1]);
      *reinterpret_cast<__half2*>(y + N + n0) = __floats2half2_rn(s1[0], s1[1]);
    } else {
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        y[n] = __float2half_rn(s0[j]);
        y[N + n] = __float2half_rn(s1[j]);
      }
    }
  }
}

template <int Threads, int OutTile, int Act>
__global__ __launch_bounds__(Threads, 2) void linear_t_act_f16_ntile_scalar_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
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
  for (int k = threadIdx.x; k < K; k += Threads) {
    const float xv = apply_act<Act>(__half2float(*reinterpret_cast<const __half*>(x_row + k)));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + k)), acc[j]);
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
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
      }
    }
  }
}

template <int Threads, int OutTile, int Act>
__global__ __launch_bounds__(Threads, 2) void linear_t_act_f16_ntile_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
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
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    float2 xv = __half22float2(load_pair(x_row + k));
    xv.x = apply_act<Act>(xv.x);
    xv.y = apply_act<Act>(xv.y);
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
    const float xv = apply_act<Act>(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + K - 1)), acc[j]);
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
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
      }
    }
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 2) void linear_wag_rank_in_f16_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rmax,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1) {
  const int r = blockIdx.x;
  const int m = blockIdx.y;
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
  }
  if (m >= M || r >= R || r >= Rmax) {
    return;
  }
  float acc = 0.0f;
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  const dtype* w_row = wt + static_cast<int64_t>(r) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 xv = __half22float2(load_pair(x_row + k));
    const float2 wv = __half22float2(load_pair(w_row + k));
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
    *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(acc);
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_in_f16_kernel(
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
  const int m = blockIdx.y;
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
  } else if (group == 3) {
    R = Rv;
    x = xv;
    wt = v1_t;
    y = v1;
  }
  if (m >= M || r >= R || r >= Rmax) {
    return;
  }
  float acc = 0.0f;
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  const dtype* w_row = wt + static_cast<int64_t>(r) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 xv2 = __half22float2(load_pair(x_row + k));
    const float2 wv = __half22float2(load_pair(w_row + k));
    acc = fmaf(xv2.x, wv.x, acc);
    acc = fmaf(xv2.y, wv.y, acc);
  }
  if ((K & 1) && threadIdx.x == 0) {
    acc = fmaf(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)),
               __half2float(*reinterpret_cast<const __half*>(w_row + K - 1)),
               acc);
  }
  acc = block_sum_t<Threads>(acc);
  if (threadIdx.x == 0) {
    *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(acc);
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_wag_rank_out_f16_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    dtype* __restrict__ w,
    dtype* __restrict__ a,
    dtype* __restrict__ g) {
  const int n0 = blockIdx.x * OutTile;
  const int m = blockIdx.y;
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
  }
  if (m >= M) {
    return;
  }
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  for (int k = threadIdx.x; k < K; k += Threads) {
    float xv = __half2float(*reinterpret_cast<const __half*>(x_row + k));
    if (group == 0) {
      xv = tanhf(xv);
    } else if (group == 2) {
      xv = 1.0f / (1.0f + expf(-xv));
    }
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < C) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(wt + static_cast<int64_t>(n) * K + k)), acc[j]);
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
      for (int u = 0; u < Threads / 32; ++u) {
        sum += partial[u][j];
      }
      const int n = n0 + j;
      if (n < C) {
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * C + n) = __float2half_rn(sum);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_out_f16_kernel(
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
  const int m = blockIdx.y;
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
  } else if (group == 3) {
    K = Kv;
    x = v1;
    wt = v2_t;
    y = v_out;
  }
  if (m >= M) {
    return;
  }
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  for (int k = threadIdx.x; k < K; k += Threads) {
    float xv = __half2float(*reinterpret_cast<const __half*>(x_row + k));
    if (group == 0) {
      xv = tanhf(xv);
    } else if (group == 2) {
      xv = 1.0f / (1.0f + expf(-xv));
    }
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < C) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(wt + static_cast<int64_t>(n) * K + k)), acc[j]);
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
      for (int u = 0; u < Threads / 32; ++u) {
        sum += partial[u][j];
      }
      const int n = n0 + j;
      if (n < C) {
        if (group == 3) {
          const int64_t idx = static_cast<int64_t>(m) * C + n;
          const float vv = __half2float(*reinterpret_cast<const __half*>(v + idx));
          const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + idx));
          const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
          *reinterpret_cast<__half*>(y + idx) = __float2half_rn(vv + (vf - vv) * gate);
        } else {
          *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * C + n) = __float2half_rn(sum);
        }
      }
    }
  }
}

// Multi-row register-tiled fused low-rank input projection (M = 2..16).
// Each CTA reads w_row once and reuses it across RowTile batch rows, avoiding
// cuBLAS's single-SM Grid=(1,1,1) cliff at B=8 and eliminating 300+ small launches.
template <int Threads, int RowTile>
__global__ __launch_bounds__(Threads, 2) void linear_wag_rank_in_f16_rows_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rmax,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1) {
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
        const float2 xv = __half22float2(load_pair(x + static_cast<int64_t>(m) * K + k));
        acc[rt] = fmaf(xv.x, wv.x, acc[rt]);
        acc[rt] = fmaf(xv.y, wv.y, acc[rt]);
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
      *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(sum);
    }
  }
}

template <int Threads, int RowTile>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_in_f16_rows_kernel(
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
  } else if (group == 3) {
    R = Rv;
    x = xv;
    wt = v1_t;
    y = v1;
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
      *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(sum);
    }
  }
}

template <int Threads, int RowTile, int OutTile>
__global__ __launch_bounds__(Threads, 4) void linear_wag_rank_out_f16_rows_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    dtype* __restrict__ w,
    dtype* __restrict__ a,
    dtype* __restrict__ g) {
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
      float v = 0.0f;
      if (m < M) {
        v = __half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + k));
        if (group == 0) v = tanhf(v);
        else if (group == 2) v = 1.0f / (1.0f + expf(-v));
      }
      xv[rt] = v;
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
      *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * C + n) = __float2half_rn(sum);
    }
  }
}

template <int Threads, int RowTile, int OutTile>
__global__ __launch_bounds__(Threads, 4) void linear_wagv_rank_out_f16_rows_kernel(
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
  } else if (group == 3) {
    K = Kv;
    x = v1;
    wt = v2_t;
    y = v_out;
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
        if (group == 0) val = tanhf(val);
        else if (group == 2) val = 1.0f / (1.0f + expf(-val));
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
      if (group == 3) {
        const float vv = __half2float(*reinterpret_cast<const __half*>(v + out_idx));
        const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + out_idx));
        const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
        *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(vv + (vf - vv) * gate);
      } else {
        *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(sum);
      }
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

// Tensor Core projection. Groups=1 produces FP32 partials for dense GEMM.
// Groups=3/4 fuse the low-rank input projections:
//   Y_g[M, R_g] = X_g[M, K] @ W_g_t^T[R_g, K],  g in [0, Groups)
// Zero wasted CTAs: active N-tiles across all groups are packed contiguously into blockIdx.x.
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_N, int STAGES, int MIN_BLOCKS, bool WeightKN = false>
__global__ __launch_bounds__(WARP_M * WARP_N * 32, MIN_BLOCKS)
void linear_grouped_mma_kernel(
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
    dtype* __restrict__ v1, float* partials = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * 32;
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
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (bid < nw) {
    // group 0
  } else if (bid < nw + na) {
    tile_n = bid - nw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || bid < nw + na + ng) {
    tile_n = bid - nw - na;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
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
  const int warp_m = (WARP_N == 1) ? warp : (warp >> 1);
  const int warp_n = (WARP_N == 1) ? 0 : (warp & 1);

  __shared__ __align__(128) __half x_shared[STAGES][BM * BK];
  __shared__ __align__(128) __half w_shared[STAGES][BN * BK];

  float acc[M_SUBS][2][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  // Dense projections split K, never the reduction order within a row.
  // The number of splits depends only on the weight shape.
  const int k_tiles = Groups == 1 ? K / BK / gridDim.z : K / BK;
  const int k_start = Groups == 1 ? blockIdx.z * k_tiles * BK : 0;
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = k_start + tile * BK;
      constexpr int x_segs = BM * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(x_shared[stage], row, ch),
            x_ptr + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
            (gr < M) ? 16 : 0);
      }
      constexpr int w_segs = BN * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        if constexpr (WeightKN) {
          static_assert(BK == BN);
          lr_cp_async_16_z(lr_smem_addr<BK>(w_shared[stage], row, ch),
                           wt_ptr + static_cast<int64_t>(k_base + row) * R + block_n + ch * 8, 16);
          continue;
        }
        const int gn = block_n + row;
        const int safe_n = (gn < R) ? gn : (R - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wt_ptr + static_cast<int64_t>(safe_n) * K + k_base + ch * 8,
            (gn < R) ? 16 : 0);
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
                     lr_smem_addr<BK>(x_shared[stage], row, ch));
    }
    if constexpr (WeightKN) {
      // FFN value is stored [K,N]. Transpose its 8x8 fragments on load.
      const int address = __cvta_generic_to_shared(lr_smem_addr<BK>(
          w_shared[stage], kp * 16 + (lane & 15), warp_n * 2 + (lane >> 4)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(address));
      return;
    }
    const int n_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(w_shared[stage], n_row, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }

  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][4];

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
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][0], b_buf[cur][1]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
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

  const int g = lane >> 2;
  const int r = lane & 3;
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int col = block_n + (warp_n * 2 + ns) * 8 + 2 * r;
      if constexpr (Groups == 1) {
        float* base = partials + static_cast<int64_t>(blockIdx.z) * M * R + col;
        if (row0 < M) *reinterpret_cast<float2*>(base + row0 * R) = make_float2(acc[m][ns][0], acc[m][ns][1]);
        if (row1 < M) *reinterpret_cast<float2*>(base + row1 * R) = make_float2(acc[m][ns][2], acc[m][ns][3]);
      } else if (col < R) {
        if (row0 < M) {
          *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row0) * R + col) =
              __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
        }
        if (row1 < M) {
          *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row1) * R + col) =
              __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
        }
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
//   group 0: w12   = tanh(w1) @ w2_t^T
//   group 1: a12   = a1       @ a2_t^T
//   group 2: g     = sigmoid(g1) @ g2_t^T
//   group 3: v_out = lerp(v_base, v_first, sigmoid(v0 + v1 @ v2_t^T))
template <int Groups, int BM, int BN, int BK, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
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
  constexpr int THREADS = 128;
  constexpr int M_SUBS = BM / 32;  // 2 M-warps: 1 for BM=32, 2 for BM=64
  constexpr int N_SUBS = BN / 16;  // 2 N-warps: 4 for BN=64 (32 cols/warp = 4x8)
  static_assert(N_SUBS == 4 && BK == 32, "expected BN=64, BK=32");
  constexpr int K_PARTS = BK / 16;  // 2
  constexpr int CHUNKS = BK / 8;    // 4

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
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  __shared__ __align__(128) __half x_shared[STAGES][BM * BK];
  __shared__ __align__(128) __half w_shared[STAGES][BN * BK];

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
      // Load W_t[block_n..block_n+63, k_base..k_base+31] via cp.async.16
      constexpr int w_segs = BN * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wt_ptr + static_cast<int64_t>(block_n + row) * K + k_base + ch * 8,
            16);
      }
      // Load X[block_m..block_m+BM-1, k_base..k_base+31] with fused tanh/sigmoid for groups 0/2
      constexpr int x_segs = BM * CHUNKS;
      if (group == 0 || group == 2) {
#pragma unroll
        for (int idx = tid; idx < x_segs; idx += THREADS) {
          const int row = idx / CHUNKS;
          const int ch = idx & (CHUNKS - 1);
          const int gr = block_m + row;
          uint4 out_v = make_uint4(0, 0, 0, 0);
          if (gr < M) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x_ptr + static_cast<int64_t>(gr) * K + k_base + ch * 8);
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
          const int safe_r = (gr < M) ? gr : (M - 1);
          lr_cp_async_16_z(
              lr_smem_addr<BK>(x_shared[stage], row, ch),
              x_ptr + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
              (gr < M) ? 16 : 0);
        }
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
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(w_shared[stage], warp_n * 32 + n_off, k_ch));
    lr_ldmatrix_x4(b[4], b[5], b[6], b[7],
                   lr_smem_addr<BK>(w_shared[stage], warp_n * 32 + 16 + n_off, k_ch));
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

  const int g = lane >> 2;
  const int r = lane & 3;
  float2 v0_reg[4];
  if (Groups == 4 && group == 3) {
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int col = block_n + (warp_n * 4 + ns) * 8 + 2 * r;
      v0_reg[ns] = __half22float2(__ldg(reinterpret_cast<const __half2*>(v0 + col)));
    }
  }
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int col = block_n + (warp_n * 4 + ns) * 8 + 2 * r;
      if (row0 < M) {
        const int64_t off0 = static_cast<int64_t>(row0) * C + col;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off0));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off0));
          const float g0 = 1.0f / (1.0f + expf(-(v0_reg[ns].x + acc[m][ns][0])));
          const float g1 = 1.0f / (1.0f + expf(-(v0_reg[ns].y + acc[m][ns][1])));
          *reinterpret_cast<__half2*>(y_ptr + off0) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off0) =
              __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
        }
      }
      if (row1 < M) {
        const int64_t off1 = static_cast<int64_t>(row1) * C + col;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off1));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off1));
          const float g0 = 1.0f / (1.0f + expf(-(v0_reg[ns].x + acc[m][ns][2])));
          const float g1 = 1.0f / (1.0f + expf(-(v0_reg[ns].y + acc[m][ns][3])));
          *reinterpret_cast<__half2*>(y_ptr + off1) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off1) =
              __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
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
template <int Groups, int Rows>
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
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (gw < Rw) {
    // group 0
  } else if (gw < Rw + Ra) {
    r = gw - Rw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || gw < Rw + Ra + Rg) {
    r = gw - Rw - Ra;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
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
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
      if (Rows == 1 || m < M) {
        const uint4 xv4 = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
        acc[m] = fma_u4_h2(xv4, wv, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    if (Rows == 1 || m < M) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        *reinterpret_cast<__half*>(y_ptr + static_cast<int64_t>(m) * R + r) = __float2half_rn(s);
      }
    }
  }
}

// Vectorized 16B uint4 8-lane sub-warp GEMV for small-batch (M = 1..8) low-rank output
// projection with fused tanh (group 0), sigmoid (group 2), and vres_gate (group 3).
// Each 8-lane sub-warp reads 128B/iter (1 exact L2 cache line) for 2 consecutive output
// channels (reusing activations & tanh/sigmoid 2x), zero SMEM, zero __syncthreads().
template <int Groups, int Rows>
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
  if (n0 + 1 >= C) return;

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

  const int K8 = K >> 3;
  const uint4* w0_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0) * K);
  const uint4* w1_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0 + 1) * K);

  auto accum_act = [&](const uint4& xv, const uint4& wv0, const uint4& wv1, float& a0, float& a1) {
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
    const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
    const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 xf = __half22float2(xh[p]);
      if (group == 0) {
        xf.x = tanhf(xf.x);
        xf.y = tanhf(xf.y);
      } else {
        xf.x = 1.0f / (1.0f + expf(-xf.x));
        xf.y = 1.0f / (1.0f + expf(-xf.y));
      }
      const float2 w0f = __half22float2(wh0[p]);
      const float2 w1f = __half22float2(wh1[p]);
      a0 = fmaf(xf.x, w0f.x, a0);
      a0 = fmaf(xf.y, w0f.y, a0);
      a1 = fmaf(xf.x, w1f.x, a1);
      a1 = fmaf(xf.y, w1f.y, a1);
    }
  };

  for (int k8 = sl; k8 < K8; k8 += 8) {
    const uint4 wv0 = __ldcs(w0_u4 + k8);
    const uint4 wv1 = __ldcs(w1_u4 + k8);
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
      if (Rows == 1 || m < M) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
        if (group == 0 || group == 2) {
          accum_act(xv, wv0, wv1, acc0[m], acc1[m]);
        } else {
          acc0[m] = fma_u4_h2(xv, wv0, acc0[m]);
          acc1[m] = fma_u4_h2(xv, wv1, acc1[m]);
        }
      }
    }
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

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_t_vres_f16_ntile_scalar_kernel(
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
  for (int k = threadIdx.x; k < K; k += Threads) {
    const float xv = __half2float(*reinterpret_cast<const __half*>(x_row + k));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + k)), acc[j]);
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
        const float vv = __half2float(*reinterpret_cast<const __half*>(v + idx));
        const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + idx));
        const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
        *reinterpret_cast<__half*>(y + idx) = __float2half_rn(vv + (vf - vv) * gate);
      }
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 2) void linear_t_vres_f16_ntile_kernel(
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
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 xv = __half22float2(load_pair(x_row + k));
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
    const float xv = __half2float(*reinterpret_cast<const __half*>(x_row + K - 1));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + K - 1)), acc[j]);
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
        const float vv = __half2float(*reinterpret_cast<const __half*>(v + idx));
        const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + idx));
        const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
        *reinterpret_cast<__half*>(y + idx) = __float2half_rn(vv + (vf - vv) * gate);
      }
    }
  }
}

}  // namespace

void rwkv7_v3a_linear_t_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y) {
  if (K <= 512 && N >= 1024 && M <= 4) {
    if (M == 1) {
      linear_t_f16_ntile_scalar_kernel<128, 2><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, y);
    } else {
      linear_t_f16_ntile_kernel<128, 4><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, y);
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
  cublasHandle_t handle = blas_handle();
  check_cublas(cublasSetStream(handle, stream), "linear_f16 cublasSetStream");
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
  cublasHandle_t handle = blas_handle();
  check_cublas(cublasSetStream(handle, stream), "linear_f16_orig cublasSetStream");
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
    // Only run the one-time micro-benchmark on fixed decode/prefill bucket sizes;
    // arbitrary variable-length hybrid token counts must NEVER synchronize the GPU!
    const bool allow_bench = !capturing && is_lt_autotune_bucket(M);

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

    constexpr int kMaxHeuristics = 16;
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
      cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
      cudaEventCreate(&ev_start);
      cudaEventCreate(&ev_stop);
      auto time_gemm_ex = [&]() -> float {
        auto run_once = [&]() {
          if (trans_a) {
            rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
          } else {
            rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
          }
        };
        run_once();
        cudaEventRecord(ev_start, stream);
        run_once();
        run_once();
        run_once();
        cudaEventRecord(ev_stop, stream);
        if (cudaEventSynchronize(ev_stop) != cudaSuccess) return 1e30f;
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        return ms;
      };

      float best_ms = time_gemm_ex();
      int best_idx = -1;  // -1 => cublasGemmEx
      const int n_eval = std::min(returned, 12);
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
        cudaEventRecord(ev_start, stream);
        cublasStatus_t st = run_lt();
        if (st == CUBLAS_STATUS_SUCCESS) st = run_lt();
        if (st == CUBLAS_STATUS_SUCCESS) st = run_lt();
        cudaEventRecord(ev_stop, stream);
        if (st != CUBLAS_STATUS_SUCCESS || cudaEventSynchronize(ev_stop) != cudaSuccess) {
          (void)cudaGetLastError();
          continue;
        }
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        if (ms < best_ms) {
          best_ms = ms;
          best_idx = i;
        }
      }
      cudaEventDestroy(ev_start);
      cudaEventDestroy(ev_stop);

      if (best_idx < 0) {
        ThreadBlasHandles::destroy_plan(plan);
        plan = LtPlan{};
        plan.use_gemm_ex = true;
      } else {
        plan.algo = heuristics[best_idx].algo;
        plan.required_workspace = heuristics[best_idx].workspaceSize;
        plan.use_gemm_ex = false;
      }
      it = handles.lt_best_plans.emplace(key, plan).first;
    }
  }

  const LtPlan& plan = it->second;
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

template <int Threads, int OutTile, bool Use4>
void linear_orig_row1_exact_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == 1);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  // A sliced output may only be half-aligned; the tiled kernel stores scalars.
  if (OutTile == 2 && (reinterpret_cast<std::uintptr_t>(y) & 3u)) {
    return linear_orig_rows_cfg_launch_impl<Threads, 1, OutTile>(stream, M, K, N, x, weight_orig, y);
  }
  if constexpr (Use4) {
    linear_orig_row1_exact4_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  } else {
    linear_orig_row1_exact_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  }
}

template <int Threads, int OutTile, bool Use4>
void linear_orig_row2_exact_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == 2);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  // A sliced output may only be half-aligned; the tiled kernel stores scalars.
  if (OutTile == 2 && (reinterpret_cast<std::uintptr_t>(y) & 3u)) {
    return linear_orig_rows_cfg_launch_impl<Threads, 2, OutTile>(stream, M, K, N, x, weight_orig, y);
  }
  if constexpr (Use4) {
    linear_orig_row2_exact4_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  } else {
    linear_orig_row2_exact_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  }
}

void rwkv7_v3a_linear_orig_rows_exact_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int out_tile, bool use4, half* y) {
  if (M == 1) {
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_row1_exact_launch_impl<128, 2, false>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 128 && out_tile == 2) return linear_orig_row1_exact_launch_impl<128, 2, true>(stream, M, K, N, x, weight_orig, y);
  }
  if (M == 2) {
    if (use4 && threads == 64 && out_tile == 2) return linear_orig_row2_exact_launch_impl<64, 2, true>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 256 && out_tile == 1) return linear_orig_row2_exact_launch_impl<256, 1, true>(stream, M, K, N, x, weight_orig, y);
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_row2_exact_launch_impl<128, 2, false>(stream, M, K, N, x, weight_orig, y);
  }
  throw std::invalid_argument("unsupported linear_orig_rows_exact_f16 rows/threads/out_tile/use4");
}

void rwkv7_v3a_linear_t_act_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y) {
  if (act == 1) {
    if (M == 1) {
      linear_t_act_f16_ntile_scalar_kernel<128, 2, 1><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
    } else {
      linear_t_act_f16_ntile_kernel<128, 4, 1><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
    }
  } else {
    if (M == 1) {
      linear_t_act_f16_ntile_scalar_kernel<128, 2, 2><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
    } else {
      linear_t_act_f16_ntile_kernel<128, 4, 2><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
    }
  }
}

namespace {
bool projection_mma_supported(bool stable) {
  if (!rwkv7_v3a_lowrank_mma_supported()) return false;
  if (!stable) return true;
  static const bool compiled = []() {
    // A compute_75-only PTX build can also run on a newer GPU, but the
    // SM80 MMA body was compiled out of that image.
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, linear_grouped_mma_kernel<1, 32, 32, 32, 2, 2, 3, 4>) != cudaSuccess)
      return false;
    return attr.ptxVersion >= 80;
  }();
  return compiled;
}

__global__ void sum_dense_partials(const float2* partials, int pairs, int splits, half2* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs) return;
  float2 sum = partials[i];
  for (int j = 1; j < splits; ++j) {
    const float2 v = partials[j * pairs + i];
    sum.x += v.x;
    sum.y += v.y;
  }
  out[i] = __floats2half2_rn(sum.x, sum.y);
}

template<bool WeightKN>
void dense_tiles(cudaStream_t stream, int M, int K, int N, int splits, const half* x,
                 const half* weight, float* partials, half* out) {
  const dim3 grid(N / 32, ceil_div(M, 32), splits);
  linear_grouped_mma_kernel<1, 32, 32, 32, 2, 2, 3, 4, WeightKN>
      <<<grid, 128, 0, stream>>>(M, K, N, 0, 0, 0, x, nullptr, nullptr, nullptr,
          weight, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, partials);
  const int pairs = M * N / 2;
  sum_dense_partials<<<ceil_div(pairs, 256), 256, 0, stream>>>(
      reinterpret_cast<const float2*>(partials), pairs, splits, reinterpret_cast<half2*>(out));
}
}  // namespace

void rwkv7_dense_linear_launch(cudaStream_t stream, int M, int K, int N, const half* x,
                               const half* weight, bool weight_kn, void* workspace,
                               size_t bytes, half* out) {
  // Bound scratch to 65536 FP32 values per row for the 7.2B model.
  // Never vary splits with M, including the last chunk of a long prefill.
  int splits = N >= 32768 ? 1 : (N >= 8192 ? 4 : 16);
  while (splits > 1 && K % (32 * splits)) splits /= 2;
  const size_t capacity = bytes / (sizeof(float) * splits * N);
  if (!capacity || !workspace || K % 32 || N % 32 || !projection_mma_supported(true)) {
    // Older architectures and untiled shapes retain a fixed GEMV per row.
    for (int i = 0; i < M; ++i) {
      if (weight_kn) rwkv7_v3a_linear_f16_launch(stream, 1, K, N, x + i * K, weight, out + i * N);
      else rwkv7_v3a_linear_f16_orig_launch(stream, 1, K, N, x + i * K, weight, out + i * N);
    }
    return;
  }
  while (M > 0) {
    const int rows = static_cast<int>(std::min<size_t>(capacity, M));
    const auto launch = weight_kn ? dense_tiles<true> : dense_tiles<false>;
    launch(stream, rows, K, N, splits, x, weight, static_cast<float*>(workspace), out);
    x += rows * K;
    out += rows * N;
    M -= rows;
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

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, bool stable) {
  if ((stable || M >= 5) && projection_mma_supported(stable) &&
      (K % 64 == 0) && (Rw % 16 == 0) && (Ra % 16 == 0) && (Rg % 16 == 0)) {
    if (M <= 16) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16);
      linear_grouped_mma_kernel<3, 16, 16, 64, 1, 1, 3, 8>
          <<<dim3(n_tiles, 1, 1), 32, 0, stream>>>(
              M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else if (M <= 32) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16);
      linear_grouped_mma_kernel<3, 32, 16, 64, 2, 1, 3, 5>
          <<<dim3(n_tiles, 1, 1), 64, 0, stream>>>(
              M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else if (M <= 64) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16);
      linear_grouped_mma_kernel<3, 64, 16, 64, 4, 1, 3, 3>
          <<<dim3(n_tiles, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else {
      const int n_tiles = ceil_div(Rw, 32) + ceil_div(Ra, 32) + ceil_div(Rg, 32);
      linear_grouped_mma_kernel<3, 64, 32, 64, 2, 2, 3, 2>
          <<<dim3(n_tiles, ceil_div(M, 64), 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    }
    return;
  }
  if (!stable && M >= 1 && M <= 8 && (K % 8 == 0) &&
      (((reinterpret_cast<std::uintptr_t>(xw) | reinterpret_cast<std::uintptr_t>(xa) |
         reinterpret_cast<std::uintptr_t>(xg) | reinterpret_cast<std::uintptr_t>(w1_t) |
         reinterpret_cast<std::uintptr_t>(a1_t) | reinterpret_cast<std::uintptr_t>(g1_t)) & 15u) == 0)) {
    const int blocks = static_cast<int>(ceil_div(Rw + Ra + Rg, 4));
    if (M == 1) {
      linear_wagv_rank_in_vec_kernel<3, 1><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else if (M <= 2) {
      linear_wagv_rank_in_vec_kernel<3, 2><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else if (M <= 4) {
      linear_wagv_rank_in_vec_kernel<3, 4><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    } else {
      linear_wagv_rank_in_vec_kernel<3, 8><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
    }
    return;
  }
  const int Rmax = std::max(Rw, std::max(Ra, Rg));
  if (stable || M <= 1) {
    linear_wag_rank_in_f16_kernel<256><<<dim3(Rmax, M, 3), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rmax, xw, xa, xg, w1_t, a1_t, g1_t, w1, a1, g1);
  } else if (M <= 4) {
    linear_wag_rank_in_f16_rows_kernel<256, 4><<<dim3(Rmax, ceil_div(M, 4), 3), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rmax, xw, xa, xg, w1_t, a1_t, g1_t, w1, a1, g1);
  } else {
    linear_wag_rank_in_f16_rows_kernel<256, 8><<<dim3(Rmax, ceil_div(M, 8), 3), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rmax, xw, xa, xg, w1_t, a1_t, g1_t, w1, a1, g1);
  }
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, bool stable) {
  if ((stable || M >= 5) && projection_mma_supported(stable) &&
      (K % 64 == 0) && (Rw % 16 == 0) && (Ra % 16 == 0) && (Rg % 16 == 0) && (Rv % 16 == 0)) {
    if (M <= 16) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16) + ceil_div(Rv, 16);
      linear_grouped_mma_kernel<4, 16, 16, 64, 1, 1, 3, 8>
          <<<dim3(n_tiles, 1, 1), 32, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 32) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16) + ceil_div(Rv, 16);
      linear_grouped_mma_kernel<4, 32, 16, 64, 2, 1, 3, 5>
          <<<dim3(n_tiles, 1, 1), 64, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 64) {
      const int n_tiles = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16) + ceil_div(Rv, 16);
      linear_grouped_mma_kernel<4, 64, 16, 64, 4, 1, 3, 3>
          <<<dim3(n_tiles, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      const int n_tiles = ceil_div(Rw, 32) + ceil_div(Ra, 32) + ceil_div(Rg, 32) + ceil_div(Rv, 32);
      linear_grouped_mma_kernel<4, 64, 32, 64, 2, 2, 3, 2>
          <<<dim3(n_tiles, ceil_div(M, 64), 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  if (!stable && M >= 1 && M <= 8 && (K % 8 == 0) &&
      (((reinterpret_cast<std::uintptr_t>(xw) | reinterpret_cast<std::uintptr_t>(xa) |
         reinterpret_cast<std::uintptr_t>(xg) | reinterpret_cast<std::uintptr_t>(xv) |
         reinterpret_cast<std::uintptr_t>(w1_t) | reinterpret_cast<std::uintptr_t>(a1_t) |
         reinterpret_cast<std::uintptr_t>(g1_t) | reinterpret_cast<std::uintptr_t>(v1_t)) & 15u) == 0)) {
    const int blocks = static_cast<int>(ceil_div(Rw + Ra + Rg + Rv, 4));
    if (M == 1) {
      linear_wagv_rank_in_vec_kernel<4, 1><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 2) {
      linear_wagv_rank_in_vec_kernel<4, 2><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 4) {
      linear_wagv_rank_in_vec_kernel<4, 4><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      linear_wagv_rank_in_vec_kernel<4, 8><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  const int Rmax = std::max(std::max(Rw, Ra), std::max(Rg, Rv));
  if (stable || M <= 1) {
    linear_wagv_rank_in_f16_kernel<256><<<dim3(Rmax, M, 4), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else if (M <= 4) {
    linear_wagv_rank_in_f16_rows_kernel<256, 4><<<dim3(Rmax, ceil_div(M, 4), 4), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else {
    linear_wagv_rank_in_f16_rows_kernel<256, 8><<<dim3(Rmax, ceil_div(M, 8), 4), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  }
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g, bool stable) {
  if ((stable || M >= 5) && projection_mma_supported(stable) &&
      (C % 64 == 0) && (Kw % 32 == 0) && (Ka % 32 == 0) && (Kg % 32 == 0)) {
    linear_wagv_rank_out_mma_kernel<3, 32, 64, 32, 3, 5>
        <<<dim3(C / 64, ceil_div(M, 32), 3), 128, 0, stream>>>(
            M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
            nullptr, nullptr, nullptr, w, a, g, nullptr);
    return;
  }
  if (!stable && M >= 1 && M <= 8 && (C % 32 == 0) && (Kw % 8 == 0) && (Ka % 8 == 0) && (Kg % 8 == 0) &&
      (((reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(a1) |
         reinterpret_cast<std::uintptr_t>(g1) | reinterpret_cast<std::uintptr_t>(w2_t) |
         reinterpret_cast<std::uintptr_t>(a2_t) | reinterpret_cast<std::uintptr_t>(g2_t)) & 15u) == 0)) {
    const dim3 grid(static_cast<unsigned>(C / 32), 1, 3);
    if (M == 1) {
      linear_wagv_rank_out_vec_kernel<3, 1><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
          nullptr, nullptr, nullptr, w, a, g, nullptr);
    } else if (M <= 2) {
      linear_wagv_rank_out_vec_kernel<3, 2><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
          nullptr, nullptr, nullptr, w, a, g, nullptr);
    } else if (M <= 4) {
      linear_wagv_rank_out_vec_kernel<3, 4><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
          nullptr, nullptr, nullptr, w, a, g, nullptr);
    } else {
      linear_wagv_rank_out_vec_kernel<3, 8><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
          nullptr, nullptr, nullptr, w, a, g, nullptr);
    }
    return;
  }
  if (stable || M <= 1) {
    linear_wag_rank_out_f16_kernel<128, 4><<<dim3(ceil_div(C, 4), M, 3), 128, 0, stream>>>(
        M, C, Kw, Ka, Kg, w1, a1, g1, w2_t, a2_t, g2_t, w, a, g);
  } else if (M <= 4) {
    linear_wag_rank_out_f16_rows_kernel<64, 4, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 4), 3), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, w1, a1, g1, w2_t, a2_t, g2_t, w, a, g);
  } else {
    linear_wag_rank_out_f16_rows_kernel<64, 8, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 8), 3), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, w1, a1, g1, w2_t, a2_t, g2_t, w, a, g);
  }
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool stable) {
  if ((stable || M >= 5) && projection_mma_supported(stable) &&
      (C % 64 == 0) && (Kw % 32 == 0) && (Ka % 32 == 0) && (Kg % 32 == 0) && (Kv % 32 == 0)) {
    linear_wagv_rank_out_mma_kernel<4, 32, 64, 32, 3, 5>
        <<<dim3(C / 64, ceil_div(M, 32), 4), 128, 0, stream>>>(
            M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
            v, v_first, v0, w, a, g, v_out);
    return;
  }
  if (!stable && M >= 1 && M <= 8 && (C % 32 == 0) && (Kw % 8 == 0) && (Ka % 8 == 0) && (Kg % 8 == 0) && (Kv % 8 == 0) &&
      (((reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(a1) |
         reinterpret_cast<std::uintptr_t>(g1) | reinterpret_cast<std::uintptr_t>(v1) |
         reinterpret_cast<std::uintptr_t>(w2_t) | reinterpret_cast<std::uintptr_t>(a2_t) |
         reinterpret_cast<std::uintptr_t>(g2_t) | reinterpret_cast<std::uintptr_t>(v2_t)) & 15u) == 0)) {
    const dim3 grid(static_cast<unsigned>(C / 32), 1, 4);
    if (M == 1) {
      linear_wagv_rank_out_vec_kernel<4, 1><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 2) {
      linear_wagv_rank_out_vec_kernel<4, 2><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 4) {
      linear_wagv_rank_out_vec_kernel<4, 4><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else {
      linear_wagv_rank_out_vec_kernel<4, 8><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    }
    return;
  }
  if (stable || M <= 1) {
    linear_wagv_rank_out_f16_kernel<128, 4><<<dim3(ceil_div(C, 4), M, 4), 128, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else if (M <= 4) {
    linear_wagv_rank_out_f16_rows_kernel<64, 4, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 4), 4), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else {
    linear_wagv_rank_out_f16_rows_kernel<64, 8, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 8), 4), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  }
}

void rwkv7_v3a_linear_t_vres_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y) {
  if (M == 1) {
    linear_t_vres_f16_ntile_scalar_kernel<128, 2><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  } else {
    linear_t_vres_f16_ntile_kernel<128, 4><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  }
}

void rwkv7_batched_linear_f16_launch(cudaStream_t stream, int batches, int M, int K, int N,
                                    const half* x, const half* weight, bool transpose, half* y) {
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle();
  check_cublas(cublasSetStream(handle, stream), "batched linear stream");
  check_cublas(cublasGemmStridedBatchedEx(
      handle, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
      &alpha, weight, CUDA_R_16F, transpose ? K : N, int64_t(K) * N,
      x, CUDA_R_16F, K, int64_t(M) * K,
      &beta, y, CUDA_R_16F, N, int64_t(M) * N, batches,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "batched linear");
}
