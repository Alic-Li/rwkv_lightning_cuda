#include "adapter_producer.hip.hpp"
#include "projection.hip.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include <assert.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <string>
#include "tensor_kernel_utils.hpp"

namespace {

using dtype = half;
using namespace rwkv7_tensor;

struct BlasError : std::runtime_error {
  BlasError(const char* operation, hipblasStatus_t status)
      : std::runtime_error(std::string(operation) + " failed with hipblas status " +
                           std::to_string(static_cast<int>(status))) {}
};

inline void check_hipblas(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS) throw BlasError(what, status);
}

struct LtDescriptors {
  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  ~LtDescriptors() {
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (c) hipblasLtMatrixLayoutDestroy(c);
    if (b) hipblasLtMatrixLayoutDestroy(b);
    if (a) hipblasLtMatrixLayoutDestroy(a);
    if (op) hipblasLtMatmulDescDestroy(op);
  }
};

struct TunedFp16Plan : LtDescriptors {
  bool valid = false;
  bool use_rocblas = false;
};

// Create each handle on first use so the ordinary GEMM also works if Lt initialization fails.
struct ThreadBlasHandles {
  hipblasHandle_t blas = nullptr;
  hipblasLtHandle_t lt = nullptr;
  hipStream_t last_stream = reinterpret_cast<hipStream_t>(~std::uintptr_t(0));
  using PlanKey = std::tuple<int, int, int, std::size_t, int, bool>;
  std::map<PlanKey, std::unique_ptr<LtDescriptors>> plans;
  using F32OutPlanKey = std::tuple<int, int, int, std::size_t>;
  std::map<F32OutPlanKey, std::unique_ptr<LtDescriptors>> f32out_plans;
  using TunedKey = std::tuple<int, int, int, std::size_t, bool>;
  std::map<TunedKey, std::unique_ptr<TunedFp16Plan>> tuned;
  ~ThreadBlasHandles() {
    tuned.clear();
    f32out_plans.clear();
    plans.clear();
    if (lt) hipblasLtDestroy(lt);
    if (blas) hipblasDestroy(blas);
  }
  ThreadBlasHandles() = default;
  ThreadBlasHandles(const ThreadBlasHandles&) = delete;
  ThreadBlasHandles& operator=(const ThreadBlasHandles&) = delete;
};

inline ThreadBlasHandles& thread_blas_handles() {
  int device;
  const auto status = hipGetDevice(&device);
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
  thread_local std::map<int, ThreadBlasHandles> handles;
  return handles.try_emplace(device).first->second;
}

inline hipblasHandle_t blas_handle(hipStream_t stream, const char* what) {
  auto& handles = thread_blas_handles();
  if (!handles.blas) check_hipblas(hipblasCreate(&handles.blas), "hipblasCreate");
  if (handles.last_stream != stream) {
    check_hipblas(hipblasSetStream(handles.blas, stream), what);
    handles.last_stream = stream;
  }
  return handles.blas;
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

template <int Rows, int OutTile>
__global__ __launch_bounds__(256, 2) void linear_wave64_ot_f16_kernel(
    int K, const half* __restrict__ x, const half* __restrict__ w, int N, half* __restrict__ y) {
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int lane = threadIdx.x & 63;
  const int wave_id = (static_cast<int>(blockIdx.x) * 4) + (threadIdx.x >> 6);
  const int n0 = wave_id * OutTile;
  if (n0 >= N) return;
  float sum[Rows][OutTile];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int j = 0; j < OutTile; ++j)
      sum[r][j] = 0.0f;
  for (int k = lane * 8; k < K; k += 512) {
    Half8 xvec[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      xvec[r] = *reinterpret_cast<const Half8*>(x + static_cast<std::size_t>(r) * K + k);
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        const Half8 wvec = *reinterpret_cast<const Half8*>(w + static_cast<std::size_t>(n) * K + k);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            sum[r][j] = fmaf(float(wvec[i]), float(xvec[r][i]), sum[r][j]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float acc = sum[r][j];
#pragma unroll
      for (int offset = 32; offset; offset >>= 1)
        acc += __shfl_down(acc, offset, 64);
      if (lane == 0 && (n0 + j) < N)
        y[static_cast<std::size_t>(r) * N + (n0 + j)] = __float2half_rn(acc);
    }
  }
}

template <int Rows, bool Produce = false>
__global__ void linear_wave64_f16_kernel(int K, const half *x, const half *w, int N, half *y,
                                         rwkv7_server::modeling::ProjectionAdapter adapter) {
  if constexpr (Produce) {
    if (blockIdx.x < adapter.max_rank) {
      rwkv7_server::modeling::write_adapter_rank<false>(adapter, blockIdx.x, K, x);
      return;
    }
  }
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int lane = threadIdx.x % 64;
  const int n = ((blockIdx.x-(Produce?adapter.max_rank:0)) * blockDim.x + threadIdx.x) / 64;
  const bool valid = n < N;
  if (!valid) return;
  float sum[Rows]{};
  for (int k = lane * 8; k < K; k += 64 * 8) {
    const Half8 weights = *reinterpret_cast<const Half8*>(w + static_cast<std::size_t>(n) * K + k);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const Half8 inputs = *reinterpret_cast<const Half8*>(x + r * K + k);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sum[r] = fmaf(float(weights[j]), float(inputs[j]), sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int offset = 32; offset; offset >>= 1)
      sum[r] += __shfl_down(sum[r], offset, 64);
    if (lane == 0) y[r * N + n] = __float2half_rn(sum[r]);
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_row1_exact_f16_kernel(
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
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      y[n0 + j] = __float2half_rn(sum);
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_row1_exact4_f16_kernel(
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
  for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
    const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(x + k));
    const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(x + k + 2));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const dtype* wj = weight_orig + static_cast<int64_t>(n0 + j) * K + k;
      const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(wj));
      const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(wj + 2));
      acc[j] = fmaf(x0.x, w0.x, acc[j]);
      acc[j] = fmaf(x0.y, w0.y, acc[j]);
      acc[j] = fmaf(x1.x, w1.x, acc[j]);
      acc[j] = fmaf(x1.y, w1.y, acc[j]);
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
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      y[n0 + j] = __float2half_rn(sum);
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_row2_exact_f16_kernel(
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
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum0 = 0.0f;
      float sum1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum0 += partial[w][0][j];
        sum1 += partial[w][1][j];
      }
      const int n = n0 + j;
      y[n] = __float2half_rn(sum0);
      y[N + n] = __float2half_rn(sum1);
    }
  }
}

template <int Threads, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_row2_exact4_f16_kernel(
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
  for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
    const float2 x00 = __half22float2(*reinterpret_cast<const __half2*>(x + k));
    const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(x + k + 2));
    const float2 x10 = __half22float2(*reinterpret_cast<const __half2*>(x + K + k));
    const float2 x11 = __half22float2(*reinterpret_cast<const __half2*>(x + K + k + 2));
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const dtype* wj = weight_orig + static_cast<int64_t>(n0 + j) * K + k;
      const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(wj));
      const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(wj + 2));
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
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum0 = 0.0f;
      float sum1 = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum0 += partial[w][0][j];
        sum1 += partial[w][1][j];
      }
      const int n = n0 + j;
      y[n] = __float2half_rn(sum0);
      y[N + n] = __float2half_rn(sum1);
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

// Independent CTAs for the three corrections share the rank-in dispatch.
__device__ void apply_point_tile(const PointCorrections &point, int target, int channels) {
  const auto cell = point.cells[target];
  const int tile = blockIdx.x * 4 + threadIdx.x / 64;
  if (!cell.table || tile * 16 >= channels)
    return;
  const int slot = cell.row_slot ? cell.row_slot[0] : 0;
  if (slot < 0)
    return;
  auto w = cell.table[slot];
  if (!w.d || !w.scale)
    return;
  rwkv7_server::modeling::add_compact_output(w, cell.latent, tile, point.output[target]);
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
    dtype* __restrict__ g1, PointCorrections point) {
  if (blockIdx.z >= 3) { apply_point_tile(point,blockIdx.z-3,K); return; }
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

template <int Threads, bool Verify = false>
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
    dtype* __restrict__ v1, PointCorrections point) {
  if (blockIdx.z >= 4) { apply_point_tile(point,blockIdx.z-4,K); return; }
  const int r = blockIdx.x;
  const int m = Verify ? threadIdx.x / 64 : blockIdx.y;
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
  // One wave per input token, four waves per rank. Each wave reads
  // one aligned 4096-wide FP16 row with eight coalesced vector loads.
  if constexpr (Verify) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    const int lane = threadIdx.x % 64;
    float sum = 0.f;
#pragma unroll
    for (int k = lane * 8; k < 4096; k += 512) {
      const auto a = *reinterpret_cast<const Half8*>(x + m * 4096 + k);
      const auto b = *reinterpret_cast<const Half8*>(wt + r * 4096 + k);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum = fmaf(float(a[j]), float(b[j]), sum);
    }
#pragma unroll
    for (int offset = 32; offset; offset >>= 1) sum += __shfl_down(sum, offset, 64);
    if (!lane) y[m * R + r] = __float2half_rn(sum);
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

// Wave64 multi-row low-rank input projection: y_g[m, r] = dot(x_g[m, :], wt_g[r, :]).
// Each wave64 owns one rank r and reuses coalesced 16-byte Half8 weight loads across RowTile rows.
template <int RowTile, bool HasV>
__global__ __launch_bounds__(256, 2) void linear_wagv_rank_in_wave64_kernel(
    int M, int K, int Rw, int Ra, int Rg, int Rv,
    const dtype* __restrict__ xw, const dtype* __restrict__ xa,
    const dtype* __restrict__ xg, const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t, const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t, const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1, dtype* __restrict__ a1,
    dtype* __restrict__ g1, dtype* __restrict__ v1) {
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int r = static_cast<int>(blockIdx.x) * 4 + wave;
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  const int group = static_cast<int>(blockIdx.z);
  int R = Rw;
  const dtype* x = xw;
  const dtype* wt = w1_t;
  dtype* y = w1;
  if (group == 1) {
    R = Ra; x = xa; wt = a1_t; y = a1;
  } else if (group == 2) {
    R = Rg; x = xg; wt = g1_t; y = g1;
  } else if constexpr (HasV) {
    if (group == 3) {
      R = Rv; x = xv; wt = v1_t; y = v1;
    }
  }
  if (r >= R || m0 >= M) return;

  const int m_cnt = (m0 + RowTile <= M) ? RowTile : (M - m0);
  const dtype* w_row = wt + static_cast<std::size_t>(r) * K;
  float sum[RowTile];
#pragma unroll
  for (int j = 0; j < RowTile; ++j) sum[j] = 0.0f;

  for (int k = lane * 8; k < K; k += 512) {
    const Half8 wv = *reinterpret_cast<const Half8*>(w_row + k);
#pragma unroll
    for (int j = 0; j < RowTile; ++j) {
      if (j < m_cnt) {
        const Half8 xv_vec = *reinterpret_cast<const Half8*>(
            x + static_cast<std::size_t>(m0 + j) * K + k);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sum[j] = fmaf(float(wv[i]), float(xv_vec[i]), sum[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < RowTile; ++j) {
    if (j < m_cnt) {
      float acc = sum[j];
#pragma unroll
      for (int offset = 32; offset; offset >>= 1)
        acc += __shfl_down(acc, offset, 64);
      if (lane == 0) {
        y[static_cast<std::size_t>(m0 + j) * R + r] = __float2half_rn(acc);
      }
    }
  }
}

// Generalized multi-row low-rank output projection with LDS-cached activated inputs
// and fused v_res gating for group == 3. Works for any C > 0 and K <= 512.
template <int RowTile, bool HasV>
__global__ __launch_bounds__(256, 2) void linear_wagv_rank_out_wave64_kernel(
    int M, int C, int Kw, int Ka, int Kg, int Kv,
    const dtype* __restrict__ w1, const dtype* __restrict__ a1,
    const dtype* __restrict__ g1, const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t, const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t, const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v, const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w, dtype* __restrict__ a,
    dtype* __restrict__ g, dtype* __restrict__ v_out) {
  const int group = static_cast<int>(blockIdx.z);
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  if (m0 >= M) return;
  const int m_cnt = (m0 + RowTile <= M) ? RowTile : (M - m0);

  int K = Kw;
  const dtype* x = w1;
  const dtype* wt = w2_t;
  dtype* out = w;
  if (group == 1) {
    K = Ka; x = a1; wt = a2_t; out = a;
  } else if (group == 2) {
    K = Kg; x = g1; wt = g2_t; out = g;
  } else if constexpr (HasV) {
    if (group == 3) {
      K = Kv; x = v1; wt = v2_t; out = v_out;
    }
  }

  __shared__ float inputs[RowTile][512];
  const int total_in = m_cnt * K;
  for (int idx = threadIdx.x; idx < total_in; idx += 256) {
    const int r = idx / K;
    const int k = idx - r * K;
    float z = __half2float(x[static_cast<std::size_t>(m0 + r) * K + k]);
    if (group == 0) z = tanhf(z);
    else if (group == 2) z = 1.0f / (1.0f + expf(-z));
    inputs[r][k] = z;
  }
  __syncthreads();

  const int lane = threadIdx.x & 15;
  const int n = ((static_cast<int>(blockIdx.x) * 256 + threadIdx.x) >> 4) * 2;
  if (n >= C) return;
  const bool has_n1 = (n + 1 < C);

  float acc[RowTile][2];
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
    acc[r][0] = 0.0f;
    acc[r][1] = 0.0f;
  }

  const int K2 = K & ~1;
  const dtype* wt0 = wt + static_cast<std::size_t>(n) * K;
  const dtype* wt1 = has_n1 ? (wt + static_cast<std::size_t>(n + 1) * K) : wt0;
  for (int k = lane * 2; k < K2; k += 32) {
    const float2 p0 = __half22float2(load_pair(wt0 + k));
    const float2 p1 = has_n1 ? __half22float2(load_pair(wt1 + k)) : make_float2(0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      if (r < m_cnt) {
        const float in0 = inputs[r][k];
        const float in1 = inputs[r][k + 1];
        acc[r][0] = fmaf(in0, p0.x, acc[r][0]);
        acc[r][0] = fmaf(in1, p0.y, acc[r][0]);
        if (has_n1) {
          acc[r][1] = fmaf(in0, p1.x, acc[r][1]);
          acc[r][1] = fmaf(in1, p1.y, acc[r][1]);
        }
      }
    }
  }
  if ((K & 1) && lane == 0) {
    const float w0_last = __half2float(wt0[K - 1]);
    const float w1_last = has_n1 ? __half2float(wt1[K - 1]) : 0.0f;
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      if (r < m_cnt) {
        const float in_last = inputs[r][K - 1];
        acc[r][0] = fmaf(in_last, w0_last, acc[r][0]);
        if (has_n1) acc[r][1] = fmaf(in_last, w1_last, acc[r][1]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
    if (r < m_cnt) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float sum = acc[r][j];
#pragma unroll
        for (int delta = 8; delta; delta >>= 1) sum += __shfl_down(sum, delta, 16);
        if (lane == 0 && (j == 0 || has_n1)) {
          const std::size_t idx = static_cast<std::size_t>(m0 + r) * C + (n + j);
          if constexpr (HasV) {
            if (group == 3) {
              const float value = __half2float(v[idx]);
              const float gate = 1.0f / (1.0f + expf(-(__half2float(v0[n + j]) + sum)));
              sum = value + (__half2float(v_first[idx]) - value) * gate;
            }
          }
          out[idx] = __float2half_rn(sum);
        }
      }
    }
  }
}

// A block computes 32 channels of one low-rank projection for all four
// verification tokens. Cache the activated inputs once per block in LDS.
__global__ void verify_rank_out(
    int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2, const half* a2, const half* g2, const half* v2,
    const half* v, const half* first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  constexpr int C = 4096;
  const int group = blockIdx.z;
  const int K = group == 0 ? Kw : group == 1 ? Ka : group == 2 ? Kg : Kv;
  const half* x = group == 0 ? w1 : group == 1 ? a1 : group == 2 ? g1 : v1;
  const half* weight = group == 0 ? w2 : group == 1 ? a2 : group == 2 ? g2 : v2;
  half* out = group == 0 ? w : group == 1 ? a : group == 2 ? g : v_out;
  const int lane = threadIdx.x % 16;
  const int n = (blockIdx.x * blockDim.x + threadIdx.x) / 16 * 2;
  __shared__ float inputs[4][512];
  for (int i = threadIdx.x; i < 4 * K; i += blockDim.x) {
    float z = __half2float(x[i]);
    if (group == 0) z = tanhf(z);
    if (group == 2) z = 1.f / (1.f + expf(-z));
    inputs[i / K][i % K] = z;
  }
  __syncthreads();
  float acc[4][2]{};
  for (int k = lane * 2; k < K; k += 32) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 pair = __half22float2(load_pair(weight + (n + j) * K + k));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[r][j] = fmaf(inputs[r][k], pair.x, acc[r][j]);
        acc[r][j] = fmaf(inputs[r][k + 1], pair.y, acc[r][j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float sum = acc[r][j];
#pragma unroll
      for (int delta = 8; delta; delta >>= 1) sum += __shfl_down(sum, delta, 16);
      if (lane == 0) {
        const int idx = r * C + n + j;
        if (group == 3) {
          const float value = __half2float(v[idx]);
          const float gate = 1.f / (1.f + expf(-(__half2float(v0[n + j]) + sum)));
          sum = value + (__half2float(first[idx]) - value) * gate;
        }
        out[idx] = __float2half_rn(sum);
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
    hipStream_t stream, int M, int K, int N,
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
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  hipblasHandle_t handle = blas_handle(stream, "linear_f16 hipblasSetStream");
  // Row-major y[M,N] = x[M,K] @ weight[K,N] is column-major
  // y^T[N,M] = weight^T[N,K] @ x^T[K,M].
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_N,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight,
      HIP_R_16F,
      N,
      x,
      HIP_R_16F,
      K,
      &beta,
      y,
      HIP_R_16F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16 hipblasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  hipblasHandle_t handle = blas_handle(stream, "linear_f16_orig hipblasSetStream");
  // weight_orig is row-major [N,K], i.e. column-major [K,N].
  // y[M,N] = x[M,K] @ weight_orig[N,K]^T.
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      HIP_R_16F,
      K,
      x,
      HIP_R_16F,
      K,
      &beta,
      y,
      HIP_R_16F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16_orig hipblasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_f32out_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, float* y_f32) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto& handles = thread_blas_handles();
  const ThreadBlasHandles::F32OutPlanKey key(M, K, N, workspace_bytes);
  auto it = handles.f32out_plans.find(key);
  if (it == handles.f32out_plans.end()) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    const bool capturing =
        hipStreamIsCapturing(stream, &capture) == hipSuccess &&
        capture != hipStreamCaptureStatusNone;
    if (!capturing) {
      if (!handles.lt) {
        (void)hipblasLtCreate(&handles.lt);
      }
      if (handles.lt) {
        auto desc = std::make_unique<LtDescriptors>();
        const hipblasOperation_t transa = HIPBLAS_OP_T;
        const hipblasOperation_t transb = HIPBLAS_OP_N;
        bool ok =
            hipblasLtMatmulDescCreate(&desc->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(desc->op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(desc->op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->a, HIP_R_16F, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->b, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->c, HIP_R_32F, N, M, N) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceCreate(&desc->pref) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceSetAttribute(
                desc->pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &workspace_bytes, sizeof(workspace_bytes)) == HIPBLAS_STATUS_SUCCESS;
        if (ok) {
          hipblasLtMatmulHeuristicResult_t heuristics[16]{};
          int returned = 0;
          if (hipblasLtMatmulAlgoGetHeuristic(
                  handles.lt, desc->op, desc->a, desc->b, desc->c, desc->c,
                  desc->pref, 16, heuristics, &returned) == HIPBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
              if (heuristics[i].state == HIPBLAS_STATUS_SUCCESS &&
                  heuristics[i].workspaceSize <= workspace_bytes) {
                desc->algo = heuristics[i].algo;
                it = handles.f32out_plans.emplace(key, std::move(desc)).first;
                break;
              }
            }
          }
        }
      }
    }
  }
  if (it != handles.f32out_plans.end() && it->second && handles.lt) {
    const auto& desc = *it->second;
    if (hipblasLtMatmul(
            handles.lt, desc.op, &alpha, weight_orig, desc.a, x, desc.b,
            &beta, y_f32, desc.c, y_f32, desc.c, &desc.algo,
            workspace, workspace_bytes, stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  hipblasHandle_t handle = blas_handle(stream, "linear_f16_orig_f32out hipblasSetStream");
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      HIP_R_16F,
      K,
      x,
      HIP_R_16F,
      K,
      &beta,
      y_f32,
      HIP_R_32F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16_orig_f32out hipblasGemmEx");
}

void rwkv7_v3a_linear_wave64_f16_launch(
    hipStream_t stream, int M, int K, int N, const half* x, const half* weight, half* y,
    const rwkv7_server::modeling::ProjectionAdapter* adapter) {
  if ((M < 1 || M > 4) || K % 8 != 0)
    throw std::invalid_argument("wave64 linear requires 1..4 rows and K divisible by eight");
  const rwkv7_server::modeling::ProjectionAdapter e =
      adapter ? *adapter : rwkv7_server::modeling::ProjectionAdapter{};
  if (e.latent) {
    if (M != 1)
      throw std::invalid_argument("wave64 adapter producer requires M == 1");
    const int blocks = (N + 3) / 4;
    linear_wave64_f16_kernel<1, true><<<blocks + e.max_rank, 256, 0, stream>>>(K, x, weight, N, y, e);
    return;
  }
  if (M == 1) {
    linear_wave64_f16_kernel<1><<<(N + 3) / 4, 256, 0, stream>>>(K, x, weight, N, y, e);
  } else if (M == 2) {
    linear_wave64_ot_f16_kernel<2, 2><<<(N + 7) / 8, 256, 0, stream>>>(K, x, weight, N, y);
  } else if (M == 3) {
    linear_wave64_ot_f16_kernel<3, 2><<<(N + 7) / 8, 256, 0, stream>>>(K, x, weight, N, y);
  } else {
    linear_wave64_ot_f16_kernel<4, 2><<<(N + 7) / 8, 256, 0, stream>>>(K, x, weight, N, y);
  }
}

void rwkv7_v3a_linear_f16_orig_lt_cfg_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, int algo_index, half* y, bool transpose_weight) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }

  try {
    auto& handles = thread_blas_handles();
    const auto key = std::make_tuple(M, K, N, workspace_bytes, algo_index, transpose_weight);
    auto plan = handles.plans.find(key);
    if (plan == handles.plans.end()) {
      // Lt initialization can allocate GPU memory. A cold capture, including
      // the autotune-disabled path, must use the ordinary BLAS fallback.
      hipStreamCaptureStatus status;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone) {
        if (transpose_weight)
          return rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight_orig, y);
      }
      if (!handles.lt) check_hipblas(hipblasLtCreate(&handles.lt), "hipblasLtCreate");
      auto descriptor = std::make_unique<LtDescriptors>();
      auto& desc = *descriptor;
      check_hipblas(hipblasLtMatmulDescCreate(&desc.op, HIPBLAS_COMPUTE_32F, HIP_R_32F), "linear_f16_orig_lt desc");
      const hipblasOperation_t transa = transpose_weight ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t transb = HIPBLAS_OP_N;
      check_hipblas(hipblasLtMatmulDescSetAttribute(desc.op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "linear_f16_orig_lt transa");
      check_hipblas(hipblasLtMatmulDescSetAttribute(desc.op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "linear_f16_orig_lt transb");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.a, HIP_R_16F, transpose_weight ? K : N,
                                                  transpose_weight ? N : K, transpose_weight ? K : N), "linear_f16_orig_lt a layout");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.b, HIP_R_16F, K, M, K), "linear_f16_orig_lt b layout");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.c, HIP_R_16F, N, M, N), "linear_f16_orig_lt c layout");
      check_hipblas(hipblasLtMatmulPreferenceCreate(&desc.pref), "linear_f16_orig_lt preference");
      check_hipblas(hipblasLtMatmulPreferenceSetAttribute(desc.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                   "linear_f16_orig_lt workspace");

      hipblasLtMatmulHeuristicResult_t heuristics[64];
      int returned = 0;
      check_hipblas(hipblasLtMatmulAlgoGetHeuristic(
          handles.lt, desc.op, desc.a, desc.b, desc.c, desc.c, desc.pref,
          64, heuristics, &returned), "linear_f16_orig_lt heuristic");
      if (returned <= 0) {
        throw BlasError("linear_f16_orig_lt found no algorithm", HIPBLAS_STATUS_NOT_SUPPORTED);
      }
      const int selected_algo = (algo_index >= 0 && algo_index < returned) ? algo_index : 0;

      const auto& candidate = heuristics[selected_algo];
      check_hipblas(candidate.state, "linear_f16_orig_lt candidate");
      if (candidate.workspaceSize > workspace_bytes || (candidate.workspaceSize && !workspace))
        throw BlasError("linear_f16_orig_lt workspace", HIPBLAS_STATUS_NOT_SUPPORTED);

      desc.algo = candidate.algo;
      if (handles.plans.size() >= 128) handles.plans.clear();
      plan = handles.plans.emplace(key, std::move(descriptor)).first;
    }
    const auto& desc = *plan->second;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_hipblas(hipblasLtMatmul(
        handles.lt,
        desc.op,
        &alpha,
        weight_orig,
        desc.a,
        x,
        desc.b,
        &beta,
        y,
        desc.c,
        y,
        desc.c,
        &desc.algo,
        workspace,
        workspace_bytes,
        stream),
        "linear_f16_orig_lt matmul");
  } catch (const BlasError& lt_error) {
    // Both implementations overwrite y (beta=0) on the caller's stream.
    static thread_local bool reported = false;
    if (!reported) {
      std::fprintf(stderr, "%s; retrying GEMM M=%d K=%d N=%d algo_index=%d workspace=%zu\n",
                   lt_error.what(), M, K, N, algo_index, workspace_bytes);
      reported = true;
    }
    try {
      if (transpose_weight)
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      else
        rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight_orig, y);
    } catch (const BlasError& gemm_error) {
      throw std::runtime_error(std::string(lt_error.what()) + "; fallback " + gemm_error.what() +
                               " (M=" + std::to_string(M) + " K=" + std::to_string(K) +
                               " N=" + std::to_string(N) + ")");
    }
  }
}

void rwkv7_v3a_linear_f16_orig_tuned_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y,
    bool transpose_weight) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  auto fallback_blas = [&]() {
    if (transpose_weight)
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
    else
      rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight_orig, y);
  };
  auto& handles = thread_blas_handles();
  const std::size_t ws_cap = workspace ? workspace_bytes : 0;
  const auto key = std::make_tuple(M, K, N, ws_cap, transpose_weight);
  auto it = handles.tuned.find(key);
  if (it == handles.tuned.end()) {
    // Capture can replay an existing plan, but a cold miss must not time
    // kernels, initialize Lt or read the disk cache on the capturing stream.
    hipStreamCaptureStatus status;
    if ((M > 64 && M % 32 != 0) ||
        hipStreamIsCapturing(stream, &status) != hipSuccess ||
        status != hipStreamCaptureStatusNone ||
        (!handles.lt && hipblasLtCreate(&handles.lt) != HIPBLAS_STATUS_SUCCESS)) {
      fallback_blas();
      return;
    }
    const auto lt = handles.lt;
    auto plan_ptr = std::make_unique<TunedFp16Plan>();
    auto& plan = *plan_ptr;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const hipblasOperation_t transa = transpose_weight ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t transb = HIPBLAS_OP_N;
    const int lda = transpose_weight ? K : N;
    const std::uint64_t a_rows = static_cast<std::uint64_t>(transpose_weight ? K : N);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(transpose_weight ? N : K);

    bool desc_ok =
        hipblasLtMatmulDescCreate(&plan.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.a, HIP_R_16F, a_rows, a_cols, lda) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.b, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.c, HIP_R_16F, N, M, N) == HIPBLAS_STATUS_SUCCESS;

    const rwkv_hip_gemm_cache::Key cache_key{
        2u, M, N, K, lda, K, transpose_weight ? 1u : 0u};
    bool restored = false;
    if (desc_ok) {
      restored = rwkv_hip_gemm_cache::lookup_and_restore(
          lt, cache_key, plan.op, &alpha, plan.a, plan.b, &beta, plan.c,
          ws_cap, plan.algo, plan.use_rocblas);
      if (restored) {
        plan.valid = true;
      }
    }

    if (desc_ok && !restored) {
      hipblasLtMatmulPreference_t pref = nullptr;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap)) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulAlgoGetHeuristic(
              lt, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 16, res, &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        float best_ms = 1e30f;
        int best_cand = -1;
        bool pick_rocblas = false;
        hipEvent_t e0 = nullptr, e1 = nullptr;
        if (hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
          // Warm up GPU clocks before timing any candidate, then take the minimum
          // across 3 independent bursts of 6 repeats so neither cold DPM clocks nor
          // a single KFD/OS scheduling hiccup can mis-rank rocBLAS vs hipBLASLt.
          auto& th = thread_blas_handles();
          if (!th.blas) check_hipblas(hipblasCreate(&th.blas), "hipblasCreate");
          hipblasHandle_t bh = th.blas;
          bool stream_ok = (th.last_stream == stream);
          if (!stream_ok && hipblasSetStream(bh, stream) == HIPBLAS_STATUS_SUCCESS) {
            th.last_stream = stream;
            stream_ok = true;
          }
          if (stream_ok) {
            for (int w = 0; w < 8; ++w) {
              if (hipblasGemmEx(bh, transa, transb, N, M, K, &alpha,
                                weight_orig, HIP_R_16F, lda, x, HIP_R_16F, K, &beta,
                                y, HIP_R_16F, N, HIPBLAS_COMPUTE_32F,
                                HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) break;
            }
            (void)hipStreamSynchronize(stream);
          }
          constexpr int kBursts = 3;
          constexpr int kRepeats = 6;
          auto measure = [&](auto launch, int index) {
            for (int w = 0; w < 2; ++w) {
              if (launch() != HIPBLAS_STATUS_SUCCESS) return;
            }
            if (hipStreamSynchronize(stream) != hipSuccess) return;
            float cand_best = 1e30f;
            for (int b = 0; b < kBursts; ++b) {
              if (hipEventRecord(e0, stream) != hipSuccess) return;
              for (int repeat = 0; repeat < kRepeats; ++repeat) {
                if (launch() != HIPBLAS_STATUS_SUCCESS) return;
              }
              float ms = 0;
              if (hipEventRecord(e1, stream) != hipSuccess ||
                  hipEventSynchronize(e1) != hipSuccess ||
                  hipEventElapsedTime(&ms, e0, e1) != hipSuccess ||
                  !(ms > 0.0f)) return;
              if (ms < cand_best) cand_best = ms;
            }
            if (cand_best < best_ms) {
              best_ms = cand_best;
              best_cand = index;
              pick_rocblas = index < 0;
            }
          };
          for (int cand = 0; cand < found; ++cand) {
            if (res[cand].state != HIPBLAS_STATUS_SUCCESS ||
                res[cand].workspaceSize > ws_cap) continue;
            measure([&] {
              return hipblasLtMatmul(lt, plan.op, &alpha, weight_orig, plan.a, x,
                                     plan.b, &beta, y, plan.c, y, plan.c,
                                     &res[cand].algo, workspace, ws_cap, stream);
            }, cand);
          }
          if (stream_ok) {
            measure([&] {
              return hipblasGemmEx(bh, transa, transb, N, M, K, &alpha,
                                   weight_orig, HIP_R_16F, lda, x, HIP_R_16F, K, &beta,
                                   y, HIP_R_16F, N, HIPBLAS_COMPUTE_32F,
                                   HIPBLAS_GEMM_DEFAULT);
            }, -1);
          }
        }
        if (e0) (void)hipEventDestroy(e0);
        if (e1) (void)hipEventDestroy(e1);
        if (best_cand >= 0 || pick_rocblas) {
          if (best_cand >= 0) plan.algo = res[best_cand].algo;
          plan.use_rocblas = pick_rocblas;
          plan.valid = true;
          rwkv_hip_gemm_cache::insert(
              lt, cache_key, plan.algo, plan.use_rocblas, best_ms / 6.0f);
        }
      }
      if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
    }

    if (handles.tuned.size() >= 512) handles.tuned.clear();
    it = handles.tuned.emplace(key, std::move(plan_ptr)).first;
  }

  const auto& plan = *it->second;
  if (plan.valid && !plan.use_rocblas) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (hipblasLtMatmul(handles.lt, plan.op, &alpha, weight_orig, plan.a, x, plan.b,
                        &beta, y, plan.c, y, plan.c, &plan.algo,
                        workspace, ws_cap, stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  fallback_blas();
}

template <int RowTile, int OutTile>
void linear_orig_rows_launch_impl(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<128, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), 128, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

template <int Threads, int RowTile, int OutTile>
void linear_orig_rows_cfg_launch_impl(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<Threads, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), Threads, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_orig_rows_f16_launch(
    hipStream_t stream, int M, int K, int N,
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
    hipStream_t stream, int M, int K, int N,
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
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == 1);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  if constexpr (Use4) {
    linear_orig_row1_exact4_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  } else {
    linear_orig_row1_exact_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  }
}

template <int Threads, int OutTile, bool Use4>
void linear_orig_row2_exact_launch_impl(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == 2);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  if constexpr (Use4) {
    linear_orig_row2_exact4_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  } else {
    linear_orig_row2_exact_f16_kernel<Threads, OutTile><<<N / OutTile, Threads, 0, stream>>>(K, N, x, weight_orig, y);
  }
}

void rwkv7_v3a_linear_orig_rows_exact_f16_launch(
    hipStream_t stream, int M, int K, int N,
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
    hipStream_t stream, int M, int K, int N,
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

inline bool aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

template <bool HasV>
void launch_wagv_rank_in_wave64(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1) {
  const int Rmax = HasV ? std::max({Rw, Ra, Rg, Rv}) : std::max({Rw, Ra, Rg});
  const int gx = static_cast<int>(ceil_div(Rmax, 4));
  const int gz = HasV ? 4 : 3;
  auto run = [&](auto row_tile_tag) {
    constexpr int RT = decltype(row_tile_tag)::value;
    linear_wagv_rank_in_wave64_kernel<RT, HasV>
        <<<dim3(gx, static_cast<unsigned>(ceil_div(M, RT)), gz), 256, 0, stream>>>(
            M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  };
  if (M == 1) run(std::integral_constant<int, 1>{});
  else if (M == 2) run(std::integral_constant<int, 2>{});
  else if (M == 3) run(std::integral_constant<int, 3>{});
  else if (M <= 4) run(std::integral_constant<int, 4>{});
  else if (M <= 6) run(std::integral_constant<int, 6>{});
  else run(std::integral_constant<int, 8>{});
}

template <bool HasV>
void launch_wagv_rank_out_wave64(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  const int gx = static_cast<int>(ceil_div(C, 32));
  const int gz = HasV ? 4 : 3;
  auto run = [&](auto row_tile_tag) {
    constexpr int RT = decltype(row_tile_tag)::value;
    linear_wagv_rank_out_wave64_kernel<RT, HasV>
        <<<dim3(gx, static_cast<unsigned>(ceil_div(M, RT)), gz), 256, 0, stream>>>(
            M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
            v, v_first, v0, w, a, g, v_out);
  };
  if (M == 1) run(std::integral_constant<int, 1>{});
  else if (M == 2) run(std::integral_constant<int, 2>{});
  else if (M == 3) run(std::integral_constant<int, 3>{});
  else if (M <= 4) run(std::integral_constant<int, 4>{});
  else if (M <= 6) run(std::integral_constant<int, 6>{});
  else run(std::integral_constant<int, 8>{});
}

}  // namespace

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, const PointCorrections *point, bool gfx90a) {
  if (gfx90a && !point && (K & 7) == 0 &&
      aligned16(xw) && aligned16(xa) && aligned16(xg) &&
      aligned16(w1_t) && aligned16(a1_t) && aligned16(g1_t)) {
    launch_wagv_rank_in_wave64<false>(stream, M, K, Rw, Ra, Rg, 0,
                                      xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr,
                                      w1, a1, g1, nullptr);
    return;
  }
  const int Rmax = std::max(Rw, std::max(Ra, Rg));
  linear_wag_rank_in_f16_kernel<256><<<dim3(point ? std::max(Rmax,int(ceil_div(K,64))) : Rmax, M, point ? 6 : 3), 256, 0, stream>>>(
      M, K, Rw, Ra, Rg, Rmax, xw, xa, xg, w1_t, a1_t, g1_t, w1, a1, g1, point ? *point : PointCorrections{});
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, const PointCorrections *point, bool verify4, bool gfx90a) {
  const int Rmax = std::max(std::max(Rw, Ra), std::max(Rg, Rv));
  if (verify4 && M == 4 && K == 4096 && !point) {
    linear_wagv_rank_in_f16_kernel<256, true><<<dim3(Rmax, 1, 4), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1, {});
    return;
  }
  if (gfx90a && !point && (K & 7) == 0 &&
      aligned16(xw) && aligned16(xa) && aligned16(xg) && aligned16(xv) &&
      aligned16(w1_t) && aligned16(a1_t) && aligned16(g1_t) && aligned16(v1_t)) {
    launch_wagv_rank_in_wave64<true>(stream, M, K, Rw, Ra, Rg, Rv,
                                     xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t,
                                     w1, a1, g1, v1);
    return;
  }
  linear_wagv_rank_in_f16_kernel<256><<<dim3(point ? std::max(Rmax,int(ceil_div(K,64))) : Rmax, M, point ? 7 : 4), 256, 0, stream>>>(
      M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1, point ? *point : PointCorrections{});
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g, bool gfx90a) {
  if (gfx90a && std::max({Kw, Ka, Kg}) <= 512) {
    launch_wagv_rank_out_wave64<false>(stream, M, C, Kw, Ka, Kg, 0,
                                       w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
                                       nullptr, nullptr, nullptr, w, a, g, nullptr);
    return;
  }
  linear_wag_rank_out_f16_kernel<128, 4><<<dim3(ceil_div(C, 4), M, 3), 128, 0, stream>>>(
      M, C, Kw, Ka, Kg, w1, a1, g1, w2_t, a2_t, g2_t, w, a, g);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool wave64, bool gfx90a) {
  if (wave64 && M == 4 && C == 4096 && (Kw | Ka | Kg | Kv) % 32 == 0 &&
      std::max({Kw, Ka, Kg, Kv}) <= 512) {
    verify_rank_out<<<dim3(128, 1, 4), 256, 0, stream>>>(
        Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
    return;
  }
  if (gfx90a && std::max({Kw, Ka, Kg, Kv}) <= 512) {
    launch_wagv_rank_out_wave64<true>(stream, M, C, Kw, Ka, Kg, Kv,
                                      w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                                      v, v_first, v0, w, a, g, v_out);
    return;
  }
  linear_wagv_rank_out_f16_kernel<128, 4><<<dim3(ceil_div(C, 4), M, 4), 128, 0, stream>>>(
      M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
}

void rwkv7_v3a_linear_t_vres_f16_launch(
    hipStream_t stream, int M, int K, int N,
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

void rwkv7_batched_linear_f16_launch(hipStream_t stream, int batches, int M, int K, int N,
                                    const half* x, const half* weight, bool transpose, half* y) {
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "batched linear stream");
  check_hipblas(hipblasGemmStridedBatchedEx(
      handle, transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K,
      &alpha, weight, HIP_R_16F, transpose ? K : N, int64_t(K) * N,
      x, HIP_R_16F, K, int64_t(M) * K,
      &beta, y, HIP_R_16F, N, int64_t(M) * N, batches,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "batched linear");
}

// Split a four-token NK projection into independent column groups.
// All groups read the same X and write disjoint slices of each output row.
void rwkv7_mtp_linear4_launch(hipStream_t stream, int N, const half* x, const half* weight, half* y) {
  constexpr int K = 4096;
  const int groups = N == 16384 ? 8 : 16;
  const int width = N / groups;
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "MTP linear stream");
  check_hipblas(hipblasGemmStridedBatchedEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, width, 4, K,
      &alpha, weight, HIP_R_16F, K, int64_t(K) * width,
      x, HIP_R_16F, K, 0,
      &beta, y, HIP_R_16F, N, width, groups,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "MTP four-row projection");
}
