#include "rwkv_w8a16.cuh"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <mma.h>

namespace {

using namespace nvcuda;

int current_device() {
  int device;
  const cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return device;
}

const W8A16DeviceInfo& cached_device_info() {
  thread_local std::map<int, W8A16DeviceInfo> devices;
  const int device = current_device();
  auto it = devices.find(device);
  if (it == devices.end()) {
    cudaDeviceProp properties{};
    const cudaError_t status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    W8A16DeviceInfo result{};
    result.sm_count = properties.multiProcessorCount;
    result.compute_major = properties.major;
    std::snprintf(result.name, sizeof(result.name), "%s", properties.name);
    it = devices.emplace(device, result).first;
  }
  return it->second;
}

// Runtime attributes belong to the current device. Thread-local bookkeeping
// avoids a host data race; concurrent CUDA attribute calls set the same value.
template <class Kernel>
void configure_shared_memory(Kernel kernel, std::size_t bytes) {
  thread_local std::set<std::pair<int, const void*>> configured;
  const auto key = std::make_pair(current_device(), reinterpret_cast<const void*>(kernel));
  if (configured.count(key)) return;
  const cudaError_t status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  configured.insert(key);
}

struct W8A16TuneKey {
  int device;
  int K;
  int N;
  int layout;
  int m_bucket;

  bool operator<(const W8A16TuneKey& other) const {
    if (device != other.device) return device < other.device;
    if (K != other.K) return K < other.K;
    if (N != other.N) return N < other.N;
    if (layout != other.layout) return layout < other.layout;
    return m_bucket < other.m_bucket;
  }
};

std::mutex g_tuning_mutex;
std::map<W8A16TuneKey, int> g_tuning_splits;
std::atomic<std::uint64_t> g_tuning_epoch{1};

struct W8A16FlatTuneEntry {
  int K;
  int N;
  int layout;
  int m_bucket;
  int split_k;
};

int tune_m_bucket(int M) {
  if (M <= 8) return 8;
  if (M <= 16) return 16;
  if (M <= 32) return 32;
  if (M <= 64) return 64;
  if (M <= 128) return 128;
  return 0;
}

int layout_key(W8BLayout layout) {
  return static_cast<int>(layout);
}

int lookup_tuned_split(int K, int N, W8BLayout layout, int M) {
  const int m_bucket = tune_m_bucket(M);
  if (m_bucket == 0) return 0;
  struct ThreadTuneCache {
    std::uint64_t epoch = 0;
    int device = -1;
    std::vector<W8A16FlatTuneEntry> entries;
  };
  thread_local ThreadTuneCache cache;
  const std::uint64_t cur_epoch = g_tuning_epoch.load(std::memory_order_acquire);
  const int dev = current_device();
  if (cache.epoch != cur_epoch || cache.device != dev) {
    std::lock_guard<std::mutex> lock(g_tuning_mutex);
    cache.entries.clear();
    for (const auto& kv : g_tuning_splits) {
      if (kv.first.device == dev) {
        cache.entries.push_back(
            {kv.first.K, kv.first.N, kv.first.layout, kv.first.m_bucket, kv.second});
      }
    }
    cache.device = dev;
    cache.epoch = cur_epoch;
  }
  const int lk = layout_key(layout);
  for (const auto& e : cache.entries) {
    if (e.K == K && e.N == N && e.layout == lk && e.m_bucket == m_bucket) {
      return e.split_k;
    }
  }
  return 0;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ std::int8_t int4_byte(const int4& value, int index) {
  return reinterpret_cast<const std::int8_t*>(&value)[index];
}

template <int BLOCK_N, int BLOCK_K>
union W8WeightTile {
  half nk[BLOCK_N][BLOCK_K];
  half kn[BLOCK_K][BLOCK_N];
};

template <int BLOCK_N, int BLOCK_K, bool Async>
struct W8QTileStorage {};

template <int BLOCK_N, int BLOCK_K>
struct W8QTileStorage<BLOCK_N, BLOCK_K, true> {
  alignas(16) std::int8_t data[BLOCK_N * BLOCK_K];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_16(void* shared_ptr, const void* global_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_address), "l"(global_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
#else
__device__ __forceinline__ void cp_async_16(void* shared_ptr, const void* global_ptr) {
  *reinterpret_cast<int4*>(shared_ptr) = *reinterpret_cast<const int4*>(global_ptr);
}

__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void cp_async_wait() {}
#endif

template <int BLOCK_N, int BLOCK_K, W8BLayout Layout, int Threads>
__device__ __forceinline__ void prefetch_q_tile(
    std::int8_t* q_tile,
    int block_k,
    int block_n,
    int K,
    int N,
    const std::int8_t* weight,
    int tid) {
  for (int vector_index = tid; vector_index < (BLOCK_N * BLOCK_K) / 16; vector_index += Threads) {
    const int first = vector_index * 16;
    int n;
    int k;
    if constexpr (Layout == W8BLayout::NK) {
      n = first / BLOCK_K;
      k = first - n * BLOCK_K;
      cp_async_16(q_tile + first,
                  weight + static_cast<std::int64_t>(block_n + n) * K + block_k + k);
    } else {
      k = first / BLOCK_N;
      n = first - k * BLOCK_N;
      cp_async_16(q_tile + first,
                  weight + static_cast<std::int64_t>(block_k + k) * N + block_n + n);
    }
  }
  cp_async_commit();
}

template <int BLOCK_N, int BLOCK_K, W8BLayout Layout, int Threads>
__device__ __forceinline__ void convert_q_tile(
    const std::int8_t* q_tile,
    W8WeightTile<BLOCK_N, BLOCK_K>& weight_tile,
    int tid) {
  for (int vector_index = tid; vector_index < (BLOCK_N * BLOCK_K) / 16; vector_index += Threads) {
    const int first = vector_index * 16;
    const int4 q = *reinterpret_cast<const int4*>(q_tile + first);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q_index = first + i * 2;
      int qn;
      int qk;
      if constexpr (Layout == W8BLayout::NK) {
        qn = q_index / BLOCK_K;
        qk = q_index - qn * BLOCK_K;
      } else {
        qn = q_index / BLOCK_N;
        qk = q_index - qn * BLOCK_N;
      }
      half* tile_value = Layout == W8BLayout::NK ? &weight_tile.nk[qn][qk] : &weight_tile.kn[qn][qk];
      *reinterpret_cast<half2*>(tile_value) =
          __halves2half2(__int2half_rn(static_cast<int>(int4_byte(q, i * 2))),
                         __int2half_rn(static_cast<int>(int4_byte(q, i * 2 + 1))));
    }
  }
}

template <int Threads, int OutTile, int MaxM>
__global__ __launch_bounds__(Threads, 4) void w8a16_gemv_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ y) {
  const int n0 = static_cast<int>(blockIdx.x) * OutTile;
  float acc[MaxM][OutTile];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) acc[m][j] = 0.0f;
  }

  for (int k0 = static_cast<int>(threadIdx.x) * 16; k0 < K; k0 += Threads * 16) {
    int4 w[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      w[j] = *reinterpret_cast<const int4*>(weight + static_cast<std::int64_t>(n0 + j) * K + k0);
    }
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (m < M) {
        const int4 x0 = *reinterpret_cast<const int4*>(x + static_cast<std::int64_t>(m) * K + k0);
        const int4 x1 = *reinterpret_cast<const int4*>(x + static_cast<std::int64_t>(m) * K + k0 + 8);
        const half* x0h = reinterpret_cast<const half*>(&x0);
        const half* x1h = reinterpret_cast<const half*>(&x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float xv = __half2float(x0h[i]);
#pragma unroll
          for (int j = 0; j < OutTile; ++j) {
            acc[m][j] = fmaf(xv, static_cast<float>(int4_byte(w[j], i)), acc[m][j]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float xv = __half2float(x1h[i]);
#pragma unroll
          for (int j = 0; j < OutTile; ++j) {
            acc[m][j] = fmaf(xv, static_cast<float>(int4_byte(w[j], i + 8)), acc[m][j]);
          }
        }
      }
    }
  }

  __shared__ float partial[Threads / 32][MaxM][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const float sum = warp_sum(acc[m][j]);
      if (lane == 0) partial[warp][m][j] = sum;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (m >= M) break;
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) sum += partial[w][m][j];
        y[static_cast<std::int64_t>(m) * N + n0 + j] =
            __float2half_rn(sum * __half2float(scales[n0 + j]));
      }
    }
  }
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, W8BLayout Layout, int THREADS, bool Async>
__global__ __launch_bounds__(THREADS, 2) void w8a16_gemm_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ y) {
  constexpr int WARP_M_TILES = BLOCK_M == 64 ? 2 : 1;
  constexpr int WARP_N_TILES = BLOCK_N == 128 ? 2 : (BLOCK_M >= 32 ? 2 : 1);
  constexpr int WARPS_M = BLOCK_M / (16 * WARP_M_TILES);
  constexpr int WARPS_N = BLOCK_N / (16 * WARP_N_TILES);
  constexpr int OUTPUT_N = BLOCK_N == 128 ? 64 : BLOCK_N;
  constexpr int GROUP_WARPS = BLOCK_N == 128 ? WARPS_N / 2 : WARPS_N;
  static_assert(THREADS == WARPS_M * WARPS_N * 32, "WMMA tile requires one warp per tile group");
  __shared__ half x_tile[BLOCK_M][BLOCK_K];
  __shared__ W8WeightTile<BLOCK_N, BLOCK_K> weight_tile;
  __shared__ float output_tile[BLOCK_M][OUTPUT_N];
  __shared__ W8QTileStorage<BLOCK_N, BLOCK_K, Async> q_storage;

  const int block_m = static_cast<int>(blockIdx.y) * BLOCK_M;
  const int block_n = static_cast<int>(blockIdx.x) * BLOCK_N;
  const int tid = threadIdx.x;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WARP_M_TILES][WARP_N_TILES];
#pragma unroll
  for (int wm = 0; wm < WARP_M_TILES; ++wm)
#pragma unroll
    for (int wn = 0; wn < WARP_N_TILES; ++wn) wmma::fill_fragment(acc[wm][wn], 0.0f);

  if constexpr (Async) {
    prefetch_q_tile<BLOCK_N, BLOCK_K, Layout, THREADS>(
        q_storage.data, 0, block_n, K, N, weight, tid);
    cp_async_wait();
    __syncthreads();
    convert_q_tile<BLOCK_N, BLOCK_K, Layout, THREADS>(q_storage.data, weight_tile, tid);
    __syncthreads();
  }

  for (int block_k = 0; block_k < K; block_k += BLOCK_K) {
    for (int index = tid; index < (BLOCK_M * BLOCK_K) / 2; index += THREADS) {
      const int m = index / (BLOCK_K / 2);
      const int k = (index - m * (BLOCK_K / 2)) * 2;
      const int global_m = block_m + m;
      *reinterpret_cast<half2*>(&x_tile[m][k]) =
          global_m < M ? *reinterpret_cast<const half2*>(x + static_cast<std::int64_t>(global_m) * K + block_k + k)
                       : __float2half2_rn(0.0f);
    }
    if constexpr (!Async) {
    for (int vector_index = tid; vector_index < (BLOCK_N * BLOCK_K) / 16; vector_index += THREADS) {
      const int first = vector_index * 16;
      int n;
      int k;
      if constexpr (Layout == W8BLayout::NK) {
        n = first / BLOCK_K;
        k = first - n * BLOCK_K;
      } else {
        k = first / BLOCK_N;
        n = first - k * BLOCK_N;
      }
      const int global_n = block_n + n;
      const int global_k = block_k + k;
      int4 q;
      if constexpr (Layout == W8BLayout::NK) {
        q = *reinterpret_cast<const int4*>(weight + static_cast<std::int64_t>(global_n) * K + global_k);
      } else {
        q = *reinterpret_cast<const int4*>(weight + static_cast<std::int64_t>(global_k) * N + global_n);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q_index = first + i * 2;
        int qn;
        int qk;
        if constexpr (Layout == W8BLayout::NK) {
          qn = q_index / BLOCK_K;
          qk = q_index - qn * BLOCK_K;
        } else {
          qn = q_index / BLOCK_N;
          qk = q_index - qn * BLOCK_N;
        }
        half* tile_value = Layout == W8BLayout::NK ? &weight_tile.nk[qn][qk] : &weight_tile.kn[qn][qk];
        *reinterpret_cast<half2*>(tile_value) =
            __halves2half2(__int2half_rn(static_cast<int>(int4_byte(q, i * 2))),
                           __int2half_rn(static_cast<int>(int4_byte(q, i * 2 + 1))));
      }
    }
    }
    if constexpr (Async) {
      if (block_k + BLOCK_K < K) {
        prefetch_q_tile<BLOCK_N, BLOCK_K, Layout, THREADS>(
            q_storage.data, block_k + BLOCK_K,
            block_n, K, N, weight, tid);
      }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    if constexpr (Layout == W8BLayout::NK) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[WARP_M_TILES];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[WARP_N_TILES];
#pragma unroll
      for (int kk = 0; kk < BLOCK_K; kk += 16) {
#pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {
          wmma::load_matrix_sync(a_frag[wm], &x_tile[(warp_m * WARP_M_TILES + wm) * 16][kk], BLOCK_K);
        }
#pragma unroll
        for (int wn = 0; wn < WARP_N_TILES; ++wn) {
          wmma::load_matrix_sync(b_frag[wn], &weight_tile.nk[(warp_n * WARP_N_TILES + wn) * 16][kk], BLOCK_K);
        }
#pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {
#pragma unroll
          for (int wn = 0; wn < WARP_N_TILES; ++wn) {
            wmma::mma_sync(acc[wm][wn], a_frag[wm], b_frag[wn], acc[wm][wn]);
          }
        }
      }
    } else {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[WARP_M_TILES];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag[WARP_N_TILES];
#pragma unroll
      for (int kk = 0; kk < BLOCK_K; kk += 16) {
#pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {
          wmma::load_matrix_sync(a_frag[wm], &x_tile[(warp_m * WARP_M_TILES + wm) * 16][kk], BLOCK_K);
        }
#pragma unroll
        for (int wn = 0; wn < WARP_N_TILES; ++wn) {
          wmma::load_matrix_sync(b_frag[wn], &weight_tile.kn[kk][(warp_n * WARP_N_TILES + wn) * 16], BLOCK_N);
        }
#pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {
#pragma unroll
          for (int wn = 0; wn < WARP_N_TILES; ++wn) {
            wmma::mma_sync(acc[wm][wn], a_frag[wm], b_frag[wn], acc[wm][wn]);
          }
        }
      }
    }
    __syncthreads();
    if constexpr (Async) {
      if (block_k + BLOCK_K < K) {
        cp_async_wait();
        __syncthreads();
        convert_q_tile<BLOCK_N, BLOCK_K, Layout, THREADS>(
            q_storage.data, weight_tile, tid);
        __syncthreads();
      }
    }
  }

  const int warp = tid >> 5;
  const int warp_m = warp / WARPS_N;
  const int warp_n = warp % WARPS_N;
  if constexpr (BLOCK_N == 128) {
    for (int group = 0; group < 2; ++group) {
#pragma unroll
      for (int wm = 0; wm < WARP_M_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < WARP_N_TILES; ++wn) {
          if (warp_n / GROUP_WARPS == group) {
            wmma::store_matrix_sync(
                &output_tile[(warp_m * WARP_M_TILES + wm) * 16]
                             [(warp_n % GROUP_WARPS * WARP_N_TILES + wn) * 16],
                acc[wm][wn], OUTPUT_N, wmma::mem_row_major);
          }
        }
      }
      __syncthreads();
      for (int index = tid; index < (BLOCK_M * OUTPUT_N) / 2; index += THREADS) {
        const int m = index / (OUTPUT_N / 2);
        const int n = (index - m * (OUTPUT_N / 2)) * 2;
        const int global_m = block_m + m;
        if (global_m < M) {
          const int global_n = block_n + group * OUTPUT_N + n;
          const float2 values = make_float2(output_tile[m][n], output_tile[m][n + 1]);
          const float2 scale_values = __half22float2(
              *reinterpret_cast<const half2*>(scales + global_n));
          *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(global_m) * N + global_n) =
              __floats2half2_rn(values.x * scale_values.x, values.y * scale_values.y);
        }
      }
      __syncthreads();
    }
  } else {
#pragma unroll
    for (int wm = 0; wm < WARP_M_TILES; ++wm) {
#pragma unroll
      for (int wn = 0; wn < WARP_N_TILES; ++wn) {
        wmma::store_matrix_sync(
            &output_tile[(warp_m * WARP_M_TILES + wm) * 16][(warp_n * WARP_N_TILES + wn) * 16],
            acc[wm][wn], OUTPUT_N, wmma::mem_row_major);
      }
    }
    __syncthreads();
    for (int index = tid; index < (BLOCK_M * OUTPUT_N) / 2; index += THREADS) {
      const int m = index / (OUTPUT_N / 2);
      const int n = (index - m * (OUTPUT_N / 2)) * 2;
      const int global_m = block_m + m;
      if (global_m < M) {
        const int global_n = block_n + n;
        const float2 values = make_float2(output_tile[m][n], output_tile[m][n + 1]);
        const float2 scale_values = __half22float2(
            *reinterpret_cast<const half2*>(scales + global_n));
        *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(global_m) * N + global_n) =
            __floats2half2_rn(values.x * scale_values.x, values.y * scale_values.y);
      }
    }
  }
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int THREADS, bool Async = false>
void launch_gemm(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* weight,
    const half* scales,
    W8BLayout layout,
    half* y) {
  const dim3 grid(static_cast<unsigned>(N / BLOCK_N), static_cast<unsigned>((M + BLOCK_M - 1) / BLOCK_M), 1);
  if (layout == W8BLayout::NK) {
    w8a16_gemm_kernel<BLOCK_M, BLOCK_N, BLOCK_K, W8BLayout::NK, THREADS, Async><<<grid, THREADS, 0, stream>>>(M, K, N, x, weight, scales, y);
  } else {
    w8a16_gemm_kernel<BLOCK_M, BLOCK_N, BLOCK_K, W8BLayout::KN, THREADS, Async><<<grid, THREADS, 0, stream>>>(M, K, N, x, weight, scales, y);
  }
}

struct W8FragA {
  half2 value[4];
};

struct W8FragB {
  half2 value[2];
};

struct W8FragC {
  float value[4];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool EvictFirst>
__device__ __forceinline__ void w8_cp_async_16(
    void* shared_ptr, const void* global_ptr, bool pred) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  if constexpr (EvictFirst) {
    asm volatile(
        "{ .reg .pred p; .reg .b64 policy; setp.ne.b32 p, %0, 0; "
        "createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
        "@p cp.async.cg.shared.global.L2::cache_hint [%1], [%2], 16, policy; }"
        :: "r"(static_cast<int>(pred)), "r"(shared_address), "l"(global_ptr)
        : "memory");
  } else {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %0, 0; "
        "@p cp.async.cg.shared.global [%1], [%2], 16; }"
        :: "r"(static_cast<int>(pred)), "r"(shared_address), "l"(global_ptr)
        : "memory");
  }
}

__device__ __forceinline__ void w8_cp_async_16_z(
    void* shared_ptr, const void* global_ptr, int src_bytes) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;"
      :: "r"(shared_address), "l"(global_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void w8_cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Wait>
__device__ __forceinline__ void w8_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(Wait) : "memory");
}

__device__ __forceinline__ void w8_ldmatrix(W8FragA& frag, const void* shared_ptr) {
  uint32_t* values = reinterpret_cast<uint32_t*>(frag.value);
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
      : "r"(shared_address));
}

__device__ __forceinline__ void w8_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* shared_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(shared_address));
}

__device__ __forceinline__ void w8_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* shared_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
      : "=r"(r0), "=r"(r1)
      : "r"(shared_address));
}

__device__ __forceinline__ W8FragB w8_dequant_packed(uint32_t word) {
  const uint32_t lo_bits = __byte_perm(word, 0x64646464u, 0x4140u);
  const uint32_t hi_bits = __byte_perm(word, 0x64646464u, 0x4342u);
  constexpr uint32_t kMagic1152 = 0x64806480u;
  W8FragB result;
  result.value[0] = __hsub2(
      *reinterpret_cast<const half2*>(&lo_bits),
      *reinterpret_cast<const half2*>(&kMagic1152));
  result.value[1] = __hsub2(
      *reinterpret_cast<const half2*>(&hi_bits),
      *reinterpret_cast<const half2*>(&kMagic1152));
  return result;
}

__device__ __forceinline__ int w8_raw_physical_col(int row, int col) {
  // w8_dequant_raw accesses rows spaced by 2 (k = k_part*16 + (lane&3)*2), so
  // swizzling by (row >> 1) & 3 maps the 4 concurrent warp rows to 4 disjoint
  // 16B chunks (zero shared-memory bank conflicts for both BN=64 and BN=128).
  return ((col >> 4) ^ ((row >> 1) & 3)) * 16 + (col & 15);
}

__device__ __forceinline__ W8FragB w8_dequant_raw(const uint8_t* tile, int stride, int k, int n) {
  // Caller always passes even k, so k, k+1, k+8, k+9 share ((row >> 1) & 3)
  // and therefore share the exact same physical column offset.
  // Keep 32-bit offset indexing to avoid holding 64-bit generic pointers in registers.
  const int off = k * stride + w8_raw_physical_col(k, n);
  const uint32_t b0 = tile[off];
  const uint32_t b1 = tile[off + stride];
  const uint32_t b2 = tile[off + 8 * stride];
  const uint32_t b3 = tile[off + 9 * stride];
  // Each b_i is zero-extended 0x000000XX, so byte_perm(b0, b1, 0x5410) = 0x00YY00XX,
  // and XOR 0x64806480 injects FP16 exponent 0x64 (1024.0) + sign-bit flip (^ 0x80) in 1 op.
  constexpr uint32_t kMagic1152 = 0x64806480u;
  const uint32_t lo_bits = __byte_perm(b0, b1, 0x5410u) ^ kMagic1152;
  const uint32_t hi_bits = __byte_perm(b2, b3, 0x5410u) ^ kMagic1152;
  W8FragB result;
  result.value[0] = __hsub2(
      *reinterpret_cast<const half2*>(&lo_bits),
      *reinterpret_cast<const half2*>(&kMagic1152));
  result.value[1] = __hsub2(
      *reinterpret_cast<const half2*>(&hi_bits),
      *reinterpret_cast<const half2*>(&kMagic1152));
  return result;
}
#endif

// High-bandwidth 128-bit (uint4) Warp-GEMV directly on PackedNK weights for M == 1 decode.
// Each CTA computes 8 output rows (one ns group) using WarpsPerCta warps. Within each warp,
// 8 lanes (g = lane & 7) load 8 x 16B = 128 contiguous bytes (one full cache line = all 16
// K-elements for the 8 rows in ns) while 4 k_sub groups (lane >> 3) read 4 consecutive kt16
// tiles in parallel (512B/warp per LDG.128, 2x unrolled = 1024B in flight, uniform uint4 x
// broadcast, zero intra-tile shuffles, and exact FP32 accumulation).
template <int MaxM, int WarpsPerCta = 4, bool FuseRelu2 = false, bool OutFp32 = false>
__global__ __launch_bounds__(WarpsPerCta * 32, WarpsPerCta == 2 ? 16 : (WarpsPerCta == 4 ? 10 : 5)) void w8a16_packed_gemv_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ y,
    float* __restrict__ y_f32 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane & 7;
  const int k_sub = lane >> 3;
  const int block_ns = static_cast<int>(blockIdx.x);
  const int nt = block_ns >> 3;
  const int ns = block_ns & 7;
  const int k_tiles16 = K >> 4;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
  const std::int64_t nt_base = static_cast<std::int64_t>(nt) * k_tiles16;
  constexpr int k_step_kt = WarpsPerCta * 4;
  constexpr int k_step_u4 = k_step_kt * 64;  // 8 ns * 8 g = 64 uint4 per kt16

  float acc[MaxM];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) acc[m] = 0.0f;

  constexpr uint32_t kMagic1152 = 0x64806480u;
  const half2 hmagic = *reinterpret_cast<const half2*>(&kMagic1152);
  auto accum_word = [&](uint32_t word, uint32_t xlo_pair, uint32_t xhi_pair, float& a) {
    const uint32_t lo = __byte_perm(word, 0x64646464u, 0x4140u);
    const uint32_t hi = __byte_perm(word, 0x64646464u, 0x4342u);
    const float2 wfa = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&lo), hmagic));
    const float2 wfb = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&hi), hmagic));
    const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xlo_pair));
    const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xhi_pair));
    a = fmaf(xa.x, wfa.x, a);
    a = fmaf(xa.y, wfa.y, a);
    a = fmaf(xb.x, wfb.x, a);
    a = fmaf(xb.y, wfb.y, a);
  };
  auto accum_u4 = [&](const uint4& wv, int kt_cur) {
    const int k0 = kt_cur * 16;
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (MaxM == 1 || m < M) {
        const half* xm = x + static_cast<std::int64_t>(m) * K + k0;
        const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(xm));
        const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(xm + 8));
        accum_word(wv.x, x_lo.x, x_hi.x, acc[m]);
        accum_word(wv.y, x_lo.y, x_hi.y, acc[m]);
        accum_word(wv.z, x_lo.z, x_hi.z, acc[m]);
        accum_word(wv.w, x_lo.w, x_hi.w, acc[m]);
      }
    }
  };

  int kt = warp * 4 + k_sub;
  const uint4* w_ptr = w_u4 + ((nt_base + kt) * 8 + ns) * 8 + g;
  for (; kt + k_step_kt < k_tiles16; kt += 2 * k_step_kt) {
    const uint4 w0 = __ldcs(w_ptr);
    const uint4 w1 = __ldcs(w_ptr + k_step_u4);
    w_ptr += 2 * k_step_u4;
    accum_u4(w0, kt);
    accum_u4(w1, kt + k_step_kt);
  }
  if (kt < k_tiles16) {
    const uint4 w0 = __ldcs(w_ptr);
    accum_u4(w0, kt);
  }

  __shared__ float partial[WarpsPerCta][MaxM][8];
#pragma unroll
  for (int m = 0; m < MaxM; ++m) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (k_sub == 0) partial[warp][m][g] = v;
  }
  __syncthreads();

  if (warp == 0 && lane < 4) {
    const int out_n = nt * 64 + ns * 8 + lane * 2;
    const float2 s2 = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + out_n)));
#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
      if (MaxM == 1 || m < M) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < WarpsPerCta; ++w) {
          sum0 += partial[w][m][lane * 2];
          sum1 += partial[w][m][lane * 2 + 1];
        }
        half2 h2 = __floats2half2_rn(sum0 * s2.x, sum1 * s2.y);
        if constexpr (FuseRelu2) {
          const float2 f2 = __half22float2(h2);
          const float r0 = fmaxf(f2.x, 0.0f);
          const float r1 = fmaxf(f2.y, 0.0f);
          h2 = __floats2half2_rn(r0 * r0, r1 * r1);
        }
        if constexpr (OutFp32) {
          *reinterpret_cast<float2*>(y_f32 + static_cast<std::int64_t>(m) * N + out_n) =
              __half22float2(h2);
        } else {
          *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(m) * N + out_n) = h2;
        }
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales; (void)y; (void)y_f32;
#endif
}

// 3-way fused 128-bit (uint4) PackedNK Warp-GEMV for M == 1 (blockIdx.y selects matrix 0/1/2),
// eliminating 2 launches & 2 GPU pipeline drains per layer for att_r/k/v.
template <int WarpsPerCta = 4>
__global__ __launch_bounds__(WarpsPerCta * 32, WarpsPerCta == 2 ? 16 : 10) void w8a16_packed_gemv_3way_m1_kernel(
    int K,
    int N,
    const half* __restrict__ x0,
    const half* __restrict__ x1,
    const half* __restrict__ x2,
    const std::int8_t* __restrict__ qw0,
    const std::int8_t* __restrict__ qw1,
    const std::int8_t* __restrict__ qw2,
    const half* __restrict__ s0,
    const half* __restrict__ s1,
    const half* __restrict__ s2,
    half* __restrict__ y0,
    half* __restrict__ y1,
    half* __restrict__ y2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int grp = static_cast<int>(blockIdx.y);
  const half* x = (grp == 0) ? x0 : ((grp == 1) ? x1 : x2);
  const std::int8_t* weight = (grp == 0) ? qw0 : ((grp == 1) ? qw1 : qw2);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane & 7;
  const int k_sub = lane >> 3;
  const int block_ns = static_cast<int>(blockIdx.x);
  const int nt = block_ns >> 3;
  const int ns = block_ns & 7;
  const int k_tiles16 = K >> 4;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
  const std::int64_t nt_base = static_cast<std::int64_t>(nt) * k_tiles16;
  constexpr int k_step_kt = WarpsPerCta * 4;
  constexpr int k_step_u4 = k_step_kt * 64;

  float acc = 0.0f;
  constexpr uint32_t kMagic1152 = 0x64806480u;
  const half2 hmagic = *reinterpret_cast<const half2*>(&kMagic1152);
  auto accum_word = [&](uint32_t word, uint32_t xlo_pair, uint32_t xhi_pair) {
    const uint32_t lo = __byte_perm(word, 0x64646464u, 0x4140u);
    const uint32_t hi = __byte_perm(word, 0x64646464u, 0x4342u);
    const float2 wfa = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&lo), hmagic));
    const float2 wfb = __half22float2(__hsub2(*reinterpret_cast<const half2*>(&hi), hmagic));
    const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xlo_pair));
    const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xhi_pair));
    acc = fmaf(xa.x, wfa.x, acc);
    acc = fmaf(xa.y, wfa.y, acc);
    acc = fmaf(xb.x, wfb.x, acc);
    acc = fmaf(xb.y, wfb.y, acc);
  };
  auto accum_u4 = [&](const uint4& wv, int kt_cur) {
    const half* xk = x + kt_cur * 16;
    const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(xk));
    const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(xk + 8));
    accum_word(wv.x, x_lo.x, x_hi.x);
    accum_word(wv.y, x_lo.y, x_hi.y);
    accum_word(wv.z, x_lo.z, x_hi.z);
    accum_word(wv.w, x_lo.w, x_hi.w);
  };

  int kt = warp * 4 + k_sub;
  const uint4* w_ptr = w_u4 + ((nt_base + kt) * 8 + ns) * 8 + g;
  for (; kt + k_step_kt < k_tiles16; kt += 2 * k_step_kt) {
    const uint4 w0 = __ldcs(w_ptr);
    const uint4 w1 = __ldcs(w_ptr + k_step_u4);
    w_ptr += 2 * k_step_u4;
    accum_u4(w0, kt);
    accum_u4(w1, kt + k_step_kt);
  }
  if (kt < k_tiles16) {
    const uint4 w0 = __ldcs(w_ptr);
    accum_u4(w0, kt);
  }

  __shared__ float partial[WarpsPerCta][8];
  acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  if (k_sub == 0) partial[warp][g] = acc;
  __syncthreads();

  if (warp == 0 && lane < 4) {
    const half* scales = (grp == 0) ? s0 : ((grp == 1) ? s1 : s2);
    half* y = (grp == 0) ? y0 : ((grp == 1) ? y1 : y2);
    const int out_n = nt * 64 + ns * 8 + lane * 2;
    const float2 sc = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + out_n)));
    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int w = 0; w < WarpsPerCta; ++w) {
      sum0 += partial[w][lane * 2];
      sum1 += partial[w][lane * 2 + 1];
    }
    *reinterpret_cast<half2*>(y + out_n) = __floats2half2_rn(sum0 * sc.x, sum1 * sc.y);
  }
#else
  (void)K; (void)N; (void)x0; (void)x1; (void)x2;
  (void)qw0; (void)qw1; (void)qw2; (void)s0; (void)s1; (void)s2;
  (void)y0; (void)y1; (void)y2;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ half* w8_x_addr(half* stage, int row, int chunk) {
  const int physical_chunk = chunk ^ (row & 7);
  return stage + row * 64 + physical_chunk * 8;
}

__device__ __forceinline__ void w8_mma(
    const W8FragA& a, const W8FragB& b, W8FragC& c) {
  const uint32_t* av = reinterpret_cast<const uint32_t*>(a.value);
  const uint32_t* bv = reinterpret_cast<const uint32_t*>(b.value);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(c.value[0]), "=f"(c.value[1]), "=f"(c.value[2]), "=f"(c.value[3])
      : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]),
        "r"(bv[0]), "r"(bv[1]),
        "f"(c.value[0]), "f"(c.value[1]), "f"(c.value[2]), "f"(c.value[3]));
}
#endif

template <int BLOCK_M, bool Packed>
__global__ __launch_bounds__(256, 1) void w8a16_mma_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int k_begin,
    int k_end,
    half* __restrict__ y,
    float* __restrict__ scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = 256;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int STAGES = 4;
  constexpr int M_SUBS = BLOCK_M / 16;
  constexpr int REDUCTION_J = BLOCK_M >= 128 ? 4 : 1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp & 1;
  const int wk = warp >> 1;
  const int block_m = static_cast<int>(blockIdx.x) * BLOCK_M;
  const int block_n = static_cast<int>(blockIdx.y) * BN;
  const int total_k_tiles = k_end - k_begin;
  const int tiles_per_split = (total_k_tiles + static_cast<int>(gridDim.z) - 1) / static_cast<int>(gridDim.z);
  const int local_k_begin = k_begin + static_cast<int>(blockIdx.z) * tiles_per_split;
  const int local_k_end = min(k_end, local_k_begin + tiles_per_split);

  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN * sizeof(std::uint8_t);
  extern __shared__ unsigned char shared[];
  half* x_shared = reinterpret_cast<half*>(shared);
  std::uint8_t* b_shared = shared + STAGES * x_stage_bytes;
  float* reduction = reinterpret_cast<float*>(b_shared + STAGES * b_stage_bytes);

  W8FragC acc[M_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][j].value[i] = 0.0f;
    }
  }

  const int k_tiles = max(0, local_k_end - local_k_begin);
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    const int x_segments = BLOCK_M * 8;
    for (int index = tid; index < x_segments; index += THREADS) {
      const int row = index / 8;
      const int chunk = index & 7;
      const int global_row = block_m + row;
      const int global_k = (local_k_begin + tile) * BK + chunk * 8;
      w8_cp_async_16<false>(
          w8_x_addr(x_stage, row, chunk),
          x + static_cast<std::int64_t>(global_row) * K + global_k,
          pred && global_row < M);
    }
    std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;
    if constexpr (Packed) {
      const int nt = block_n / BN;
      const int kt16 = (local_k_begin + tile) * 4;
      const std::int64_t word_base =
          (static_cast<std::int64_t>(nt) * (K / 16) + kt16) * 8 * 32;
      w8_cp_async_16<false>(
          b_stage + tid * 16,
          weight + word_base * 4 + static_cast<std::int64_t>(tid) * 16,
          pred);
    } else {
      const int row = tid / 4;
      const int chunk = tid & 3;
      const int global_k = (local_k_begin + tile) * BK + row;
      w8_cp_async_16<false>(
          b_stage + row * BN + w8_raw_physical_col(row, chunk * 16),
          weight + static_cast<std::int64_t>(global_k) * N + block_n + chunk * 16,
          pred);
    }
    w8_cp_async_commit();
  };

  for (int stage = 0; stage < STAGES - 1; ++stage) {
    fetch_stage(stage, stage, stage < k_tiles);
  }
  for (int tile = 0; tile < k_tiles; ++tile) {
    w8_cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int next = tile + STAGES - 1;
    fetch_stage((tile + STAGES - 1) % STAGES, next, next < k_tiles);
    const int stage = tile % STAGES;
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    const std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;
    W8FragA a[M_SUBS];
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = m * 16 + (lane & 15);
      const int chunk = wk * 2 + (lane >> 4);
      w8_ldmatrix(a[m], w8_x_addr(x_stage, row, chunk));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      W8FragB b;
      if constexpr (Packed) {
        const int word_offset = (wk * 8 + wn * 4 + j) * 32 + lane;
        const uint32_t word = *reinterpret_cast<const uint32_t*>(b_stage + word_offset * 4);
        b = w8_dequant_packed(word);
      } else {
        const int n0 = wn * 32 + j * 8 + (lane >> 2);
        b = w8_dequant_raw(b_stage, BN, wk * 16 + ((lane & 3) * 2), n0);
      }
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) w8_mma(a[m], b, acc[m][j]);
    }
    __syncthreads();
  }
  w8_cp_async_wait<0>();
  __syncthreads();

  const int warp_slot = wk * 2 + wn;
  if constexpr (REDUCTION_J == 4) {
    for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::size_t index = (((static_cast<std::size_t>(j) * 8 + warp_slot) * 32 + lane) * 4 + i);
          reduction[index] = acc[m][j].value[i];
        }
      }
      __syncthreads();
      if (wk == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          W8FragC total;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int part = 0; part < 4; ++part) {
              const std::size_t index = (((static_cast<std::size_t>(j) * 8 + part * 2 + wn) * 32 + lane) * 4 + i);
              sum += reduction[index];
            }
            total.value[i] = sum;
          }
          const int g = lane >> 2;
          const int r = lane & 3;
          const int col = block_n + wn * 32 + j * 8 + 2 * r;
          const int row0 = block_m + m * 16 + g;
          const int row1 = row0 + 8;
          const bool split = scratch != nullptr;
          if (row0 < M) {
            if (split) {
              atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col, total.value[0]);
              atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col + 1, total.value[1]);
            } else {
              const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
              *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row0) * N + col) =
                  __floats2half2_rn(total.value[0] * s.x, total.value[1] * s.y);
            }
          }
          if (row1 < M) {
            if (split) {
              atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col, total.value[2]);
              atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col + 1, total.value[3]);
            } else {
              const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
              *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row1) * N + col) =
                  __floats2half2_rn(total.value[2] * s.x, total.value[3] * s.y);
            }
          }
        }
      }
      __syncthreads();
    }
  } else for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::size_t index = ((static_cast<std::size_t>(warp_slot) * 32 + lane) * 4 + i);
        reduction[index] = acc[m][j].value[i];
      }
      __syncthreads();
      if (wk == 0) {
        W8FragC total;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float sum = 0.0f;
#pragma unroll
          for (int part = 0; part < 4; ++part) {
            const std::size_t index = ((static_cast<std::size_t>(part * 2 + wn) * 32 + lane) * 4 + i);
            sum += reduction[index];
          }
          total.value[i] = sum;
        }
        const int g = lane >> 2;
        const int r = lane & 3;
        const int col = block_n + wn * 32 + j * 8 + 2 * r;
        const int row0 = block_m + m * 16 + g;
        const int row1 = row0 + 8;
        const bool split = scratch != nullptr;
        if (row0 < M) {
          if (split) {
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col, total.value[0]);
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col + 1, total.value[1]);
          } else {
            const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
            *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row0) * N + col) =
                __floats2half2_rn(total.value[0] * s.x, total.value[1] * s.y);
          }
        }
        if (row1 < M) {
          if (split) {
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col, total.value[2]);
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col + 1, total.value[3]);
          } else {
            const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
            *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row1) * N + col) =
                __floats2half2_rn(total.value[2] * s.x, total.value[3] * s.y);
          }
        }
      }
      __syncthreads();
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales;
  (void)k_begin; (void)k_end; (void)y; (void)scratch;
#endif
}

// Unified 8-warp (2x4 warp grid) SM80 W8A16 MMA kernel covering BM={32,64,128}
// and BN={64,128} with BK=64, 3 async stages, and compile-time M_SUBS = BLOCK_M/32.
template <int BLOCK_M, int BN, int MIN_BLOCKS, bool Packed>
__global__ __launch_bounds__(256, MIN_BLOCKS) void w8a16_mma_8w_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int k_begin,
    int k_end,
    half* __restrict__ y,
    float* __restrict__ scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = 256;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  constexpr int M_SUBS = BLOCK_M / 32;
  constexpr int N_GROUPS_PER_WARP = BN / 32;
  constexpr int WORDS_PER_64 = (BK / 16) * 8 * 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int block_m = static_cast<int>(blockIdx.x) * BLOCK_M;
  const int block_n = static_cast<int>(blockIdx.y) * BN;
  const int total_k_tiles = k_end - k_begin;
  const int tiles_per_split = (total_k_tiles + static_cast<int>(gridDim.z) - 1) /
                              static_cast<int>(gridDim.z);
  const int local_k_begin = k_begin + static_cast<int>(blockIdx.z) * tiles_per_split;
  const int local_k_end = min(k_end, local_k_begin + tiles_per_split);

  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  extern __shared__ unsigned char shared[];
  half* x_shared = reinterpret_cast<half*>(shared);
  std::uint8_t* b_shared = shared + STAGES * x_stage_bytes;

  W8FragC acc[M_SUBS][N_GROUPS_PER_WARP];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_GROUPS_PER_WARP; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n].value[i] = 0.0f;
    }
  }

  const int k_tiles = max(0, local_k_end - local_k_begin);
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    const int x_segments = BLOCK_M * 8;
    for (int index = tid; index < x_segments; index += THREADS) {
      const int row = index / 8;
      const int chunk = index & 7;
      const int global_row = block_m + row;
      const int global_k = (local_k_begin + tile) * BK + chunk * 8;
      const bool valid = pred && global_row < M;
      if (valid) {
        w8_cp_async_16<false>(
            w8_x_addr(x_stage, row, chunk),
            x + static_cast<std::int64_t>(global_row) * K + global_k,
            true);
      } else {
        *reinterpret_cast<uint4*>(w8_x_addr(x_stage, row, chunk)) = make_uint4(0, 0, 0, 0);
      }
    }
    std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;
    const int b_segments = (BK * BN) / 16;
    for (int vector = tid; vector < b_segments; vector += THREADS) {
      if constexpr (Packed) {
        const int group = vector / 256;
        const int local = vector & 255;
        const int nt = block_n / 64 + group;
        const int kt16 = (local_k_begin + tile) * 4;
        const std::int64_t word_base =
            (static_cast<std::int64_t>(nt) * (K / 16) + kt16) * 8 * 32;
        w8_cp_async_16<false>(
            b_stage + static_cast<std::size_t>(group) * BK * 64 + local * 16,
            weight + word_base * 4 + static_cast<std::int64_t>(local) * 16,
            pred);
      } else {
        const int chunks_per_row = BN / 16;
        const int row = vector / chunks_per_row;
        const int chunk = vector & (chunks_per_row - 1);
        const int global_k = (local_k_begin + tile) * BK + row;
        w8_cp_async_16<false>(
            b_stage + row * BN + w8_raw_physical_col(row, chunk * 16),
            weight + static_cast<std::int64_t>(global_k) * N + block_n + chunk * 16,
            pred);
      }
    }
    w8_cp_async_commit();
  };

  for (int stage = 0; stage < STAGES - 1; ++stage) {
    fetch_stage(stage, stage, stage < k_tiles);
  }
  for (int tile = 0; tile < k_tiles; ++tile) {
    w8_cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int next = tile + STAGES - 1;
    fetch_stage((tile + STAGES - 1) % STAGES, next, next < k_tiles);
    const int stage = tile % STAGES;
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    const std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;
    for (int k_part = 0; k_part < 4; ++k_part) {
      W8FragA a[M_SUBS];
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
        const int chunk = k_part * 2 + (lane >> 4);
        w8_ldmatrix(a[m], w8_x_addr(x_stage, row, chunk));
      }
#pragma unroll
      for (int n = 0; n < N_GROUPS_PER_WARP; ++n) {
        const int n_group = warp_n * N_GROUPS_PER_WARP + n;
        W8FragB b;
        if constexpr (Packed) {
          const int word_offset = (n_group / 8) * WORDS_PER_64 +
                                  (k_part * 8 + (n_group & 7)) * 32 + lane;
          const uint32_t word = *reinterpret_cast<const uint32_t*>(b_stage + word_offset * 4);
          b = w8_dequant_packed(word);
        } else {
          const int n0 = n_group * 8 + (lane >> 2);
          b = w8_dequant_raw(b_stage, BN, k_part * 16 + ((lane & 3) * 2), n0);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) w8_mma(a[m], b, acc[m][n]);
      }
    }
  }
  w8_cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int r = lane & 3;
  const bool split = scratch != nullptr;
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_GROUPS_PER_WARP; ++n) {
      const int col = block_n + (warp_n * N_GROUPS_PER_WARP + n) * 8 + 2 * r;
      const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
      const int row1 = row0 + 8;
      const W8FragC& total = acc[m][n];
      if (row0 < M) {
        if (split) {
          atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col, total.value[0]);
          atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col + 1, total.value[1]);
        } else {
          const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
          *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row0) * N + col) =
              __floats2half2_rn(total.value[0] * s.x, total.value[1] * s.y);
        }
      }
      if (row1 < M) {
        if (split) {
          atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col, total.value[2]);
          atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col + 1, total.value[3]);
        } else {
          const float2 s = __half22float2(*reinterpret_cast<const half2*>(scales + col));
          *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(row1) * N + col) =
              __floats2half2_rn(total.value[2] * s.x, total.value[3] * s.y);
        }
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales;
  (void)k_begin; (void)k_end; (void)y; (void)scratch;
#endif
}

struct W8ThreeWayParams {
  const half* x[3];
  const std::int8_t* qw[3];
  const half* s[3];
  half* y[3];
};

template <int BLOCK_M, int BK, int STAGES, bool Packed, bool FuseRelu2, bool OutFp32 = false>
__device__ __forceinline__ void w8a16_mma_4w_bn64_core(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int local_k_begin,
    int local_k_end,
    half* __restrict__ y,
    float* __restrict__ scratch,
    float* __restrict__ y_f32 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // 128 threads (1x4 warps for BM=16; 2x2 warps for BM=32/64/128), BN=64, 0% SMEM
  // bank conflicts, L2 group-M swizzle, double-buffered register prefetching for
  // A/B fragments, and cp.async overlapped inside the MMA loop.
  static_assert(BLOCK_M == 16 || BLOCK_M == 32 || BLOCK_M == 64 || BLOCK_M == 128,
                "BLOCK_M must be 16, 32, 64, or 128");
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  static_assert(STAGES >= 3, "STAGES must be >= 3 for single-barrier overlap");
  constexpr int THREADS = 128;
  constexpr int BN = 64;
  constexpr int WARP_M = (BLOCK_M == 16) ? 1 : 2;
  constexpr int WARP_N = 4 / WARP_M;
  constexpr int M_SUBS = BLOCK_M / (WARP_M * 16);  // 1 for BM=16/32, 2 for BM=64, 4 for BM=128
  constexpr int N_GROUPS = BN / (WARP_N * 8);      // 2 for BM=16, 4 for BM=32/64/128
  constexpr int N_HALF = N_GROUPS / 2;
  constexpr int K_PARTS = BK / 16;      // 2 for BK=32, 4 for BK=64
  constexpr int X_CHUNKS = BK / 8;      // 4 for BK=32, 8 for BK=64
  constexpr int GROUP_M = 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (WARP_M == 1) ? 0 : (warp >> 1);
  const int warp_n = (WARP_M == 1) ? warp : (warp & 1);

  // L2-friendly Group-M CTA swizzling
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
  const int block_m = tile_m * BLOCK_M;
  const int block_n = tile_n * BN;

  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  extern __shared__ unsigned char shared[];
  half* x_shared = reinterpret_cast<half*>(shared);
  std::uint8_t* b_shared = shared + STAGES * x_stage_bytes;

  auto x_addr = [](half* stage, int row, int chunk) -> half* {
    if constexpr (BK == 64) {
      return stage + row * 64 + (chunk ^ (row & 7)) * 8;
    } else {
      // BK == 32 (64B/row = 16 banks/row): XOR by (row >> 1) & 3 gives 0% BC on ldmatrix.x4
      return stage + row * 32 + (chunk ^ ((row >> 1) & 3)) * 8;
    }
  };

  W8FragC acc[M_SUBS][N_GROUPS];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_GROUPS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n].value[i] = 0.0f;
    }
  }

  const int k_tiles = max(0, local_k_end - local_k_begin);

  auto fetch_x = [&](int stage, int tile, bool pred) {
    if (!pred) return;
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    constexpr int x_segments = BLOCK_M * X_CHUNKS;
#pragma unroll
    for (int index = tid; index < x_segments; index += THREADS) {
      const int row = index / X_CHUNKS;
      const int chunk = index & (X_CHUNKS - 1);
      const int global_row = block_m + row;
      const int safe_row = (global_row < M) ? global_row : (M - 1);
      const int global_k = (local_k_begin + tile) * BK + chunk * 8;
      w8_cp_async_16_z(
          x_addr(x_stage, row, chunk),
          x + static_cast<std::int64_t>(safe_row) * K + global_k,
          (global_row < M) ? 16 : 0);
    }
  };

  auto fetch_b = [&](int stage, int tile, bool pred) {
    if (!pred) return;
    std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;
    constexpr int b_segments = (BK * BN) / 16;
    if constexpr (Packed) {
      const int nt = block_n / 64;
      const int k16_total = K / 16;
      const int kt16 = (local_k_begin + tile) * K_PARTS;
      const std::int64_t byte_base =
          (static_cast<std::int64_t>(nt) * k16_total + kt16) * (8 * 32 * 4);
#pragma unroll
      for (int vector = tid; vector < b_segments; vector += THREADS) {
        w8_cp_async_16<false>(
            b_stage + vector * 16,
            weight + byte_base + static_cast<std::int64_t>(vector) * 16,
            true);
      }
    } else {
#pragma unroll
      for (int vector = tid; vector < b_segments; vector += THREADS) {
        const int row = vector >> 2;
        const int chunk = vector & 3;
        const int global_k = (local_k_begin + tile) * BK + row;
        w8_cp_async_16<false>(
            b_stage + row * BN + w8_raw_physical_col(row, chunk * 16),
            weight + static_cast<std::int64_t>(global_k) * N + block_n + chunk * 16,
            true);
      }
    }
  };

  auto load_a = [&](half* x_stage, int k_part, W8FragA (&a)[M_SUBS]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int chunk = k_part * 2 + (lane >> 4);
      w8_ldmatrix(a[m], x_addr(x_stage, row, chunk));
    }
  };

  constexpr bool kRawTrans = (!Packed && (N_GROUPS == 2 || N_GROUPS == 4));
  constexpr int kRawPairs = N_GROUPS / 2;
  auto load_b = [&](const std::uint8_t* b_stage, int k_part, W8FragB (&b)[N_GROUPS]) {
    if constexpr (kRawTrans) {
      constexpr uint32_t kMagic1152 = 0x64806480u;
      const half2 hmagic = *reinterpret_cast<const half2*>(&kMagic1152);
      auto unpack_pair = [&](uint32_t lo_w, uint32_t hi_w, W8FragB& b_even, W8FragB& b_odd) {
        const uint32_t e0 = __byte_perm(lo_w, 0x64646464u, 0x4240u);
        const uint32_t e1 = __byte_perm(hi_w, 0x64646464u, 0x4240u);
        const uint32_t o0 = __byte_perm(lo_w, 0x64646464u, 0x4341u);
        const uint32_t o1 = __byte_perm(hi_w, 0x64646464u, 0x4341u);
        b_even.value[0] = __hsub2(*reinterpret_cast<const half2*>(&e0), hmagic);
        b_even.value[1] = __hsub2(*reinterpret_cast<const half2*>(&e1), hmagic);
        b_odd.value[0]  = __hsub2(*reinterpret_cast<const half2*>(&o0), hmagic);
        b_odd.value[1]  = __hsub2(*reinterpret_cast<const half2*>(&o1), hmagic);
      };
      if constexpr (N_GROUPS == 4) {
        // Single 0%-BC ldmatrix.x4.trans loads all 4 B-fragments (16 rows x 32 cols = 512B),
        // replacing 16 scalar ld.shared.u8 loads per k-step.
        const int lm_row = k_part * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int lm_col = warp_n * 32 + (lane >> 4) * 16;
        uint32_t r0, r1, r2, r3;
        w8_ldmatrix_x4_trans(r0, r1, r2, r3,
                             b_stage + lm_row * BN + w8_raw_physical_col(lm_row, lm_col));
        r0 ^= 0x80808080u;
        r1 ^= 0x80808080u;
        r2 ^= 0x80808080u;
        r3 ^= 0x80808080u;
        unpack_pair(r0, r1, b[0], b[1]);
        unpack_pair(r2, r3, b[2], b[3]);
      } else {
        // Single 0%-BC ldmatrix.x2.trans loads both B-fragments (16 rows x 16 cols = 256B),
        // replacing 8 scalar ld.shared.u8 loads per k-step for BM=16.
        const int lm_row = k_part * 16 + (lane & 15);
        const int lm_col = warp_n * 16;
        uint32_t r0, r1;
        w8_ldmatrix_x2_trans(r0, r1,
                             b_stage + lm_row * BN + w8_raw_physical_col(lm_row, lm_col));
        r0 ^= 0x80808080u;
        r1 ^= 0x80808080u;
        unpack_pair(r0, r1, b[0], b[1]);
      }
    } else {
#pragma unroll
      for (int n = 0; n < N_GROUPS; ++n) {
        const int n_group = warp_n * N_GROUPS + n;
        if constexpr (Packed) {
          const int word_offset = (k_part * 8 + n_group) * 32 + lane;
          const uint32_t word = *reinterpret_cast<const uint32_t*>(b_stage + word_offset * 4);
          b[n] = w8_dequant_packed(word);
        } else {
          const int n0 = n_group * 8 + (lane >> 2);
          b[n] = w8_dequant_raw(b_stage, BN, k_part * 16 + ((lane & 3) * 2), n0);
        }
      }
    }
  };

  for (int stage = 0; stage < STAGES - 1; ++stage) {
    const bool pred = stage < k_tiles;
    fetch_x(stage, stage, pred);
    fetch_b(stage, stage, pred);
    w8_cp_async_commit();
  }

  if (k_tiles > 0) {
    W8FragA a_buf[2][M_SUBS];
    W8FragB b_buf[2][N_GROUPS];

    w8_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_a(x_shared, 0, a_buf[0]);
    load_b(b_shared, 0, b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;
      const bool next_pred = next_tile < k_tiles;

      half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
      const std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * BK * BN;

#pragma unroll
      for (int k_part = 0; k_part < K_PARTS; ++k_part) {
        const int cur = k_part & 1;
        const int nxt = cur ^ 1;

        if (k_part == 0) {
          fetch_x(write_stage, next_tile, next_pred);
        }

        // First half of N groups
#pragma unroll
        for (int n = 0; n < N_HALF; ++n) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            w8_mma(a_buf[cur][m], b_buf[cur][n], acc[m][n]);
          }
        }

        if (k_part + 1 < K_PARTS) {
          // Intra-tile register prefetch + B cp.async overlapped between MMA halves
          load_a(x_stage, k_part + 1, a_buf[nxt]);
          if (k_part == 0) {
            fetch_b(write_stage, next_tile, next_pred);
            w8_cp_async_commit();
          }
          load_b(b_stage, k_part + 1, b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          // Cross-tile register prefetch: cur_stage was fully read during k_part-1,
          // so sync for (tile + 1) and preload next tile's k_part=0 into slot 0
          // (cur == 1 since K_PARTS is even), hiding SMEM latency behind second-half MMAs!
          w8_cp_async_wait<STAGES - 2>();
          __syncthreads();
          const int next_stage = (tile + 1) % STAGES;
          half* next_x_stage = x_shared + static_cast<std::size_t>(next_stage) * BLOCK_M * BK;
          const std::uint8_t* next_b_stage = b_shared + static_cast<std::size_t>(next_stage) * BK * BN;
          load_a(next_x_stage, 0, a_buf[0]);
          load_b(next_b_stage, 0, b_buf[0]);
        }

        // Second half of N groups
#pragma unroll
        for (int n = N_HALF; n < N_GROUPS; ++n) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            w8_mma(a_buf[cur][m], b_buf[cur][n], acc[m][n]);
          }
        }
      }
    }
  }
  w8_cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int r = lane & 3;
  const bool split = scratch != nullptr;
  auto apply_relu2 = [](half2 h2) -> half2 {
    if constexpr (FuseRelu2) {
      const float2 f2 = __half22float2(h2);
      const float r0 = fmaxf(f2.x, 0.0f);
      const float r1 = fmaxf(f2.y, 0.0f);
      return __floats2half2_rn(r0 * r0, r1 * r1);
    } else {
      return h2;
    }
  };

  if (!split) {
    // Reuse dead A/B staging SMEM to transpose MMA fragments into row-major layout
    // for 100% coalesced 128B/warp global stores (32.0/32 B vs 16.0/32 B direct stores).
    // Stride BN+8 (4 banks/row) gives 0-BC half2 stores; BN+16 (8 banks/row) gives 0-BC uint2 stores.
    constexpr int kOutStride = kRawTrans ? (BN + 16) : (BN + 8);
    half* y_smem = reinterpret_cast<half*>(shared);
    if constexpr (kRawTrans) {
      float2 s_reg[N_GROUPS];
#pragma unroll
      for (int p = 0; p < kRawPairs; ++p) {
        const int col = block_n + warp_n * (N_GROUPS * 8) + p * 16 + 4 * r;
        s_reg[2 * p]     = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col)));
        s_reg[2 * p + 1] = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col + 2)));
      }
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int p = 0; p < kRawPairs; ++p) {
          const int lc = warp_n * (N_GROUPS * 8) + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          const half2 h0a = apply_relu2(__floats2half2_rn(te.value[0] * s_reg[2 * p].x, to.value[0] * s_reg[2 * p].y));
          const half2 h0b = apply_relu2(__floats2half2_rn(te.value[1] * s_reg[2 * p + 1].x, to.value[1] * s_reg[2 * p + 1].y));
          const half2 h1a = apply_relu2(__floats2half2_rn(te.value[2] * s_reg[2 * p].x, to.value[2] * s_reg[2 * p].y));
          const half2 h1b = apply_relu2(__floats2half2_rn(te.value[3] * s_reg[2 * p + 1].x, to.value[3] * s_reg[2 * p + 1].y));
          uint2 u0, u1;
          u0.x = *reinterpret_cast<const uint32_t*>(&h0a);
          u0.y = *reinterpret_cast<const uint32_t*>(&h0b);
          u1.x = *reinterpret_cast<const uint32_t*>(&h1a);
          u1.y = *reinterpret_cast<const uint32_t*>(&h1b);
          *reinterpret_cast<uint2*>(y_smem + lr0 * kOutStride + lc) = u0;
          *reinterpret_cast<uint2*>(y_smem + lr1 * kOutStride + lc) = u1;
        }
      }
    } else {
      float2 s_reg[N_GROUPS];
#pragma unroll
      for (int n = 0; n < N_GROUPS; ++n) {
        const int col = block_n + (warp_n * N_GROUPS + n) * 8 + 2 * r;
        s_reg[n] = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col)));
      }
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          *reinterpret_cast<half2*>(y_smem + lr0 * kOutStride + lc) =
              apply_relu2(__floats2half2_rn(total.value[0] * s_reg[n].x, total.value[1] * s_reg[n].y));
          *reinterpret_cast<half2*>(y_smem + lr1 * kOutStride + lc) =
              apply_relu2(__floats2half2_rn(total.value[2] * s_reg[n].x, total.value[3] * s_reg[n].y));
        }
      }
    }
    __syncthreads();
    if constexpr (OutFp32) {
      constexpr int kOutF4 = BLOCK_M * (BN / 4);
#pragma unroll
      for (int idx = tid; idx < kOutF4; idx += 128) {
        const int lr = idx >> 4;
        const int lc = (idx & 15) << 2;
        const int gr = block_m + lr;
        if (gr < M) {
          const uint2 raw = *reinterpret_cast<const uint2*>(y_smem + lr * kOutStride + lc);
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
          *reinterpret_cast<float4*>(y_f32 + static_cast<std::int64_t>(gr) * N + block_n + lc) =
              make_float4(f0.x, f0.y, f1.x, f1.y);
        }
      }
    } else {
      const bool y_aligned16 =
          ((reinterpret_cast<std::uintptr_t>(y) | (static_cast<std::uintptr_t>(N) * sizeof(half))) & 15u) == 0;
      if (y_aligned16) {
        constexpr int kOutVec4 = BLOCK_M * (BN / 8);
#pragma unroll
        for (int idx = tid; idx < kOutVec4; idx += 128) {
          const int lr = idx >> 3;
          const int lc = (idx & 7) << 3;
          const int gr = block_m + lr;
          if (gr < M) {
            *reinterpret_cast<uint4*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
                *reinterpret_cast<const uint4*>(y_smem + lr * kOutStride + lc);
          }
        }
      } else {
        constexpr int kOutH2 = BLOCK_M * (BN / 2);
        for (int idx = tid; idx < kOutH2; idx += 128) {
          const int lr = idx >> 5;
          const int lc = (idx & 31) << 1;
          const int gr = block_m + lr;
          if (gr < M) {
            *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
                *reinterpret_cast<const half2*>(y_smem + lr * kOutStride + lc);
          }
        }
      }
    }
  } else if constexpr (BLOCK_M <= 64) {
    // Stage FP32 split-K partials through dead SMEM (stride BN+4 -> 0% BC on float2 stores)
    // for coalesced 32-lane atomicAdd.
    constexpr int kF32Stride = BN + 4;
    float* f_smem = reinterpret_cast<float*>(shared);
    if constexpr (kRawTrans) {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int p = 0; p < kRawPairs; ++p) {
          const int lc = warp_n * (N_GROUPS * 8) + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc)     = make_float2(te.value[0], to.value[0]);
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc + 2) = make_float2(te.value[1], to.value[1]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc)     = make_float2(te.value[2], to.value[2]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc + 2) = make_float2(te.value[3], to.value[3]);
        }
      }
    } else {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc) = make_float2(total.value[0], total.value[1]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc) = make_float2(total.value[2], total.value[3]);
        }
      }
    }
    __syncthreads();
    constexpr int kOutF32 = BLOCK_M * BN;
    for (int idx = tid; idx < kOutF32; idx += 128) {
      const int lr = idx >> 6;
      const int lc = idx & 63;
      const int gr = block_m + lr;
      if (gr < M) {
        atomicAdd(scratch + static_cast<std::int64_t>(gr) * N + block_n + lc,
                  f_smem[lr * kF32Stride + lc]);
      }
    }
  } else {
    if constexpr (kRawTrans) {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int p = 0; p < kRawPairs; ++p) {
          const int col = block_n + warp_n * (N_GROUPS * 8) + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          if (row0 < M) {
            float* dst = scratch + static_cast<std::int64_t>(row0) * N + col;
            atomicAdd(dst + 0, te.value[0]);
            atomicAdd(dst + 1, to.value[0]);
            atomicAdd(dst + 2, te.value[1]);
            atomicAdd(dst + 3, to.value[1]);
          }
          if (row1 < M) {
            float* dst = scratch + static_cast<std::int64_t>(row1) * N + col;
            atomicAdd(dst + 0, te.value[2]);
            atomicAdd(dst + 1, to.value[2]);
            atomicAdd(dst + 2, te.value[3]);
            atomicAdd(dst + 3, to.value[3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int col = block_n + (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          if (row0 < M) {
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col, total.value[0]);
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col + 1, total.value[1]);
          }
          if (row1 < M) {
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col, total.value[2]);
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col + 1, total.value[3]);
          }
        }
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales;
  (void)local_k_begin; (void)local_k_end; (void)y; (void)scratch; (void)y_f32;
#endif
}

template <int BLOCK_M, int BK, int STAGES, int MIN_BLOCKS, bool Packed, bool FuseRelu2 = false, bool OutFp32 = false>
__global__ __launch_bounds__(128, MIN_BLOCKS) void w8a16_mma_4w_bn64_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int k_begin,
    int k_end,
    half* __restrict__ y,
    float* __restrict__ scratch,
    float* __restrict__ y_f32 = nullptr) {
  const int total_k_tiles = k_end - k_begin;
  const int tiles_per_split = (total_k_tiles + static_cast<int>(gridDim.z) - 1) / static_cast<int>(gridDim.z);
  const int local_k_begin = k_begin + static_cast<int>(blockIdx.z) * tiles_per_split;
  const int local_k_end = min(k_end, local_k_begin + tiles_per_split);
  w8a16_mma_4w_bn64_core<BLOCK_M, BK, STAGES, Packed, FuseRelu2, OutFp32>(
      M, K, N, x, weight, scales, local_k_begin, local_k_end, y, scratch, y_f32);
}

template <int BLOCK_M, int BK, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS) void w8a16_mma_4w_bn64_3way_kernel(
    int M,
    int K,
    int N,
    W8ThreeWayParams params,
    int k_tiles_total) {
  const int grp = static_cast<int>(blockIdx.z);
  // Compile-time constant indices keep params in constant/register storage instead
  // of spilling the entire struct into per-thread local memory.
  const half* x = (grp == 0) ? params.x[0] : ((grp == 1) ? params.x[1] : params.x[2]);
  const std::int8_t* qw = (grp == 0) ? params.qw[0] : ((grp == 1) ? params.qw[1] : params.qw[2]);
  const half* s = (grp == 0) ? params.s[0] : ((grp == 1) ? params.s[1] : params.s[2]);
  half* y = (grp == 0) ? params.y[0] : ((grp == 1) ? params.y[1] : params.y[2]);
  w8a16_mma_4w_bn64_core<BLOCK_M, BK, STAGES, true, false>(
      M, K, N, x, qw, s, 0, k_tiles_total, y, nullptr);
}

// 4-warp BN=32, BK=64, 3-stage PackedNK MMA kernel for narrow-N mid-batch decode (M = 17..32):
// doubles CTA count (N/32 vs N/64) to fill all SMs without split-K launch/atomic overhead,
// and uses 128B/row X (BK=64) + 512B contiguous half-nt PackedNK B for 0 excessive LDGSTS wavefronts.
// 4-warp BN=32, BK=64, 3-stage PackedNK MMA core for narrow-N / mid-batch decode (BM=32 or 64):
// - Doubles CTA count (N/32 vs N/64) to fill all SMs without split-K launch/atomic overhead.
// - 128B/row X (BK=64) + 512B contiguous half-nt PackedNK B eliminates 100% of the 18-20%
//   LDGSTS shared-memory wavefront penalty of BK=32 while keeping 1x weight reads and
//   18 KiB (BM=32 -> 5 CTAs/SM) or 30 KiB (BM=64 -> 3 CTAs/SM) SMEM.
template <int BLOCK_M, bool FuseRelu2 = false>
__device__ __forceinline__ void w8a16_mma_4w_bn32_bk64_core(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BLOCK_M == 32 || BLOCK_M == 64, "w8a16_mma_4w_bn32_bk64_core expects BLOCK_M=32 or 64");
  constexpr int THREADS = 128;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  constexpr int K_PARTS = 4;
  constexpr int X_CHUNKS = 8;
  constexpr int M_SUBS = BLOCK_M / 32;  // 1 for BM=32, 2 for BM=64
  constexpr int N_GROUPS = 2;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  const int block_m = static_cast<int>(blockIdx.x) * BLOCK_M;
  const int tile_n = static_cast<int>(blockIdx.y);
  const int nt = tile_n >> 1;
  const int half_n = tile_n & 1;
  const int block_n = tile_n * BN;
  const int k_tiles = K / BK;
  const int k16_total = K / 16;

  constexpr std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  constexpr std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;  // 2048 B
  extern __shared__ unsigned char shared[];
  half* x_shared = reinterpret_cast<half*>(shared);
  std::uint8_t* b_shared = shared + STAGES * x_stage_bytes;

  auto x_addr = [](half* stage, int row, int chunk) -> half* {
    return stage + row * 64 + (chunk ^ (row & 7)) * 8;
  };

  W8FragC acc[M_SUBS][N_GROUPS];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_GROUPS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n].value[i] = 0.0f;
    }
  }

  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
      constexpr int x_segments = BLOCK_M * X_CHUNKS;  // 256 (BM=32) or 512 (BM=64)
#pragma unroll
      for (int idx = tid; idx < x_segments; idx += THREADS) {
        const int row = idx >> 3;
        const int chunk = idx & 7;
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        const int gk = tile * BK + chunk * 8;
        w8_cp_async_16_z(
            x_addr(x_stage, row, chunk),
            x + static_cast<std::int64_t>(safe_r) * K + gk,
            (gr < M) ? 16 : 0);
      }
      // 4 kt16 x 4 ns groups x 128B = 2048B = 128 x 16B vectors (1 per thread)
      std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * b_stage_bytes;
      const int kp = tid >> 5;
      const int v = tid & 31;
      const int kt16 = tile * 4 + kp;
      const std::int64_t src_byte =
          ((static_cast<std::int64_t>(nt) * k16_total + kt16) * 8 + half_n * 4) * 128 + v * 16;
      w8_cp_async_16<false>(b_stage + kp * 512 + v * 16, weight + src_byte, true);
    }
    w8_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, W8FragA (&a)[M_SUBS], W8FragB (&b)[N_GROUPS]) {
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    const std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * b_stage_bytes;
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int chunk = kp * 2 + (lane >> 4);
      w8_ldmatrix(a[m], x_addr(x_stage, row, chunk));
    }
#pragma unroll
    for (int n = 0; n < N_GROUPS; ++n) {
      const int sub_ns = warp_n * 2 + n;
      const int word_off = (kp * 4 + sub_ns) * 32 + lane;
      const uint32_t word = *reinterpret_cast<const uint32_t*>(b_stage + word_off * 4);
      b[n] = w8_dequant_packed(word);
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }
  if (k_tiles > 0) {
    W8FragA a_buf[2][M_SUBS];
    W8FragB b_buf[2][N_GROUPS];
    w8_cp_async_wait<STAGES - 2>();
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
          w8_mma(a_buf[cur][m], b_buf[cur][0], acc[m][0]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          w8_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          w8_mma(a_buf[cur][m], b_buf[cur][1], acc[m][1]);
        }
      }
    }
  }
  w8_cp_async_wait<0>();
  __syncthreads();

  // Stage output through dead SMEM (kOutStride = BN+8 = 40 halfs -> 2.5/5.0 KiB) for 100% coalesced uint4 stores.
  constexpr int kOutStride = BN + 8;
  half* y_smem = reinterpret_cast<half*>(shared);
  const int g = lane >> 2;
  const int r = lane & 3;
  auto apply_relu2 = [](half2 h2) -> half2 {
    if constexpr (FuseRelu2) {
      const float2 f2 = __half22float2(h2);
      const float r0 = fmaxf(f2.x, 0.0f);
      const float r1 = fmaxf(f2.y, 0.0f);
      return __floats2half2_rn(r0 * r0, r1 * r1);
    } else {
      return h2;
    }
  };
  float2 s_reg[N_GROUPS];
#pragma unroll
  for (int n = 0; n < N_GROUPS; ++n) {
    const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
    s_reg[n] = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + block_n + lc)));
  }
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
    const int lr1 = lr0 + 8;
#pragma unroll
    for (int n = 0; n < N_GROUPS; ++n) {
      const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
      *reinterpret_cast<half2*>(y_smem + lr0 * kOutStride + lc) =
          apply_relu2(__floats2half2_rn(acc[m][n].value[0] * s_reg[n].x, acc[m][n].value[1] * s_reg[n].y));
      *reinterpret_cast<half2*>(y_smem + lr1 * kOutStride + lc) =
          apply_relu2(__floats2half2_rn(acc[m][n].value[2] * s_reg[n].x, acc[m][n].value[3] * s_reg[n].y));
    }
  }
  __syncthreads();
  const bool y_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(y) | (static_cast<std::uintptr_t>(N) * sizeof(half))) & 15u) == 0;
  if (y_aligned16) {
    constexpr int kOutVec4 = BLOCK_M * (BN / 8);  // 128 (BM=32) or 256 (BM=64)
#pragma unroll
    for (int idx = tid; idx < kOutVec4; idx += THREADS) {
      const int lr = idx >> 2;
      const int lc = (idx & 3) << 3;
      const int gr = block_m + lr;
      if (gr < M) {
        *reinterpret_cast<uint4*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
            *reinterpret_cast<const uint4*>(y_smem + lr * kOutStride + lc);
      }
    }
  } else {
    constexpr int kOutH2 = BLOCK_M * (BN / 2);
    for (int idx = tid; idx < kOutH2; idx += THREADS) {
      const int lr = idx >> 4;
      const int lc = (idx & 15) << 1;
      const int gr = block_m + lr;
      if (gr < M) {
        *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
            *reinterpret_cast<const half2*>(y_smem + lr * kOutStride + lc);
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales; (void)y;
#endif
}

template <int BLOCK_M, int MIN_BLOCKS, bool FuseRelu2 = false>
__global__ __launch_bounds__(128, MIN_BLOCKS) void w8a16_mma_4w_bn32_bk64_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ y) {
  w8a16_mma_4w_bn32_bk64_core<BLOCK_M, FuseRelu2>(M, K, N, x, weight, scales, y);
}

template <int BLOCK_M, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS) void w8a16_mma_4w_bn32_bk64_3way_kernel(
    int M,
    int K,
    int N,
    W8ThreeWayParams params) {
  const int grp = static_cast<int>(blockIdx.z);
  const half* x = (grp == 0) ? params.x[0] : ((grp == 1) ? params.x[1] : params.x[2]);
  const std::int8_t* qw = (grp == 0) ? params.qw[0] : ((grp == 1) ? params.qw[1] : params.qw[2]);
  const half* s = (grp == 0) ? params.s[0] : ((grp == 1) ? params.s[1] : params.s[2]);
  half* y = (grp == 0) ? params.y[0] : ((grp == 1) ? params.y[1] : params.y[2]);
  w8a16_mma_4w_bn32_bk64_core<BLOCK_M, false>(M, K, N, x, qw, s, y);
}

// 8-warp (2x4 warp grid) BN=128, BK=64, 3-stage SM80+ W8A16 MMA core for Prefill and large-batch Decode:
// - 128B/row X (BK=64) and 128B/row B (BN=128 for KN, 4KiB contiguous/nt for PackedNK) eliminate
//   100% of the 2x LDGSTS shared-memory wavefront penalty present in BK=32 / BN=64 tiles.
// - Halves X global/L2 bandwidth vs BN=64 and doubles K-work per __syncthreads() barrier.
// - Uses 0-BC ldmatrix.x4.trans for KN layout, register double-buffering, L2 Group-M swizzle,
//   and dead-SMEM staged epilogue for 100% coalesced uint4 global stores.
template <int BLOCK_M, bool Packed, bool FuseRelu2, bool OutFp32 = false>
__device__ __forceinline__ void w8a16_mma_8w_bn128_bk64_core(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int local_k_begin,
    int local_k_end,
    half* __restrict__ y,
    float* __restrict__ scratch,
    float* __restrict__ y_f32 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BLOCK_M == 32 || BLOCK_M == 64 || BLOCK_M == 128,
                "BLOCK_M must be 32, 64, or 128");
  constexpr int THREADS = 256;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  constexpr int WARP_M = 2;
  constexpr int WARP_N = 4;
  constexpr int M_SUBS = BLOCK_M / (WARP_M * 16);  // 1 for BM=32, 2 for BM=64, 4 for BM=128
  constexpr int N_GROUPS = BN / (WARP_N * 8);      // 4
  constexpr int N_HALF = 2;
  constexpr int K_PARTS = 4;
  constexpr int X_CHUNKS = 8;
  constexpr int GROUP_M = 8;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;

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
  const int block_m = tile_m * BLOCK_M;
  const int block_n = tile_n * BN;

  constexpr std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  constexpr std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;  // 8192 B
  extern __shared__ unsigned char shared[];
  half* x_shared = reinterpret_cast<half*>(shared);
  std::uint8_t* b_shared = shared + STAGES * x_stage_bytes;

  auto x_addr = [](half* stage, int row, int chunk) -> half* {
    return stage + row * 64 + (chunk ^ (row & 7)) * 8;
  };
  auto b_raw_col = [](int row, int col) -> int {
    return (((col >> 4) ^ (row & 7)) << 4) + (col & 15);
  };
  (void)b_raw_col;

  W8FragC acc[M_SUBS][N_GROUPS];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_GROUPS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n].value[i] = 0.0f;
    }
  }

  const int k_tiles = max(0, local_k_end - local_k_begin);
  const int k16_total = K / 16;

  auto fetch_x = [&](int stage, int tile, bool pred) {
    if (!pred) return;
    half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
    constexpr int x_segments = BLOCK_M * X_CHUNKS;
#pragma unroll
    for (int index = tid; index < x_segments; index += THREADS) {
      const int row = index >> 3;
      const int chunk = index & 7;
      const int global_row = block_m + row;
      const int safe_row = (global_row < M) ? global_row : (M - 1);
      const int global_k = (local_k_begin + tile) * BK + chunk * 8;
      w8_cp_async_16_z(
          x_addr(x_stage, row, chunk),
          x + static_cast<std::int64_t>(safe_row) * K + global_k,
          (global_row < M) ? 16 : 0);
    }
  };

  auto fetch_b = [&](int stage, int tile, bool pred) {
    if (!pred) return;
    std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * b_stage_bytes;
    constexpr int b_segments = (BK * BN) / 16;  // 512 (2 per thread)
    if constexpr (Packed) {
      const int nt_base = block_n >> 6;
      const int kt16 = (local_k_begin + tile) * 4;
#pragma unroll
      for (int vector = tid; vector < b_segments; vector += THREADS) {
        const int g_nt = vector >> 8;
        const int local = vector & 255;
        const std::int64_t byte_base =
            (static_cast<std::int64_t>(nt_base + g_nt) * k16_total + kt16) * (8 * 32 * 4);
        w8_cp_async_16<false>(
            b_stage + g_nt * 4096 + local * 16,
            weight + byte_base + static_cast<std::int64_t>(local) * 16,
            true);
      }
    } else {
#pragma unroll
      for (int vector = tid; vector < b_segments; vector += THREADS) {
        const int row = vector >> 3;
        const int chunk = vector & 7;
        const int global_k = (local_k_begin + tile) * BK + row;
        w8_cp_async_16<false>(
            b_stage + row * BN + b_raw_col(row, chunk * 16),
            weight + static_cast<std::int64_t>(global_k) * N + block_n + chunk * 16,
            true);
      }
    }
  };

  auto load_a = [&](half* x_stage, int k_part, W8FragA (&a)[M_SUBS]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int chunk = k_part * 2 + (lane >> 4);
      w8_ldmatrix(a[m], x_addr(x_stage, row, chunk));
    }
  };

  auto load_b = [&](const std::uint8_t* b_stage, int k_part, W8FragB (&b)[N_GROUPS]) {
    if constexpr (!Packed) {
      constexpr uint32_t kMagic1152 = 0x64806480u;
      const half2 hmagic = *reinterpret_cast<const half2*>(&kMagic1152);
      auto unpack_pair = [&](uint32_t lo_w, uint32_t hi_w, W8FragB& b_even, W8FragB& b_odd) {
        const uint32_t e0 = __byte_perm(lo_w, 0x64646464u, 0x4240u);
        const uint32_t e1 = __byte_perm(hi_w, 0x64646464u, 0x4240u);
        const uint32_t o0 = __byte_perm(lo_w, 0x64646464u, 0x4341u);
        const uint32_t o1 = __byte_perm(hi_w, 0x64646464u, 0x4341u);
        b_even.value[0] = __hsub2(*reinterpret_cast<const half2*>(&e0), hmagic);
        b_even.value[1] = __hsub2(*reinterpret_cast<const half2*>(&e1), hmagic);
        b_odd.value[0]  = __hsub2(*reinterpret_cast<const half2*>(&o0), hmagic);
        b_odd.value[1]  = __hsub2(*reinterpret_cast<const half2*>(&o1), hmagic);
      };
      const int lm_row = k_part * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      const int lm_col = warp_n * 32 + (lane >> 4) * 16;
      uint32_t r0, r1, r2, r3;
      w8_ldmatrix_x4_trans(r0, r1, r2, r3, b_stage + lm_row * BN + b_raw_col(lm_row, lm_col));
      r0 ^= 0x80808080u;
      r1 ^= 0x80808080u;
      r2 ^= 0x80808080u;
      r3 ^= 0x80808080u;
      unpack_pair(r0, r1, b[0], b[1]);
      unpack_pair(r2, r3, b[2], b[3]);
    } else {
      const int g_nt = warp_n >> 1;
      const int sub_wn = warp_n & 1;
#pragma unroll
      for (int n = 0; n < N_GROUPS; ++n) {
        const int n_group = sub_wn * 4 + n;
        const int word_offset = g_nt * 1024 + (k_part * 8 + n_group) * 32 + lane;
        const uint32_t word = *reinterpret_cast<const uint32_t*>(b_stage + word_offset * 4);
        b[n] = w8_dequant_packed(word);
      }
    }
  };

#pragma unroll
  for (int stage = 0; stage < STAGES - 1; ++stage) {
    const bool pred = stage < k_tiles;
    fetch_x(stage, stage, pred);
    fetch_b(stage, stage, pred);
    w8_cp_async_commit();
  }

  if (k_tiles > 0) {
    W8FragA a_buf[2][M_SUBS];
    W8FragB b_buf[2][N_GROUPS];
    w8_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_a(x_shared, 0, a_buf[0]);
    load_b(b_shared, 0, b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;
      const bool next_pred = next_tile < k_tiles;

      half* x_stage = x_shared + static_cast<std::size_t>(stage) * BLOCK_M * BK;
      const std::uint8_t* b_stage = b_shared + static_cast<std::size_t>(stage) * b_stage_bytes;

#pragma unroll
      for (int k_part = 0; k_part < K_PARTS; ++k_part) {
        const int cur = k_part & 1;
        const int nxt = cur ^ 1;

        if (k_part == 0) {
          fetch_x(write_stage, next_tile, next_pred);
        }

#pragma unroll
        for (int n = 0; n < N_HALF; ++n) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            w8_mma(a_buf[cur][m], b_buf[cur][n], acc[m][n]);
          }
        }

        if (k_part + 1 < K_PARTS) {
          load_a(x_stage, k_part + 1, a_buf[nxt]);
          if (k_part == 0) {
            fetch_b(write_stage, next_tile, next_pred);
            w8_cp_async_commit();
          }
          load_b(b_stage, k_part + 1, b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          w8_cp_async_wait<STAGES - 2>();
          __syncthreads();
          const int next_stage = (tile + 1) % STAGES;
          half* next_x_stage = x_shared + static_cast<std::size_t>(next_stage) * BLOCK_M * BK;
          const std::uint8_t* next_b_stage = b_shared + static_cast<std::size_t>(next_stage) * b_stage_bytes;
          load_a(next_x_stage, 0, a_buf[0]);
          load_b(next_b_stage, 0, b_buf[0]);
        }

#pragma unroll
        for (int n = N_HALF; n < N_GROUPS; ++n) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            w8_mma(a_buf[cur][m], b_buf[cur][n], acc[m][n]);
          }
        }
      }
    }
  }
  w8_cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int r = lane & 3;
  const bool split = scratch != nullptr;
  auto apply_relu2 = [](half2 h2) -> half2 {
    if constexpr (FuseRelu2) {
      const float2 f2 = __half22float2(h2);
      const float r0 = fmaxf(f2.x, 0.0f);
      const float r1 = fmaxf(f2.y, 0.0f);
      return __floats2half2_rn(r0 * r0, r1 * r1);
    } else {
      return h2;
    }
  };

  if (!split) {
    constexpr int kOutStride = (!Packed) ? (BN + 16) : (BN + 8);
    half* y_smem = reinterpret_cast<half*>(shared);
    if constexpr (!Packed) {
      float2 s_reg[N_GROUPS];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int col = block_n + warp_n * 32 + p * 16 + 4 * r;
        s_reg[2 * p]     = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col)));
        s_reg[2 * p + 1] = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col + 2)));
      }
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int lc = warp_n * 32 + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          const half2 h0a = apply_relu2(__floats2half2_rn(te.value[0] * s_reg[2 * p].x, to.value[0] * s_reg[2 * p].y));
          const half2 h0b = apply_relu2(__floats2half2_rn(te.value[1] * s_reg[2 * p + 1].x, to.value[1] * s_reg[2 * p + 1].y));
          const half2 h1a = apply_relu2(__floats2half2_rn(te.value[2] * s_reg[2 * p].x, to.value[2] * s_reg[2 * p].y));
          const half2 h1b = apply_relu2(__floats2half2_rn(te.value[3] * s_reg[2 * p + 1].x, to.value[3] * s_reg[2 * p + 1].y));
          uint2 u0, u1;
          u0.x = *reinterpret_cast<const uint32_t*>(&h0a);
          u0.y = *reinterpret_cast<const uint32_t*>(&h0b);
          u1.x = *reinterpret_cast<const uint32_t*>(&h1a);
          u1.y = *reinterpret_cast<const uint32_t*>(&h1b);
          *reinterpret_cast<uint2*>(y_smem + lr0 * kOutStride + lc) = u0;
          *reinterpret_cast<uint2*>(y_smem + lr1 * kOutStride + lc) = u1;
        }
      }
    } else {
      float2 s_reg[N_GROUPS];
#pragma unroll
      for (int n = 0; n < N_GROUPS; ++n) {
        const int col = block_n + (warp_n * N_GROUPS + n) * 8 + 2 * r;
        s_reg[n] = __half22float2(__ldg(reinterpret_cast<const half2*>(scales + col)));
      }
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          *reinterpret_cast<half2*>(y_smem + lr0 * kOutStride + lc) =
              apply_relu2(__floats2half2_rn(total.value[0] * s_reg[n].x, total.value[1] * s_reg[n].y));
          *reinterpret_cast<half2*>(y_smem + lr1 * kOutStride + lc) =
              apply_relu2(__floats2half2_rn(total.value[2] * s_reg[n].x, total.value[3] * s_reg[n].y));
        }
      }
    }
    __syncthreads();
    if constexpr (OutFp32) {
      constexpr int kOutF4 = BLOCK_M * (BN / 4);
#pragma unroll
      for (int idx = tid; idx < kOutF4; idx += THREADS) {
        const int lr = idx >> 5;
        const int lc = (idx & 31) << 2;
        const int gr = block_m + lr;
        if (gr < M) {
          const uint2 raw = *reinterpret_cast<const uint2*>(y_smem + lr * kOutStride + lc);
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
          *reinterpret_cast<float4*>(y_f32 + static_cast<std::int64_t>(gr) * N + block_n + lc) =
              make_float4(f0.x, f0.y, f1.x, f1.y);
        }
      }
    } else {
      const bool y_aligned16 =
          ((reinterpret_cast<std::uintptr_t>(y) | (static_cast<std::uintptr_t>(N) * sizeof(half))) & 15u) == 0;
      if (y_aligned16) {
        constexpr int kOutVec4 = BLOCK_M * (BN / 8);
#pragma unroll
        for (int idx = tid; idx < kOutVec4; idx += THREADS) {
          const int lr = idx >> 4;
          const int lc = (idx & 15) << 3;
          const int gr = block_m + lr;
          if (gr < M) {
            *reinterpret_cast<uint4*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
                *reinterpret_cast<const uint4*>(y_smem + lr * kOutStride + lc);
          }
        }
      } else {
        constexpr int kOutH2 = BLOCK_M * (BN / 2);
        for (int idx = tid; idx < kOutH2; idx += THREADS) {
          const int lr = idx >> 6;
          const int lc = (idx & 63) << 1;
          const int gr = block_m + lr;
          if (gr < M) {
            *reinterpret_cast<half2*>(y + static_cast<std::int64_t>(gr) * N + block_n + lc) =
                *reinterpret_cast<const half2*>(y_smem + lr * kOutStride + lc);
          }
        }
      }
    }
  } else if constexpr (BLOCK_M <= 64) {
    // Stride BN+4 (132 floats, 132 % 32 == 4) eliminates 2-way bank conflicts on float2 stores.
    constexpr int kF32Stride = BN + 4;
    float* f_smem = reinterpret_cast<float*>(shared);
    if constexpr (!Packed) {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int lc = warp_n * 32 + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc)     = make_float2(te.value[0], to.value[0]);
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc + 2) = make_float2(te.value[1], to.value[1]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc)     = make_float2(te.value[2], to.value[2]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc + 2) = make_float2(te.value[3], to.value[3]);
        }
      }
    } else {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int lc = (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          *reinterpret_cast<float2*>(f_smem + lr0 * kF32Stride + lc) = make_float2(total.value[0], total.value[1]);
          *reinterpret_cast<float2*>(f_smem + lr1 * kF32Stride + lc) = make_float2(total.value[2], total.value[3]);
        }
      }
    }
    __syncthreads();
    constexpr int kOutF32 = BLOCK_M * BN;
    for (int idx = tid; idx < kOutF32; idx += THREADS) {
      const int lr = idx >> 7;
      const int lc = idx & 127;
      const int gr = block_m + lr;
      if (gr < M) {
        atomicAdd(scratch + static_cast<std::int64_t>(gr) * N + block_n + lc,
                  f_smem[lr * kF32Stride + lc]);
      }
    }
  } else {
    if constexpr (!Packed) {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int col = block_n + warp_n * 32 + p * 16 + 4 * r;
          const W8FragC& te = acc[m][2 * p];
          const W8FragC& to = acc[m][2 * p + 1];
          if (row0 < M) {
            float* dst = scratch + static_cast<std::int64_t>(row0) * N + col;
            atomicAdd(dst + 0, te.value[0]);
            atomicAdd(dst + 1, to.value[0]);
            atomicAdd(dst + 2, te.value[1]);
            atomicAdd(dst + 3, to.value[1]);
          }
          if (row1 < M) {
            float* dst = scratch + static_cast<std::int64_t>(row1) * N + col;
            atomicAdd(dst + 0, te.value[2]);
            atomicAdd(dst + 1, to.value[2]);
            atomicAdd(dst + 2, te.value[3]);
            atomicAdd(dst + 3, to.value[3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int m = 0; m < M_SUBS; ++m) {
        const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int n = 0; n < N_GROUPS; ++n) {
          const int col = block_n + (warp_n * N_GROUPS + n) * 8 + 2 * r;
          const W8FragC& total = acc[m][n];
          if (row0 < M) {
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col, total.value[0]);
            atomicAdd(scratch + static_cast<std::int64_t>(row0) * N + col + 1, total.value[1]);
          }
          if (row1 < M) {
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col, total.value[2]);
            atomicAdd(scratch + static_cast<std::int64_t>(row1) * N + col + 1, total.value[3]);
          }
        }
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)weight; (void)scales;
  (void)local_k_begin; (void)local_k_end; (void)y; (void)scratch; (void)y_f32;
#endif
}

template <int BLOCK_M, int MIN_BLOCKS, bool Packed, bool FuseRelu2 = false, bool OutFp32 = false>
__global__ __launch_bounds__(256, MIN_BLOCKS) void w8a16_mma_8w_bn128_bk64_kernel(
    int M,
    int K,
    int N,
    const half* __restrict__ x,
    const std::int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    int k_begin,
    int k_end,
    half* __restrict__ y,
    float* __restrict__ scratch,
    float* __restrict__ y_f32 = nullptr) {
  const int total_k_tiles = k_end - k_begin;
  const int tiles_per_split = (total_k_tiles + static_cast<int>(gridDim.z) - 1) / static_cast<int>(gridDim.z);
  const int local_k_begin = k_begin + static_cast<int>(blockIdx.z) * tiles_per_split;
  const int local_k_end = min(k_end, local_k_begin + tiles_per_split);
  w8a16_mma_8w_bn128_bk64_core<BLOCK_M, Packed, FuseRelu2, OutFp32>(
      M, K, N, x, weight, scales, local_k_begin, local_k_end, y, scratch, y_f32);
}

template <int BLOCK_M, int MIN_BLOCKS>
__global__ __launch_bounds__(256, MIN_BLOCKS) void w8a16_mma_8w_bn128_bk64_3way_kernel(
    int M,
    int K,
    int N,
    W8ThreeWayParams params,
    int k_tiles_total) {
  const int grp = static_cast<int>(blockIdx.z);
  const half* x = (grp == 0) ? params.x[0] : ((grp == 1) ? params.x[1] : params.x[2]);
  const std::int8_t* qw = (grp == 0) ? params.qw[0] : ((grp == 1) ? params.qw[1] : params.qw[2]);
  const half* s = (grp == 0) ? params.s[0] : ((grp == 1) ? params.s[1] : params.s[2]);
  half* y = (grp == 0) ? params.y[0] : ((grp == 1) ? params.y[1] : params.y[2]);
  w8a16_mma_8w_bn128_bk64_core<BLOCK_M, true, false>(
      M, K, N, x, qw, s, 0, k_tiles_total, y, nullptr);
}

__global__ void w8a16_zero_f32_kernel(float* data, std::size_t count) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) data[index] = 0.0f;
}

__global__ void w8a16_zero_f32_vec4_kernel(float4* data, std::size_t count4) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count4) data[index] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

template <bool FuseRelu2 = false, bool OutFp32 = false>
__global__ void w8a16_scale_epilogue_kernel(
    const float* __restrict__ scratch,
    const half* __restrict__ scales,
    half* __restrict__ y,
    int M,
    int N,
    float* __restrict__ y_f32 = nullptr) {
  const std::size_t pair_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_pairs = static_cast<std::size_t>(M) * (N >> 1);
  if (pair_idx >= total_pairs) return;
  const int n2 = static_cast<int>(pair_idx % static_cast<std::size_t>(N >> 1));
  const float2 v = reinterpret_cast<const float2*>(scratch)[pair_idx];
  const float2 s = __half22float2(__ldg(reinterpret_cast<const half2*>(scales) + n2));
  half2 h2 = __floats2half2_rn(v.x * s.x, v.y * s.y);
  if constexpr (FuseRelu2) {
    const float2 f2 = __half22float2(h2);
    const float r0 = fmaxf(f2.x, 0.0f);
    const float r1 = fmaxf(f2.y, 0.0f);
    h2 = __floats2half2_rn(r0 * r0, r1 * r1);
  }
  if constexpr (OutFp32) {
    reinterpret_cast<float2*>(y_f32)[pair_idx] = __half22float2(h2);
  } else {
    reinterpret_cast<half2*>(y)[pair_idx] = h2;
  }
}

inline float* prepare_split_k_scratch(
    cudaStream_t stream, int M, int N, int split_k, void* workspace, std::size_t workspace_bytes) {
  if (split_k <= 1) return nullptr;
  const std::size_t count = static_cast<std::size_t>(M) * N;
  const std::size_t required = count * sizeof(float);
  if (workspace == nullptr || workspace_bytes < required) {
    std::fprintf(stderr, "W8A16 split-K workspace too small: need %zu bytes, have %zu\n",
                 required, workspace_bytes);
    std::exit(1);
  }
  float* scratch = reinterpret_cast<float*>(workspace);
  constexpr int threads = 256;
  if ((count & 3u) == 0 && (reinterpret_cast<std::uintptr_t>(scratch) & 15u) == 0) {
    const std::size_t count4 = count >> 2;
    w8a16_zero_f32_vec4_kernel<<<static_cast<int>((count4 + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<float4*>(scratch), count4);
  } else {
    w8a16_zero_f32_kernel<<<static_cast<int>((count + threads - 1) / threads), threads, 0, stream>>>(
        scratch, count);
  }
  return scratch;
}

template <bool FuseRelu2 = false, bool OutFp32 = false>
inline void launch_split_k_epilogue(
    cudaStream_t stream, float* scratch, const half* scales, half* y, int M, int N,
    float* y_f32 = nullptr) {
  if (scratch == nullptr) return;
  constexpr int threads = 256;
  const std::size_t pairs = static_cast<std::size_t>(M) * (N / 2);
  w8a16_scale_epilogue_kernel<FuseRelu2, OutFp32><<<static_cast<int>((pairs + threads - 1) / threads), threads, 0, stream>>>(
      scratch, scales, y, M, N, y_f32);
}

template <bool Packed, int TargetWaves>
inline int resolve_tuned_split_k(
    int M, int K, int N, int m_tiles, int n_tiles, int k_tiles_total,
    void* workspace, std::size_t workspace_bytes, int force_split_k) {
  int split_k = 1;
  const bool has_ws =
      workspace != nullptr && workspace_bytes >= static_cast<std::size_t>(M) * N * sizeof(float);
  if (force_split_k > 0) {
    split_k = force_split_k;
  } else if (!has_ws) {
    split_k = 1;
  } else if (const int tuned = lookup_tuned_split(K, N, Packed ? W8BLayout::PackedNK : W8BLayout::KN, M); tuned > 0) {
    split_k = tuned;
  } else {
    const int target_ctas = TargetWaves * std::max(1, cached_device_info().sm_count);
    while (n_tiles * m_tiles * split_k < target_ctas &&
           split_k * 2 <= k_tiles_total / 4) split_k *= 2;
  }
  if (split_k < 1) split_k = 1;
  if (split_k > k_tiles_total) split_k = k_tiles_total;
  return split_k;
}

template <int BLOCK_M, int BK, int STAGES, int MIN_BLOCKS, bool Packed, bool FuseRelu2 = false, bool OutFp32 = false>
void launch_mma_4w_bn64(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* weight,
    const half* scales,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k,
    float* y_f32 = nullptr) {
  constexpr int BN = 64;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  int split_k = 1;
  const bool has_ws =
      workspace != nullptr && workspace_bytes >= static_cast<std::size_t>(M) * N * sizeof(float);
  const int sm = std::max(1, cached_device_info().sm_count);
  const int grid_tiles = n_tiles * m_tiles;
  // Avoid applying a split_k tuned on launch_mma_8w<32,128> (when FuseRelu2=false)
  // to the 2x-wider grid of FuseRelu2=true 4w_bn64<32,64>.
  const bool tuned_on_other_kernel =
      FuseRelu2 && M == 32 && (N % 128 == 0) && Packed && N >= 32768 && (N / 128) >= sm * 2;
  if (force_split_k > 0) {
    split_k = force_split_k;
  } else if (!has_ws) {
    split_k = 1;
  } else if (const int tuned = tuned_on_other_kernel
                                   ? 0
                                   : lookup_tuned_split(K, N, Packed ? W8BLayout::PackedNK : W8BLayout::KN, M);
             tuned > 0) {
    split_k = tuned;
  } else {
    const int target_ctas = (M <= 64) ? (sm * 2) : sm;
    while (grid_tiles * split_k < target_ctas && split_k * 2 <= k_tiles_total / 4 &&
           static_cast<std::size_t>(M) * N * sizeof(float) <= (4u << 20)) {
      split_k *= 2;
    }
    // For deep K (e.g. 2.9B/7.2B FFN value K>=10240 at M>=64) with < 4 CTAs/SM,
    // split_k=2 improves multi-wave occupancy while keeping scratch in L2.
    if (split_k == 1 && (K >= 16384 || (K >= 10240 && M >= 64)) && grid_tiles < sm * 4 &&
        static_cast<std::size_t>(M) * N * sizeof(float) <= (4u << 20)) {
      split_k = 2;
    }
  }
  if (split_k < 1) split_k = 1;
  if (split_k > k_tiles_total) split_k = k_tiles_total;
  float* scratch = prepare_split_k_scratch(stream, M, N, split_k, workspace, workspace_bytes);
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes);
  configure_shared_memory(w8a16_mma_4w_bn64_kernel<BLOCK_M, BK, STAGES, MIN_BLOCKS, Packed, FuseRelu2, OutFp32>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
  w8a16_mma_4w_bn64_kernel<BLOCK_M, BK, STAGES, MIN_BLOCKS, Packed, FuseRelu2, OutFp32><<<grid, 128, shared_bytes, stream>>>(
      M, K, N, x, weight, scales, 0, k_tiles_total, y, scratch, y_f32);
  launch_split_k_epilogue<FuseRelu2, OutFp32>(stream, scratch, scales, y, M, N, y_f32);
}

template <int BLOCK_M, int BK, int STAGES, int MIN_BLOCKS>
void launch_mma_4w_bn64_3way(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const W8ThreeWayParams& params) {
  constexpr int BN = 64;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes);
  configure_shared_memory(w8a16_mma_4w_bn64_3way_kernel<BLOCK_M, BK, STAGES, MIN_BLOCKS>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), 3u);
  w8a16_mma_4w_bn64_3way_kernel<BLOCK_M, BK, STAGES, MIN_BLOCKS><<<grid, 128, shared_bytes, stream>>>(
      M, K, N, params, k_tiles_total);
}

template <int BLOCK_M, int MIN_BLOCKS, bool Packed, bool FuseRelu2 = false, bool OutFp32 = false>
void launch_mma_8w_bn128_bk64(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* weight,
    const half* scales,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k,
    float* y_f32 = nullptr) {
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  int split_k = 1;
  const bool has_ws =
      workspace != nullptr && workspace_bytes >= static_cast<std::size_t>(M) * N * sizeof(float);
  const int sm = std::max(1, cached_device_info().sm_count);
  const int grid_tiles = m_tiles * n_tiles;
  if (force_split_k > 0) {
    split_k = force_split_k;
  } else if (!has_ws) {
    split_k = 1;
  } else if (M <= 128) {
    const int tuned = lookup_tuned_split(K, N, Packed ? W8BLayout::PackedNK : W8BLayout::KN, M);
    if (tuned > 0) {
      split_k = tuned;
    } else {
      // Untuned fallback: fill >= 2 CTAs/SM (1 full wave of 8-warp blocks) when scratch fits L2.
      const int target_ctas = sm * 2;
      while (grid_tiles * split_k < target_ctas && split_k * 2 <= k_tiles_total / 4 &&
             static_cast<std::size_t>(M) * N * sizeof(float) <= (4u << 20)) {
        split_k *= 2;
      }
    }
  } else if (!Packed && K >= 8192 && grid_tiles < sm * 4 &&
             static_cast<std::size_t>(M) * N * sizeof(float) <= (8u << 20)) {
    // Deep-K Prefill KN (e.g. 2.9B ffn_value M=512, K=10240, N=2560 -> 160 CTAs = 1.74 waves):
    // split_k=2 halves wave-tail quantization while keeping FP32 scratch L2-resident.
    split_k = 2;
  }
  if (split_k < 1) split_k = 1;
  if (split_k > k_tiles_total) split_k = k_tiles_total;
  float* scratch = prepare_split_k_scratch(stream, M, N, split_k, workspace, workspace_bytes);
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes);
  configure_shared_memory(
      w8a16_mma_8w_bn128_bk64_kernel<BLOCK_M, MIN_BLOCKS, Packed, FuseRelu2, OutFp32>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
  w8a16_mma_8w_bn128_bk64_kernel<BLOCK_M, MIN_BLOCKS, Packed, FuseRelu2, OutFp32><<<grid, 256, shared_bytes, stream>>>(
      M, K, N, x, weight, scales, 0, k_tiles_total, y, scratch, y_f32);
  launch_split_k_epilogue<FuseRelu2, OutFp32>(stream, scratch, scales, y, M, N, y_f32);
}

template <int BLOCK_M, int MIN_BLOCKS>
void launch_mma_8w_bn128_bk64_3way(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const W8ThreeWayParams& params) {
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes);
  configure_shared_memory(
      w8a16_mma_8w_bn128_bk64_3way_kernel<BLOCK_M, MIN_BLOCKS>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), 3u);
  w8a16_mma_8w_bn128_bk64_3way_kernel<BLOCK_M, MIN_BLOCKS><<<grid, 256, shared_bytes, stream>>>(
      M, K, N, params, k_tiles_total);
}

bool use_w8a16_prefill_bn128() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_PREFILL_BN128")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    return true;
  }();
  return enabled;
}

bool use_w8a16_gemv_2w() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_GEMV_2W")) {
      if (env[0] == '1' && env[1] == '\0') return true;
    }
    return false;
  }();
  return enabled;
}

bool use_w8a16_3way() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_3WAY")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    return true;
  }();
  return enabled;
}

bool use_w8a16_prefill_4w() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_PREFILL_4W")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    return true;
  }();
  return enabled;
}

bool use_w8a16_decode_4w() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_4W_DECODE")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    return true;
  }();
  return enabled;
}

bool use_w8a16_prefill_bm128() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_W8A16_PREFILL_BM128")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    return true;
  }();
  return enabled;
}

template <int BLOCK_M, int BN, int MIN_BLOCKS, bool Packed, int TargetWaves>
void launch_mma_8w(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* weight,
    const half* scales,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k) {
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  const int split_k = resolve_tuned_split_k<Packed, TargetWaves>(
      M, K, N, m_tiles, n_tiles, k_tiles_total, workspace, workspace_bytes, force_split_k);
  float* scratch = prepare_split_k_scratch(stream, M, N, split_k, workspace, workspace_bytes);
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes);
  configure_shared_memory(w8a16_mma_8w_kernel<BLOCK_M, BN, MIN_BLOCKS, Packed>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
  w8a16_mma_8w_kernel<BLOCK_M, BN, MIN_BLOCKS, Packed><<<grid, 256, shared_bytes, stream>>>(
      M, K, N, x, weight, scales, 0, k_tiles_total, y, scratch);
  launch_split_k_epilogue<false>(stream, scratch, scales, y, M, N);
}

template <int BLOCK_M, bool Packed>
void launch_mma_gemm(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* weight,
    const half* scales,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k) {
  constexpr int BK = 64;
  constexpr int BN = 64;
  constexpr int STAGES = 4;
  const int k_tiles_total = K / BK;
  const int m_tiles = (M + BLOCK_M - 1) / BLOCK_M;
  const int n_tiles = N / BN;
  const int split_k = resolve_tuned_split_k<Packed, 2>(
      M, K, N, m_tiles, n_tiles, k_tiles_total, workspace, workspace_bytes, force_split_k);
  float* scratch = prepare_split_k_scratch(stream, M, N, split_k, workspace, workspace_bytes);
  const std::size_t x_stage_bytes = static_cast<std::size_t>(BLOCK_M) * BK * sizeof(half);
  const std::size_t b_stage_bytes = static_cast<std::size_t>(BK) * BN;
  constexpr int reduction_j = BLOCK_M >= 128 ? 4 : 1;
  const std::size_t shared_bytes = STAGES * (x_stage_bytes + b_stage_bytes) +
                                   static_cast<std::size_t>(reduction_j) * 8 * 32 * 4 * sizeof(float);
  configure_shared_memory(w8a16_mma_kernel<BLOCK_M, Packed>, shared_bytes);
  const dim3 grid(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
  w8a16_mma_kernel<BLOCK_M, Packed><<<grid, 256, shared_bytes, stream>>>(
      M, K, N, x, weight, scales, 0, k_tiles_total, y, scratch);
  launch_split_k_epilogue<false>(stream, scratch, scales, y, M, N);
}

__global__ void w8a16_relu2_inplace_kernel(half* __restrict__ y, std::size_t pairs) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  const float2 f = __half22float2(reinterpret_cast<const half2*>(y)[idx]);
  const float r0 = fmaxf(f.x, 0.0f);
  const float r1 = fmaxf(f.y, 0.0f);
  reinterpret_cast<half2*>(y)[idx] = __floats2half2_rn(r0 * r0, r1 * r1);
}

template <bool FuseRelu2>
bool launch_sm80_w8a16_4w(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* qweight,
    const half* scale,
    W8BLayout layout,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k) {
  const bool packed = (layout == W8BLayout::PackedNK);
  const int sm = std::max(1, cached_device_info().sm_count);
  const bool has_ws =
      workspace != nullptr && workspace_bytes >= static_cast<std::size_t>(M) * N * sizeof(float);
  if (M <= 16) {
    if (!use_w8a16_decode_4w()) return false;
    if (!packed) {
      launch_mma_4w_bn64<16, 64, 4, 4, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      return true;
    }
    // At M <= 16, 8-warp mma_gemm<16> (2 K-warps per N-tile) beats 4-warp bn64 on
    // mid-sized N (4096..16384), while 4w_bn64<16> wins when N-tiles < SM (e.g. N=2560)
    // or very wide N (head N=65536) where per-CTA K-reduction overhead dominates.
    if (!FuseRelu2 && (N / 64) >= sm && N < 32768) return false;
    launch_mma_4w_bn64<16, 64, 4, 4, true, FuseRelu2>(
        stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    return true;
  }
  if (M <= 32) {
    if (!use_w8a16_decode_4w()) return false;
    // For narrow PackedNK N (N/64 < 2*SM, e.g. 2.9B/7.2B att_output N=2560/4096 -> 40/64 CTAs),
    // BN=32 BK=64 doubles CTA count (80/128 CTAs) with 0 split-K launches and 0 LDGSTS BC.
    if (packed && M > 16 && force_split_k == 0 && (N / 64) < sm * 2) {
      constexpr std::size_t shared_bytes = 3 * (32 * 64 * sizeof(half) + 64 * 32);
      w8a16_mma_4w_bn32_bk64_kernel<32, 5, FuseRelu2>
          <<<dim3(1u, static_cast<unsigned>(N / 32), 1u), 128, shared_bytes, stream>>>(
              M, K, N, x, qweight, scale, y);
      return true;
    }
    // For KN decode at M=17..32 (e.g. 2.9B ffn_value), 8w_bn128_bk64<32,2> (36 KiB SMEM ->
    // 2 CTAs/SM = 16 warps/SM) eliminates the 25% LDGSTS shared-wavefront penalty of BN=64 BK=32
    // when either (N/128) >= sm (fills SMs directly) or (N/64) < sm (4w_bn64 already underfills
    // SMs and needs split-K anyway). When (N/64) >= sm && (N/128) < sm (e.g. 7.2B N=4096 on 46 SMs),
    // 4w_bn64 keeps >= 1 CTA/SM without dropping below SM count or adding extra split-K overhead.
    if (!packed && M > 16 && use_w8a16_prefill_bn128() && (N % 128 == 0) &&
        K >= 256 && (((N / 128) >= sm) || ((N / 64) < sm && has_ws))) {
      launch_mma_8w_bn128_bk64<32, 2, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      return true;
    }
    // Only route ultra-wide PackedNK (e.g. head N=65536) to 8w_kernel<32,128>;
    // 4w_bn64<32,64> (0-BC BK=64 + staged epilogue) handles FFN key N<=16384 for both fused
    // and unfused paths.
    if (!FuseRelu2 && M == 32 && (N % 128 == 0) && packed && N >= 32768 && (N / 128) >= sm * 2) {
      return false;
    }
    if (packed) {
      launch_mma_4w_bn64<32, 64, 3, 4, true, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    } else {
      launch_mma_4w_bn64<32, 32, 4, 5, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    }
    return true;
  }
  if (M <= 64) {
    if (!use_w8a16_decode_4w()) return false;
    // For wide PackedNK at M=33..64 (e.g. 2.9B/7.2B ffn_key, head), 8w_bn128_bk64<64,2>
    // keeps 16 warps/SM (33.3% occ, same as 4w_bn64<64,32,4,4>) while eliminating the 2x
    // LDGSTS wavefront penalty and halving X reads. Narrow N stays on 4w_bn64<64,32,4,4>
    // (4 CTAs/SM) so split-K fills all SMs without dropping occupancy to 16.7%.
    if (packed && use_w8a16_prefill_bn128() && (N % 128 == 0) && (N / 128) >= sm) {
      launch_mma_8w_bn128_bk64<64, 2, true, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      return true;
    }
    // For KN decode at M=33..64 (e.g. 2.9B/7.2B ffn_value), 8w_bn128_bk64<64,2> eliminates
    // the 25% LDGSTS wavefront penalty and raises occupancy from ~18% to ~28-33% with split-K.
    if (!packed && use_w8a16_prefill_bn128() && (N % 128 == 0) &&
        K >= 256 && (has_ws || (N / 128) >= sm)) {
      launch_mma_8w_bn128_bk64<64, 2, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      return true;
    }
    // For narrow PackedNK at M=33..64 (e.g. 2.9B/7.2B att_output N=2560/4096 where BN=64
    // has 18% LDGSTS excess and underfills SMs or requires split-K), BN=32 BK=64 (30 KiB SMEM,
    // 3 CTAs/SM) doubles CTA count (80/128 CTAs) with 0% LDGSTS excess and 0 split-K launches.
    if (packed && force_split_k == 0 && (N / 128) < sm) {
      constexpr std::size_t shared_bytes = 3 * (64 * 64 * sizeof(half) + 64 * 32);
      w8a16_mma_4w_bn32_bk64_kernel<64, 3, FuseRelu2>
          <<<dim3(1u, static_cast<unsigned>(N / 32), 1u), 128, shared_bytes, stream>>>(
              M, K, N, x, qweight, scale, y);
      return true;
    }
    if (packed) {
      launch_mma_4w_bn64<64, 32, 4, 4, true, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    } else {
      launch_mma_4w_bn64<64, 32, 4, 4, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    }
    return true;
  }
  if (!use_w8a16_prefill_4w()) return false;
  // For KN at M = 97..128 (e.g. B=128 ffn_value), 8w_bn128_bk64<64,2> eliminates the 25%
  // LDGSTS wavefront penalty while keeping 16 warps/SM. M = 65..96 stays on 4w_bn64<32,32,4,5>
  // so 3 M-tiles x (N/64) fill all SMs without relying on M=128's tuned split_k.
  if (!packed && M > 96 && M <= 128 && use_w8a16_prefill_bn128() && (N % 128 == 0) &&
      K >= 256 && (has_ws || (N / 128) >= sm)) {
    launch_mma_8w_bn128_bk64<64, 2, false, FuseRelu2>(
        stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    return true;
  }
  // For 64 < M <= 96 (e.g. B=80..96), BM=32 uses 3 M-tiles (<=96 rows) instead of
  // 2 BM=64 tiles (128 rows), cutting wasted M-padding by up to 25% while raising CTA count 1.5x.
  // For 96 < M <= 128 on narrow N where BM=64 underfills SMs (< 2 CTAs/SM), BM=32 doubles
  // CTA occupancy without incurring split-K atomicAdd/epilogue overhead.
  const bool use_mid_bm32 =
      use_w8a16_decode_4w() &&
      ((M <= 96) || (M <= 128 && ((M + 63) / 64) * (N / 64) < sm * 2));
  if (use_mid_bm32) {
    // At M = 65..128 (2..4 M-tiles), grid has 3..10 CTAs/SM so BK=32 (16 KiB SMEM, 5 CTAs/SM)
    // maintains higher occupancy than BK=64 (24 KiB SMEM, 4 CTAs/SM).
    if (packed) {
      launch_mma_4w_bn64<32, 32, 4, 5, true, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    } else {
      launch_mma_4w_bn64<32, 32, 4, 5, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    }
    return true;
  }
  // Prefill (M >= 128, N % 128 == 0): 8-warp BM=64 BN=128 BK=64 (48 KiB SMEM -> 2 CTAs/SM =
  // 16 warps/SM) eliminates the 2x LDGSTS wavefront penalty on both X (128B/row) and KN B
  // (128B/row), halves X reads, and halves barriers per Tensor Core FLOP. Require >= 2 full
  // 2-CTA/SM waves for PackedNK (4*SM CTAs) and >= 1 full wave for KN (2*SM CTAs, where
  // eliminating KN B's 25% LDGSTS penalty dominates) so 1-CTA/SM tail waves never hurt overlap.
  if (use_w8a16_prefill_bn128() && M >= 128 && (N % 128 == 0)) {
    const int n128 = N / 128;
    const int m64 = (M + 63) / 64;
    const int min_ctas = packed ? (sm * 4) : (sm * 2);
    if (m64 * n128 >= min_ctas) {
      if (packed) {
        launch_mma_8w_bn128_bk64<64, 2, true, FuseRelu2>(
            stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      } else {
        launch_mma_8w_bn128_bk64<64, 2, false, FuseRelu2>(
            stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
      }
      return true;
    }
  }
  const bool use_bm128 =
      M >= 512 && use_w8a16_prefill_bm128() &&
      ((M + 127) / 128) * (N / 64) >= sm * 4;
  if (use_bm128) {
    if (packed) {
      launch_mma_4w_bn64<128, 32, 3, 2, true, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    } else {
      launch_mma_4w_bn64<128, 32, 3, 2, false, FuseRelu2>(
          stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
    }
    return true;
  }
  if (packed) {
    launch_mma_4w_bn64<64, 32, 4, 4, true, FuseRelu2>(
        stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
  } else {
    launch_mma_4w_bn64<64, 32, 4, 4, false, FuseRelu2>(
        stream, M, K, N, x, qweight, scale, y, workspace, workspace_bytes, force_split_k);
  }
  return true;
}

}  // namespace

W8A16DeviceInfo rwkv7_w8a16_device_info() {
  return cached_device_info();
}

void rwkv7_w8a16_tuning_reset() {
  std::lock_guard<std::mutex> lock(g_tuning_mutex);
  g_tuning_splits.clear();
  g_tuning_epoch.fetch_add(1, std::memory_order_release);
}

void rwkv7_w8a16_tuning_set(int K, int N, W8BLayout layout, int m_bucket, int split_k) {
  const int bucket = tune_m_bucket(m_bucket);
  if (K <= 0 || N <= 0 || bucket == 0 || split_k <= 0) return;
  std::lock_guard<std::mutex> lock(g_tuning_mutex);
  g_tuning_splits[{current_device(), K, N, layout_key(layout), bucket}] = split_k;
  g_tuning_epoch.fetch_add(1, std::memory_order_release);
}

int rwkv7_w8a16_tuning_get(int K, int N, W8BLayout layout, int M) {
  return lookup_tuned_split(K, N, layout, M);
}

void rwkv7_w8a16_linear_launch(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* qweight,
    const half* scale,
    W8BLayout layout,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (N % 64 || K % 64 || !x || !qweight || !scale || !y || force_split_k < 0 ||
      (layout != W8BLayout::NK && layout != W8BLayout::KN && layout != W8BLayout::PackedNK) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 ||
      reinterpret_cast<std::uintptr_t>(qweight) % 16 ||
      reinterpret_cast<std::uintptr_t>(scale) % 4 ||
      reinterpret_cast<std::uintptr_t>(y) % 4 ||
      (workspace && reinterpret_cast<std::uintptr_t>(workspace) % alignof(float)))
    throw std::invalid_argument("W8A16 requires valid buffers, layout, and aligned dimensions/pointers");
  if ((std::size_t(N) / 64) > 65535 || (std::size_t(M) + 15) / 16 > 65535 ||
      force_split_k > 65535)
    throw std::invalid_argument("W8A16 launch grid exceeds device limits");
  const int major = cached_device_info().compute_major;
  if (major >= 8 && (layout == W8BLayout::PackedNK || layout == W8BLayout::KN)) {
    // At M == 1, Tensor-Core mma<16> wastes 15/16 rows and suffers SM/wave-tail
    // underutilization; the dedicated PackedNK Warp-GEMV hits ~90%+ peak DRAM BW.
    // For M >= 2, Tensor-Core mma<16> has higher throughput than scalar FMA GEMV.
    if (layout == W8BLayout::PackedNK && M == 1 && force_split_k == 0) {
      const int blocks = N / 8;
      const int sm = std::max(1, cached_device_info().sm_count);
      const dim3 grid(static_cast<unsigned>(blocks), 1, 1);
      // Avoid 1.0..1.6 tail-wave quantization (e.g. N=4096 -> 512 blocks on 46 SMs -> 1.11 waves
      // at 4 warps/CTA vs 0.70 single wave at 2 warps/CTA) while keeping >=4 warps for small/wide N.
      const int cap4 = sm * 10;
      const int cap2 = sm * 16;
      if (use_w8a16_gemv_2w() || (blocks > cap4 && blocks <= cap2)) {
        w8a16_packed_gemv_kernel<1, 2, false><<<grid, 64, 0, stream>>>(M, K, N, x, qweight, scale, y);
      } else if (blocks < sm * 6 && (K / 16) >= 32) {
        w8a16_packed_gemv_kernel<1, 8, false><<<grid, 256, 0, stream>>>(M, K, N, x, qweight, scale, y);
      } else {
        w8a16_packed_gemv_kernel<1, 4, false><<<grid, 128, 0, stream>>>(M, K, N, x, qweight, scale, y);
      }
      return;
    }
    if (launch_sm80_w8a16_4w<false>(stream, M, K, N, x, qweight, scale, layout, y,
                                    workspace, workspace_bytes, force_split_k)) {
      return;
    }
    // Dedicated BM=32xBN=128 kernel avoids wasting 50% of BM=64 Tensor-Core rows at M=32.
    if (M == 32 && N % 128 == 0) {
      if (layout == W8BLayout::PackedNK) {
        launch_mma_8w<32, 128, 2, true, 2>(stream, M, K, N, x, qweight, scale, y,
                                           workspace, workspace_bytes, force_split_k);
      } else {
        launch_mma_8w<32, 128, 2, false, 2>(stream, M, K, N, x, qweight, scale, y,
                                            workspace, workspace_bytes, force_split_k);
      }
      return;
    }
    if (M <= 16) {
      if (layout == W8BLayout::PackedNK) {
        launch_mma_gemm<16, true>(stream, M, K, N, x, qweight, scale, y,
                                  workspace, workspace_bytes, force_split_k);
      } else {
        launch_mma_gemm<16, false>(stream, M, K, N, x, qweight, scale, y,
                                   workspace, workspace_bytes, force_split_k);
      }
    } else if (M <= 32) {
      if (layout == W8BLayout::PackedNK) {
        launch_mma_gemm<32, true>(stream, M, K, N, x, qweight, scale, y,
                                  workspace, workspace_bytes, force_split_k);
      } else {
        launch_mma_gemm<32, false>(stream, M, K, N, x, qweight, scale, y,
                                   workspace, workspace_bytes, force_split_k);
      }
    } else if (M <= 64) {
      if (layout == W8BLayout::PackedNK) {
        if (N % 128 == 0) {
          launch_mma_8w<64, 128, 2, true, 2>(stream, M, K, N, x, qweight, scale, y,
                                             workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_gemm<64, true>(stream, M, K, N, x, qweight, scale, y,
                                    workspace, workspace_bytes, force_split_k);
        }
      } else {
        if (N % 128 == 0) {
          launch_mma_8w<64, 128, 2, false, 2>(stream, M, K, N, x, qweight, scale, y,
                                              workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_gemm<64, false>(stream, M, K, N, x, qweight, scale, y,
                                     workspace, workspace_bytes, force_split_k);
        }
      }
    } else if (use_w8a16_prefill_4w()) {
      // 4-warp BM=64xBN=64xBK=32 (4 stages, 24 KiB SMEM -> 4 CTAs/SM, cross-tile
      // register prefetch + L2 Group-M swizzle): eliminates bm128 wave quantization
      // and reaches ~83-87% Tensor Core active across M > 64 Prefill shapes.
      if (layout == W8BLayout::PackedNK) {
        launch_mma_4w_bn64<64, 32, 4, 4, true>(stream, M, K, N, x, qweight, scale, y,
                                               workspace, workspace_bytes, force_split_k);
      } else {
        launch_mma_4w_bn64<64, 32, 4, 4, false>(stream, M, K, N, x, qweight, scale, y,
                                                workspace, workspace_bytes, force_split_k);
      }
    } else if (M <= 128) {
      if (N % 128 == 0) {
        if (layout == W8BLayout::PackedNK) {
          launch_mma_8w<128, 128, 1, true, 1>(stream, M, K, N, x, qweight, scale, y,
                                              workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_8w<128, 128, 1, false, 1>(stream, M, K, N, x, qweight, scale, y,
                                               workspace, workspace_bytes, force_split_k);
        }
      } else {
        if (layout == W8BLayout::PackedNK) {
          launch_mma_8w<128, 64, 1, true, 1>(stream, M, K, N, x, qweight, scale, y,
                                             workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_8w<128, 64, 1, false, 1>(stream, M, K, N, x, qweight, scale, y,
                                              workspace, workspace_bytes, force_split_k);
        }
      }
    } else {
      if (layout == W8BLayout::PackedNK) {
        if (N % 128 == 0) {
          launch_mma_8w<128, 128, 1, true, 1>(stream, M, K, N, x, qweight, scale, y,
                                              workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_gemm<64, true>(stream, M, K, N, x, qweight, scale, y,
                                    workspace, workspace_bytes, force_split_k);
        }
      } else {
        if (N % 128 == 0) {
          launch_mma_8w<128, 128, 1, false, 1>(stream, M, K, N, x, qweight, scale, y,
                                               workspace, workspace_bytes, force_split_k);
        } else {
          launch_mma_gemm<64, false>(stream, M, K, N, x, qweight, scale, y,
                                     workspace, workspace_bytes, force_split_k);
        }
      }
    }
    return;
  }
  if (layout == W8BLayout::PackedNK) {
    std::fprintf(stderr, "Packed W8A16 requires compute capability 8.0 or newer\n");
    std::exit(1);
  }
  if (layout == W8BLayout::NK && M <= 4) {
    if (M == 1) {
      w8a16_gemv_kernel<128, 4, 1><<<N / 4, 128, 0, stream>>>(M, K, N, x, qweight, scale, y);
    } else if (M == 2) {
      w8a16_gemv_kernel<128, 4, 2><<<N / 4, 128, 0, stream>>>(M, K, N, x, qweight, scale, y);
    } else if (M <= 4) {
      w8a16_gemv_kernel<128, 4, 4><<<N / 4, 128, 0, stream>>>(M, K, N, x, qweight, scale, y);
    }
    return;
  }
  if (N <= 4096 || (N % 128) != 0) {
    const bool use_nk_bk128 = layout == W8BLayout::NK && K >= 4096 && (K % 128) == 0;
    if (M <= 16) {
      if (use_nk_bk128) {
        launch_gemm<16, 64, 128, 128>(stream, M, K, N, x, qweight, scale, layout, y);
      } else {
        launch_gemm<16, 64, 64, 128, true>(stream, M, K, N, x, qweight, scale, layout, y);
      }
    } else if (M <= 32) {
      if (use_nk_bk128) {
        launch_gemm<32, 64, 128, 128>(stream, M, K, N, x, qweight, scale, layout, y);
      } else {
        launch_gemm<32, 64, 64, 128, true>(stream, M, K, N, x, qweight, scale, layout, y);
      }
    } else {
      if (use_nk_bk128) {
        launch_gemm<64, 64, 128, 128>(stream, M, K, N, x, qweight, scale, layout, y);
      } else {
        launch_gemm<64, 64, 64, 128, true>(stream, M, K, N, x, qweight, scale, layout, y);
      }
    }
    return;
  }
  if (M <= 16) {
    if (layout == W8BLayout::KN && K >= 8192 && (K % 128) == 0) {
      launch_gemm<16, 128, 128, 128>(stream, M, K, N, x, qweight, scale, layout, y);
    } else if (layout == W8BLayout::NK) {
      launch_gemm<16, 128, 64, 128, true>(stream, M, K, N, x, qweight, scale, layout, y);
    } else {
      launch_gemm<16, 128, 64, 128>(stream, M, K, N, x, qweight, scale, layout, y);
    }
  } else if (M <= 32) {
    if (layout == W8BLayout::KN && K >= 8192 && (K % 128) == 0) {
      launch_gemm<32, 128, 128, 256>(stream, M, K, N, x, qweight, scale, layout, y);
    } else if (layout == W8BLayout::NK) {
      launch_gemm<32, 128, 64, 256, true>(stream, M, K, N, x, qweight, scale, layout, y);
    } else {
      launch_gemm<32, 128, 64, 256>(stream, M, K, N, x, qweight, scale, layout, y);
    }
  } else {
    if (layout == W8BLayout::KN && K >= 8192 && (K % 128) == 0) {
      launch_gemm<32, 128, 128, 256>(stream, M, K, N, x, qweight, scale, layout, y);
    } else if (layout == W8BLayout::NK) {
      launch_gemm<64, 128, 64, 256, true>(stream, M, K, N, x, qweight, scale, layout, y);
    } else {
      launch_gemm<64, 128, 64, 256>(stream, M, K, N, x, qweight, scale, layout, y);
    }
  }
}

void rwkv7_w8a16_linear_relu2_launch(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* qweight,
    const half* scale,
    W8BLayout layout,
    half* y,
    void* workspace,
    std::size_t workspace_bytes,
    int force_split_k) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (N % 64 || K % 64 || !x || !qweight || !scale || !y || force_split_k < 0 ||
      (layout != W8BLayout::NK && layout != W8BLayout::KN && layout != W8BLayout::PackedNK) ||
      reinterpret_cast<std::uintptr_t>(x) % 16 ||
      reinterpret_cast<std::uintptr_t>(qweight) % 16 ||
      reinterpret_cast<std::uintptr_t>(scale) % 4 ||
      reinterpret_cast<std::uintptr_t>(y) % 4 ||
      (workspace && reinterpret_cast<std::uintptr_t>(workspace) % alignof(float)))
    throw std::invalid_argument("W8A16 requires valid buffers, layout, and aligned dimensions/pointers");
  const int major = cached_device_info().compute_major;
  if (major >= 8 && (layout == W8BLayout::PackedNK || layout == W8BLayout::KN)) {
    if (layout == W8BLayout::PackedNK && M == 1 && force_split_k == 0) {
      const int blocks = N / 8;
      const int sm = std::max(1, cached_device_info().sm_count);
      const dim3 grid(static_cast<unsigned>(blocks), 1, 1);
      const int cap4 = sm * 10;
      const int cap2 = sm * 16;
      if (use_w8a16_gemv_2w() || (blocks > cap4 && blocks <= cap2)) {
        w8a16_packed_gemv_kernel<1, 2, true><<<grid, 64, 0, stream>>>(M, K, N, x, qweight, scale, y);
      } else if (blocks < sm * 6 && (K / 16) >= 32) {
        w8a16_packed_gemv_kernel<1, 8, true><<<grid, 256, 0, stream>>>(M, K, N, x, qweight, scale, y);
      } else {
        w8a16_packed_gemv_kernel<1, 4, true><<<grid, 128, 0, stream>>>(M, K, N, x, qweight, scale, y);
      }
      return;
    }
    if (launch_sm80_w8a16_4w<true>(stream, M, K, N, x, qweight, scale, layout, y,
                                   workspace, workspace_bytes, force_split_k)) {
      return;
    }
  }
  rwkv7_w8a16_linear_launch(
      stream, M, K, N, x, qweight, scale, layout, y, workspace, workspace_bytes, force_split_k);
  constexpr int threads = 256;
  const std::size_t pairs = static_cast<std::size_t>(M) * (N / 2);
  w8a16_relu2_inplace_kernel<<<static_cast<int>((pairs + threads - 1) / threads), threads, 0, stream>>>(y, pairs);
}

bool rwkv7_w8a16_linear_f32_launch(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x,
    const std::int8_t* qweight,
    const half* scale,
    W8BLayout layout,
    float* y_f32,
    void* workspace,
    std::size_t workspace_bytes) {
  if (M <= 0 || K <= 0 || N <= 0) return true;
  if (layout != W8BLayout::PackedNK || (N % 64) != 0 || (K % 64) != 0 ||
      !x || !qweight || !scale || !y_f32 ||
      (reinterpret_cast<std::uintptr_t>(x) & 15u) != 0 ||
      (reinterpret_cast<std::uintptr_t>(qweight) & 15u) != 0 ||
      (reinterpret_cast<std::uintptr_t>(scale) & 3u) != 0 ||
      (reinterpret_cast<std::uintptr_t>(y_f32) & 15u) != 0 ||
      (workspace && (reinterpret_cast<std::uintptr_t>(workspace) % alignof(float)) != 0)) {
    return false;
  }
  const int major = cached_device_info().compute_major;
  if (major < 8) return false;
  const int sm = std::max(1, cached_device_info().sm_count);
  if (M == 1) {
    const int blocks = N / 8;
    const dim3 grid(static_cast<unsigned>(blocks), 1, 1);
    const int cap4 = sm * 10;
    const int cap2 = sm * 16;
    if (use_w8a16_gemv_2w() || (blocks > cap4 && blocks <= cap2)) {
      w8a16_packed_gemv_kernel<1, 2, false, true><<<grid, 64, 0, stream>>>(
          M, K, N, x, qweight, scale, nullptr, y_f32);
    } else if (blocks < sm * 6 && (K / 16) >= 32) {
      w8a16_packed_gemv_kernel<1, 8, false, true><<<grid, 256, 0, stream>>>(
          M, K, N, x, qweight, scale, nullptr, y_f32);
    } else {
      w8a16_packed_gemv_kernel<1, 4, false, true><<<grid, 128, 0, stream>>>(
          M, K, N, x, qweight, scale, nullptr, y_f32);
    }
    return true;
  }
  if (!use_w8a16_decode_4w()) return false;
  if (M <= 16) {
    launch_mma_4w_bn64<16, 64, 4, 4, true, false, true>(
        stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    return true;
  }
  if (M <= 32) {
    if (use_w8a16_prefill_bn128() && (N % 128 == 0) && (N / 128) >= sm * 2) {
      launch_mma_8w_bn128_bk64<32, 2, true, false, true>(
          stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    } else {
      launch_mma_4w_bn64<32, 64, 3, 4, true, false, true>(
          stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    }
    return true;
  }
  if (M <= 64) {
    if (use_w8a16_prefill_bn128() && (N % 128 == 0) && (N / 128) >= sm) {
      launch_mma_8w_bn128_bk64<64, 2, true, false, true>(
          stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    } else {
      launch_mma_4w_bn64<64, 32, 4, 4, true, false, true>(
          stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    }
    return true;
  }
  if (!use_w8a16_prefill_4w()) return false;
  if (M <= 96) {
    launch_mma_4w_bn64<32, 32, 4, 5, true, false, true>(
        stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    return true;
  }
  if (use_w8a16_prefill_bn128() && (N % 128 == 0) && ((M + 63) / 64) * (N / 128) >= sm * 3) {
    launch_mma_8w_bn128_bk64<64, 2, true, false, true>(
        stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
    return true;
  }
  launch_mma_4w_bn64<64, 32, 4, 4, true, false, true>(
      stream, M, K, N, x, qweight, scale, nullptr, workspace, workspace_bytes, 0, y_f32);
  return true;
}

void rwkv7_w8a16_linear_3way_m1_launch(
    cudaStream_t stream,
    int K,
    int N,
    const half* x0,
    const half* x1,
    const half* x2,
    const std::int8_t* qw0,
    const std::int8_t* qw1,
    const std::int8_t* qw2,
    const half* s0,
    const half* s1,
    const half* s2,
    half* y0,
    half* y1,
    half* y2) {
  if (K <= 0 || N <= 0) return;
  const int major = cached_device_info().compute_major;
  if (major >= 8 && (K % 64 == 0) && (N % 64 == 0)) {
    const dim3 grid(static_cast<unsigned>(N / 8), 3, 1);
    if (use_w8a16_gemv_2w()) {
      w8a16_packed_gemv_3way_m1_kernel<2><<<grid, 64, 0, stream>>>(
          K, N, x0, x1, x2, qw0, qw1, qw2, s0, s1, s2, y0, y1, y2);
    } else {
      w8a16_packed_gemv_3way_m1_kernel<4><<<grid, 128, 0, stream>>>(
          K, N, x0, x1, x2, qw0, qw1, qw2, s0, s1, s2, y0, y1, y2);
    }
    return;
  }
  rwkv7_w8a16_linear_launch(stream, 1, K, N, x0, qw0, s0, W8BLayout::PackedNK, y0);
  rwkv7_w8a16_linear_launch(stream, 1, K, N, x1, qw1, s1, W8BLayout::PackedNK, y1);
  rwkv7_w8a16_linear_launch(stream, 1, K, N, x2, qw2, s2, W8BLayout::PackedNK, y2);
}

void rwkv7_w8a16_linear_3way_launch(
    cudaStream_t stream,
    int M,
    int K,
    int N,
    const half* x0,
    const half* x1,
    const half* x2,
    const std::int8_t* qw0,
    const std::int8_t* qw1,
    const std::int8_t* qw2,
    const half* s0,
    const half* s1,
    const half* s2,
    half* y0,
    half* y1,
    half* y2,
    void* workspace,
    std::size_t workspace_bytes) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (M == 1) {
    rwkv7_w8a16_linear_3way_m1_launch(stream, K, N, x0, x1, x2, qw0, qw1, qw2, s0, s1, s2, y0, y1, y2);
    return;
  }
  const int major = cached_device_info().compute_major;
  const int sm = std::max(1, cached_device_info().sm_count);
  const bool aligned =
      (K % 64 == 0) && (N % 64 == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x0) | reinterpret_cast<std::uintptr_t>(x1) |
         reinterpret_cast<std::uintptr_t>(x2) | reinterpret_cast<std::uintptr_t>(qw0) |
         reinterpret_cast<std::uintptr_t>(qw1) | reinterpret_cast<std::uintptr_t>(qw2)) & 15u) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(s0) | reinterpret_cast<std::uintptr_t>(s1) |
         reinterpret_cast<std::uintptr_t>(s2) | reinterpret_cast<std::uintptr_t>(y0) |
         reinterpret_cast<std::uintptr_t>(y1) | reinterpret_cast<std::uintptr_t>(y2)) & 3u) == 0);
  if (major >= 8 && aligned && use_w8a16_3way() && 3 * (N / 64) >= sm) {
    W8ThreeWayParams params{{x0, x1, x2}, {qw0, qw1, qw2}, {s0, s1, s2}, {y0, y1, y2}};
    if (M <= 16) {
      launch_mma_4w_bn64_3way<16, 64, 4, 4>(stream, M, K, N, params);
      return;
    }
    if (M <= 32) {
      launch_mma_4w_bn64_3way<32, 64, 3, 4>(stream, M, K, N, params);
      return;
    }
    if (M > 32 && M <= 64) {
      // Use BN=32 BK=64 (30 KiB SMEM -> 3 CTAs/SM, 0% LDGSTS excess) when BN=64 3-way
      // exceeds 1 full 4-CTA/SM wave (3*(N/64) > 4*SM, e.g. 7.2B 192 CTAs -> 1.04 tail wave),
      // while keeping single-wave BN=64 when 3*(N/64) <= 4*SM (e.g. 2.9B 120 CTAs = 0.65 wave).
      static const bool use_bn32_3way = []() {
        const char* env = std::getenv("RWKV_W8A16_3WAY_BN32");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      if (use_bn32_3way && 3 * (N / 64) > sm * 4) {
        constexpr std::size_t shared_bytes = 3 * (64 * 64 * sizeof(half) + 64 * 32);
        w8a16_mma_4w_bn32_bk64_3way_kernel<64, 3>
            <<<dim3(1u, static_cast<unsigned>(N / 32), 3u), 128, shared_bytes, stream>>>(
                M, K, N, params);
        return;
      }
      launch_mma_4w_bn64_3way<64, 32, 4, 4>(stream, M, K, N, params);
      return;
    }
    if (M > 64 && M <= 96) {
      launch_mma_4w_bn64_3way<32, 32, 4, 5>(stream, M, K, N, params);
      return;
    }
    if (use_w8a16_prefill_bn128() && M >= 128 && (N % 128 == 0)) {
      const int n128 = N / 128;
      if (3 * ((M + 63) / 64) * n128 >= sm * 2) {
        launch_mma_8w_bn128_bk64_3way<64, 2>(stream, M, K, N, params);
        return;
      }
    }
    if (M >= 512 && use_w8a16_prefill_bm128() && 3 * ((M + 127) / 128) * (N / 64) >= sm * 4) {
      launch_mma_4w_bn64_3way<128, 32, 3, 2>(stream, M, K, N, params);
      return;
    }
    launch_mma_4w_bn64_3way<64, 32, 4, 4>(stream, M, K, N, params);
    return;
  }
  rwkv7_w8a16_linear_launch(stream, M, K, N, x0, qw0, s0, W8BLayout::PackedNK, y0, workspace, workspace_bytes);
  rwkv7_w8a16_linear_launch(stream, M, K, N, x1, qw1, s1, W8BLayout::PackedNK, y1, workspace, workspace_bytes);
  rwkv7_w8a16_linear_launch(stream, M, K, N, x2, qw2, s2, W8BLayout::PackedNK, y2, workspace, workspace_bytes);
}
