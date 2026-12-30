#include "sparse_ffn.cuh"
#include "mixing_kernel_utils.hpp"
#include <stdexcept>

namespace {

using namespace rwkv7_mixing;

constexpr int FFN_SPMV_THREADS = 128;
constexpr int FFN_TILE = 128;

__global__ void zero_vec4_kernel(dtype* __restrict__ out, int64_t n_vec4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_vec4) {
    reinterpret_cast<int4*>(out)[i] = make_int4(0, 0, 0, 0);
  }
}

// Fast exact int8 -> float2 dequantization via IEEE-754 FP16 magic constant bit-trick:
// maps signed int8 q in [-128,127] to uint8 (q ^ 0x80) = q + 128 in [0,255], inserts
// into FP16 [1024..1279] (exact integers), subtracts 1152.0 (0x6480), then converts
// to float2. Completely avoids I2F.S8 / F2FP on the slow XU pipe while remaining
// bit-for-bit identical to static_cast<float>(q).
__device__ __forceinline__ float2 load_i8_pair_as_float2_fast(
    const std::int8_t* value_i8, std::int64_t index) {
  const std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(value_i8 + index);
  const std::uint32_t u = static_cast<std::uint32_t>(raw) ^ 0x8080u;
  const std::uint32_t lo_bits = __byte_perm(u, 0x64646464u, 0x4140u);
  constexpr std::uint32_t kMagic1152 = 0x64806480u;
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&lo_bits),
                            *reinterpret_cast<const __half2*>(&kMagic1152));
  return __half22float2(h);
}

__device__ __forceinline__ void accumulate_i8_word_fma(
    std::uint32_t raw_word,
    float vec,
    float& acc0,
    float& acc1,
    float& acc2,
    float& acc3) {
  const std::uint32_t u = raw_word ^ 0x80808080u;
  const std::uint32_t lo_bits = __byte_perm(u, 0x64646464u, 0x4140u);
  const std::uint32_t hi_bits = __byte_perm(u, 0x64646464u, 0x4342u);
  constexpr std::uint32_t kMagic1152 = 0x64806480u;
  const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&lo_bits),
                             *reinterpret_cast<const __half2*>(&kMagic1152));
  const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&hi_bits),
                             *reinterpret_cast<const __half2*>(&kMagic1152));
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  acc0 = fmaf(vec, f0.x, acc0);
  acc1 = fmaf(vec, f0.y, acc1);
  acc2 = fmaf(vec, f1.x, acc2);
  acc3 = fmaf(vec, f1.y, acc3);
}

// Unified FFN_TILE=128 sparse SpMV + ReLU^2 for both single-row (grid.z == 1) and multi-row.
__global__ __launch_bounds__(FFN_SPMV_THREADS, 4) void cmix_sparse_spmv_relu_rows_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const dtype* __restrict__ value_fc,
    dtype* __restrict__ out) {
  __shared__ __align__(256) __half vec_slice[FFN_TILE];
  __shared__ __align__(256) int nnz_ids[FFN_TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[FFN_TILE / 32];
  __shared__ int warp_prefix[FFN_TILE / 32];

  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * FFN_TILE;
  const dtype* pre_row = preact + static_cast<int64_t>(row) * F;

  if (tid < FFN_TILE) {
    const float v = fmaxf(load_h1(pre_row + start_f + tid), 0.0f);
    vec_slice[tid] = __float2half_rn(v * v);
  }
  __syncthreads();

  bool nonzero = false;
  int local_pos = 0;
  if (tid < FFN_TILE) {
    nonzero = bool(__half_as_ushort(vec_slice[tid]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    local_pos = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) {
      warp_counts[warp_id] = __popc(mask);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < FFN_TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();
  if (nnz_count == 0) return;

  if (tid < FFN_TILE && nonzero) {
    nnz_ids[warp_prefix[warp_id] + local_pos] = tid;
  }
  __syncthreads();

  __half2 acc;
  *reinterpret_cast<int*>(&acc) = 0;
  for (int i = 0; i < nnz_count; ++i) {
    const int actual_f = start_f + nnz_ids[i];
    const __half2 mat = *reinterpret_cast<const __half2*>(
        value_fc + static_cast<int64_t>(actual_f) * C + c_block * (2 * FFN_SPMV_THREADS) + tid * 2);
    acc = __hfma2(__half2half2(vec_slice[nnz_ids[i]]), mat, acc);
  }
  atomicAdd(
      reinterpret_cast<__half2*>(out + static_cast<int64_t>(row) * C + c_block * (2 * FFN_SPMV_THREADS) + tid * 2),
      acc);
}

__global__ __launch_bounds__(256, 2) void cmix_sparse_spmv_relu_rows_t512_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const dtype* __restrict__ value_fc,
    dtype* __restrict__ out) {
  constexpr int TILE = 512;
  constexpr int THREADS = 256;
  __shared__ __align__(256) __half vec_slice[TILE];
  __shared__ __align__(256) int nnz_ids[TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[TILE / 32];
  __shared__ int warp_prefix[TILE / 32];

  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * TILE;
  const dtype* pre_row = preact + static_cast<int64_t>(row) * F;

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int local_f = tid + u * THREADS;
    const float v = fmaxf(load_h1(pre_row + start_f + local_f), 0.0f);
    vec_slice[local_f] = __float2half_rn(v * v);
  }
  __syncthreads();

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int local_f = tid + u * THREADS;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    if (lane == 0) {
      warp_counts[warp_id + u * (THREADS / 32)] = __popc(mask);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();
  if (nnz_count == 0) return;

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int local_f = tid + u * THREADS;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    const int local_pos = __popc(mask & ((1u << lane) - 1u));
    const int group = warp_id + u * (THREADS / 32);
    if (nonzero) {
      nnz_ids[warp_prefix[group] + local_pos] = local_f;
    }
  }
  __syncthreads();

  __half2 acc;
  *reinterpret_cast<int*>(&acc) = 0;
  for (int i = 0; i < nnz_count; ++i) {
    const int local_f = nnz_ids[i];
    const int actual_f = start_f + local_f;
    const __half2 mat = *reinterpret_cast<const __half2*>(
        value_fc + static_cast<int64_t>(actual_f) * C + c_block * (2 * THREADS) + tid * 2);
    acc = __hfma2(__half2half2(vec_slice[local_f]), mat, acc);
  }
  atomicAdd(
      reinterpret_cast<__half2*>(out + static_cast<int64_t>(row) * C + c_block * (2 * THREADS) + tid * 2),
      acc);
}

// Unified FFN_TILE=128 INT8 sparse SpMV + ReLU^2 for both single-row and multi-row fallback.
__global__ __launch_bounds__(FFN_SPMV_THREADS, 4) void cmix_sparse_spmv_relu_rows_i8_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const std::int8_t* __restrict__ value_i8,
    const dtype* __restrict__ scale,
    dtype* __restrict__ out) {
  __shared__ __align__(256) __half vec_slice[FFN_TILE];
  __shared__ __align__(256) int nnz_ids[FFN_TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[FFN_TILE / 32];
  __shared__ int warp_prefix[FFN_TILE / 32];
  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * FFN_TILE;
  const int c_base = c_block * (2 * FFN_SPMV_THREADS);
  const dtype* pre_row = preact + static_cast<std::int64_t>(row) * F;
  if (tid < FFN_TILE / 2) {
    const float2 values = __half22float2(load_h2(pre_row + start_f + tid * 2));
    const float relu0 = fmaxf(values.x, 0.0f);
    const float relu1 = fmaxf(values.y, 0.0f);
    vec_slice[tid * 2] = __float2half_rn(relu0 * relu0);
    vec_slice[tid * 2 + 1] = __float2half_rn(relu1 * relu1);
  }
  __syncthreads();
  bool nonzero = false;
  int local_pos = 0;
  if (tid < FFN_TILE) {
    nonzero = bool(__half_as_ushort(vec_slice[tid]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    local_pos = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) warp_counts[warp_id] = __popc(mask);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < FFN_TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();
  if (nnz_count == 0) return;

  if (tid < FFN_TILE && nonzero) nnz_ids[warp_prefix[warp_id] + local_pos] = tid;
  __syncthreads();
  float2 acc = make_float2(0.0f, 0.0f);
  for (int i = 0; i < nnz_count; ++i) {
    const int actual_f = start_f + nnz_ids[i];
    const float vec = __half2float(vec_slice[nnz_ids[i]]);
    const float2 mat = load_i8_pair_as_float2_fast(
        value_i8, static_cast<std::int64_t>(actual_f) * C + c_base + tid * 2);
    acc.x = fmaf(vec, mat.x, acc.x);
    acc.y = fmaf(vec, mat.y, acc.y);
  }
  const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + c_base + tid * 2));
  atomicAdd(reinterpret_cast<__half2*>(out + static_cast<std::int64_t>(row) * C + c_base + tid * 2),
            __floats2half2_rn(acc.x * s2.x, acc.y * s2.y));
}

// 0-extra-byte bank-conflict-free SMEM staging swizzles for ELEMS_PER_THREAD = 16, 8, 4:
// XOR bijections on [0, 1024) / [0, 512) that eliminate both write-stride and coalesced pair-read conflicts.
__device__ __forceinline__ int sparse_swz_f16(int row, int col) {
  return (row << 4) | (col ^ ((row >> 1) & 15));
}

__device__ __forceinline__ int sparse_swz_f8(int row, int col) {
  return (row << 3) | (col ^ ((row >> 2) & 7));
}

__device__ __forceinline__ int sparse_swz_f4(int row, int col) {
  return (row << 2) | (col ^ ((row >> 3) & 3));
}

// SM75 supports at most four resident blocks of 256 threads per SM.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
constexpr int kT1024MinBlocksPerSm = 4;
#else
constexpr int kT1024MinBlocksPerSm = 6;
#endif
template <int F_TILE, int C_TILE>
__global__ __launch_bounds__(256, kT1024MinBlocksPerSm) void cmix_sparse_spmv_relu_rows_tiled_i8_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const std::int8_t* __restrict__ value_i8,
    const dtype* __restrict__ scale,
    dtype* __restrict__ out) {
  constexpr int THREADS = 256;
  constexpr int TILE = F_TILE;
  static_assert(TILE >= 512 && (TILE % 512) == 0, "F_TILE must be a positive multiple of 512");
  __shared__ __align__(256) __half vec_slice[TILE];
  __shared__ __align__(256) int nnz_ids[TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[TILE / 32];
  __shared__ int warp_prefix[TILE / 32];
  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * TILE;
  constexpr int ELEMS_PER_THREAD = C_TILE / THREADS;
  static_assert(ELEMS_PER_THREAD == 2 || ELEMS_PER_THREAD == 4 ||
                    ELEMS_PER_THREAD == 8 || ELEMS_PER_THREAD == 16,
                "C_TILE must yield 2, 4, 8, or 16 elements per thread");
  const int c_base = c_block * C_TILE;
  const dtype* pre_row = preact + static_cast<std::int64_t>(row) * F;
#pragma unroll
  for (int u = 0; u < TILE / 512; ++u) {
    const int local_f = tid * 2 + u * 512;
    const float2 values = __half22float2(load_h2(pre_row + start_f + local_f));
    const float relu0 = fmaxf(values.x, 0.0f);
    const float relu1 = fmaxf(values.y, 0.0f);
    vec_slice[local_f] = __float2half_rn(relu0 * relu0);
    vec_slice[local_f + 1] = __float2half_rn(relu1 * relu1);
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < TILE / 256; ++u) {
    const int local_f = tid + u * THREADS;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    if (lane == 0) warp_counts[warp_id + u * (THREADS / 32)] = __popc(mask);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();
  if (nnz_count == 0) return;

#pragma unroll
  for (int u = 0; u < TILE / 256; ++u) {
    const int local_f = tid + u * THREADS;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    const int local_pos = __popc(mask & ((1u << lane) - 1u));
    const int group = warp_id + u * (THREADS / 32);
    if (nonzero) nnz_ids[warp_prefix[group] + local_pos] = local_f;
  }
  __syncthreads();

  if constexpr (ELEMS_PER_THREAD == 16) {
    static_assert(TILE >= 1024, "ELEMS_PER_THREAD=16 staging requires TILE >= 1024");
    const int c_offset = c_base + tid * 16;
    float acc[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) acc[p] = 0.0f;
    int i = 0;
    for (; i + 1 < nnz_count; i += 2) {
      const int local_f0 = nnz_ids[i];
      const int local_f1 = nnz_ids[i + 1];
      const float vec0 = __half2float(vec_slice[local_f0]);
      const float vec1 = __half2float(vec_slice[local_f1]);
      const uint4 q0 = *reinterpret_cast<const uint4*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f0) * C + c_offset);
      const uint4 q1 = *reinterpret_cast<const uint4*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f1) * C + c_offset);
      accumulate_i8_word_fma(q0.x, vec0, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q0.y, vec0, acc[4], acc[5], acc[6], acc[7]);
      accumulate_i8_word_fma(q0.z, vec0, acc[8], acc[9], acc[10], acc[11]);
      accumulate_i8_word_fma(q0.w, vec0, acc[12], acc[13], acc[14], acc[15]);
      accumulate_i8_word_fma(q1.x, vec1, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q1.y, vec1, acc[4], acc[5], acc[6], acc[7]);
      accumulate_i8_word_fma(q1.z, vec1, acc[8], acc[9], acc[10], acc[11]);
      accumulate_i8_word_fma(q1.w, vec1, acc[12], acc[13], acc[14], acc[15]);
    }
    if (i < nnz_count) {
      const int local_f = nnz_ids[i];
      const float vec = __half2float(vec_slice[local_f]);
      const uint4 q = *reinterpret_cast<const uint4*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f) * C + c_offset);
      accumulate_i8_word_fma(q.x, vec, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q.y, vec, acc[4], acc[5], acc[6], acc[7]);
      accumulate_i8_word_fma(q.z, vec, acc[8], acc[9], acc[10], acc[11]);
      accumulate_i8_word_fma(q.w, vec, acc[12], acc[13], acc[14], acc[15]);
    }
    // Stage FP32 outputs through dead nnz_ids SMEM (4096B = 1024 floats) in 4 passes
    // using conflict-free swizzle so scale reads and __half2 global atomicAdds are 100% warp-coalesced.
    float* smem_f = reinterpret_cast<float*>(nnz_ids);
    dtype* row_out = out + static_cast<std::int64_t>(row) * C;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      __syncthreads();
      if (tid >= q * 64 && tid < (q + 1) * 64) {
        const int local_t = tid - q * 64;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
          smem_f[sparse_swz_f16(local_t, p)] = acc[p];
        }
      }
      __syncthreads();
      const int q_base = c_base + q * 1024;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c_off = u * 512 + tid * 2;
        const int s_row = c_off >> 4;
        const int s_col = c_off & 15;
        const float v0 = smem_f[sparse_swz_f16(s_row, s_col)];
        const float v1 = smem_f[sparse_swz_f16(s_row, s_col + 1)];
        const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + q_base + c_off));
        atomicAdd(reinterpret_cast<__half2*>(row_out + q_base + c_off),
                  __floats2half2_rn(v0 * s2.x, v1 * s2.y));
      }
    }
  } else if constexpr (ELEMS_PER_THREAD == 8) {
    static_assert(TILE >= 1024, "ELEMS_PER_THREAD=8 staging requires TILE >= 1024");
    const int c_offset = c_base + tid * 8;
    float acc[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[p] = 0.0f;
    int i = 0;
    for (; i + 1 < nnz_count; i += 2) {
      const int local_f0 = nnz_ids[i];
      const int local_f1 = nnz_ids[i + 1];
      const float vec0 = __half2float(vec_slice[local_f0]);
      const float vec1 = __half2float(vec_slice[local_f1]);
      const uint2 q0 = *reinterpret_cast<const uint2*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f0) * C + c_offset);
      const uint2 q1 = *reinterpret_cast<const uint2*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f1) * C + c_offset);
      accumulate_i8_word_fma(q0.x, vec0, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q0.y, vec0, acc[4], acc[5], acc[6], acc[7]);
      accumulate_i8_word_fma(q1.x, vec1, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q1.y, vec1, acc[4], acc[5], acc[6], acc[7]);
    }
    if (i < nnz_count) {
      const int local_f = nnz_ids[i];
      const float vec = __half2float(vec_slice[local_f]);
      const uint2 q = *reinterpret_cast<const uint2*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f) * C + c_offset);
      accumulate_i8_word_fma(q.x, vec, acc[0], acc[1], acc[2], acc[3]);
      accumulate_i8_word_fma(q.y, vec, acc[4], acc[5], acc[6], acc[7]);
    }
    float* smem_f = reinterpret_cast<float*>(nnz_ids);
    dtype* row_out = out + static_cast<std::int64_t>(row) * C;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      __syncthreads();
      if (tid >= q * 128 && tid < (q + 1) * 128) {
        const int local_t = tid - q * 128;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          smem_f[sparse_swz_f8(local_t, p)] = acc[p];
        }
      }
      __syncthreads();
      const int q_base = c_base + q * 1024;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c_off = u * 512 + tid * 2;
        const int s_row = c_off >> 3;
        const int s_col = c_off & 7;
        const float v0 = smem_f[sparse_swz_f8(s_row, s_col)];
        const float v1 = smem_f[sparse_swz_f8(s_row, s_col + 1)];
        const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + q_base + c_off));
        atomicAdd(reinterpret_cast<__half2*>(row_out + q_base + c_off),
                  __floats2half2_rn(v0 * s2.x, v1 * s2.y));
      }
    }
  } else if constexpr (ELEMS_PER_THREAD == 4) {
    // 4 bytes/thread (uint32_t) = exact 128B full-cacheline loads per warp;
    // staged through dead nnz_ids SMEM (TILE >= 512 floats) in 2 coalesced passes.
    const int c_offset = c_base + tid * 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int i = 0;
    for (; i + 1 < nnz_count; i += 2) {
      const int local_f0 = nnz_ids[i];
      const int local_f1 = nnz_ids[i + 1];
      const float vec0 = __half2float(vec_slice[local_f0]);
      const float vec1 = __half2float(vec_slice[local_f1]);
      const std::uint32_t q0 = *reinterpret_cast<const std::uint32_t*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f0) * C + c_offset);
      const std::uint32_t q1 = *reinterpret_cast<const std::uint32_t*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f1) * C + c_offset);
      accumulate_i8_word_fma(q0, vec0, acc0, acc1, acc2, acc3);
      accumulate_i8_word_fma(q1, vec1, acc0, acc1, acc2, acc3);
    }
    if (i < nnz_count) {
      const int local_f = nnz_ids[i];
      const float vec = __half2float(vec_slice[local_f]);
      const std::uint32_t q = *reinterpret_cast<const std::uint32_t*>(
          value_i8 + static_cast<std::int64_t>(start_f + local_f) * C + c_offset);
      accumulate_i8_word_fma(q, vec, acc0, acc1, acc2, acc3);
    }
    float* smem_f = reinterpret_cast<float*>(nnz_ids);
    dtype* row_out = out + static_cast<std::int64_t>(row) * C;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      __syncthreads();
      if (tid >= q * 128 && tid < (q + 1) * 128) {
        const int local_t = tid - q * 128;
        smem_f[sparse_swz_f4(local_t, 0)] = acc0;
        smem_f[sparse_swz_f4(local_t, 1)] = acc1;
        smem_f[sparse_swz_f4(local_t, 2)] = acc2;
        smem_f[sparse_swz_f4(local_t, 3)] = acc3;
      }
      __syncthreads();
      const int q_base = c_base + q * 512;
      const int c_off = tid * 2;
      const int s_row = c_off >> 2;
      const int s_col = c_off & 3;
      const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + q_base + c_off));
      atomicAdd(reinterpret_cast<__half2*>(row_out + q_base + c_off),
                __floats2half2_rn(smem_f[sparse_swz_f4(s_row, s_col)] * s2.x,
                                  smem_f[sparse_swz_f4(s_row, s_col + 1)] * s2.y));
    }
  } else {
    const int c_offset = c_base + tid * 2;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int i = 0; i < nnz_count; ++i) {
      const int local_f = nnz_ids[i];
      const int actual_f = start_f + local_f;
      const float vec = __half2float(vec_slice[local_f]);
      const float2 mat = load_i8_pair_as_float2_fast(
          value_i8, static_cast<std::int64_t>(actual_f) * C + c_offset);
      acc.x = fmaf(vec, mat.x, acc.x);
      acc.y = fmaf(vec, mat.y, acc.y);
    }
    const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + c_offset));
    atomicAdd(reinterpret_cast<__half2*>(out + static_cast<std::int64_t>(row) * C + c_offset),
              __floats2half2_rn(acc.x * s2.x, acc.y * s2.y));
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
constexpr int kT1024C2560MinBlocksPerSm = 3;
#else
constexpr int kT1024C2560MinBlocksPerSm = 4;
#endif
// Dedicated C_TILE=2560 (320 threads = 10 warps x 8B uint2 = 2560B) sparse FFN value
// kernel for 2.9B-class (C=2560) multi-row decode: 1 C-block covers all 2560 output
// channels with 1x preact/nnz scan and 100% coalesced 8B loads + staged half2 atomics.
__global__ __launch_bounds__(320, kT1024C2560MinBlocksPerSm) void cmix_sparse_spmv_relu_rows_t1024_c2560_i8_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const std::int8_t* __restrict__ value_i8,
    const dtype* __restrict__ scale,
    dtype* __restrict__ out) {
  constexpr int THREADS = 320;
  constexpr int TILE = 1024;
  constexpr int C_TILE = 2560;
  __shared__ __align__(256) __half vec_slice[TILE];
  __shared__ __align__(256) int nnz_ids[TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[TILE / 32];
  __shared__ int warp_prefix[TILE / 32];

  const int f_block = blockIdx.x;
  const int c_block = blockIdx.y;
  const int row = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * TILE;
  const int c_base = c_block * C_TILE;
  const dtype* pre_row = preact + static_cast<std::int64_t>(row) * F;

  for (int pair = tid; pair < TILE / 2; pair += THREADS) {
    const int local_f = pair * 2;
    const float2 values = __half22float2(load_h2(pre_row + start_f + local_f));
    const float relu0 = fmaxf(values.x, 0.0f);
    const float relu1 = fmaxf(values.y, 0.0f);
    vec_slice[local_f] = __float2half_rn(relu0 * relu0);
    vec_slice[local_f + 1] = __float2half_rn(relu1 * relu1);
  }
  __syncthreads();

  for (int w = warp_id; w < TILE / 32; w += THREADS / 32) {
    const int local_f = w * 32 + lane;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    if (lane == 0) warp_counts[w] = __popc(mask);
  }
  __syncthreads();

  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();
  if (nnz_count == 0) return;

  for (int w = warp_id; w < TILE / 32; w += THREADS / 32) {
    const int local_f = w * 32 + lane;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    const int local_pos = __popc(mask & ((1u << lane) - 1u));
    if (nonzero) nnz_ids[warp_prefix[w] + local_pos] = local_f;
  }
  __syncthreads();

  const int c_offset = c_base + tid * 8;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int i = 0;
  for (; i + 1 < nnz_count; i += 2) {
    const int local_f0 = nnz_ids[i];
    const int local_f1 = nnz_ids[i + 1];
    const float vec0 = __half2float(vec_slice[local_f0]);
    const float vec1 = __half2float(vec_slice[local_f1]);
    const uint2 q0 = *reinterpret_cast<const uint2*>(
        value_i8 + static_cast<std::int64_t>(start_f + local_f0) * C + c_offset);
    const uint2 q1 = *reinterpret_cast<const uint2*>(
        value_i8 + static_cast<std::int64_t>(start_f + local_f1) * C + c_offset);
    accumulate_i8_word_fma(q0.x, vec0, acc[0], acc[1], acc[2], acc[3]);
    accumulate_i8_word_fma(q0.y, vec0, acc[4], acc[5], acc[6], acc[7]);
    accumulate_i8_word_fma(q1.x, vec1, acc[0], acc[1], acc[2], acc[3]);
    accumulate_i8_word_fma(q1.y, vec1, acc[4], acc[5], acc[6], acc[7]);
  }
  if (i < nnz_count) {
    const int local_f = nnz_ids[i];
    const float vec = __half2float(vec_slice[local_f]);
    const uint2 q = *reinterpret_cast<const uint2*>(
        value_i8 + static_cast<std::int64_t>(start_f + local_f) * C + c_offset);
    accumulate_i8_word_fma(q.x, vec, acc[0], acc[1], acc[2], acc[3]);
    accumulate_i8_word_fma(q.y, vec, acc[4], acc[5], acc[6], acc[7]);
  }

  // Stage 320 x 8 = 2560 FP32 outputs through dead nnz_ids SMEM (1024 floats)
  // in 3 passes (1024 + 1024 + 512) for 100% coalesced scale reads & half2 atomics.
  float* smem_f = reinterpret_cast<float*>(nnz_ids);
  dtype* row_out = out + static_cast<std::int64_t>(row) * C;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    __syncthreads();
    if (tid >= q * 128 && tid < (q + 1) * 128) {
      const int local_t = tid - q * 128;
#pragma unroll
      for (int p = 0; p < 8; ++p) smem_f[sparse_swz_f8(local_t, p)] = acc[p];
    }
    __syncthreads();
    const int q_base = c_base + q * 1024;
    for (int pair = tid; pair < 512; pair += THREADS) {
      const int c_off = pair * 2;
      const int s_row = c_off >> 3;
      const int s_col = c_off & 7;
      const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + q_base + c_off));
      atomicAdd(reinterpret_cast<__half2*>(row_out + q_base + c_off),
                __floats2half2_rn(smem_f[sparse_swz_f8(s_row, s_col)] * s2.x,
                                  smem_f[sparse_swz_f8(s_row, s_col + 1)] * s2.y));
    }
  }
  __syncthreads();
  if (tid >= 256) {
    const int local_t = tid - 256;
#pragma unroll
    for (int p = 0; p < 8; ++p) smem_f[sparse_swz_f8(local_t, p)] = acc[p];
  }
  __syncthreads();
  if (tid < 256) {
    const int q_base = c_base + 2048;
    const int c_off = tid * 2;
    const int s_row = c_off >> 3;
    const int s_col = c_off & 7;
    const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(scale + q_base + c_off));
    atomicAdd(reinterpret_cast<__half2*>(row_out + q_base + c_off),
              __floats2half2_rn(smem_f[sparse_swz_f8(s_row, s_col)] * s2.x,
                                smem_f[sparse_swz_f8(s_row, s_col + 1)] * s2.y));
  }
}

// FP32-accumulated FP16 sparse FFN value kernel (16B uint4 streaming loads, 1x preact scan
// per F_TILE=1024 across full C_TILE, writes FP32 partials to workspace for zero-atomic exact reduction).
template <int THREADS, int F_TILE, int C_TILE>
__global__ __launch_bounds__(THREADS, kT1024C2560MinBlocksPerSm)
void cmix_sparse_spmv_relu_rows_f16_fp32ws_kernel(
    int C,
    int F,
    const dtype* __restrict__ preact,
    const dtype* __restrict__ value_fc,
    float* __restrict__ partial) {
  static_assert(C_TILE == THREADS * 8, "each thread processes 8 halfs (16B uint4)");
  static_assert((F_TILE % 512) == 0, "F_TILE must be multiple of 512");
  __shared__ __align__(256) __half vec_slice[F_TILE];
  __shared__ __align__(256) int nnz_ids[F_TILE];
  __shared__ int nnz_count;
  __shared__ int warp_counts[F_TILE / 32];
  __shared__ int warp_prefix[F_TILE / 32];

  const int f_block = static_cast<int>(blockIdx.x);
  const int c_block = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int start_f = f_block * F_TILE;
  const int c_offset = c_block * C_TILE + tid * 8;
  const dtype* pre_row = preact + static_cast<std::int64_t>(row) * F;

  for (int pair = tid; pair < F_TILE / 2; pair += THREADS) {
    const int local_f = pair * 2;
    const float2 values = __half22float2(load_h2(pre_row + start_f + local_f));
    const float relu0 = fmaxf(values.x, 0.0f);
    const float relu1 = fmaxf(values.y, 0.0f);
    vec_slice[local_f] = __float2half_rn(relu0 * relu0);
    vec_slice[local_f + 1] = __float2half_rn(relu1 * relu1);
  }
  __syncthreads();

  for (int w = warp_id; w < F_TILE / 32; w += THREADS / 32) {
    const int local_f = w * 32 + lane;
    const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
    const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
    if (lane == 0) warp_counts[w] = __popc(mask);
  }
  __syncthreads();

  if (tid == 0) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < F_TILE / 32; ++w) {
      warp_prefix[w] = s;
      s += warp_counts[w];
    }
    nnz_count = s;
  }
  __syncthreads();

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int cnt = nnz_count;
  if (cnt > 0) {
    for (int w = warp_id; w < F_TILE / 32; w += THREADS / 32) {
      const int local_f = w * 32 + lane;
      const bool nonzero = bool(__half_as_ushort(vec_slice[local_f]) << 1);
      const unsigned mask = __ballot_sync(0xffffffffu, nonzero);
      const int local_pos = __popc(mask & ((1u << lane) - 1u));
      if (nonzero) nnz_ids[warp_prefix[w] + local_pos] = local_f;
    }
    __syncthreads();

    int i = 0;
    for (; i + 1 < cnt; i += 2) {
      const int lf0 = nnz_ids[i];
      const int lf1 = nnz_ids[i + 1];
      const float v0 = __half2float(vec_slice[lf0]);
      const float v1 = __half2float(vec_slice[lf1]);
      const uint4 m0 = __ldcs(reinterpret_cast<const uint4*>(
          value_fc + static_cast<std::int64_t>(start_f + lf0) * C + c_offset));
      const uint4 m1 = __ldcs(reinterpret_cast<const uint4*>(
          value_fc + static_cast<std::int64_t>(start_f + lf1) * C + c_offset));
      const __half2* h0 = reinterpret_cast<const __half2*>(&m0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&m1);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f0 = __half22float2(h0[p]);
        const float2 f1 = __half22float2(h1[p]);
        acc[p * 2 + 0] = fmaf(v0, f0.x, acc[p * 2 + 0]);
        acc[p * 2 + 1] = fmaf(v0, f0.y, acc[p * 2 + 1]);
        acc[p * 2 + 0] = fmaf(v1, f1.x, acc[p * 2 + 0]);
        acc[p * 2 + 1] = fmaf(v1, f1.y, acc[p * 2 + 1]);
      }
    }
    if (i < cnt) {
      const int lf = nnz_ids[i];
      const float v = __half2float(vec_slice[lf]);
      const uint4 m = __ldcs(reinterpret_cast<const uint4*>(
          value_fc + static_cast<std::int64_t>(start_f + lf) * C + c_offset));
      const __half2* h = reinterpret_cast<const __half2*>(&m);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(h[p]);
        acc[p * 2 + 0] = fmaf(v, f.x, acc[p * 2 + 0]);
        acc[p * 2 + 1] = fmaf(v, f.y, acc[p * 2 + 1]);
      }
    }
  }

  float* dst = partial + (static_cast<std::int64_t>(f_block) * gridDim.z + row) * C + c_offset;
  *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void cmix_sparse_reduce_f32_to_f16_kernel(
    int rows,
    int C,
    int f_splits,
    const float* __restrict__ partial,
    dtype* __restrict__ out) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total_pairs = static_cast<std::int64_t>(rows) * (C >> 1);
  if (idx >= total_pairs) return;
  const std::int64_t stride = static_cast<std::int64_t>(rows) * C;
  const std::int64_t off = idx << 1;
  float s0 = 0.0f, s1 = 0.0f;
  for (int sp = 0; sp < f_splits; ++sp) {
    const float2 v = *reinterpret_cast<const float2*>(partial + sp * stride + off);
    s0 += v.x;
    s1 += v.y;
  }
  *reinterpret_cast<__half2*>(out + off) = __floats2half2_rn(s0, s1);
}

__global__ void cmix_stats_relu2_kernel(
    const dtype* __restrict__ preact,
    unsigned long long* __restrict__ nonzero,
    unsigned long long* __restrict__ total,
    unsigned int* __restrict__ max_bits,
    long long elements) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const float value = __half2float(preact[index]);
  const float relu2 = value > 0.0f ? value * value : 0.0f;
  atomicAdd(total, 1ULL);
  if (relu2 > 0.0f) atomicAdd(nonzero, 1ULL);
  atomicMax(max_bits, __float_as_uint(relu2));
}

}  // namespace

void rwkv7_cmix_sparse_down_relu_one_launch(
    cudaStream_t stream,
    int C,
    int F,
    const half* preact,
    const half* value_fc,
    half* out) {
  rwkv7_cmix_sparse_down_relu_rows_launch(stream, 1, 1, C, F, preact, value_fc, out);
}

void rwkv7_cmix_sparse_down_relu_rows_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* preact,
    const half* value_fc,
    half* out) {
  if (B <= 0 || T <= 0 || static_cast<long long>(B) * T > 65535)
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  if (C <= 0 || F <= 0 || C % 256 || F % 128)
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  const int rows = B * T;
  const int64_t out_vec4 = static_cast<int64_t>(rows) * (C / 8);
  zero_vec4_kernel<<<static_cast<int>(ceil_div(out_vec4, 128)), 128, 0, stream>>>(out, out_vec4);
  cmix_sparse_spmv_relu_rows_kernel<<<dim3(F / FFN_TILE, C / (2 * FFN_SPMV_THREADS), rows), FFN_SPMV_THREADS, 0, stream>>>(
      C, F, preact, value_fc, out);
}

void rwkv7_cmix_sparse_down_relu_rows_t512_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* preact,
    const half* value_fc,
    half* out) {
  if (B <= 0 || T <= 0 || static_cast<long long>(B) * T > 65535)
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  if (C <= 0 || F <= 0 || C % 256 || F % 128)
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  if (C % 512 || F % 512) {
    rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, preact, value_fc, out);
    return;
  }
  const int rows = B * T;
  const int64_t out_vec4 = static_cast<int64_t>(rows) * (C / 8);
  zero_vec4_kernel<<<static_cast<int>(ceil_div(out_vec4, 128)), 128, 0, stream>>>(out, out_vec4);
  cmix_sparse_spmv_relu_rows_t512_kernel<<<dim3(F / 512, C / 512, rows), 256, 0, stream>>>(
      C, F, preact, value_fc, out);
}

void rwkv7_cmix_sparse_down_relu_rows_fp32ws_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* preact,
    const half* value_fc,
    void* workspace,
    std::size_t workspace_bytes,
    half* out) {
  if (B <= 0 || T <= 0 || static_cast<long long>(B) * T > 65535)
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  if (C <= 0 || F <= 0 || C % 256 || F % 128)
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  const int rows = B * T;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(preact) | reinterpret_cast<std::uintptr_t>(value_fc) |
      reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(workspace);
  const int f_splits = F / 1024;
  const std::size_t need_bytes =
      static_cast<std::size_t>(f_splits) * rows * C * sizeof(float);
  if (workspace != nullptr && need_bytes <= workspace_bytes && (align_mask & 15u) == 0 &&
      F >= 1024 && (F % 1024) == 0) {
    float* partial = reinterpret_cast<float*>(workspace);
    if ((C % 2560) == 0) {
      cmix_sparse_spmv_relu_rows_f16_fp32ws_kernel<320, 1024, 2560>
          <<<dim3(f_splits, C / 2560, rows), 320, 0, stream>>>(C, F, preact, value_fc, partial);
      const std::int64_t total_pairs = static_cast<std::int64_t>(rows) * (C >> 1);
      cmix_sparse_reduce_f32_to_f16_kernel<<<static_cast<int>(ceil_div(total_pairs, 256)), 256, 0, stream>>>(
          rows, C, f_splits, partial, out);
      return;
    }
    if ((C % 2048) == 0) {
      cmix_sparse_spmv_relu_rows_f16_fp32ws_kernel<256, 1024, 2048>
          <<<dim3(f_splits, C / 2048, rows), 256, 0, stream>>>(C, F, preact, value_fc, partial);
      const std::int64_t total_pairs = static_cast<std::int64_t>(rows) * (C >> 1);
      cmix_sparse_reduce_f32_to_f16_kernel<<<static_cast<int>(ceil_div(total_pairs, 256)), 256, 0, stream>>>(
          rows, C, f_splits, partial, out);
      return;
    }
  }
  rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, T, C, F, preact, value_fc, out);
}

void rwkv7_cmix_sparse_down_relu_one_i8_launch(
    cudaStream_t stream,
    int C,
    int F,
    const half* preact,
    const std::int8_t* value_i8,
    const half* scale,
    half* out) {
  rwkv7_cmix_sparse_down_relu_rows_i8_launch(stream, 1, 1, C, F, preact, value_i8, scale, out);
}

void rwkv7_cmix_sparse_down_relu_rows_i8_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* preact,
    const std::int8_t* value_i8,
    const half* scale,
    half* out) {
  if (B <= 0 || T <= 0 || static_cast<long long>(B) * T > 65535)
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  if (C <= 0 || F <= 0 || C % 256 || F % 128)
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  const int rows = B * T;
  const int64_t out_vec4 = static_cast<int64_t>(rows) * (C / 8);
  zero_vec4_kernel<<<static_cast<int>(ceil_div(out_vec4, 128)), 128, 0, stream>>>(out, out_vec4);
  cmix_sparse_spmv_relu_rows_i8_kernel<<<dim3(F / FFN_TILE, C / (2 * FFN_SPMV_THREADS), rows), FFN_SPMV_THREADS, 0, stream>>>(
      C, F, preact, value_i8, scale, out);
}

void rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
    cudaStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* preact,
    const std::int8_t* value_i8,
    const half* scale,
    half* out) {
  if (B <= 0 || T <= 0 || static_cast<long long>(B) * T > 65535)
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  if (C <= 0 || F <= 0 || C % 256 || F % 128)
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  const int rows = B * T;
  if ((C % 512) != 0 || F < 512 || (F % 512) != 0) {
    rwkv7_cmix_sparse_down_relu_rows_i8_launch(stream, B, T, C, F, preact, value_i8, scale, out);
    return;
  }
  const int64_t out_vec4 = static_cast<int64_t>(rows) * (C / 8);
  zero_vec4_kernel<<<static_cast<int>(ceil_div(out_vec4, 128)), 128, 0, stream>>>(out, out_vec4);
  if (F < 1024 || (F % 1024) != 0) {
    cmix_sparse_spmv_relu_rows_tiled_i8_kernel<512, 512><<<dim3(F / 512, C / 512, rows), 256, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  } else if (rows >= 64 && (C % 4096) == 0) {
    cmix_sparse_spmv_relu_rows_tiled_i8_kernel<1024, 4096><<<dim3(F / 1024, C / 4096, rows), 256, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  } else if (rows >= 8 && (C % 2560) == 0) {
    cmix_sparse_spmv_relu_rows_t1024_c2560_i8_kernel<<<dim3(F / 1024, C / 2560, rows), 320, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  } else if (rows >= 16 && (C % 2048) == 0) {
    cmix_sparse_spmv_relu_rows_tiled_i8_kernel<1024, 2048><<<dim3(F / 1024, C / 2048, rows), 256, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  } else if (rows >= 2 && (C % 1024) == 0) {
    cmix_sparse_spmv_relu_rows_tiled_i8_kernel<1024, 1024><<<dim3(F / 1024, C / 1024, rows), 256, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  } else {
    cmix_sparse_spmv_relu_rows_tiled_i8_kernel<1024, 512><<<dim3(F / 1024, C / 512, rows), 256, 0, stream>>>(
        C, F, preact, value_i8, scale, out);
  }
}

void rwkv7_cmix_stats_relu2_launch(
    cudaStream_t stream,
    int rows,
    int F,
    const half* preact,
    unsigned long long* nonzero,
    unsigned long long* total,
    unsigned int* max_bits) {
  const long long elements = static_cast<long long>(rows) * F;
  constexpr int threads = 256;
  cmix_stats_relu2_kernel<<<static_cast<int>((elements + threads - 1) / threads), threads, 0, stream>>>(
      preact, nonzero, total, max_bits, elements);
}
