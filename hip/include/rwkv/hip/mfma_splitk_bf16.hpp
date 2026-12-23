#pragma once

// Deterministic CDNA (gfx90a/gfx94x) Split-K BF16->FP32 MFMA projection kernel
// and coalesced 32x32 BF16 transpose helper for NoRA / low-rank training GEMMs.

#include <cstring>

#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || \
    defined(__gfx942__)
#define RWKV_HIP_MFMA_SPLITK_CDNA 1
#else
#define RWKV_HIP_MFMA_SPLITK_CDNA 0
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace rwkv_hip_mfma {

inline bool is_cdna_device() {
  static thread_local int cached_dev = -1;
  static thread_local bool cached_cdna = false;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return false;
  if (dev != cached_dev) {
    hipDeviceProp_t prop{};
    cached_cdna = (hipGetDeviceProperties(&prop, dev) == hipSuccess) &&
                  (std::strncmp(prop.gcnArchName, "gfx90a", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx940", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx941", 6) == 0 ||
                   std::strncmp(prop.gcnArchName, "gfx942", 6) == 0);
    cached_dev = dev;
  }
  return cached_cdna;
}

// Coalesced bank-conflict-free 32x32 BF16 transpose: in[K, N] -> out[N, K].
static __global__ __launch_bounds__(256) void transpose_bf16_32x32_kernel(
    int K, int N, const std::uint16_t* __restrict__ in,
    std::uint16_t* __restrict__ out) {
  __shared__ std::uint16_t tile[32][33];
  const int x = blockIdx.x * 32 + threadIdx.x;
  const int y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (y + j < K && x < N)
      tile[threadIdx.y + j][threadIdx.x] =
          in[static_cast<std::size_t>(y + j) * N + x];
  }
  __syncthreads();
  const int ox = blockIdx.y * 32 + threadIdx.x;
  const int oy = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (oy + j < N && ox < K)
      out[static_cast<std::size_t>(oy + j) * K + ox] =
          tile[threadIdx.x][threadIdx.y + j];
  }
}

inline void launch_transpose_bf16(hipStream_t stream, int K, int N,
                                  const void* in, void* out) {
  const dim3 grid((N + 31) / 32, (K + 31) / 32);
  const dim3 block(32, 8);
  transpose_bf16_32x32_kernel<<<grid, block, 0, stream>>>(
      K, N, reinterpret_cast<const std::uint16_t*>(in),
      reinterpret_cast<std::uint16_t*>(out));
}

// Double-buffered LDS Split-K BF16->FP32 MFMA kernel for row-major TN layout:
//   C[M, N] = alpha * A[M, K] @ B[N, K]^T   (A: [M, lda], B: [N, ldb], C: [M, N])
// Partial sums are reduced deterministically in split order (no atomics).
template <int BM, int BN, int BK, int WM, int WN>
__global__ __launch_bounds__(256) void mfma_bf16_db_tn_splitk_kernel(
    int M, int N, int K, int k_per_split, float alpha,
    const std::uint16_t* __restrict__ A, int lda,
    const std::uint16_t* __restrict__ B, int ldb,
    float* __restrict__ out, int split_k) {
#if RWKV_HIP_MFMA_SPLITK_CDNA
  using v4i16 = short __attribute__((ext_vector_type(4)));
  using v4f32 = float __attribute__((ext_vector_type(4)));

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int bm = blockIdx.x * BM;
  const int bn = blockIdx.y * BN;
  const int sk = blockIdx.z;

  const int k_start = sk * k_per_split;
  const int k_end = min(K, k_start + k_per_split);
  if (k_start >= k_end) return;

  constexpr int SA_STRIDE = BK + 8;
  constexpr int SB_STRIDE = BK + 8;
  __shared__ std::uint16_t sA[2][BM * SA_STRIDE];
  __shared__ std::uint16_t sB[2][BN * SB_STRIDE];

  constexpr int TW_M = BM / WM;
  constexpr int TW_N = BN / WN;
  constexpr int RM = TW_M / 16;
  constexpr int RN = TW_N / 16;
  const int wm = (wave / WN) * TW_M;
  const int wn = (wave % WN) * TW_N;

  v4f32 acc[RM][RN];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm)
#pragma unroll
    for (int rn = 0; rn < RN; ++rn) acc[rm][rn] = {0.f, 0.f, 0.f, 0.f};

  constexpr int A_VEC = (BM * BK) / 8;
  constexpr int B_VEC = (BN * BK) / 8;
  constexpr int A_ITERS = (A_VEC + 255) / 256;
  constexpr int B_ITERS = (B_VEC + 255) / 256;

  int a_r[A_ITERS], a_c[A_ITERS], b_r[B_ITERS], b_c[B_ITERS];
  const std::uint16_t* a_row_ptr[A_ITERS];
  const std::uint16_t* b_row_ptr[B_ITERS];
#pragma unroll
  for (int it = 0; it < A_ITERS; ++it) {
    const int i = tid + it * 256;
    a_r[it] = (i * 8) / BK;
    a_c[it] = (i * 8) % BK;
    const int gr = bm + a_r[it];
    a_row_ptr[it] = (i < A_VEC && gr < M)
                        ? (A + static_cast<std::size_t>(gr) * lda)
                        : nullptr;
  }
#pragma unroll
  for (int it = 0; it < B_ITERS; ++it) {
    const int i = tid + it * 256;
    b_r[it] = (i * 8) / BK;
    b_c[it] = (i * 8) % BK;
    const int gr = bn + b_r[it];
    b_row_ptr[it] = (i < B_VEC && gr < N)
                        ? (B + static_cast<std::size_t>(gr) * ldb)
                        : nullptr;
  }

  auto load_tile = [&](int kb, uint4 (&regA)[A_ITERS], uint4 (&regB)[B_ITERS]) {
    const bool full = (kb + BK <= k_end);
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
      if (tid + it * 256 < A_VEC) {
        uint4 v = {0, 0, 0, 0};
        const int gc = kb + a_c[it];
        if (a_row_ptr[it]) {
          if (full || gc + 7 < k_end) {
            v = *reinterpret_cast<const uint4*>(a_row_ptr[it] + gc);
          } else {
            std::uint16_t tmp[8] = {};
            for (int e = 0; e < 8; ++e)
              if (gc + e < k_end) tmp[e] = a_row_ptr[it][gc + e];
            v = *reinterpret_cast<const uint4*>(tmp);
          }
        }
        regA[it] = v;
      }
    }
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      if (tid + it * 256 < B_VEC) {
        uint4 v = {0, 0, 0, 0};
        const int gc = kb + b_c[it];
        if (b_row_ptr[it]) {
          if (full || gc + 7 < k_end) {
            v = *reinterpret_cast<const uint4*>(b_row_ptr[it] + gc);
          } else {
            std::uint16_t tmp[8] = {};
            for (int e = 0; e < 8; ++e)
              if (gc + e < k_end) tmp[e] = b_row_ptr[it][gc + e];
            v = *reinterpret_cast<const uint4*>(tmp);
          }
        }
        regB[it] = v;
      }
    }
  };

  auto store_lds = [&](int buf, const uint4 (&regA)[A_ITERS],
                       const uint4 (&regB)[B_ITERS]) {
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it)
      if (tid + it * 256 < A_VEC)
        *reinterpret_cast<uint4*>(sA[buf] + a_r[it] * SA_STRIDE + a_c[it]) =
            regA[it];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it)
      if (tid + it * 256 < B_VEC)
        *reinterpret_cast<uint4*>(sB[buf] + b_r[it] * SB_STRIDE + b_c[it]) =
            regB[it];
  };

  const int lane_rc = lane & 15;
  const int lane_k = (lane >> 4) * 4;

  auto compute_buf = [&](int buf) {
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      v4i16 a_reg[RM];
      v4i16 b_reg[RN];
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const uint2 q = *reinterpret_cast<const uint2*>(
            sA[buf] + (wm + rm * 16 + lane_rc) * SA_STRIDE + kk + lane_k);
        a_reg[rm] = __builtin_bit_cast(v4i16, q);
      }
#pragma unroll
      for (int rn = 0; rn < RN; ++rn) {
        const uint2 q = *reinterpret_cast<const uint2*>(
            sB[buf] + (wn + rn * 16 + lane_rc) * SB_STRIDE + kk + lane_k);
        b_reg[rn] = __builtin_bit_cast(v4i16, q);
      }
#pragma unroll
      for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rn = 0; rn < RN; ++rn)
          acc[rm][rn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
              b_reg[rn], a_reg[rm], acc[rm][rn], 0, 0, 0);
    }
  };

  int cur = 0;
  uint4 regA[A_ITERS], regB[B_ITERS];
  load_tile(k_start, regA, regB);
  store_lds(cur, regA, regB);
  __syncthreads();

  for (int kb = k_start + BK; kb < k_end; kb += BK) {
    const int nxt = cur ^ 1;
    load_tile(kb, regA, regB);
    compute_buf(cur);
    store_lds(nxt, regA, regB);
    __syncthreads();
    cur = nxt;
  }
  compute_buf(cur);

  float* dst = out + static_cast<std::size_t>(sk) * M * N;
  const float scale = (split_k == 1) ? alpha : 1.0f;
  const int row_off = lane & 15;
  const int col_base = (lane >> 4) * 4;
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    const int gm = bm + wm + rm * 16 + row_off;
    if (gm < M) {
#pragma unroll
      for (int rn = 0; rn < RN; ++rn) {
        const int gn = bn + wn + rn * 16 + col_base;
        if (gn + 3 < N) {
          const float4 v = {acc[rm][rn][0] * scale, acc[rm][rn][1] * scale,
                            acc[rm][rn][2] * scale, acc[rm][rn][3] * scale};
          *reinterpret_cast<float4*>(
              dst + static_cast<std::size_t>(gm) * N + gn) = v;
        } else {
          for (int i = 0; i < 4; ++i)
            if (gn + i < N)
              dst[static_cast<std::size_t>(gm) * N + gn + i] =
                  acc[rm][rn][i] * scale;
        }
      }
    }
  }
#else
  (void)M;
  (void)N;
  (void)K;
  (void)k_per_split;
  (void)alpha;
  (void)A;
  (void)lda;
  (void)B;
  (void)ldb;
  (void)out;
  (void)split_k;
#endif
}

static __global__ __launch_bounds__(256) void reduce_splitk_f32_vec4_kernel(
    std::size_t n4, int split_k, float alpha,
    const float4* __restrict__ partials, float4* __restrict__ out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  float4 sum = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < split_k; ++s) {
    const float4 p = partials[static_cast<std::size_t>(s) * n4 + i];
    sum.x += p.x;
    sum.y += p.y;
    sum.z += p.z;
    sum.w += p.w;
  }
  sum.x *= alpha;
  sum.y *= alpha;
  sum.z *= alpha;
  sum.w *= alpha;
  out[i] = sum;
}

inline bool try_bf16_tn_splitk_f32(hipStream_t stream, int M, int N, int K,
                                   float alpha, const void* A, int lda,
                                   const void* B, int ldb, void* ws,
                                   std::size_t ws_bytes, float* C) {
  if (!is_cdna_device() || !ws || M < 16 || N < 16 || K < 2048 ||
      (N & 3) != 0 || (lda & 7) != 0 || (ldb & 7) != 0)
    return false;
  if (((reinterpret_cast<std::uintptr_t>(A) |
        reinterpret_cast<std::uintptr_t>(B) |
        reinterpret_cast<std::uintptr_t>(C) |
        reinterpret_cast<std::uintptr_t>(ws)) &
       15u) != 0)
    return false;

  constexpr int BM = 32, BN = 64, BK = 64, WM = 2, WN = 2;
  const int tiles_m = (M + BM - 1) / BM;
  const int tiles_n = (N + BN - 1) / BN;
  const int tiles = tiles_m * tiles_n;
  const int k_chunks = (K + BK - 1) / BK;
  const std::size_t out_bytes =
      static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
  const int max_ws_splits =
      out_bytes > 0 ? static_cast<int>(ws_bytes / out_bytes) : 1;
  int split_k = (tiles <= 8) ? 12 : 8;
  split_k = std::max(1, std::min({split_k, k_chunks, max_ws_splits}));
  const int chunks_per_split = (k_chunks + split_k - 1) / split_k;
  const int k_per_split = chunks_per_split * BK;
  const int actual_sk = (K + k_per_split - 1) / k_per_split;
  if (actual_sk > 1 && static_cast<std::size_t>(actual_sk) * out_bytes > ws_bytes)
    return false;

  float* target = (actual_sk == 1) ? C : reinterpret_cast<float*>(ws);
  const dim3 grid(tiles_m, tiles_n, actual_sk);
  mfma_bf16_db_tn_splitk_kernel<BM, BN, BK, WM, WN><<<grid, 256, 0, stream>>>(
      M, N, K, k_per_split, alpha, reinterpret_cast<const std::uint16_t*>(A),
      lda, reinterpret_cast<const std::uint16_t*>(B), ldb, target, actual_sk);
  if (actual_sk > 1) {
    const std::size_t n4 =
        (static_cast<std::size_t>(M) * static_cast<std::size_t>(N)) >> 2;
    reduce_splitk_f32_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
        n4, actual_sk, alpha, reinterpret_cast<const float4*>(ws),
        reinterpret_cast<float4*>(C));
  }
  return true;
}

}  // namespace rwkv_hip_mfma
