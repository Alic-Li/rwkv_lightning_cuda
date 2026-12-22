#include "rwkv_asym_a16.hip.hpp"
#include <cstring>
#include <hip/hip_runtime.h>
#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
#define RWKV_ASYM_CDNA_MFMA 1
#else
#define RWKV_ASYM_CDNA_MFMA 0
#endif
#include "rwkv/runtime/quantized_workspace.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace rwkv::hip {
namespace {
bool is_cdna_device() {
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


// One lane reads eight consecutive codes. W6 appends two 32-bit planes
// to the 16 low-nibble bytes, so each lane needs a byte from each plane.
template<int Bits>
__device__ __forceinline__ void unpack8_codes(const std::uint8_t* q, std::size_t group,
                                              int part, unsigned (&codes)[8]) {
  const auto* src = q + group * (4 * Bits);
  const unsigned low = reinterpret_cast<const unsigned*>(src)[part];
  unsigned hi4 = 0;
  unsigned hi5 = 0;
  if constexpr (Bits == 6) {
    hi4 = src[16 + part];
    hi5 = src[20 + part];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned code = (low >> (4 * j)) & 15u;
    if constexpr (Bits == 6) {
      code |= ((hi4 >> j) & 1u) << 4;
      code |= ((hi5 >> j) & 1u) << 5;
    }
    codes[j] = code;
  }
}

template<int Bits>
__device__ __forceinline__ void unpack8(const std::uint8_t* q, const half2* sm,
                                        std::size_t group, int part, float (&w)[8]) {
  unsigned codes[8];
  unpack8_codes<Bits>(q, group, part, codes);
  const half2 params = sm[group];
  const float scale = __half2float(__low2half(params));
  const float offset = __half2float(__high2half(params));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    w[j] = fmaf(float(codes[j]), scale, offset);
  }
}

template<int Bits>
__global__ void gather_rows(int K, const std::int32_t* ids, const std::uint8_t* q,
                            const half2* sm, half* out) {
  const auto base = std::size_t(ids[blockIdx.x]) * (K / 32);
  for (int k = threadIdx.x * 8; k < K; k += blockDim.x * 8) {
    float w[8];
    unpack8<Bits>(q, sm, base + k / 32, k / 8 % 4, w);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      out[std::size_t(blockIdx.x) * K + k + j] = __float2half_rn(w[j]);
  }
}

// Vectorized 128-bit X load + group-factored decode GEMV for aligned K % 32 == 0
// and M <= 4: applies scale/offset once per 32-element group via 4-lane shuffle.
template<int Bits, int Rows>
__global__ __launch_bounds__(128) void linear_vec_decode(
    int M, int K, int N, const half* __restrict__ x, const std::uint8_t* __restrict__ q,
    const half2* __restrict__ sm, half* __restrict__ y, float* __restrict__ partial, int splits) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= N) return;
  const int m = blockIdx.y * Rows;
  const int groups = K >> 5;
  const int first = static_cast<int>(std::int64_t(groups) * blockIdx.z / splits);
  const int last = static_cast<int>(std::int64_t(groups) * (blockIdx.z + 1) / splits);
  const int part = lane & 3;
  const std::size_t row_group_base = std::size_t(n) * groups;
  float sum[Rows] = {};
  for (int g = first + (lane >> 2); g < last; g += 8) {
    const int k = g * 32 + part * 8;
    const std::size_t grp_idx = row_group_base + g;
    unsigned codes[8];
    unpack8_codes<Bits>(q, grp_idx, part, codes);
    const half2 params = sm[grp_idx];
    const float scale = __half2float(__low2half(params));
    const float offset = __half2float(__high2half(params));
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (m + r >= M) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(x + std::size_t(m + r) * K + k);
      const half* xh = reinterpret_cast<const half*>(&raw);
      float dot = 0.0f;
      float xsum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xv = __half2float(xh[j]);
        xsum += xv;
        dot = fmaf(float(codes[j]), xv, dot);
      }
      dot += __shfl_xor(dot, 1, 4);
      dot += __shfl_xor(dot, 2, 4);
      xsum += __shfl_xor(xsum, 1, 4);
      xsum += __shfl_xor(xsum, 2, 4);
      if (part == 0) {
        sum[r] = fmaf(dot, scale, fmaf(xsum, offset, sum[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    sum[r] += __shfl_down(sum[r], 16, 32);
    sum[r] += __shfl_down(sum[r], 8, 32);
    sum[r] += __shfl_down(sum[r], 4, 32);
    if (!lane && m + r < M) {
      const auto i = std::size_t(m + r) * N + n;
      if (splits == 1) y[i] = __float2half_rn(sum[r]);
      else partial[std::size_t(blockIdx.z) * M * N + i] = sum[r];
    }
  }
}

// Double-buffered CDNA FP16 MFMA kernel (BM x 64 x 32 per K-group) with on-the-fly
// per-thread 8-weight unpack into bank-conflict-free LDS for prefill / batched decode.
template<int Bits, int BM>
__global__ __launch_bounds__(256) void linear_cdna_mfma(
    int M, int K, int N, const half* __restrict__ x, const std::uint8_t* __restrict__ q,
    const half2* __restrict__ sm, half* __restrict__ y, float* __restrict__ partial, int splits) {
#if RWKV_ASYM_CDNA_MFMA
  using v4f16 = _Float16 __attribute__((ext_vector_type(4)));
  using v4f32 = float __attribute__((ext_vector_type(4)));

  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int TW_M = BM / WM;
  constexpr int TW_N = BN / WN;
  constexpr int RM = TW_M / 16;
  constexpr int RN = TW_N / 16;
  constexpr int S_STRIDE = BK + 8;
  constexpr int A_VEC = (BM * BK) / 8;

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int groups = K >> 5;
  const int g_first = static_cast<int>(std::int64_t(groups) * blockIdx.z / splits);
  const int g_last = static_cast<int>(std::int64_t(groups) * (blockIdx.z + 1) / splits);
  if (g_first >= g_last) return;

  __shared__ half sA[2][BM * S_STRIDE];
  __shared__ half sB[2][BN * S_STRIDE];

  const int wm = (wave / WN) * TW_M;
  const int wn = (wave % WN) * TW_N;

  v4f32 acc[RM][RN];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm)
#pragma unroll
    for (int rn = 0; rn < RN; ++rn)
      acc[rm][rn] = {0.f, 0.f, 0.f, 0.f};

  const int a_row = tid >> 2;
  const int a_col = (tid & 3) * 8;
  const int gm_load = m0 + a_row;
  const half* a_row_ptr = (tid < A_VEC && gm_load < M)
                              ? (x + std::size_t(gm_load) * K)
                              : nullptr;

  const int b_row = tid >> 2;
  const int b_part = tid & 3;
  const int b_col = b_part * 8;
  const std::size_t b_grp_base = std::size_t(n0 + b_row) * groups;

  auto load_tile = [&](int g, uint4& regA, uint4& regB) {
    if (a_row_ptr) {
      regA = *reinterpret_cast<const uint4*>(a_row_ptr + g * 32 + a_col);
    } else {
      regA = make_uint4(0, 0, 0, 0);
    }
    float w[8];
    unpack8<Bits>(q, sm, b_grp_base + g, b_part, w);
    half wh[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) wh[j] = __float2half_rn(w[j]);
    regB = *reinterpret_cast<const uint4*>(wh);
  };

  auto store_lds = [&](int buf, const uint4& regA, const uint4& regB) {
    if (tid < A_VEC) {
      *reinterpret_cast<uint4*>(sA[buf] + a_row * S_STRIDE + a_col) = regA;
    }
    *reinterpret_cast<uint4*>(sB[buf] + b_row * S_STRIDE + b_col) = regB;
  };

  const int lane_rc = lane & 15;
  const int lane_k = (lane >> 4) * 4;

  auto compute_buf = [&](int buf) {
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      v4f16 a_reg[RM];
      v4f16 b_reg[RN];
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const uint2 v = *reinterpret_cast<const uint2*>(
            sA[buf] + (wm + rm * 16 + lane_rc) * S_STRIDE + kk + lane_k);
        a_reg[rm] = __builtin_bit_cast(v4f16, v);
      }
#pragma unroll
      for (int rn = 0; rn < RN; ++rn) {
        const uint2 v = *reinterpret_cast<const uint2*>(
            sB[buf] + (wn + rn * 16 + lane_rc) * S_STRIDE + kk + lane_k);
        b_reg[rn] = __builtin_bit_cast(v4f16, v);
      }
#pragma unroll
      for (int rm = 0; rm < RM; ++rm)
#pragma unroll
        for (int rn = 0; rn < RN; ++rn)
          acc[rm][rn] = __builtin_amdgcn_mfma_f32_16x16x16f16(
              b_reg[rn], a_reg[rm], acc[rm][rn], 0, 0, 0);
    }
  };

  int cur = 0;
  uint4 regA, regB;
  load_tile(g_first, regA, regB);
  store_lds(cur, regA, regB);
  __syncthreads();

  for (int g = g_first + 1; g < g_last; ++g) {
    const int nxt = cur ^ 1;
    load_tile(g, regA, regB);
    compute_buf(cur);
    store_lds(nxt, regA, regB);
    __syncthreads();
    cur = nxt;
  }
  compute_buf(cur);

  const int row_off = lane & 15;
  const int col_base = (lane >> 4) * 4;
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    const int gm = m0 + wm + rm * 16 + row_off;
    if (gm >= M) continue;
#pragma unroll
    for (int rn = 0; rn < RN; ++rn) {
      const int gn = n0 + wn + rn * 16 + col_base;
      const std::size_t idx = std::size_t(gm) * N + gn;
      if (splits == 1) {
        half out_h[4] = {
            __float2half_rn(acc[rm][rn][0]),
            __float2half_rn(acc[rm][rn][1]),
            __float2half_rn(acc[rm][rn][2]),
            __float2half_rn(acc[rm][rn][3]),
        };
        *reinterpret_cast<uint2*>(y + idx) = *reinterpret_cast<const uint2*>(out_h);
      } else {
        float* dst = partial + std::size_t(blockIdx.z) * M * N + idx;
        dst[0] = acc[rm][rn][0];
        dst[1] = acc[rm][rn][1];
        dst[2] = acc[rm][rn][2];
        dst[3] = acc[rm][rn][3];
      }
    }
  }
#else
  (void)M; (void)K; (void)N; (void)x; (void)q; (void)sm; (void)y; (void)partial; (void)splits;
#endif
}

// Bounds-safe fallback for ragged K/N or non-CDNA architectures.
// Explicit 32-lane reductions work on both wave32 and wave64.
template<int Bits, int Rows>
__global__ void linear(int M, int K, int N, const half* x, const std::uint8_t* q,
                       const half2* sm, half* y, float* partial, int splits) {
  const int lane = threadIdx.x % 32;
  const int n = blockIdx.x * 4 + threadIdx.x / 32;
  if (n >= N) return;
  const int m = blockIdx.y * Rows;
  const int groups = (K - 1) / 32 + 1;
  const int first = std::int64_t(groups) * blockIdx.z / splits;
  const int last = std::int64_t(groups) * (blockIdx.z + 1) / splits;
  float sum[Rows] = {};
  for (int g = first + lane / 4; g < last; g += 8) {
    const int k = g * 32 + lane % 4 * 8;
    float w[8];
    unpack8<Bits>(q, sm, std::size_t(n) * groups + g, lane % 4, w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      // Match the FP16 weight rounding of the M > 4 matrix path.
      if constexpr (Rows > 4) w[j] = __half2float(__float2half_rn(w[j]));
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (m + r >= M) continue;
      const auto base = std::size_t(m + r) * K;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (k + j < K)
          sum[r] = fmaf(__half2float(x[base + k + j]), w[j], sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    for (int d = 16; d; d >>= 1) sum[r] += __shfl_down(sum[r], d, 32);
    if (!lane && m + r < M) {
      const auto i = std::size_t(m + r) * N + n;
      if (splits == 1) y[i] = __float2half_rn(sum[r]);
      else partial[std::size_t(blockIdx.z) * M * N + i] = sum[r];
    }
  }
}

__global__ void reduce(const float* partial, half* y, std::size_t count, int splits) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float sum = 0;
  for (int s = 0; s < splits; ++s) sum += partial[std::size_t(s) * count + i];
  y[i] = __float2half_rn(sum);
}

int choose_auto_splits(int M, int N, int groups, int base_blocks, void* workspace,
                       std::size_t bytes) {
  if (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
      groups < 16 || base_blocks >= 208) {
    return 1;
  }
  const int target = std::min({groups, 16, (208 + base_blocks - 1) / std::max(1, base_blocks)});
  for (int s = target; s >= 2; --s) {
    if (bytes >= rwkv7_quantized_workspace_bytes(M, N, s)) return s;
  }
  return 1;
}

}  // namespace

std::size_t rwkv7_asym_workspace_bytes(int M, int N, int splits) {
  return rwkv7_quantized_workspace_bytes(M, N, splits);
}

void rwkv7_asym_gather_rows_launch(hipStream_t stream, int rows, int K,
    const std::int32_t* ids, const std::uint8_t* q, const half2* sm, half* out, int bits) {
  if ((bits != 4 && bits != 6) || K <= 0 || K % 32 || rows <= 0 || !ids || !q || !sm || !out)
    throw std::invalid_argument("invalid SB6 row gather");
  if (bits == 4)
    gather_rows<4><<<rows, 256, 0, stream>>>(K, ids, q, sm, out);
  else
    gather_rows<6><<<rows, 256, 0, stream>>>(K, ids, q, sm, out);
}

void rwkv7_asym_linear_launch(hipStream_t stream, int M, int K, int N,
    const half* x, const std::uint8_t* q, const half2* sm, half* y, int bits,
    void* workspace, std::size_t bytes, int force_split_k) {
  if ((bits != 4 && bits != 6) || force_split_k < 0)
    throw std::invalid_argument("invalid SB6 bit width/split");
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (!x || !q || !sm || !y) throw std::invalid_argument("null SB6 buffer");
  const int groups = (K - 1) / 32 + 1;
  if (force_split_k > groups || force_split_k > 65535)
    throw std::invalid_argument("invalid SB6 split count");
  if (force_split_k > 1 &&
      (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) ||
       bytes < rwkv7_asym_workspace_bytes(M, N, force_split_k)))
    throw std::invalid_argument("insufficient/misaligned SB6 workspace");

  auto dispatch_bits = [&](auto fn) {
    if (bits == 4) fn(std::integral_constant<int, 4>{});
    else fn(std::integral_constant<int, 6>{});
  };
  const bool x_aligned16 = (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0;
  const bool y_aligned8 = (reinterpret_cast<std::uintptr_t>(y) & 7u) == 0;
  auto* partial = static_cast<float*>(workspace);
  int splits = force_split_k;

  if (M > 4 && (K & 31) == 0 && (N & 63) == 0 && x_aligned16 && y_aligned8 &&
      is_cdna_device() && (M + ((M <= 32) ? 31 : 63)) / ((M <= 32) ? 32 : 64) <= 65535) {
    const int bm = (M <= 32) ? 32 : 64;
    const int grid_x = N / 64;
    const int grid_y = (M + bm - 1) / bm;
    if (splits == 0)
      splits = choose_auto_splits(M, N, groups, grid_x * grid_y, workspace, bytes);
    const dim3 grid(grid_x, grid_y, splits);
    dispatch_bits([&](auto b_tag) {
      constexpr int B = decltype(b_tag)::value;
      if (bm == 32)
        linear_cdna_mfma<B, 32><<<grid, 256, 0, stream>>>(M, K, N, x, q, sm, y, partial, splits);
      else
        linear_cdna_mfma<B, 64><<<grid, 256, 0, stream>>>(M, K, N, x, q, sm, y, partial, splits);
    });
  } else if (M <= 4 && (K & 31) == 0 && x_aligned16) {
    const int grid_x = (N - 1) / 4 + 1;
    if (splits == 0)
      splits = choose_auto_splits(M, N, groups, grid_x, workspace, bytes);
    auto launch_vec = [&](auto rows_tag) {
      constexpr int R = decltype(rows_tag)::value;
      const dim3 grid(grid_x, (M - 1) / R + 1, splits);
      dispatch_bits([&](auto b_tag) {
        linear_vec_decode<decltype(b_tag)::value, R><<<grid, 128, 0, stream>>>(
            M, K, N, x, q, sm, y, partial, splits);
      });
    };
    if (M == 1) launch_vec(std::integral_constant<int, 1>{});
    else if (M == 2) launch_vec(std::integral_constant<int, 2>{});
    else launch_vec(std::integral_constant<int, 4>{});
  } else {
    if (splits == 0) splits = 1;
    auto launch = [&](auto rows_tag) {
      constexpr int R = decltype(rows_tag)::value;
      const dim3 grid((N - 1) / 4 + 1, (M - 1) / R + 1, splits);
      if (grid.y > 65535) throw std::invalid_argument("SB6 linear grid too large");
      dispatch_bits([&](auto b_tag) {
        linear<decltype(b_tag)::value, R><<<grid, 128, 0, stream>>>(
            M, K, N, x, q, sm, y, partial, splits);
      });
    };
    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M == 2) launch(std::integral_constant<int, 2>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
  }

  if (splits > 1) {
    const auto count = std::size_t(M) * N;
    reduce<<<(count + 255) / 256, 256, 0, stream>>>(partial, y, count, splits);
  }
}

}  // namespace rwkv::hip
