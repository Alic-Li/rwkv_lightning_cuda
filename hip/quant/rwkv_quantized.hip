#include "rwkv/runtime/quantized_workspace.hpp"
#include "rwkv/hip/runtime_compat.hpp"
#include "rwkv/hip/w8a16.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
int ceil_div(int x, int y) { return x / y + (x % y != 0); }

bool quant_profile_summary_enabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("RWKV_PROFILE_SUMMARY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
  }();
  return enabled;
}

int w8a16_gemv_max_m_override() {
  static const int val = []() {
    const char *v = std::getenv("RWKV_W8A16_GEMV_MAX_M");
    if (v == nullptr || v[0] == '\0')
      return 0;
    const int parsed = std::atoi(v);
    return parsed >= 1 ? parsed : 0;
  }();
  return val;
}

int w8a16_env_force_splits() {
  static const int val = []() {
    const char *v = std::getenv("RWKV_W8A16_FORCE_SPLITS");
    if (v == nullptr || v[0] == '\0')
      return 0;
    const int parsed = std::atoi(v);
    return parsed > 0 ? parsed : 0;
  }();
  return val;
}

struct QuantProfileCollector {
  std::mutex mu;
  // Key: (variant, M, K, N, splits) -> call count
  std::map<std::tuple<const char *, int, int, int, int>, std::uint64_t> counts;

  void record(const char *variant, int M, int K, int N, int splits) {
    std::lock_guard<std::mutex> lock(mu);
    counts[std::make_tuple(variant, M, K, N, splits)] += 1;
  }

  ~QuantProfileCollector() {
    if (counts.empty())
      return;
    std::vector<
        std::pair<std::uint64_t, std::tuple<const char *, int, int, int, int>>>
        rows;
    rows.reserve(counts.size());
    std::uint64_t total = 0;
    for (const auto &kv : counts) {
      rows.emplace_back(kv.second, kv.first);
      total += kv.second;
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    std::fprintf(
        stderr,
        "\n[RWKV_PROFILE_SUMMARY] HIP rwkv7_w8a16_linear_launch (total=%llu):\n"
        "  %-24s %6s %6s %6s %6s %10s\n",
        static_cast<unsigned long long>(total), "variant", "M", "K", "N",
        "splits", "calls");
    const std::size_t limit = std::min<std::size_t>(rows.size(), 32);
    for (std::size_t i = 0; i < limit; ++i) {
      const auto &[variant, m, k, n, sp] = rows[i].second;
      std::fprintf(stderr, "  %-24s %6d %6d %6d %6d %10llu\n", variant, m, k, n,
                   sp, static_cast<unsigned long long>(rows[i].first));
    }
  }
};

void record_quant_profile(const char *variant, int M, int K, int N, int splits) {
  static QuantProfileCollector collector;
  collector.record(variant, M, K, N, splits);
}

// Explicit 32-lane subgroups also keep the scalar paths valid on wave64.
__device__ float weight_at(const unsigned char *q, const half *s, int n, int k,
                           int K, int N, bool kn) {
  const auto *w = reinterpret_cast<const signed char *>(q);
  return float(w[kn ? std::size_t(k) * N + n : std::size_t(n) * K + k]) *
         __half2float(s[n]);
}

template <int R>
__global__ void quant_gemv(int M, int K, int N, const half *x,
                           const unsigned char *q, const half *scales, half *y,
                           bool kn, float *partial, int splits) {
  const int lane = threadIdx.x % 32;
  const int n = blockIdx.x * 4 + threadIdx.x / 32;
  const int m0 = blockIdx.y * R;
  if (n >= N)
    return;
  const int begin = (std::int64_t(K) * blockIdx.z / splits);
  const int end = (std::int64_t(K) * (blockIdx.z + 1) / splits);
  float sum[R] = {};
  if (!kn && K % 8 == 0 && begin % 8 == 0 && end % 8 == 0 &&
      reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(q) % 8 == 0) {
    for (int k = begin + lane * 8; k < end; k += 256) {
      unsigned long long packed = *reinterpret_cast<const unsigned long long *>(
          q + std::size_t(n) * K + k);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (m0 + r < M) {
          const int4 raw =
              *reinterpret_cast<const int4 *>(x + std::size_t(m0 + r) * K + k);
          const half *xv = reinterpret_cast<const half *>(&raw);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int v = (packed >> (8 * j)) & 255;
            const int w = (v ^ 128) - 128;
            sum[r] = fmaf(__half2float(xv[j]), float(w), sum[r]);
          }
        }
    }
    const float scale = __half2float(scales[n]);
#pragma unroll
    for (int r = 0; r < R; ++r)
      sum[r] *= scale;
  } else {
    for (int k = begin + lane; k < end; k += 32) {
      const float w = weight_at(q, scales, n, k, K, N, kn);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (m0 + r < M)
          sum[r] =
              fmaf(__half2float(x[std::size_t(m0 + r) * K + k]), w, sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    for (int d = 16; d; d >>= 1)
      sum[r] += __shfl_down(sum[r], d, 32);
    if (lane == 0 && m0 + r < M) {
      const std::size_t i = std::size_t(m0 + r) * N + n;
      if (splits == 1)
        y[i] = __float2half_rn(sum[r]);
      else
        partial[std::size_t(blockIdx.z) * M * N + i] = sum[r];
    }
  }
}

#if !defined(RWKV_QUANT_SCALAR_ONLY)

static bool is_gfx90a_device() {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64)
    return false;
  static int cache[64] = {};
  if (cache[dev] == 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        rwkv_hip::is_cdna_arch(prop.gcnArchName))
      cache[dev] = 1;
    else
      cache[dev] = -1;
  }
  return cache[dev] == 1;
}

static int device_cu_count() {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64)
    return 104;
  static int cache[64] = {};
  if (cache[dev] == 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.multiProcessorCount > 0)
      cache[dev] = prop.multiProcessorCount;
    else
      cache[dev] = 104;
  }
  return cache[dev];
}

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 load_nt_u4(const void *ptr) {
#if RWKV_HIP_CDNA_MFMA
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(ptr));
  return uint4{v[0], v[1], v[2], v[3]};
#else
  return *reinterpret_cast<const uint4 *>(ptr);
#endif
}

__device__ __forceinline__ f16x4 unpack_i8x4_f16x4(std::uint32_t v) {
#if RWKV_HIP_CDNA_MFMA
  const std::uint32_t x = v ^ 0x80808080u;
  const std::uint32_t lo_bits = __builtin_amdgcn_perm(0x64006400u, x, 0x05010500u);
  const std::uint32_t hi_bits = __builtin_amdgcn_perm(0x64006400u, x, 0x05030502u);
  f16x2 lo, hi;
  __builtin_memcpy(&lo, &lo_bits, 4);
  __builtin_memcpy(&hi, &hi_bits, 4);
  const f16x2 bias = {static_cast<_Float16>(-1152.0f),
                      static_cast<_Float16>(-1152.0f)};
  lo += bias;
  hi += bias;
  return f16x4{lo[0], lo[1], hi[0], hi[1]};
#else
  (void)v;
  return f16x4{0, 0, 0, 0};
#endif
}

__device__ __forceinline__ float dot4_f16_f32(f16x4 a, f16x4 b, float acc) {
#if RWKV_HIP_CDNA_MFMA
  const f16x2 a0{a[0], a[1]}, a1{a[2], a[3]};
  const f16x2 b0{b[0], b[1]}, b1{b[2], b[3]};
  acc = __builtin_amdgcn_fdot2(a0, b0, acc, false);
  acc = __builtin_amdgcn_fdot2(a1, b1, acc, false);
  return acc;
#else
  return acc + float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) +
         float(a[2]) * float(b[2]) + float(a[3]) * float(b[3]);
#endif
}

// HBM2e-saturated wave64 GEMV for gfx90a (M=1..4, fast NK, K % 16 == 0, 16B aligned).
// Uses non-temporal 16B loads on weights q so streaming weights never evict activations x from L2.
// 4 waves (256 threads) -> 4 output rows per block, 1024B (8 exact 128B cachelines) per wave iter.
template <int R>
__global__ __launch_bounds__(256) void quant_gemv_wave64_gfx90a(
    int M, int K, int N, const half *__restrict__ x,
    const unsigned char *__restrict__ q, const half *__restrict__ scales,
    half *__restrict__ y, float *__restrict__ partial, int splits) {
  const int lane = threadIdx.x & 63;
  const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
  const int m0 = blockIdx.y * R;
  if (n >= N)
    return;
  const int k_chunks = K >> 4; // units of 16 elements
  const int c_begin = static_cast<int>((std::int64_t(k_chunks) * blockIdx.z) / splits);
  const int c_end = static_cast<int>((std::int64_t(k_chunks) * (blockIdx.z + 1)) / splits);
  const int begin = c_begin << 4;
  const int end = c_end << 4;

  float sum[R] = {};
  const auto *q_row = q + std::size_t(n) * K;

  // 2x unrolled loop to keep multiple 128B HBM2e cacheline fetches in flight per wave
  int k = begin + lane * 16;
  for (; k + 1024 < end; k += 2048) {
    const uint4 qv0 = load_nt_u4(q_row + k);
    const uint4 qv1 = load_nt_u4(q_row + k + 1024);

    const f16x4 w00 = unpack_i8x4_f16x4(qv0.x);
    const f16x4 w01 = unpack_i8x4_f16x4(qv0.y);
    const f16x4 w02 = unpack_i8x4_f16x4(qv0.z);
    const f16x4 w03 = unpack_i8x4_f16x4(qv0.w);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (m0 + r < M) {
        const auto *xp = x + std::size_t(m0 + r) * K + k;
        const uint4 x01 = *reinterpret_cast<const uint4 *>(xp);
        const uint4 x23 = *reinterpret_cast<const uint4 *>(xp + 8);
        f16x4 a0, a1, a2, a3;
        __builtin_memcpy(&a0, &x01.x, 8);
        __builtin_memcpy(&a1, &x01.z, 8);
        __builtin_memcpy(&a2, &x23.x, 8);
        __builtin_memcpy(&a3, &x23.z, 8);
        float s = sum[r];
        s = dot4_f16_f32(a0, w00, s);
        s = dot4_f16_f32(a1, w01, s);
        s = dot4_f16_f32(a2, w02, s);
        s = dot4_f16_f32(a3, w03, s);
        sum[r] = s;
      }
    }

    const f16x4 w10 = unpack_i8x4_f16x4(qv1.x);
    const f16x4 w11 = unpack_i8x4_f16x4(qv1.y);
    const f16x4 w12 = unpack_i8x4_f16x4(qv1.z);
    const f16x4 w13 = unpack_i8x4_f16x4(qv1.w);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (m0 + r < M) {
        const auto *xp = x + std::size_t(m0 + r) * K + k + 1024;
        const uint4 x01 = *reinterpret_cast<const uint4 *>(xp);
        const uint4 x23 = *reinterpret_cast<const uint4 *>(xp + 8);
        f16x4 a0, a1, a2, a3;
        __builtin_memcpy(&a0, &x01.x, 8);
        __builtin_memcpy(&a1, &x01.z, 8);
        __builtin_memcpy(&a2, &x23.x, 8);
        __builtin_memcpy(&a3, &x23.z, 8);
        float s = sum[r];
        s = dot4_f16_f32(a0, w10, s);
        s = dot4_f16_f32(a1, w11, s);
        s = dot4_f16_f32(a2, w12, s);
        s = dot4_f16_f32(a3, w13, s);
        sum[r] = s;
      }
    }
  }
  for (; k < end; k += 1024) {
    const uint4 qv = load_nt_u4(q_row + k);
    const f16x4 w0 = unpack_i8x4_f16x4(qv.x);
    const f16x4 w1 = unpack_i8x4_f16x4(qv.y);
    const f16x4 w2 = unpack_i8x4_f16x4(qv.z);
    const f16x4 w3 = unpack_i8x4_f16x4(qv.w);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (m0 + r < M) {
        const auto *xp = x + std::size_t(m0 + r) * K + k;
        const uint4 x01 = *reinterpret_cast<const uint4 *>(xp);
        const uint4 x23 = *reinterpret_cast<const uint4 *>(xp + 8);
        f16x4 a0, a1, a2, a3;
        __builtin_memcpy(&a0, &x01.x, 8);
        __builtin_memcpy(&a1, &x01.z, 8);
        __builtin_memcpy(&a2, &x23.x, 8);
        __builtin_memcpy(&a3, &x23.z, 8);
        float s = sum[r];
        s = dot4_f16_f32(a0, w0, s);
        s = dot4_f16_f32(a1, w1, s);
        s = dot4_f16_f32(a2, w2, s);
        s = dot4_f16_f32(a3, w3, s);
        sum[r] = s;
      }
    }
  }

  const float scale = __half2float(scales[n]);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float s = sum[r];
    for (int d = 32; d; d >>= 1)
      s += __shfl_down(s, d, 64);
    if (lane == 0 && m0 + r < M) {
      s *= scale;
      const std::size_t out_idx = std::size_t(m0 + r) * N + n;
      if (splits == 1)
        y[out_idx] = __float2half_rn(s);
      else
        partial[std::size_t(blockIdx.z) * M * N + out_idx] = s;
    }
  }
}

// HBM2e 128B-cacheline aligned CDNA2 (gfx90a) wave64 MFMA W8A16 GEMM kernel.
// BK = 128 in fast NK path: each weight row reads an exact full 128B HBM2e cacheline
// (8 threads x 16B = 128B), halving __syncthreads() count and doubling MFMA work per tile.
// Uses non-temporal loads on B when NT_B=true (small M where weights aren't reused across M-blocks).
template <int BM, int BN, int BK, int WM, int WN, bool FAST_NK, bool DOUBLE_BUF, bool NT_B>
__global__ __launch_bounds__(256) void quant_gemm_mfma_gfx90a(
    int M, int K, int N, const half *__restrict__ x,
    const unsigned char *__restrict__ q, const half *__restrict__ scales,
    half *__restrict__ y, bool kn, float *__restrict__ partial, int splits) {
  static_assert(WM * WN == 4, "4 waves (256 threads) per block");
  static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
  constexpr int TM = (BM / WM) / 16;
  constexpr int TN = (BN / WN) / 16;
  constexpr int K_STEPS = BK / 16;
  constexpr int STAGES = DOUBLE_BUF ? 2 : 1;

  // A: XOR-16 swizzle per 64-half (128B) bank block -> 0 bank conflicts on both write and read.
  // B: +4B stride padding (68B or 132B; both odd multiples of 4B, gcd(17,32)=gcd(33,32)=1) -> 0 bank conflicts!
  __shared__ _Float16 a_lds[STAGES][BM][BK];
  __shared__ std::int8_t b_lds[STAGES][BN][BK + 4];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int wm = wave / WN;
  const int wn = wave % WN;
  const int row16 = lane & 15;
  const int kgrp = lane >> 4;

  // L2-friendly tile swizzle when M spans multiple blocks: group 8 N-blocks per M sweep
  // so weight B tiles stay resident in the 8 MiB L2 across adjacent M-blocks.
  int bx = blockIdx.x;
  int by = blockIdx.y;
  if (gridDim.y > 1) {
    constexpr int kGroupN = 8;
    const int linear_id = blockIdx.y * gridDim.x + blockIdx.x;
    const int group_blocks = gridDim.y * kGroupN;
    const int group_id = linear_id / group_blocks;
    const int first_n = group_id * kGroupN;
    const int width_n = min(static_cast<int>(gridDim.x) - first_n, kGroupN);
    const int in_group = linear_id - group_id * group_blocks;
    by = in_group / width_n;
    bx = first_n + (in_group % width_n);
  }
  const int m0 = by * BM;
  const int n0 = bx * BN;
  const int total_tiles = (K + BK - 1) / BK;
  const int t_begin = static_cast<int>((std::int64_t(total_tiles) * blockIdx.z) / splits);
  const int t_end = static_cast<int>((std::int64_t(total_tiles) * (blockIdx.z + 1)) / splits);

  f32x4 acc[TM][TN];
#pragma unroll
  for (int tm = 0; tm < TM; ++tm)
#pragma unroll
    for (int tn = 0; tn < TN; ++tn)
      acc[tm][tn] = f32x4{0.f, 0.f, 0.f, 0.f};

  const auto *q_i8 = reinterpret_cast<const std::int8_t *>(q);

  if (t_begin < t_end) {
    if constexpr (FAST_NK) {
      constexpr int kVecPerRowA = BK / 8;  // 8 or 16 uint4s per row of A
      constexpr int kVecPerRowB = BK / 16; // 4 or 8 uint4s per row of B
      constexpr int kShiftA = (BK == 128) ? 4 : 3;
      constexpr int kMaskA = kVecPerRowA - 1;
      constexpr int kShiftB = (BK == 128) ? 3 : 2;
      constexpr int kMaskB = kVecPerRowB - 1;
      constexpr int kVecA = BM * kVecPerRowA;
      constexpr int kVecB = BN * kVecPerRowB;
      constexpr int kItersA = (kVecA + 255) / 256;
      constexpr int kItersB = (kVecB + 255) / 256;

      auto load_global = [&](int k0, uint4 a_reg[kItersA], uint4 b_reg[kItersB]) {
#pragma unroll
        for (int it = 0; it < kItersA; ++it) {
          const int idx = tid + it * 256;
          if (idx < kVecA) {
            const int r = idx >> kShiftA;
            const int c8 = idx & kMaskA;
            const int gm = m0 + r;
            a_reg[it] = (gm < M)
                            ? *reinterpret_cast<const uint4 *>(
                                  x + std::size_t(gm) * K + k0 + c8 * 8)
                            : uint4{0u, 0u, 0u, 0u};
          }
        }
#pragma unroll
        for (int it = 0; it < kItersB; ++it) {
          const int idx = tid + it * 256;
          if (idx < kVecB) {
            const int r = idx >> kShiftB;
            const int c16 = idx & kMaskB;
            const int gn = n0 + r;
            if (gn < N) {
              const void *ptr = q_i8 + std::size_t(gn) * K + k0 + c16 * 16;
              b_reg[it] = NT_B ? load_nt_u4(ptr)
                               : *reinterpret_cast<const uint4 *>(ptr);
            } else {
              b_reg[it] = uint4{0u, 0u, 0u, 0u};
            }
          }
        }
      };

      auto store_lds = [&](int stage, const uint4 a_reg[kItersA], const uint4 b_reg[kItersB]) {
#pragma unroll
        for (int it = 0; it < kItersA; ++it) {
          const int idx = tid + it * 256;
          if (idx < kVecA) {
            const int r = idx >> kShiftA;
            const int c8 = idx & kMaskA;
            const int c4_base = c8 * 2;
            const int swz0 = (c4_base & ~15) | ((c4_base & 15) ^ (r & 15));
            const int swz1 = ((c4_base + 1) & ~15) | (((c4_base + 1) & 15) ^ (r & 15));
            *reinterpret_cast<uint2 *>(&a_lds[stage][r][swz0 * 4]) =
                make_uint2(a_reg[it].x, a_reg[it].y);
            *reinterpret_cast<uint2 *>(&a_lds[stage][r][swz1 * 4]) =
                make_uint2(a_reg[it].z, a_reg[it].w);
          }
        }
#pragma unroll
        for (int it = 0; it < kItersB; ++it) {
          const int idx = tid + it * 256;
          if (idx < kVecB) {
            const int r = idx >> kShiftB;
            const int c16 = idx & kMaskB;
            auto *dst = reinterpret_cast<std::uint32_t *>(&b_lds[stage][r][c16 * 16]);
            dst[0] = b_reg[it].x;
            dst[1] = b_reg[it].y;
            dst[2] = b_reg[it].z;
            dst[3] = b_reg[it].w;
          }
        }
      };

      auto compute_stage = [&](int stage) {
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
          const int c4 = ks * 4 + kgrp;
          f16x4 a_frag[TM];
          f16x4 b_frag[TN];
#pragma unroll
          for (int tm = 0; tm < TM; ++tm) {
            const int m_lds = wm * (TM * 16) + tm * 16 + row16;
            const int swz = (c4 & ~15) | ((c4 & 15) ^ (m_lds & 15));
            a_frag[tm] = *reinterpret_cast<const f16x4 *>(
                &a_lds[stage][m_lds][swz * 4]);
          }
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            const int n_lds = wn * (TN * 16) + tn * 16 + row16;
            const std::uint32_t packed =
                *reinterpret_cast<const std::uint32_t *>(&b_lds[stage][n_lds][c4 * 4]);
            b_frag[tn] = unpack_i8x4_f16x4(packed);
          }
#pragma unroll
          for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
#if RWKV_HIP_CDNA_MFMA
              acc[tm][tn] = __builtin_amdgcn_mfma_f32_16x16x16f16(
                  a_frag[tm], b_frag[tn], acc[tm][tn], 0, 0, 0);
#else
              (void)a_frag;
              (void)b_frag;
#endif
            }
          }
        }
      };

      uint4 a_reg[kItersA];
      uint4 b_reg[kItersB];
      load_global(t_begin * BK, a_reg, b_reg);
      store_lds(0, a_reg, b_reg);
      __syncthreads();

      int cur = 0;
      for (int t = t_begin; t + 1 < t_end; ++t) {
        load_global((t + 1) * BK, a_reg, b_reg);
        compute_stage(cur);
        if constexpr (DOUBLE_BUF) {
          const int nxt = cur ^ 1;
          store_lds(nxt, a_reg, b_reg);
          __syncthreads();
          cur = nxt;
        } else {
          __syncthreads();
          store_lds(0, a_reg, b_reg);
          __syncthreads();
        }
      }
      compute_stage(cur);
    } else {
      // General tail / KN / unaligned path (BK = 64)
      constexpr int kChunkA = BM * (BK / 4);
      constexpr int kChunkB = BN * (BK / 4);
      constexpr int kShiftC = (BK == 128) ? 5 : 4;
      constexpr int kMaskC = (BK / 4) - 1;
      for (int t = t_begin; t < t_end; ++t) {
        const int k0 = t * BK;
        for (int idx = tid; idx < kChunkA; idx += 256) {
          const int r = idx >> kShiftC;
          const int c4 = idx & kMaskC;
          const int gm = m0 + r;
          const int gk = k0 + c4 * 4;
          f16x4 vals = {0, 0, 0, 0};
          if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (gk + j < K)
                vals[j] = static_cast<_Float16>(
                    __half2float(x[std::size_t(gm) * K + gk + j]));
            }
          }
          const int swz = (c4 & ~15) | ((c4 & 15) ^ (r & 15));
          *reinterpret_cast<f16x4 *>(&a_lds[0][r][swz * 4]) = vals;
        }
        for (int idx = tid; idx < kChunkB; idx += 256) {
          const int r = idx >> kShiftC;
          const int c4 = idx & kMaskC;
          const int gn = n0 + r;
          const int gk = k0 + c4 * 4;
          std::int8_t tmp[4] = {0, 0, 0, 0};
          if (gn < N) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (gk + j < K) {
                tmp[j] = q_i8[kn ? std::size_t(gk + j) * N + gn
                                 : std::size_t(gn) * K + gk + j];
              }
            }
          }
          std::uint32_t packed;
          __builtin_memcpy(&packed, tmp, 4);
          *reinterpret_cast<std::uint32_t *>(&b_lds[0][r][c4 * 4]) = packed;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
          const int c4 = ks * 4 + kgrp;
          f16x4 a_frag[TM];
          f16x4 b_frag[TN];
#pragma unroll
          for (int tm = 0; tm < TM; ++tm) {
            const int m_lds = wm * (TM * 16) + tm * 16 + row16;
            const int swz = (c4 & ~15) | ((c4 & 15) ^ (m_lds & 15));
            a_frag[tm] = *reinterpret_cast<const f16x4 *>(
                &a_lds[0][m_lds][swz * 4]);
          }
#pragma unroll
          for (int tn = 0; tn < TN; ++tn) {
            const int n_lds = wn * (TN * 16) + tn * 16 + row16;
            const std::uint32_t packed =
                *reinterpret_cast<const std::uint32_t *>(&b_lds[0][n_lds][c4 * 4]);
            b_frag[tn] = unpack_i8x4_f16x4(packed);
          }
#pragma unroll
          for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
#if RWKV_HIP_CDNA_MFMA
              acc[tm][tn] = __builtin_amdgcn_mfma_f32_16x16x16f16(
                  a_frag[tm], b_frag[tn], acc[tm][tn], 0, 0, 0);
#else
              (void)a_frag;
              (void)b_frag;
#endif
            }
          }
        }
        __syncthreads();
      }
    }
  }

  // Epilogue: apply per-channel scale once in FP32 and store coalesced along N.
#pragma unroll
  for (int tn = 0; tn < TN; ++tn) {
    const int gn = n0 + wn * (TN * 16) + tn * 16 + row16;
    if (gn >= N)
      continue;
    const float scale = __half2float(scales[gn]);
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
      const int gm_base = m0 + wm * (TM * 16) + tm * 16 + kgrp * 4;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int gm = gm_base + r;
        if (gm < M) {
          const float val = acc[tm][tn][r] * scale;
          const std::size_t out_idx = std::size_t(gm) * N + gn;
          if (splits == 1)
            y[out_idx] = __float2half_rn(val);
          else
            partial[std::size_t(blockIdx.z) * M * N + out_idx] = val;
        }
      }
    }
  }
}

#endif // !defined(RWKV_QUANT_SCALAR_ONLY)

__global__ void quant_gemm(int M, int K, int N, const half *x,
                           const unsigned char *q, const half *scales, half *y,
                           bool kn, float *partial, int splits) {
#if defined(__gfx1100__) && !defined(RWKV_QUANT_SCALAR_ONLY)
  using half16 = _Float16 __attribute__((ext_vector_type(16)));
  using float8 = float __attribute__((ext_vector_type(8)));
  __shared__ _Float16 a_tile[16][72], b_tile[64][72];
  const int lane = threadIdx.x % 32;
  const int m0 = blockIdx.y * 16,
            n0 = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
  const int tiles = (K + 63) / 64;
  const int begin = std::int64_t(tiles) * blockIdx.z / splits;
  const int end = std::int64_t(tiles) * (blockIdx.z + 1) / splits;
  float8 acc = {};
  for (int t = begin; t < end; ++t) {
    for (int i = threadIdx.x; i < 16 * 64; i += 128) {
      const int m = m0 + i / 64, k = t * 64 + i % 64;
      a_tile[i / 64][i % 64] =
          m < M && k < K ? _Float16(__half2float(x[std::size_t(m) * K + k]))
                         : _Float16(0);
    }
    for (int i = threadIdx.x; i < 64 * 64; i += 128) {
      const int n = blockIdx.x * 64 + i / 64, k = t * 64 + i % 64;
      b_tile[i / 64][i % 64] =
          n < N && k < K ? _Float16(weight_at(q, scales, n, k, K, N, kn))
                         : _Float16(0);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      half16 a, b;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        a[j] = a_tile[lane % 16][kk + j];
        b[j] = b_tile[(threadIdx.x / 32) * 16 + lane % 16][kk + j];
      }
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int m = m0 + 2 * j + lane / 16, n = n0 + lane % 16;
    if (m < M && n < N) {
      const std::size_t i = std::size_t(m) * N + n;
      if (splits == 1)
        y[i] = __float2half_rn(acc[j]);
      else
        partial[std::size_t(blockIdx.z) * M * N + i] = acc[j];
    }
  }
#else
  __shared__ float a[16][16], b[16][16];
  const int row = threadIdx.x / 16, col = threadIdx.x % 16;
  const int tiles = (K + 15) / 16;
  const int begin = std::int64_t(tiles) * blockIdx.z / splits;
  const int end = std::int64_t(tiles) * (blockIdx.z + 1) / splits;
  for (int nt = 0; nt < 4; ++nt) {
    const int m = blockIdx.y * 16 + row, n = blockIdx.x * 64 + nt * 16 + col;
    float sum[2] = {};
    for (int t = begin; t < end; ++t) {
      for (int r = 0; r < 2; ++r) {
        const int rr = row + r * 8, mm = m + r * 8;
        const int ka = t * 16 + col, kb = t * 16 + rr;
        a[rr][col] =
            mm < M && ka < K ? __half2float(x[std::size_t(mm) * K + ka]) : 0;
        b[rr][col] =
            n < N && kb < K ? weight_at(q, scales, n, kb, K, N, kn) : 0;
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 16; ++k)
        for (int r = 0; r < 2; ++r)
          sum[r] = fmaf(a[row + r * 8][k], b[k][col], sum[r]);
      __syncthreads();
    }
    for (int r = 0; r < 2; ++r)
      if (m + r * 8 < M && n < N) {
        const std::size_t i = std::size_t(m + r * 8) * N + n;
        if (splits == 1)
          y[i] = __float2half_rn(sum[r]);
        else
          partial[std::size_t(blockIdx.z) * M * N + i] = sum[r];
      }
  }
#endif
}

__global__ void reduce(half *y, const float *partial, std::size_t count,
                       int splits) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float sum = 0;
  for (int s = 0; s < splits; ++s)
    sum += partial[std::size_t(s) * count + i];
  y[i] = __float2half_rn(sum);
}

void linear(hipStream_t stream, int M, int K, int N, const half *x,
            const unsigned char *q, const half *s, half *y, bool kn,
            void *workspace, std::size_t bytes, int force_split) {
  if (M <= 0 || K <= 0 || N <= 0)
    return;
  if (!x || !q || !s || !y || force_split < 0)
    throw std::invalid_argument("invalid quantized linear arguments");
  if (ceil_div(M, 4) > 65535 || (std::size_t(M) * N + 255) / 256 > 2147483647)
    throw std::invalid_argument("quantized linear grid too large");

  const bool gfx90a =
#if !defined(RWKV_QUANT_SCALAR_ONLY)
      is_gfx90a_device();
#else
      false;
#endif

  const bool fast_nk_16 =
      gfx90a && !kn && (K % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(q) % 16 == 0);
  const bool fast_nk_128 = fast_nk_16 && (K % 128 == 0);
  const int gemv_override = w8a16_gemv_max_m_override();
  // On MI250 (gfx90a), wave64 GEMV<2> beats 16x64 MFMA at M=2 when N>=16384
  // (large N already saturates all CUs without Split-K, avoiding 12.5% M-tile fill).
  const bool use_wave64_gemv =
      fast_nk_16 &&
      (gemv_override > 0 ? (M <= gemv_override)
                         : (M == 1 || (M == 2 && N >= 16384)));
  const bool use_mfma_gfx90a = gfx90a && !use_wave64_gemv && (M >= 2);

  int bm = 16, bn = 64, bk = 64;
  if (use_mfma_gfx90a) {
    if (M <= 16) {
      bm = 16;
      bn = 64;
      bk = fast_nk_128 ? 128 : 64;
    } else if (M <= 32) {
      bm = 32;
      bn = 64;
      bk = fast_nk_128 ? 128 : 64;
    } else if (M <= 64) {
      if (N <= 4096) {
        // 32x128x128: 24.9KB LDS (2 blk/CU), 64 blocks x splits=3 = 192 blocks, full 128B cacheline
        bm = 32;
        bn = 128;
        bk = fast_nk_128 ? 128 : 64;
      } else {
        // Large N (16k, 64k): single pass over huge weight matrix W
        bm = 64;
        bn = 128;
        bk = 64;
      }
    } else {
      bm = 128;
      bn = 128;
      bk = 64;
    }
  }

  const int tile_k = use_mfma_gfx90a ? bk : (M <= 4 ? 128 : 64);
  const int tiles = ceil_div(K, tile_k);
  const int effective_force_split =
      force_split ? force_split : w8a16_env_force_splits();
  int splits = effective_force_split ? effective_force_split : 1;
  if (!effective_force_split && (use_mfma_gfx90a || (!gfx90a && M > 4))) {
    const std::size_t blocks = std::size_t(ceil_div(N, bn)) * ceil_div(M, bm);
    if (use_mfma_gfx90a) {
      // Query actual CU count per GCD (MI250: 104, MI250X: 110) and pick
      // split-K near 1x or 2x CU count instead of power-of-2 over-subscription.
      const std::size_t cus = static_cast<std::size_t>(device_cu_count());
      if (blocks < cus && tiles >= 12) {
        int best_s = 1;
        const std::size_t target = (M <= 64) ? (2 * cus) : cus;
        best_s = static_cast<int>(ceil_div(static_cast<int>(target), static_cast<int>(blocks)));
        if (M > 64 && blocks * 3 <= cus && blocks * 3 * 10 >= cus * 8)
          best_s = 3;
        else if (M <= 64 && blocks * 3 <= 2 * cus && blocks * 3 * 10 >= 2 * cus * 8)
          best_s = 3;
        best_s = std::min(best_s, std::min(8, tiles / 4));
        splits = std::max(1, best_s);
      }
      while (splits > 1 && (!workspace || bytes < rwkv7_quantized_workspace_bytes(
                                                      M, N, splits)))
        --splits;
    } else {
      while (splits < 16 && blocks * splits < 512 && tiles / (splits * 2) >= 4)
        splits *= 2;
      while (splits > 1 && (!workspace || bytes < rwkv7_quantized_workspace_bytes(
                                                      M, N, splits)))
        splits /= 2;
    }
  }
  if (!force_split && effective_force_split > 0 && splits > tiles)
    splits = std::max(1, tiles);
  if (splits > tiles || splits > 65535)
    throw std::invalid_argument(
        "quantized split exceeds K tiles or grid limit");
  const std::size_t needed = rwkv7_quantized_workspace_bytes(M, N, splits);
  if (splits > 1 &&
      (!workspace ||
       reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) ||
       bytes < needed))
    throw std::invalid_argument(
        "split-K requires a sufficiently large float-aligned workspace");

  auto *p = static_cast<float *>(workspace);
  const char *profile_variant = "scalar_fallback";
#if !defined(RWKV_QUANT_SCALAR_ONLY)
  if (use_wave64_gemv) {
    if (M == 1) {
      profile_variant = "gemv_w64_r1";
      quant_gemv_wave64_gfx90a<1>
          <<<dim3(ceil_div(N, 4), 1, splits), 256, 0, stream>>>(
              M, K, N, x, q, s, y, p, splits);
    } else if (M == 2) {
      profile_variant = "gemv_w64_r2";
      quant_gemv_wave64_gfx90a<2>
          <<<dim3(ceil_div(N, 4), 1, splits), 256, 0, stream>>>(
              M, K, N, x, q, s, y, p, splits);
    } else {
      profile_variant = "gemv_w64_r4";
      quant_gemv_wave64_gfx90a<4>
          <<<dim3(ceil_div(N, 4), ceil_div(M, 4), splits), 256, 0, stream>>>(
              M, K, N, x, q, s, y, p, splits);
    }
  } else if (use_mfma_gfx90a) {
    const dim3 grid(ceil_div(N, bn), ceil_div(M, bm), splits);
    const bool fast_nk_64 = fast_nk_16 && (K % 64 == 0);
    if (fast_nk_128 && bk == 128) {
      if (bm == 16 && bn == 64) {
        profile_variant = "mfma_fast_16x64x128_db";
        quant_gemm_mfma_gfx90a<16, 64, 128, 1, 4, true, true, true>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else if (bm == 32 && bn == 64) {
        profile_variant = "mfma_fast_32x64x128";
        quant_gemm_mfma_gfx90a<32, 64, 128, 2, 2, true, false, true>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else {
        profile_variant = "mfma_fast_32x128x128";
        quant_gemm_mfma_gfx90a<32, 128, 128, 2, 2, true, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      }
    } else if (fast_nk_64 && bm == 64 && bn == 128) {
      profile_variant = "mfma_fast_64x128x64";
      quant_gemm_mfma_gfx90a<64, 128, 64, 2, 2, true, false, true>
          <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
    } else if (fast_nk_64 && bm == 128 && bn == 128) {
      profile_variant = "mfma_fast_128x128x64";
      quant_gemm_mfma_gfx90a<128, 128, 64, 2, 2, true, false, false>
          <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
    } else {
      if (bm == 16 && bn == 64) {
        profile_variant = "mfma_gen_16x64x64";
        quant_gemm_mfma_gfx90a<16, 64, 64, 1, 4, false, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else if (bm == 32 && bn == 64) {
        profile_variant = "mfma_gen_32x64x64";
        quant_gemm_mfma_gfx90a<32, 64, 64, 2, 2, false, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else if (bm == 32 && bn == 128) {
        profile_variant = "mfma_gen_32x128x64";
        quant_gemm_mfma_gfx90a<32, 128, 64, 2, 2, false, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else if (bm == 64 && bn == 128) {
        profile_variant = "mfma_gen_64x128x64";
        quant_gemm_mfma_gfx90a<64, 128, 64, 2, 2, false, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      } else {
        profile_variant = "mfma_gen_128x128x64";
        quant_gemm_mfma_gfx90a<128, 128, 64, 2, 2, false, false, false>
            <<<grid, 256, 0, stream>>>(M, K, N, x, q, s, y, kn, p, splits);
      }
    }
  } else
#endif
  if (M == 1) {
    profile_variant = "scalar_gemv_r1";
    quant_gemv<1><<<dim3(ceil_div(N, 4), 1, splits), 128, 0, stream>>>(
        M, K, N, x, q, s, y, kn, p, splits);
  } else if (M <= 4) {
    profile_variant = "scalar_gemv_r4";
    quant_gemv<4>
        <<<dim3(ceil_div(N, 4), ceil_div(M, 4), splits), 128, 0, stream>>>(
            M, K, N, x, q, s, y, kn, p, splits);
  } else {
    profile_variant = "scalar_gemm";
    quant_gemm<<<dim3(ceil_div(N, 64), ceil_div(M, 16), splits), 128, 0,
                 stream>>>(M, K, N, x, q, s, y, kn, p, splits);
  }
  if (quant_profile_summary_enabled())
    record_quant_profile(profile_variant, M, K, N, splits);
  if (splits > 1) {
    const std::size_t count = std::size_t(M) * N;
    reduce<<<(count + 255) / 256, 256, 0, stream>>>(y, p, count, splits);
  }
}

} // namespace

void rwkv7_w8a16_linear_launch(hipStream_t stream, int M, int K, int N,
                               const half *x, const std::int8_t *q,
                               const half *s, W8BLayout layout, half *y,
                               void *workspace, std::size_t bytes, int splits) {
  if (M <= 0 || K <= 0 || N <= 0)
    return;
  if (layout != W8BLayout::NK && layout != W8BLayout::KN)
    throw std::invalid_argument(
        "HIP W8 supports raw NK/KN; CUDA PackedNK is not a HIP layout");
  linear(stream, M, K, N, x, reinterpret_cast<const unsigned char *>(q), s, y,
         layout == W8BLayout::KN, workspace, bytes, splits);
}

__global__ __launch_bounds__(256) void dequant_i8_nk_to_f16_kernel(
    int K, int N, const std::int8_t *__restrict__ q,
    const half *__restrict__ scales, half *__restrict__ out_f16) {
  const std::size_t vec_k = static_cast<std::size_t>(K) >> 4; // 16 elems per thread
  const std::size_t total_vecs = static_cast<std::size_t>(N) * vec_k;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs)
    return;
  const int n = static_cast<int>(idx / vec_k);
  const std::size_t k = (idx - static_cast<std::size_t>(n) * vec_k) << 4;
  const std::size_t off = static_cast<std::size_t>(n) * K + k;
  const float scale = __half2float(scales[n]);
#if RWKV_HIP_CDNA_MFMA && !defined(RWKV_QUANT_SCALAR_ONLY)
  const uint4 qv = load_nt_u4(q + off);
  const f16x4 w0 = unpack_i8x4_f16x4(qv.x);
  const f16x4 w1 = unpack_i8x4_f16x4(qv.y);
  const f16x4 w2 = unpack_i8x4_f16x4(qv.z);
  const f16x4 w3 = unpack_i8x4_f16x4(qv.w);
  auto scale4 = [&](f16x4 w) -> uint2 {
    _Float16 r[4];
    r[0] = static_cast<_Float16>(static_cast<float>(w[0]) * scale);
    r[1] = static_cast<_Float16>(static_cast<float>(w[1]) * scale);
    r[2] = static_cast<_Float16>(static_cast<float>(w[2]) * scale);
    r[3] = static_cast<_Float16>(static_cast<float>(w[3]) * scale);
    uint2 out;
    __builtin_memcpy(&out, r, 8);
    return out;
  };
  const uint2 o0 = scale4(w0);
  const uint2 o1 = scale4(w1);
  const uint2 o2 = scale4(w2);
  const uint2 o3 = scale4(w3);
  *reinterpret_cast<uint4 *>(out_f16 + off) = make_uint4(o0.x, o0.y, o1.x, o1.y);
  *reinterpret_cast<uint4 *>(out_f16 + off + 8) = make_uint4(o2.x, o2.y, o3.x, o3.y);
#else
  for (int j = 0; j < 16; ++j)
    out_f16[off + j] = __float2half_rn(static_cast<float>(q[off + j]) * scale);
#endif
}

void rwkv7_w8a16_dequant_nk_launch(hipStream_t stream, int K, int N,
                                   const std::int8_t *q, const half *s,
                                   half *out_f16) {
  if (K <= 0 || N <= 0)
    return;
  if ((K & 15) != 0)
    throw std::invalid_argument("dequant_nk requires K divisible by 16");
  const std::size_t total_vecs = static_cast<std::size_t>(N) * (K >> 4);
  const int blocks = static_cast<int>((total_vecs + 255) / 256);
  dequant_i8_nk_to_f16_kernel<<<blocks, 256, 0, stream>>>(K, N, q, s, out_f16);
}

__global__ __launch_bounds__(256) void unpack_i8_nk_to_f16_kernel(
    int K, int N, const std::int8_t *__restrict__ q, half *__restrict__ out_f16) {
  const std::size_t vec_k = static_cast<std::size_t>(K) >> 4; // 16 elems per thread
  const std::size_t total_vecs = static_cast<std::size_t>(N) * vec_k;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs)
    return;
  const std::size_t off = idx << 4;
#if RWKV_HIP_CDNA_MFMA && !defined(RWKV_QUANT_SCALAR_ONLY)
  const uint4 qv = load_nt_u4(q + off);
  const f16x4 w0 = unpack_i8x4_f16x4(qv.x);
  const f16x4 w1 = unpack_i8x4_f16x4(qv.y);
  const f16x4 w2 = unpack_i8x4_f16x4(qv.z);
  const f16x4 w3 = unpack_i8x4_f16x4(qv.w);
  uint4 o0, o1;
  __builtin_memcpy(&o0.x, &w0, 8);
  __builtin_memcpy(&o0.z, &w1, 8);
  __builtin_memcpy(&o1.x, &w2, 8);
  __builtin_memcpy(&o1.z, &w3, 8);
  *reinterpret_cast<uint4 *>(out_f16 + off) = o0;
  *reinterpret_cast<uint4 *>(out_f16 + off + 8) = o1;
#else
  for (int j = 0; j < 16; ++j)
    out_f16[off + j] = __float2half_rn(static_cast<float>(q[off + j]));
#endif
}

void rwkv7_w8a16_unpack_nk_launch(hipStream_t stream, int K, int N,
                                  const std::int8_t *q, half *out_f16) {
  if (K <= 0 || N <= 0)
    return;
  if ((K & 15) != 0)
    throw std::invalid_argument("unpack_nk requires K divisible by 16");
  const std::size_t total_vecs = static_cast<std::size_t>(N) * (K >> 4);
  const int blocks = static_cast<int>((total_vecs + 255) / 256);
  unpack_i8_nk_to_f16_kernel<<<blocks, 256, 0, stream>>>(K, N, q, out_f16);
}

__global__ __launch_bounds__(256) void scale_f32_to_f16_vec4_kernel(
    int M, int N4, const float4 *__restrict__ in_f32,
    const half2 *__restrict__ scales2, uint2 *__restrict__ out_f16) {
  const std::size_t total = static_cast<std::size_t>(M) * N4;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int n4 = static_cast<int>(idx % static_cast<std::size_t>(N4));
  const float4 v = in_f32[idx];
  const float2 s0 = __half22float2(scales2[n4 * 2]);
  const float2 s1 = __half22float2(scales2[n4 * 2 + 1]);
  const half2 o0 = __floats2half2_rn(v.x * s0.x, v.y * s0.y);
  const half2 o1 = __floats2half2_rn(v.z * s1.x, v.w * s1.y);
  uint2 packed;
  __builtin_memcpy(&packed.x, &o0, 4);
  __builtin_memcpy(&packed.y, &o1, 4);
  out_f16[idx] = packed;
}

__global__ __launch_bounds__(256) void scale_f32_to_f16_scalar_kernel(
    int M, int N, const float *__restrict__ in_f32,
    const half *__restrict__ scales, half *__restrict__ out_f16) {
  const std::size_t total = static_cast<std::size_t>(M) * N;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int n = static_cast<int>(idx % static_cast<std::size_t>(N));
  out_f16[idx] = __float2half_rn(in_f32[idx] * __half2float(scales[n]));
}

void rwkv7_w8a16_scale_f32_to_f16_launch(hipStream_t stream, int M, int N,
                                         const float *in_f32,
                                         const half *scales, half *out_f16) {
  if (M <= 0 || N <= 0)
    return;
  if (!in_f32 || !scales || !out_f16)
    throw std::invalid_argument("invalid scale_f32_to_f16 arguments");
  const bool vec4_ok =
      ((N & 3) == 0) &&
      (reinterpret_cast<std::uintptr_t>(in_f32) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(scales) % 4 == 0) &&
      (reinterpret_cast<std::uintptr_t>(out_f16) % 8 == 0);
  if (vec4_ok) {
    const int N4 = N >> 2;
    const std::size_t total = static_cast<std::size_t>(M) * N4;
    const int blocks = static_cast<int>((total + 255) / 256);
    scale_f32_to_f16_vec4_kernel<<<blocks, 256, 0, stream>>>(
        M, N4, reinterpret_cast<const float4 *>(in_f32),
        reinterpret_cast<const half2 *>(scales),
        reinterpret_cast<uint2 *>(out_f16));
  } else {
    const std::size_t total = static_cast<std::size_t>(M) * N;
    const int blocks = static_cast<int>((total + 255) / 256);
    scale_f32_to_f16_scalar_kernel<<<blocks, 256, 0, stream>>>(
        M, N, in_f32, scales, out_f16);
  }
}
