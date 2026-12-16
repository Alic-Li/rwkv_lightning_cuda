#include "rwkv_asym_a16.hip.hpp"
#include "rwkv/runtime/quantized_workspace.hpp"
#include <stdexcept>
#include <type_traits>

namespace rwkv::hip {
namespace {
// One lane reads eight consecutive codes. W6 appends two 32-bit planes
// to the 16 low-nibble bytes, so each lane needs a byte from each plane.
template<int Bits>
__device__ __forceinline__ void unpack8(const std::uint8_t* q, const half2* sm,
                                        std::size_t group, int part, float (&w)[8]) {
  const auto* src = q + group * (4 * Bits);
  const unsigned low = reinterpret_cast<const unsigned*>(src)[part];
  const half2 params = sm[group];
  const float scale = __half2float(__low2half(params));
  const float offset = __half2float(__high2half(params));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned code = (low >> (4 * j)) & 15;
    if constexpr (Bits == 6) {
      code |= ((src[16 + part] >> j) & 1) << 4;
      code |= ((src[20 + part] >> j) & 1) << 5;
    }
    w[j] = fmaf(float(code), scale, offset);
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

// Explicit 32-lane reductions work on both wave32 and wave64. Reuse each
// decoded fragment across verification rows without expanding the full head.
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
  const int splits = force_split_k ? force_split_k : 1;
  if (splits > (K - 1) / 32 + 1 || splits > 65535)
    throw std::invalid_argument("invalid SB6 split count");
  if (splits > 1 && (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) ||
                     bytes < rwkv7_asym_workspace_bytes(M, N, splits)))
    throw std::invalid_argument("insufficient/misaligned SB6 workspace");
  auto* partial = static_cast<float*>(workspace);
  auto launch = [&](auto rows) {
    constexpr int R = decltype(rows)::value;
    const dim3 grid((N - 1) / 4 + 1, (M - 1) / R + 1, splits);
    if (grid.y > 65535) throw std::invalid_argument("SB6 linear grid too large");
    if (bits == 4)
      linear<4, R><<<grid, 128, 0, stream>>>(M, K, N, x, q, sm, y, partial, splits);
    else
      linear<6, R><<<grid, 128, 0, stream>>>(M, K, N, x, q, sm, y, partial, splits);
  };
  if (M == 1) launch(std::integral_constant<int, 1>{});
  else if (M == 2) launch(std::integral_constant<int, 2>{});
  else if (M <= 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 8>{});
  if (splits > 1) {
    const auto count = std::size_t(M) * N;
    reduce<<<(count + 255) / 256, 256, 0, stream>>>(partial, y, count, splits);
  }
}

}  // namespace rwkv::hip
