#include "i8_pack.cuh"
#include "mixing_kernel_utils.hpp"
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace rwkv7_mixing;

__global__ void i8_pack_kernel(
    const std::int8_t* __restrict__ src_nk,
    std::uint32_t* __restrict__ dst_words,
    int N,
    int K,
    int64_t words) {
  const int64_t word_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (word_index >= words) return;
  const int64_t words_per_nt = static_cast<int64_t>(K / 16) * 8 * 32;
  const int nt = word_index / words_per_nt;
  int64_t rem = word_index - static_cast<int64_t>(nt) * words_per_nt;
  const int kt = rem / (8 * 32);
  rem -= kt * 8 * 32;
  const int ns = rem / 32;
  const int lane = rem - ns * 32;
  const int g = lane / 4;
  const int r = lane & 3;
  const int n = nt * 64 + ns * 8 + g;
  const int k0 = kt * 16 + 2 * r;
  const std::int8_t* row = src_nk + static_cast<std::int64_t>(n) * K;
  const auto encode = [](std::int8_t value) -> std::uint32_t {
    return static_cast<std::uint32_t>(static_cast<unsigned int>(static_cast<int>(value) + 128) & 0xffu);
  };
  dst_words[word_index] = encode(row[k0]) | (encode(row[k0 + 1]) << 8) |
                          (encode(row[k0 + 8]) << 16) | (encode(row[k0 + 9]) << 24);
}

}  // namespace

void rwkv7_v4_i8_pack_launch(
    cudaStream_t stream, const std::int8_t* src_nk, std::int8_t* dst_packed, int N, int K) {
  if (N <= 0 || K <= 0) return;
  if ((N % 64) != 0 || (K % 16) != 0) {
    std::fprintf(stderr, "i8 pack requires N %% 64 == 0 and K %% 16 == 0 (N=%d K=%d)\n", N, K);
    std::exit(1);
  }
  const int64_t words = static_cast<int64_t>(N) * K / 4;
  constexpr int threads = 256;
  i8_pack_kernel<<<static_cast<int>(ceil_div(words, threads)), threads, 0, stream>>>(
      src_nk, reinterpret_cast<std::uint32_t*>(dst_packed), N, K, words);
}
