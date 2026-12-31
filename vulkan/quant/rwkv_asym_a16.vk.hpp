#pragma once

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

namespace rwkv::vk {

// SB6 NK weights use 16 (W4) or 24 (W6) bytes per group of 32 columns.
// Each group has a half2(scale, offset) expanded when the archive is loaded.
std::size_t rwkv7_asym_workspace_bytes(int M, int N, int splits);

// Gather prevalidated vocabulary IDs into FP16 [rows, K]. K must be divisible by 32.
void rwkv7_asym_gather_rows_launch(
    cudaStream_t stream, int rows, int K,
    const std::int32_t* ids, const std::uint8_t* q, const half2* sm,
    half* out, int bits);

// One split needs no workspace. Multiple splits require separate FP32 partials per stream.
void rwkv7_asym_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::uint8_t* q, const half2* sm,
    half* y, int bits,
    void* workspace = nullptr, std::size_t workspace_bytes = 0,
    int force_split_k = 0, bool relu_sq = false);

struct AsymProjection {
  const half* x;
  const std::uint8_t* q;
  const half2* sm;
  half* y;
};

void rwkv7_asym_rkv_launch(
    cudaStream_t stream, int M, int K, int N, const AsymProjection (&rkv)[3],
    int bits, void* workspace, std::size_t workspace_bytes, bool defer_barrier);

}  // namespace rwkv::vk
