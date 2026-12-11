#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

void linear_orig_layout_launch(
    cudaStream_t stream,
    const PathConfig& path,
    LinearGroup group,
    int M,
    int K,
    int N,
    const half* x,
    const GpuTensor* weight_tensor,
    void* workspace,
    std::size_t workspace_bytes,
    half* y);

void linear_rank_in_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y);

void linear_rank_out_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y);

void linear_rank_out_act_launch(
    cudaStream_t stream,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    int act,
    half* act_scratch,
    half* y);

// Keep the large-rank cuBLAS crossover for 4096-channel models.
inline int lowrank_rows_limit(int channels) {
  return channels < 4096 ? 8 : 7;
}

}  // namespace rwkv7_server::modeling
