#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "adapter_projection.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

void linear_weight_launch(hipStream_t stream, bool gfx90a, LinearGroup group,
                          int M, int K, int N, const half* x, const GpuTensor* w,
                          DeviceBuffer<unsigned char>& workspace, half* y,
                          const ProjectionAdapter* adapter = nullptr);

void linear_ffn_value_dense_launch(hipStream_t stream, bool gfx90a,
                                   int M, int K, int N, const half* x,
                                   const half* weight_kn,
                                   DeviceBuffer<unsigned char>& workspace,
                                   half* y);

void linear_rank_in_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y);

void linear_rank_out_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    half* y);

void linear_rank_out_act_launch(
    hipStream_t stream,
    bool gfx90a,
    int rows,
    int K,
    int N,
    const half* x,
    const half* weight,
    const half* weight_t,
    int act,
    half* act_scratch,
    half* y);

}  // namespace rwkv7_server::modeling
