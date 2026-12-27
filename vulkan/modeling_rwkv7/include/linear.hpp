#pragma once

#include "adapter_projection.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

// With split4 supplied, a nonzero result is the BDA of four FP32 planes
// in workspace. Pass it to add + layer norm before reusing workspace.
// Otherwise the projection writes y as usual. Also applies to dense FFN value.
void linear_weight_launch(
    cudaStream_t stream, bool coop_f16, LinearGroup group,
    int M, int K, int N, const half* x, const GpuTensor* w,
    DeviceBuffer<unsigned char>& workspace, half* y,
    const ProjectionAdapter* adapter = nullptr, std::uint64_t* split4 = nullptr);

void linear_weight_relu_sq_launch(
    cudaStream_t stream, bool coop_f16, LinearGroup group,
    int M, int K, int N, const half* x, const GpuTensor* w,
    DeviceBuffer<unsigned char>& workspace, half* y,
    const ProjectionAdapter* adapter = nullptr);

void linear_rkv_weight_launch(
    cudaStream_t stream, bool coop_f16,
    int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const GpuTensor* wr, const GpuTensor* wk, const GpuTensor* wv,
    DeviceBuffer<unsigned char>& workspace,
    half* r, half* k, half* v, bool defer_rkv_barrier = false);

void linear_ffn_value_dense_launch(
    cudaStream_t stream, bool coop_f16,
    int M, int K, int N, const half* x,
    const half* weight_kn,
    DeviceBuffer<unsigned char>& workspace,
    half* y, std::uint64_t* split4 = nullptr);

void linear_rank_in_launch(
    cudaStream_t stream, bool coop_f16,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t, half* y);

void linear_rank_out_launch(
    cudaStream_t stream, bool coop_f16,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t, half* y);

void linear_rank_out_act_launch(
    cudaStream_t stream, bool coop_f16,
    int rows, int K, int N,
    const half* x, const half* weight, const half* weight_t,
    int act, half* act_scratch, half* y);

}  // namespace rwkv7_server::modeling
