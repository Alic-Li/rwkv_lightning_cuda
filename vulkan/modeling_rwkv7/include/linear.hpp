#pragma once

#include "projection.vk.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

// Consume any deferred residual before reusing workspace.
void linear_weight_launch(
    cudaStream_t stream, bool coop_f16, LinearGroup group,
    int M, int K, int N, const half* x, const GpuTensor* w,
    DeviceBuffer<unsigned char>& workspace, half* y,
    const ProjectionAdapter* adapter = nullptr, SplitKResidual* deferred = nullptr);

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
    half* r, half* k, half* v, RkvBarrier barrier = RkvBarrier::Full);

void linear_ffn_value_dense_launch(
    cudaStream_t stream, bool coop_f16,
    int M, int K, int N, const half* x,
    const half* weight_kn,
    DeviceBuffer<unsigned char>& workspace,
    half* y, SplitKResidual* deferred = nullptr, bool finite_weight = false,
    const half* weight_nk = nullptr);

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
