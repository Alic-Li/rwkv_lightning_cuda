#pragma once

#include "projection.vk.hpp"
#include "rwkv/runtime/cmix_policy.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class LinearGroup {
  AttC2C,
  FfnKey,
  Head,
};

struct FfnRoute {
  // The standalone sparse kernels take pre-activations. The compact
  // projection consumes already squared activations like the dense GEMM.
  bool sparse_preact;
  FfnDecode projection;
};

inline int cmix_max_rows_override() {
  static const int max_rows_override = []() {
    const char* env = std::getenv("RWKV_VULKAN_CMIX_MAX_ROWS");
    return (env && env[0] != '\0') ? std::atoi(env) : -1;
  }();
  return max_rows_override;
}

inline FfnRoute select_ffn_route(bool enabled, int rows, int channels, int ffn,
                                 const GpuTensor& value, int w8_limit,
                                 bool decode, bool finite_ffn_value,
                                 bool non_coop = false) {
  const bool supported = !value.is_quantized() ||
      (value.is_int8() && value.i8_transposed && ffn % 256 == 0);
  const int max_rows_override = cmix_max_rows_override();
  CmixMode mode = CmixMode::Dense;
  if (max_rows_override >= 0 && enabled && supported) {
    mode = rows <= max_rows_override
               ? (rows == 1 ? CmixMode::NoFcOne : CmixMode::NoFcRows2)
               : CmixMode::Dense;
  } else if (non_coop && enabled && supported && value.dtype == GpuTensor::DType::I8 &&
             rows > 0 && rows <= 64) {
    // Measured via interleaved A-B-B-A on non-coop Vulkan (Apple M5 / KosmicKrisp)
    // 1.5B W8A16: without cooperative matrix hardware, skipping ~85% zeros beats
    // dense tiled GEMM across B1..B64 (B1 +30.8%, B16 +13.7%, B32 +5.5%, B64 +8.6%),
    // while larger prefill chunks retain the dense key epilogue.
    mode = rows == 1 ? CmixMode::NoFcOne : CmixMode::NoFcRows2;
  } else {
    mode = select_layer_cmix(enabled && supported, rows, channels, ffn, value.dtype, w8_limit);
  }
  if (mode == CmixMode::Dense) return {false, decode ? FfnDecode::Dense : FfnDecode::None};
  if (decode && finite_ffn_value && !value.is_quantized()) return {false, FfnDecode::SkipZero};
  return {true, FfnDecode::None};
}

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
    half* y, SplitKResidual* deferred = nullptr, FfnDecode ffn = FfnDecode::None,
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
