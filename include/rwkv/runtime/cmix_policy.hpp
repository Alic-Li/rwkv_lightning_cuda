#pragma once

#include <iterator>

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_fast_v4 {

constexpr int kDefaultQuantizedCmixSparseMaxRows = 32;

inline bool allow_sparse_2560() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_CMIX_SPARSE_2560");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

// CUDA's per-layer limits extend the base no-fc range. A tune cache
// can replace the measured W8 limits, and fp16_limit allows GPU-tuned
// FP16 thresholds while defaulting to 32 for Vulkan and untuned callers.
inline CmixMode select_layer_cmix(bool enabled, int rows, int channels, int ffn,
                                  GpuTensor::DType dtype, int w8_limit,
                                  int fp16_limit = 32) {
  if (!enabled || rows <= 0 || dtype == GpuTensor::DType::Asym) return CmixMode::Dense;
  if (rows == 1) return CmixMode::NoFcOne;
  int limit = default_cmix_nofc_max_rows(channels);
  if (dtype == GpuTensor::DType::I8 && channels >= (allow_sparse_2560() ? 2560 : 4096)) {
    limit = std::max(limit, w8_limit);
  } else if (dtype == GpuTensor::DType::F16 && channels % 2560 == 0 && ffn % 1024 == 0) {
    limit = std::max(limit, fp16_limit);
  }
  return rows <= limit ? CmixMode::NoFcRows2 : CmixMode::Dense;
}

inline std::vector<int> measured_cmix_sparse_rows_by_layer(const ModelDims& dims) {
  std::vector<int> rows(static_cast<std::size_t>(dims.layers), kDefaultQuantizedCmixSparseMaxRows);
  if (dims.layers == 32 && dims.channels == 4096 && dims.ffn == 16384) {
    static constexpr int measured[] = {
        64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 32, 16,
        16, 16, 16, 16, 16, 16, 16, 32, 16, 64, 64, 64, 64, 32, 32, 16};
    rows.assign(std::begin(measured), std::end(measured));
  } else if (dims.layers == 32 && dims.channels == 2560 && dims.ffn == 10240) {
    // Measured per-layer ReLU^2 nonzero ratios on 2.9B:
    // L0-5 (1.5-3.7%): <=64; L6-10 & L23-25 (4.3-10.5%): <=32;
    // L14-19 (22.7-28.3%): <=12; remaining middle/late layers (11-19%): <=16.
    static constexpr int measured[] = {
        64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32, 16,
        16, 16, 12, 12, 12, 12, 12, 12, 16, 16, 16, 32,
        32, 32, 16, 16, 16, 16, 16, 16};
    rows.assign(std::begin(measured), std::end(measured));
  }
  return rows;
}

}  // namespace rwkv7_fast_v4
