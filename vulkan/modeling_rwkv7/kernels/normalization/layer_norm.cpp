#include "layer_norm.vk.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {

static const std::uint32_t kLayerNormF16Spv[] = {
#include "layer_norm_f16.spv.inc"
};

static const std::uint32_t kAddLayerNormF16Spv[] = {
#include "add_layer_norm_f16.spv.inc"
};

static const std::uint32_t kAddLastLayerNormF16Spv[] = {
#include "add_last_layer_norm_f16.spv.inc"
};

static const std::uint32_t kAddLayerNormCmixMixF16Spv[] = {
#include "add_layer_norm_cmix_mix_f16.spv.inc"
};

static const std::uint32_t kAddLayerNormTmixMix6F16Spv[] = {
#include "add_layer_norm_tmix_mix6_f16.spv.inc"
};

constexpr std::uint32_t kMaxGrid = 65535u;

inline std::uint32_t grid_rows(int rows) {
  return std::min(static_cast<std::uint32_t>(rows), kMaxGrid);
}

// Keep the unfused norm pipelines free of partial reads and extra register pressure.
template <std::size_t N>
auto split4_pipeline(const char* name, const std::uint32_t (&spv)[N], std::uint32_t push_bytes) {
  const VkBool32 enabled = VK_TRUE;
  const VkSpecializationMapEntry entry{0, 0, sizeof(enabled)};
  const VkSpecializationInfo spec{1, &entry, sizeof(enabled), &enabled};
  return rwkv::vk::get_pipeline(name, spv, N, push_bytes, false, &spec);
}

struct TmixMix6Params {
  std::uint64_t x;
  std::uint64_t residual;
  std::uint64_t shift_state;
  std::uint64_t slot_indices;
  std::uint64_t weight;
  std::uint64_t bias;
  std::uint64_t x_r;
  std::uint64_t x_w;
  std::uint64_t x_k;
  std::uint64_t x_v;
  std::uint64_t x_a;
  std::uint64_t x_g;
  std::uint64_t x_out;
  std::uint64_t out_r;
  std::uint64_t out_w;
  std::uint64_t out_k;
  std::uint64_t out_v;
  std::uint64_t out_a;
  std::uint64_t out_g;
  std::uint32_t rows;
  std::uint32_t C;
  float eps;
  std::uint32_t pad;
};

}  // namespace

void rwkv7_v3a_layer_norm_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* weight, const half* bias, half* y, float eps) {
  if (rows <= 0 || C <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t y;
    std::uint32_t rows;
    std::uint32_t C;
    float eps;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C),
      eps,
      0u,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_layer_norm_f16", kLayerNormF16Spv, sizeof(kLayerNormF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(rows));
}

void rwkv7_v3a_add_layer_norm_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* x_out, half* y, float eps, std::uint64_t split4) {
  if (rows <= 0 || C <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t residual;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t x_out;
    std::uint64_t y;
    std::uint32_t rows;
    std::uint32_t C;
    float eps;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(x),
      split4 ? split4 : rwkv::vk::bda(residual),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(x_out),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C),
      eps,
      0u,
  };
  if (split4) {
    static const auto fused = split4_pipeline(
        "rwkv7_add_layer_norm_f16_split4", kAddLayerNormF16Spv, sizeof(pc));
    rwkv::vk::dispatch(stream, fused, &pc, sizeof(pc), grid_rows(rows));
    return;
  }
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_layer_norm_f16", kAddLayerNormF16Spv, sizeof(kAddLayerNormF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(rows));
}

void rwkv7_v3a_add_last_layer_norm_f16_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* y, float eps) {
  if (B <= 0 || T <= 0 || C <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t residual;
    std::uint64_t output_tok_indices;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t y;
    std::uint32_t B;
    std::uint32_t T;
    std::uint32_t C;
    float eps;
  } pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(residual),
      0ul,
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(B),
      static_cast<std::uint32_t>(T),
      static_cast<std::uint32_t>(C),
      eps,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_last_layer_norm_f16",
      kAddLastLayerNormF16Spv,
      sizeof(kAddLastLayerNormF16Spv) / 4,
      sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(B));
}

void rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
    cudaStream_t stream, int num_outputs, int C,
    const half* x, const half* residual, const std::int32_t* output_tok_indices,
    const half* weight, const half* bias, half* y, float eps) {
  if (num_outputs <= 0 || C <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t residual;
    std::uint64_t output_tok_indices;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t y;
    std::uint32_t B;
    std::uint32_t T;
    std::uint32_t C;
    float eps;
  } pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(residual),
      rwkv::vk::bda(output_tok_indices),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(num_outputs),
      1u,
      static_cast<std::uint32_t>(C),
      eps,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_last_layer_norm_f16",
      kAddLastLayerNormF16Spv,
      sizeof(kAddLastLayerNormF16Spv) / 4,
      sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(num_outputs));
}

void rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const std::int32_t* slot_indices,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps, std::uint64_t split4) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  struct Push {
    std::uint64_t x;
    std::uint64_t residual;
    std::uint64_t shift_state;
    std::uint64_t slot_indices;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t x_k;
    std::uint64_t x_out;
    std::uint64_t mixed;
    std::uint32_t rows;
    std::uint32_t C;
    float eps;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(x),
      split4 ? split4 : rwkv::vk::bda(residual),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(slot_indices),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(x_out),
      rwkv::vk::bda(mixed),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C),
      eps,
      0u,
  };
  static_assert(sizeof(pc) <= 128, "push constants must fit in 128 bytes");
  if (split4) {
    static const auto fused = split4_pipeline(
        "rwkv7_add_layer_norm_cmix_mix_f16_split4", kAddLayerNormCmixMixF16Spv, sizeof(pc));
    rwkv::vk::dispatch(stream, fused, &pc, sizeof(pc), grid_rows(rows));
    return;
  }
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_layer_norm_cmix_mix_f16",
      kAddLayerNormCmixMixF16Spv,
      sizeof(kAddLayerNormCmixMixF16Spv) / 4,
      sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(rows));
}

void rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps, std::uint64_t split4) {
  rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
      stream, rows, C, x, residual, shift_state, nullptr, weight, bias, x_k, x_out, mixed, eps, split4);
}

void rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const std::int32_t* slot_indices,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps, std::uint64_t split4) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const TmixMix6Params params{
      rwkv::vk::bda(x),
      split4 ? split4 : rwkv::vk::bda(residual),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(slot_indices),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(x_r),
      rwkv::vk::bda(x_w),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(x_v),
      rwkv::vk::bda(x_a),
      rwkv::vk::bda(x_g),
      rwkv::vk::bda(x_out),
      rwkv::vk::bda(out_r),
      rwkv::vk::bda(out_w),
      rwkv::vk::bda(out_k),
      rwkv::vk::bda(out_v),
      rwkv::vk::bda(out_a),
      rwkv::vk::bda(out_g),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C),
      eps,
      0u,
  };
  struct Push {
    std::uint64_t params_ptr;
  } pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  if (split4) {
    static const auto fused = split4_pipeline(
        "rwkv7_add_layer_norm_tmix_mix6_f16_split4", kAddLayerNormTmixMix6F16Spv, sizeof(pc));
    rwkv::vk::dispatch(stream, fused, &pc, sizeof(pc), grid_rows(rows));
    return;
  }
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_layer_norm_tmix_mix6_f16",
      kAddLayerNormTmixMix6F16Spv,
      sizeof(kAddLayerNormTmixMix6F16Spv) / 4,
      sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_rows(rows));
}

void rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps, std::uint64_t split4) {
  rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
      stream, rows, C, x, residual, shift_state, nullptr, weight, bias,
      x_r, x_w, x_k, x_v, x_a, x_g,
      x_out, out_r, out_w, out_k, out_v, out_a, out_g, eps, split4);
}
