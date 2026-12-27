#include "elementwise.vk.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {

static const std::uint32_t kElementwiseSpv[] = {
#include "rwkv7_elementwise.spv.inc"
};

static const std::uint32_t kF16ToF32Spv[] = {
#include "f16_to_f32.spv.inc"
};

static const std::uint32_t kF16ToF32IndexedSpv[] = {
#include "f16_to_f32_indexed.spv.inc"
};

constexpr std::uint32_t kMaxGrid = 65535u;

inline std::uint32_t grid_1d(std::uint64_t n, std::uint32_t block = 256u) {
  const std::uint64_t g = (n + block - 1u) / block;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>(g, 1u), kMaxGrid));
}

void launch_elementwise(
    cudaStream_t stream,
    const half* x,
    const half* vec,
    half* out,
    long long elems,
    int C,
    std::uint32_t op) {
  if (elems <= 0) return;
  const std::uint64_t x_addr = rwkv::vk::bda(x);
  const std::uint64_t vec_addr = rwkv::vk::bda(vec);
  const std::uint64_t out_addr = rwkv::vk::bda(out);
  const std::uint64_t align_mask = x_addr | out_addr | ((op == 3u) ? vec_addr : 0ul);

  const bool use_2d = (op == 3u) && (C > 0) && ((elems % C) == 0);
  const std::uint32_t rows_2d = use_2d ? static_cast<std::uint32_t>(elems / C) : 0u;

  std::uint32_t gx = 1u;
  std::uint32_t gy = 1u;
  if (use_2d) {
    const std::uint32_t c_units =
        (((C & 7) == 0) && ((align_mask & 15ul) == 0ul)) ? static_cast<std::uint32_t>(C >> 3)
        : ((((C & 3) == 0) && ((align_mask & 7ul) == 0ul)) ? static_cast<std::uint32_t>(C >> 2)
        : ((((C & 1) == 0) && ((align_mask & 3ul) == 0ul)) ? static_cast<std::uint32_t>(C >> 1)
                                                             : static_cast<std::uint32_t>(C)));
    gx = grid_1d(c_units);
    gy = std::min<std::uint32_t>(rows_2d, kMaxGrid);
  } else {
    const bool use_vec8 = ((elems & 7) == 0) && (op != 3u || (C & 7) == 0) &&
                          ((align_mask & 15ul) == 0ul);
    const bool use_vec4 = !use_vec8 && ((elems & 3) == 0) && (op != 3u || (C & 3) == 0) &&
                          ((align_mask & 7ul) == 0ul);
    const bool use_pairs = !use_vec8 && !use_vec4 && ((elems & 1) == 0) && (op != 3u || (C & 1) == 0);
    const std::uint64_t work = use_vec8
        ? (static_cast<std::uint64_t>(elems) >> 3)
        : (use_vec4 ? (static_cast<std::uint64_t>(elems) >> 2)
                    : (use_pairs ? (static_cast<std::uint64_t>(elems) >> 1)
                                 : static_cast<std::uint64_t>(elems)));
    gx = grid_1d(work);
  }

  struct Push {
    std::uint64_t x;
    std::uint64_t vec;
    std::uint64_t out_;
    std::uint64_t elems;
    std::uint32_t C;
    std::uint32_t op;
    std::uint32_t rows_2d;
    std::uint32_t _pad;
  } pc{
      x_addr,
      vec_addr,
      out_addr,
      static_cast<std::uint64_t>(elems),
      static_cast<std::uint32_t>(C),
      op,
      rows_2d,
      0u,
  };
  auto get_elem_pipe = [](std::uint32_t op_val) -> rwkv::vk::PipelineHandle {
    static constexpr VkSpecializationMapEntry kOpMap = {0u, 0u, sizeof(std::uint32_t)};
    auto make_spec = [](const char* name, std::uint32_t spec_op) {
      VkSpecializationInfo spec{};
      spec.mapEntryCount = 1u;
      spec.pMapEntries = &kOpMap;
      spec.dataSize = sizeof(std::uint32_t);
      spec.pData = &spec_op;
      return rwkv::vk::get_pipeline(
          name, kElementwiseSpv, sizeof(kElementwiseSpv) / 4, sizeof(Push), false, &spec);
    };
    if (op_val == 0u) {
      static const auto p = make_spec("rwkv7_elementwise_relu_sq", 0u);
      return p;
    }
    if (op_val == 3u) {
      static const auto p = make_spec("rwkv7_elementwise_add_vec", 3u);
      return p;
    }
    static const auto p = make_spec("rwkv7_elementwise", 255u);
    return p;
  };
  rwkv::vk::dispatch(stream, get_elem_pipe(op), &pc, sizeof(pc), gx, gy, 1u);
}

}  // namespace

void rwkv7_relu_square_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  launch_elementwise(stream, x, nullptr, out, elems, 1, 0u);
}

void rwkv7_act_tanh_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  launch_elementwise(stream, x, nullptr, out, elems, 1, 1u);
}

void rwkv7_act_sigmoid_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  launch_elementwise(stream, x, nullptr, out, elems, 1, 2u);
}

void rwkv7_add_vec_launch(
    cudaStream_t stream, int C, const half* x, const half* vec, half* out, long long elems) {
  if (elems <= 0) return;
  if (C <= 0) throw std::invalid_argument("add_vec requires positive channels");
  launch_elementwise(stream, x, vec, out, elems, C, 3u);
}

void rwkv7_v4_f16_to_f32_launch(
    cudaStream_t stream, const half* src_f16, float* dst_f32, long long elems) {
  if (elems <= 0) return;
  struct Push {
    std::uint64_t src;
    std::uint64_t dst;
    std::uint64_t elems;
  } pc{rwkv::vk::bda(src_f16), rwkv::vk::bda(dst_f32), static_cast<std::uint64_t>(elems)};
  const bool vec_ok = (pc.elems >= 4ul) && ((pc.src & 7ul) == 0ul) && ((pc.dst & 15ul) == 0ul);
  const std::uint64_t work = vec_ok ? (pc.elems >> 2) : pc.elems;
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_f16_to_f32", kF16ToF32Spv, sizeof(kF16ToF32Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(work));
}

void rwkv7_v4_f16_to_f32_indexed_launch(
    cudaStream_t stream, int num_outputs, int V,
    const half* src_f16, float* dst_f32_pool, const std::int32_t* output_slots) {
  if (num_outputs <= 0 || V <= 0) return;
  struct Push {
    std::uint64_t src;
    std::uint64_t dst_pool;
    std::uint64_t output_slots;
    std::uint32_t num_outputs;
    std::uint32_t V;
  } pc{
      rwkv::vk::bda(src_f16),
      rwkv::vk::bda(dst_f32_pool),
      rwkv::vk::bda(output_slots),
      static_cast<std::uint32_t>(num_outputs),
      static_cast<std::uint32_t>(V),
  };
  const bool vec_ok = ((pc.V & 3u) == 0u) && ((pc.src & 7ul) == 0ul) && ((pc.dst_pool & 15ul) == 0ul);
  const std::uint64_t work = vec_ok ? (pc.V >> 2) : pc.V;
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_f16_to_f32_indexed", kF16ToF32IndexedSpv, sizeof(kF16ToF32IndexedSpv) / 4, sizeof(pc));
  rwkv::vk::dispatch(
      stream,
      pipe,
      &pc,
      sizeof(pc),
      grid_1d(work),
      std::min(static_cast<std::uint32_t>(num_outputs), kMaxGrid));
}
