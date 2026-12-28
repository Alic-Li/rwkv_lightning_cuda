#include "packed_projection.vk.hpp"

#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <stdexcept>

namespace rwkv7_server::modeling {
namespace {

const std::uint32_t kPack[] = {
#include "pack_gemv_f16.spv.inc"
};
const std::uint32_t kGemv[] = {
#include "gemv_f16_nk_packed.spv.inc"
};

const std::uint32_t kPackGemm[] = {
#include "pack_gemm_f16.spv.inc"
};
const std::uint32_t kGemm[] = {
#include "gemm_f16_nk_packed.spv.inc"
};

struct PackPC {
  std::uint64_t source, packed, flags;
};

struct ProjectionPC {
  std::uint64_t x[3], weight[3], packed[3], y[3];
  std::uint32_t columns, pad;
};
static_assert(sizeof(PackPC) == 24 && sizeof(ProjectionPC) == 104);

void launch(cudaStream_t stream, int rows, const PackedProjection* weights, unsigned groups, const half* const* x,
            void* const* y, PackedOutput output, bool defer_barrier) {
  const bool gemm = weights[0].layout == PackedLayout::Fragment;
  if (rows < 1 || rows > 16 || gemm != (rows >= 8))
    throw std::invalid_argument("packed projection batch/layout mismatch");
  if (!gemm && output == PackedOutput::Partial4)
    throw std::invalid_argument("packed projection partials require fragment layout");
  ProjectionPC pc{};
  pc.columns = weights[0].columns;
  for (unsigned i = 0; i < groups; ++i) {
    pc.x[i] = rwkv::vk::bda(x[i]);
    pc.weight[i] = rwkv::vk::bda(weights[i].source);
    pc.packed[i] = rwkv::vk::bda(weights[i].data.p);
    pc.y[i] = rwkv::vk::bda(y[i]);
  }
  const std::uint32_t spec_data[] = {static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(output)};
  constexpr VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
  const VkSpecializationInfo spec{2, entries, sizeof(spec_data), spec_data};
  const auto submit = defer_barrier ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
  if (gemm) {
    const auto pipe = rwkv::vk::get_pipeline(groups == 3 ? "gemm_f16_packed_rkv" : "gemm_f16_packed", kGemm,
                                             std::size(kGemm), sizeof(pc),
                                             /*require_subgroup_32=*/true, &spec);
    submit(stream, pipe, &pc, sizeof(pc), pc.columns / 16u, output == PackedOutput::Partial4 ? 4 : 1, groups);
    return;
  }
  const auto pipe = rwkv::vk::get_pipeline(groups == 3 ? "gemv_f16_packed_rkv" : "gemv_f16_packed", kGemv,
                                           std::size(kGemv), sizeof(pc),
                                           /*require_subgroup_32=*/true, &spec);
  submit(stream, pipe, &pc, sizeof(pc), std::min(pc.columns, 32768u), pc.columns == 65536 ? 2 : 1, groups);
}
}  // namespace

bool packed_projection_supported(PackedLayout layout) {
  const auto& caps = rwkv::vk::caps();
  if (layout == PackedLayout::Fragment && (!caps.coop_f16 || caps.cm2_max_wg_size < 256)) return false;
  return caps.coop_mat2 && caps.subgroup_size == 32 && caps.subgroup_size_control && caps.subgroup_arithmetic &&
         caps.max_wg_size_x >= 128 && caps.max_wg_count[0] >= 32768;
}

void pack_projection_f16(PackedProjection& dst, const half* source, int columns, PackedLayout layout) {
  if (columns != 4096 && columns != 16384 && columns != 65536)
    throw std::invalid_argument("unsupported packed projection width");
  dst.data.resize(PackedProjection::words(columns, layout), "alloc packed projection cache");
  dst.layout = layout;
  dst.columns = columns;
  dst.source = source;
  const auto packed = rwkv::vk::bda(dst.data.p);
  const auto flags = packed + columns * PackedProjection::kPayloadWords * sizeof(std::uint32_t);
  const PackPC pc{rwkv::vk::bda(source), packed, flags};
  if (layout == PackedLayout::Fragment) {
    const auto pipe = rwkv::vk::get_pipeline("pack_gemm_f16", kPackGemm, std::size(kPackGemm), sizeof(pc),
                                             /*require_subgroup_32=*/true);
    rwkv::vk::dispatch(nullptr, pipe, &pc, sizeof(pc), columns / 16, 1, 1);
    return;
  }
  const auto pipe = rwkv::vk::get_pipeline("pack_gemv_f16", kPack, std::size(kPack), sizeof(pc));
  rwkv::vk::dispatch(nullptr, pipe, &pc, sizeof(pc), std::min(columns, 32768), columns == 65536 ? 2 : 1, 1);
}

void packed_projection_launch(cudaStream_t stream, int rows, const half* x, const PackedProjection& weight, void* y,
                              PackedOutput output) {
  launch(stream, rows, &weight, 1, &x, &y, output, false);
}

void packed_rkv_launch(cudaStream_t stream, int rows, const half* xr, const half* xk, const half* xv,
                       const std::array<PackedProjection, 3>& weights, half* r, half* k, half* v, bool defer_barrier) {
  const half* inputs[] = {xr, xk, xv};
  void* outputs[] = {r, k, v};
  launch(stream, rows, weights.data(), 3, inputs, outputs, PackedOutput::Half, defer_barrier);
}
}  // namespace rwkv7_server::modeling
