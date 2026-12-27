#include <cstdint>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"
#include "wkv.vk.hpp"

namespace {

constexpr int kHeadSize = 64;

static const std::uint32_t kWkvFp32V2Spv[] = {
#include "rwkv7_wkv_fp32_v2.spv.inc"
};

struct WkvFp32Push {
  std::uint64_t state;
  std::uint64_t r;
  std::uint64_t w;
  std::uint64_t k;
  std::uint64_t v;
  std::uint64_t a;
  std::uint64_t b;
  std::uint64_t y;
  std::uint64_t slot_indices;
  std::uint64_t cu_seqlens;
  std::int32_t T_in;
  std::int32_t C;
  std::int32_t H;
  std::int32_t pad;
};
static_assert(sizeof(WkvFp32Push) == 96, "WkvFp32Push must match std430 layout");
static_assert(sizeof(WkvFp32Push) <= 128, "WkvFp32Push must fit in 128-byte push constants");

inline rwkv::vk::PipelineHandle get_wkv_fp32_pipeline() {
  static const rwkv::vk::PipelineHandle pipe = rwkv::vk::get_pipeline(
      "rwkv7_wkv_fp32_v2",
      kWkvFp32V2Spv,
      sizeof(kWkvFp32V2Spv) / sizeof(kWkvFp32V2Spv[0]),
      static_cast<std::uint32_t>(sizeof(WkvFp32Push)),
      /*require_subgroup_32=*/false);
  return pipe;
}

void launch_wkv_fp32_common(
    cudaStream_t stream,
    int num_seqs,
    int T_in,
    int C,
    int H,
    float* state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      (!cu_seqlens && T_in <= 0) ||
      static_cast<std::int64_t>(num_seqs) * H > 2147483647LL) {
    throw std::invalid_argument("invalid WKV FP32 dimensions or grid size");
  }

  WkvFp32Push pc{};
  pc.state = rwkv::vk::bda(state);
  pc.r = rwkv::vk::bda(r);
  pc.w = rwkv::vk::bda(w);
  pc.k = rwkv::vk::bda(k);
  pc.v = rwkv::vk::bda(v);
  pc.a = rwkv::vk::bda(a);
  pc.b = rwkv::vk::bda(b);
  pc.y = rwkv::vk::bda(y);
  pc.slot_indices = rwkv::vk::bda(slot_indices);
  pc.cu_seqlens = rwkv::vk::bda(cu_seqlens);
  pc.T_in = T_in;
  pc.C = C;
  pc.H = H;
  pc.pad = 0;

  const auto pipe = get_wkv_fp32_pipeline();
  rwkv::vk::dispatch(
      stream,
      pipe,
      &pc,
      static_cast<std::uint32_t>(sizeof(pc)),
      static_cast<std::uint32_t>(num_seqs * H),
      /*gy=*/2u,
      /*gz=*/1u);
}

}  // namespace

void rwkv7_wkv_fp32io16_launch(
    cudaStream_t stream, int B, int T, int C, int H, int mode,
    float* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y) {
  // All modes compute the identical FP32 recurrence with FP16 I/O.
  // The unified 32-lane row-tiled Vulkan kernel covers all modes optimally.
  (void)mode;
  launch_wkv_fp32_common(
      stream, B, T, C, H, state, nullptr, nullptr,
      r, w, k, v, a, b, y);
}

void rwkv7_wkv_fp32io16_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    float* state, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y) {
  launch_wkv_fp32_common(
      stream, B, 1, C, H, state, nullptr, slot_indices,
      r, w, k, v, a, b, y);
}

void rwkv7_wkv_fp32io16_varlen_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int C, int H,
    float* state, const std::int32_t* cu_seqlens, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      num_decode_seqs < 0 || num_decode_seqs > num_seqs) {
    throw std::invalid_argument("invalid varlen FP32 WKV dimensions");
  }
  launch_wkv_fp32_common(
      stream, num_seqs, 1, C, H, state, cu_seqlens, slot_indices,
      r, w, k, v, a, b, y);
}
