#include "mtp_kernels.vk.hpp"

#include "rwkv/vulkan/vk_dispatch.hpp"

#include <cstdint>

namespace rwkv7_server::modeling::mtp {
namespace {

static const std::uint32_t kDraftDownSpv[] = {
#include "mtp_draft_down.spv.inc"
};

static const std::uint32_t kGatherHeadF16Spv[] = {
#include "mtp_gather_head_f16.spv.inc"
};

static const std::uint32_t kGatherHeadI8NkSpv[] = {
#include "mtp_gather_head_i8_nk.spv.inc"
};

static const std::uint32_t kQuantizeF16ToI8NkSpv[] = {
#include "mtp_quantize_f16_to_i8_nk.spv.inc"
};

static const std::uint32_t kTransposeF16Spv[] = {
#include "mtp_transpose_f16.spv.inc"
};

static const std::uint32_t kPickSpv[] = {
#include "mtp_pick.spv.inc"
};

static const std::uint32_t kPickConfidentSpv[] = {
#include "mtp_pick_confident.spv.inc"
};

static const std::uint32_t kInterleaveSpv[] = {
#include "mtp_interleave.spv.inc"
};

static const std::uint32_t kSelectLastSpv[] = {
#include "mtp_select_last.spv.inc"
};

struct DraftDownPC {
  std::uint64_t x;
  std::uint64_t weight;
  std::uint64_t out_;
  std::uint32_t C4;
  std::uint32_t pad;
};
static_assert(sizeof(DraftDownPC) == 32 && sizeof(DraftDownPC) <= 128);

struct GatherHeadF16PC {
  std::uint64_t ids;
  std::uint64_t bytes;
  std::uint64_t scale;
  std::uint64_t out_;
  std::uint32_t C;
  std::uint32_t pad;
};
static_assert(sizeof(GatherHeadF16PC) == 40 && sizeof(GatherHeadF16PC) <= 128);

struct GatherHeadI8NkPC {
  std::uint64_t ids;
  std::uint64_t bytes;
  std::uint64_t src_scale;
  std::uint64_t dst_nk;
  std::uint64_t dst_scale;
  std::uint32_t C;
  std::uint32_t pad;
};
static_assert(sizeof(GatherHeadI8NkPC) == 48 && sizeof(GatherHeadI8NkPC) <= 128);

struct QuantizeF16ToI8NkPC {
  std::uint64_t src;
  std::uint64_t dst;
  std::uint64_t scale;
  std::uint32_t N;
  std::uint32_t K;
};
static_assert(sizeof(QuantizeF16ToI8NkPC) == 32 && sizeof(QuantizeF16ToI8NkPC) <= 128);

struct TransposeF16PC {
  std::uint64_t src;
  std::uint64_t dst;
  std::uint32_t rows;
  std::uint32_t cols;
};
static_assert(sizeof(TransposeF16PC) == 24 && sizeof(TransposeF16PC) <= 128);

struct PickPC {
  std::uint64_t logits;
  std::uint64_t ids;
  std::uint64_t token;
  std::uint32_t draft_vocab;
  std::uint32_t pad;
};
static_assert(sizeof(PickPC) == 32 && sizeof(PickPC) <= 128);

struct PickConfidentPC {
  std::uint64_t logits;
  std::uint64_t ids;
  std::uint64_t token;
  std::uint64_t confidence;
  std::uint32_t draft_vocab;
  std::uint32_t pad;
};
static_assert(sizeof(PickConfidentPC) == 40 && sizeof(PickConfidentPC) <= 128);

struct InterleavePC {
  std::uint64_t src;
  std::uint64_t dst;
  std::uint32_t rows;
  std::uint32_t planes;
  std::uint32_t C;
  std::uint32_t pad;
};
static_assert(sizeof(InterleavePC) == 32 && sizeof(InterleavePC) <= 128);

struct SelectLastPC {
  std::uint64_t accepted;
  std::uint64_t ln;
  std::uint64_t mixed;
  std::uint64_t res;
  std::uint64_t shift;
  std::uint64_t last_mix;
  std::uint64_t last_res;
  std::uint32_t width;
  std::uint32_t C;
};
static_assert(sizeof(SelectLastPC) == 64 && sizeof(SelectLastPC) <= 128);

}  // namespace

void draft_down_launch(cudaStream_t stream, const half* x, const half* weight, half* out) {
  DraftDownPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(out),
      static_cast<std::uint32_t>(4 * C),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_draft_down", kDraftDownSpv,
      sizeof(kDraftDownSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(C));
}

void gather_head_f16_launch(
    cudaStream_t stream, const std::int32_t* ids, const std::int8_t* bytes,
    const half* scale, half* out) {
  GatherHeadF16PC pc{
      rwkv::vk::bda(ids),
      rwkv::vk::bda(bytes),
      rwkv::vk::bda(scale),
      rwkv::vk::bda(out),
      static_cast<std::uint32_t>(C),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_gather_head_f16", kGatherHeadF16Spv,
      sizeof(kGatherHeadF16Spv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(DraftVocab));
}

void gather_head_i8_nk_launch(
    cudaStream_t stream, const std::int32_t* ids, const std::int8_t* bytes,
    const half* src_scale, std::int8_t* dst_nk, half* dst_scale) {
  GatherHeadI8NkPC pc{
      rwkv::vk::bda(ids),
      rwkv::vk::bda(bytes),
      rwkv::vk::bda(src_scale),
      rwkv::vk::bda(dst_nk),
      rwkv::vk::bda(dst_scale),
      static_cast<std::uint32_t>(C),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_gather_head_i8_nk", kGatherHeadI8NkSpv,
      sizeof(kGatherHeadI8NkSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(DraftVocab));
}

void quantize_f16_to_i8_nk_launch(
    cudaStream_t stream, int N, int K, const half* src,
    std::int8_t* dst, half* scale) {
  if (N <= 0 || K <= 0) return;
  QuantizeF16ToI8NkPC pc{
      rwkv::vk::bda(src),
      rwkv::vk::bda(dst),
      rwkv::vk::bda(scale),
      static_cast<std::uint32_t>(N),
      static_cast<std::uint32_t>(K),
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_quantize_f16_to_i8_nk", kQuantizeF16ToI8NkSpv,
      sizeof(kQuantizeF16ToI8NkSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(N));
}

void transpose_f16_launch(
    cudaStream_t stream, int rows, int cols, const half* src, half* dst) {
  if (rows <= 0 || cols <= 0) return;
  TransposeF16PC pc{
      rwkv::vk::bda(src),
      rwkv::vk::bda(dst),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(cols),
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_transpose_f16", kTransposeF16Spv,
      sizeof(kTransposeF16Spv) / sizeof(std::uint32_t), sizeof(pc), false);
  const std::uint32_t gx = static_cast<std::uint32_t>((cols + 15) / 16);
  const std::uint32_t gy = static_cast<std::uint32_t>((rows + 15) / 16);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy);
}

void pick_launch(
    cudaStream_t stream, int batch, const half* logits, const std::int32_t* ids,
    std::int32_t* token) {
  if (batch <= 0) return;
  PickPC pc{
      rwkv::vk::bda(logits),
      rwkv::vk::bda(ids),
      rwkv::vk::bda(token),
      static_cast<std::uint32_t>(DraftVocab),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_pick", kPickSpv,
      sizeof(kPickSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(batch));
}

void pick_confident_launch(
    cudaStream_t stream, const half* logits, const std::int32_t* ids,
    std::int32_t* token, float* confidence) {
  PickConfidentPC pc{
      rwkv::vk::bda(logits),
      rwkv::vk::bda(ids),
      rwkv::vk::bda(token),
      rwkv::vk::bda(confidence),
      static_cast<std::uint32_t>(DraftVocab),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_pick_confident", kPickConfidentSpv,
      sizeof(kPickConfidentSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), 1u);
}

void interleave_launch(
    cudaStream_t stream, const half* src, half* dst, int rows, int planes) {
  if (rows <= 0 || planes <= 0) return;
  InterleavePC pc{
      rwkv::vk::bda(src),
      rwkv::vk::bda(dst),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(planes),
      static_cast<std::uint32_t>(C),
      0u,
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_interleave", kInterleaveSpv,
      sizeof(kInterleaveSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(
      stream, pipe, &pc, sizeof(pc),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(planes));
}

void select_last_launch(
    cudaStream_t stream, int batch, int width, const int* accepted,
    const half* ln, const half* mixed, const half* res,
    half* shift, half* last_mix, half* last_res) {
  if (batch <= 0 || width <= 0) return;
  SelectLastPC pc{
      rwkv::vk::bda(accepted),
      rwkv::vk::bda(ln),
      rwkv::vk::bda(mixed),
      rwkv::vk::bda(res),
      rwkv::vk::bda(shift),
      rwkv::vk::bda(last_mix),
      rwkv::vk::bda(last_res),
      static_cast<std::uint32_t>(width),
      static_cast<std::uint32_t>(C),
  };
  const auto pipe = rwkv::vk::get_pipeline(
      "mtp_select_last", kSelectLastSpv,
      sizeof(kSelectLastSpv) / sizeof(std::uint32_t), sizeof(pc), false);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), static_cast<std::uint32_t>(batch));
}

}  // namespace rwkv7_server::modeling::mtp
