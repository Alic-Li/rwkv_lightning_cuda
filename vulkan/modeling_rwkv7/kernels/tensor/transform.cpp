#include "transform.vk.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {

static const std::uint32_t kBf16ToF16Spv[] = {
#include "bf16_to_f16.spv.inc"
};

static const std::uint32_t kBf16ToF16TransposeRowsSpv[] = {
#include "bf16_to_f16_transpose_rows.spv.inc"
};

static const std::uint32_t kF16TransposeSpv[] = {
#include "f16_transpose.spv.inc"
};

static const std::uint32_t kEmbLn0Bf16ToF16Spv[] = {
#include "emb_ln0_bf16_to_f16.spv.inc"
};

static const std::uint32_t kAddF16Spv[] = {
#include "add_f16.spv.inc"
};

static const std::uint32_t kAdvanceI32Spv[] = {
#include "advance_i32.spv.inc"
};

static const std::uint32_t kAdvanceI32IndexedSpv[] = {
#include "advance_i32_indexed.spv.inc"
};

static const std::uint32_t kAdvanceI32VarlenSpv[] = {
#include "advance_i32_varlen.spv.inc"
};

static const std::uint32_t kGatherEmbF16Spv[] = {
#include "gather_emb_f16.spv.inc"
};

constexpr std::uint32_t kMaxGrid = 65535u;

inline std::uint32_t grid_1d(std::uint64_t n, std::uint32_t block = 256u) {
  const std::uint64_t g = (n + block - 1u) / block;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>(g, 1u), kMaxGrid));
}

inline std::uint32_t grid_2d(std::uint32_t n, std::uint32_t block = 16u) {
  const std::uint32_t g = (n + block - 1u) / block;
  return std::min(std::max(g, 1u), kMaxGrid);
}

}  // namespace

void rwkv7_v4_bf16_to_f16_launch(
    cudaStream_t stream, const std::uint16_t* src_bf16, std::uint16_t* dst_f16, long long elems) {
  if (elems <= 0) return;
  struct Push {
    std::uint64_t src;
    std::uint64_t dst;
    std::uint64_t n;
  } pc{rwkv::vk::bda(src_bf16), rwkv::vk::bda(dst_f16), static_cast<std::uint64_t>(elems)};
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_bf16_to_f16", kBf16ToF16Spv, sizeof(kBf16ToF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(pc.n));
}

void rwkv7_v4_bf16_to_f16_transpose_rows_launch(
    cudaStream_t stream,
    const std::uint16_t* src_bf16,
    std::uint16_t* dst_f16,
    int chunk_rows,
    int cols,
    int total_rows,
    int row_offset) {
  if (chunk_rows <= 0 || cols <= 0) return;
  struct Push {
    std::uint64_t src;
    std::uint64_t dst;
    std::uint32_t chunk_rows;
    std::uint32_t cols;
    std::uint32_t total_rows;
    std::uint32_t row_offset;
  } pc{
      rwkv::vk::bda(src_bf16),
      rwkv::vk::bda(dst_f16),
      static_cast<std::uint32_t>(chunk_rows),
      static_cast<std::uint32_t>(cols),
      static_cast<std::uint32_t>(total_rows),
      static_cast<std::uint32_t>(row_offset),
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_bf16_to_f16_transpose_rows",
      kBf16ToF16TransposeRowsSpv,
      sizeof(kBf16ToF16TransposeRowsSpv) / 4,
      sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_2d(pc.cols), grid_2d(pc.chunk_rows));
}

void rwkv7_v4_bf16_to_f16_transpose_launch(
    cudaStream_t stream, const std::uint16_t* src_bf16, std::uint16_t* dst_f16, int rows, int cols) {
  rwkv7_v4_bf16_to_f16_transpose_rows_launch(stream, src_bf16, dst_f16, rows, cols, rows, 0);
}

void rwkv7_v4_f16_transpose_launch(
    cudaStream_t stream, const std::uint16_t* src_f16, std::uint16_t* dst_f16, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  struct Push {
    std::uint64_t src;
    std::uint64_t dst;
    std::uint32_t rows;
    std::uint32_t cols;
  } pc{
      rwkv::vk::bda(src_f16),
      rwkv::vk::bda(dst_f16),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(cols),
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_f16_transpose", kF16TransposeSpv, sizeof(kF16TransposeSpv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_2d(pc.cols), grid_2d(pc.rows));
}

void rwkv7_v4_emb_ln0_bf16_to_f16_launch(
    cudaStream_t stream, int V, int C,
    const std::uint16_t* emb_bf16, const std::uint16_t* weight_bf16, const std::uint16_t* bias_bf16,
    std::uint16_t* out_f16, float eps) {
  if (V <= 0 || C <= 0) return;
  struct Push {
    std::uint64_t emb;
    std::uint64_t weight;
    std::uint64_t bias;
    std::uint64_t out_;
    std::uint32_t V;
    std::uint32_t C;
    float eps;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(emb_bf16),
      rwkv::vk::bda(weight_bf16),
      rwkv::vk::bda(bias_bf16),
      rwkv::vk::bda(out_f16),
      static_cast<std::uint32_t>(V),
      static_cast<std::uint32_t>(C),
      eps,
      0u,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_emb_ln0_bf16_to_f16", kEmbLn0Bf16ToF16Spv, sizeof(kEmbLn0Bf16ToF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), std::min(static_cast<std::uint32_t>(V), kMaxGrid));
}

void rwkv7_v3a_add_f16_launch(
    cudaStream_t stream, const half* x, const half* y, half* out, long long elems) {
  if (elems <= 0) return;
  if (elems & 1) throw std::invalid_argument("add_f16 requires an even element count");
  const std::uint64_t pairs = static_cast<std::uint64_t>(elems) >> 1;
  struct Push {
    std::uint64_t x;
    std::uint64_t y;
    std::uint64_t out_;
    std::uint64_t n_pairs;
  } pc{rwkv::vk::bda(x), rwkv::vk::bda(y), rwkv::vk::bda(out), pairs};
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_add_f16", kAddF16Spv, sizeof(kAddF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(pairs));
}

void rwkv7_v3a_advance_i32_launch(cudaStream_t stream, int* x, int amount, long long elems) {
  if (elems <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t n;
    std::int32_t amount;
    std::int32_t pad;
  } pc{rwkv::vk::bda(x), static_cast<std::uint64_t>(elems), amount, 0};
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_advance_i32", kAdvanceI32Spv, sizeof(kAdvanceI32Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(pc.n));
}

void rwkv7_v3a_advance_i32_indexed_launch(
    cudaStream_t stream, int* x, const std::int32_t* slot_indices, int amount, int count) {
  if (count <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t slot_indices;
    std::int32_t amount;
    std::uint32_t count;
  } pc{rwkv::vk::bda(x), rwkv::vk::bda(slot_indices), amount, static_cast<std::uint32_t>(count)};
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_advance_i32_indexed", kAdvanceI32IndexedSpv, sizeof(kAdvanceI32IndexedSpv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(pc.count));
}

void rwkv7_v3a_advance_i32_varlen_launch(
    cudaStream_t stream, int* x, const std::int32_t* slot_indices, const std::int32_t* cu_seqlens, int num_seqs) {
  if (num_seqs <= 0) return;
  struct Push {
    std::uint64_t x;
    std::uint64_t slot_indices;
    std::uint64_t cu_seqlens;
    std::uint32_t num_seqs;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(slot_indices),
      rwkv::vk::bda(cu_seqlens),
      static_cast<std::uint32_t>(num_seqs),
      0u,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_advance_i32_varlen", kAdvanceI32VarlenSpv, sizeof(kAdvanceI32VarlenSpv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), grid_1d(pc.num_seqs));
}

void rwkv7_v4_gather_emb_f16_launch(
    cudaStream_t stream, int rows, int C, const std::int32_t* token_ids,
    const half* gpu_emb_ln0, half* out_x) {
  if (rows <= 0 || C <= 0) return;
  const bool vec_ok = ((C & 7) == 0) &&
                      ((rwkv::vk::bda(gpu_emb_ln0) & 15u) == 0u) &&
                      ((rwkv::vk::bda(out_x) & 15u) == 0u);
  struct Push {
    std::uint64_t token_ids;
    std::uint64_t emb;
    std::uint64_t out_;
    std::uint32_t rows;
    std::uint32_t C;
    std::uint32_t use_vec8;
    std::uint32_t pad;
  } pc{
      rwkv::vk::bda(token_ids),
      rwkv::vk::bda(gpu_emb_ln0),
      rwkv::vk::bda(out_x),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C),
      vec_ok ? 1u : 0u,
      0u,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_gather_emb_f16", kGatherEmbF16Spv, sizeof(kGatherEmbF16Spv) / 4, sizeof(pc));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), std::min(static_cast<std::uint32_t>(rows), kMaxGrid));
}
