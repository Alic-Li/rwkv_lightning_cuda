#pragma once

#include "rwkv/bf16_training/span_rkl.hpp"
#include <cstddef>
#include <vector>

namespace rwkv_bf16_training::executor_detail {

struct ChunkSpec {
  int rows = 0;
  float inv_normalizer = 1.0f;
  int active_lanes = 1;
  bool packed = false;
  bool has_doc_start = false;
  std::vector<int> offsets;
  std::vector<uint8_t> doc_start;
  std::vector<int> inputs;
  std::vector<int> targets;
  std::vector<float> weights;
  std::vector<TokenRklMeta> rkl;
  std::vector<TokenRlMeta> rl;
};

// The planner only needs model dimensions and lane capacity. It never mutates
// the executor's WKV, shifts, gradient buffers or stream.
struct ChunkPlanner {
  int vocab, chunk, lanes, heads;
  std::vector<ChunkSpec> single(const std::vector<int> &tokens,
                                const std::vector<float> &weights,
                                size_t normalizer, float temperature,
                                const std::vector<int> *label_ids,
                                const std::vector<TokenRklMeta> *rkl_meta,
                                const BackwardOptions &options,
                                const std::vector<TokenRlMeta> *rl_meta) const;
  std::vector<ChunkSpec>
  packed(const std::vector<std::vector<int>> &tokens,
         const std::vector<std::vector<float>> &weights, size_t normalizer,
         float temperature, const std::vector<std::vector<int>> *label_ids,
         const std::vector<std::vector<TokenRklMeta>> *rkl_meta,
         const BackwardOptions &options,
         const std::vector<std::vector<TokenRlMeta>> *rl_meta) const;
};

} // namespace rwkv_bf16_training::executor_detail
