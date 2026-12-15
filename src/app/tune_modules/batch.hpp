#pragma once

#include "dataset.hpp"
#include "rwkv/bf16_training/span_rkl.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rwkv_tune {

// Target i of a sample predicts tokens[i + 1]; weights[i + 1] gives its signed
// supervision weight (0 = masked, >0 = SFT / weighted RKL, <0 = soft-damped
// Unlikelihood). Untrained prefixes still run forward and backward because the
// tuned initial state receives its gradient through them.
struct Sample {
  std::vector<int> tokens;
  std::vector<int> labels;
  std::vector<float> weights;
  std::vector<rwkv_bf16_training::TokenRklMeta> rkl;
  bool has_rkl = false;
};

struct PrefetchedBatch {
  std::vector<Sample> batch;
  // batch_tokens counts loss targets and normalises the gradient;
  // batch_positions counts every position run through the model.
  std::size_t batch_tokens = 0;
  std::size_t batch_positions = 0;
  std::uint64_t end_row = 0;
  std::size_t skipped_rows = 0;
  bool exhausted = false;
};

// One reader per epoch. Only the prefetch task advances reader_row.
// Checkpoints always use the consumed batch's end_row.
class BatchReader {
public:
  BatchReader(const std::string &path,
              const rwkv7_server::TrieTokenizer &tokenizer, int batch_size,
              int ctx, std::uint64_t resume_row);
  PrefetchedBatch next();

private:
  rwkv7_state_tuning::JsonlTextReader dataset;
  const rwkv7_server::TrieTokenizer &tokenizer;
  int batch_size, ctx;
  std::uint64_t reader_row = 0;
};

using MicroGroups = std::vector<std::vector<std::size_t>>;
MicroGroups state_groups(const std::vector<Sample> &batch, int micro_bsz);
MicroGroups adapter_groups(const std::vector<Sample> &batch, int micro_bsz,
                           std::size_t cap_s1, bool consistent);

} // namespace rwkv_tune
