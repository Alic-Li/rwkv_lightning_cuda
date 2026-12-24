#pragma once

#include "dataset.hpp"
#include "rwkv/bf16_training/anchor_opd.hpp"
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
              int ctx, std::uint64_t resume_row,
              const rwkv_bf16_training::AnchorOpdConfig &opd = {});
  PrefetchedBatch next();

private:
  rwkv7_state_tuning::JsonlTextReader dataset;
  const rwkv7_server::TrieTokenizer &tokenizer;
  int batch_size, ctx;
  rwkv_bf16_training::AnchorOpdConfig opd;
  std::uint64_t reader_row = 0;
};

struct EvalBucket {
  std::string name;
  std::vector<Sample> samples;
};

// Encodes one JSONL segment list into a masked Sample using identical EOS
// target and suffix-trimming semantics as BatchReader. Returns false if the
// row has fewer than 2 tokens after trimming.
bool encode_segments_sample(
    const std::vector<rwkv7_state_tuning::TextSegment> &segments,
    const rwkv7_server::TrieTokenizer &tokenizer, int ctx, Sample &out_sample,
    std::size_t &out_trained_tokens,
    const rwkv_bf16_training::AnchorOpdConfig *opd_cfg = nullptr,
    rwkv_bf16_training::AnchorOpdStats *opd_stats = nullptr);

// Loads held-out validation buckets from either a single JSONL file (bucket
// name "eval") or a directory of sorted *.jsonl files (each stem = one bucket).
std::vector<EvalBucket>
load_eval_buckets(const std::string &path,
                  const rwkv7_server::TrieTokenizer &tokenizer, int ctx);

using MicroGroups = std::vector<std::vector<std::size_t>>;
MicroGroups state_groups(const std::vector<Sample> &batch, int micro_bsz);
MicroGroups adapter_groups(const std::vector<Sample> &batch, int micro_bsz,
                           std::size_t cap_s1, bool consistent);

} // namespace rwkv_tune
