#pragma once

#include "dataset.hpp"
#include "rwkv/bf16_training/anchor_opd.hpp"
#include "rwkv/bf16_training/span_rkl.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <json/json.h>
#include <memory>
#include <string>
#include <vector>

namespace rwkv_tune {

// Returns true if `path` is a JSON multi-bucket mix manifest (`.json` file with
// `"buckets"` array) rather than a single JSONL dataset file.
bool is_mix_manifest_path(const std::string &path);

// Fast row count helper: for single JSONL calls count_jsonl_rows(); for a mix
// manifest reads `target_rows` (or returns a large sentinel when --target-tokens
// / --max-steps controls stopping) without scanning 100 GB of shards on startup.
std::size_t count_dataset_rows(const std::string &path);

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
  Json::Value mix_state;
};

// Cross-platform deterministic Fisher-Yates permutation of [0, count) keyed by
// (seed, epoch). Guarantees identical epoch order across compilers and exact
// zero-duplication resume cursors.
std::vector<std::size_t>
deterministic_epoch_permutation(std::size_t count, std::uint64_t seed,
                                int epoch);

// One reader per epoch. Only the prefetch task advances reader_row.
// Checkpoints always use the consumed batch's end_row.
class BatchReader {
public:
  BatchReader(const std::string &path,
              const rwkv7_server::TrieTokenizer &tokenizer, int batch_size,
              int ctx, std::uint64_t resume_row, bool shuffle = false,
              std::uint64_t seed = 0, int epoch = 1,
              const rwkv_bf16_training::AnchorOpdConfig &opd = {},
              const Json::Value *mix_resume_state = nullptr);
  ~BatchReader();
  PrefetchedBatch next();
  // Exact O(1)-resume state for mix manifests (null JSON for single JSONL).
  Json::Value mix_state() const;
  bool is_mix() const { return mix_ != nullptr; }

private:
  bool read_next_row(std::vector<rwkv7_state_tuning::TextSegment> &segments);

  struct MixImpl;
  std::unique_ptr<MixImpl> mix_;
  std::unique_ptr<rwkv7_state_tuning::JsonlTextReader> dataset;
  std::string path_;
  std::ifstream shuffle_input_;
  std::vector<rwkv7_state_tuning::JsonlRowOffset> row_offsets_;
  std::vector<std::size_t> row_order_;
  bool shuffle_ = false;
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

// Loads held-out validation buckets from either a single JSONL file (optionally
// split by per-row `"bucket"` tags, defaulting untagged rows to `"eval"`) or a
// directory of sorted *.jsonl files (each stem = one bucket).
std::vector<EvalBucket>
load_eval_buckets(const std::string &path,
                  const rwkv7_server::TrieTokenizer &tokenizer, int ctx);

// Deterministic 64-bit fingerprint over eval bucket names and sample
// tokens/labels/weights so DP ranks can verify they loaded identical snapshots
// before sharded scoring and reduction.
std::uint64_t eval_buckets_fingerprint(const std::vector<EvalBucket> &buckets);

using MicroGroups = std::vector<std::vector<std::size_t>>;
MicroGroups state_groups(const std::vector<Sample> &batch, int micro_bsz);
MicroGroups adapter_groups(const std::vector<Sample> &batch, int micro_bsz,
                           std::size_t cap_s1, bool consistent);

} // namespace rwkv_tune
