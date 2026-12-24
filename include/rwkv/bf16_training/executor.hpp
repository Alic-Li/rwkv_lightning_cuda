#pragma once
#include "rwkv/bf16_training/span_rkl.hpp"
#include "rwkv/bf16_training/training.hpp"
#include <functional>
#include <memory>
#include <vector>

namespace rwkv_bf16_training {
struct RlSample {
  std::vector<int> tokens;
  std::vector<float> weights;
  std::vector<TokenRlMeta> rl_meta;
  bool has_rl_meta = false;
  float temperature = 1;
};

// Callbacks use the executor stream and exact, policy-scoped token prefixes.
struct ScoreCheckpoints {
  std::function<size_t(const std::vector<int> &, size_t, size_t)> restore;
  std::function<void(const std::vector<int> &, size_t)> save;
};

enum class LogitsMode { All, Last, None };
// Shared CLI/server execution workspace. Only recurrent boundary checkpoints
// survive a forward sweep; backward replays each chunk and propagates BOTH WKV
// and attention/FFN shift adjoints, including through masked prompt tokens.
//
// lanes > 1 supports prefill_packed() and backward_packed(): chunk * lanes rows of
// activations/logits and per-lane states. The single-sequence calls below
// require lanes == 1.
class Executor {
public:
  static constexpr int kOutputTileRows = 2048;
  Executor(const FrozenModelView &, int chunk, cudaStream_t, int lanes = 1);
  ~Executor();
  Executor(const Executor &) = delete;
  Executor &operator=(const Executor &) = delete;
  std::vector<BlockTapeView> &tapes();
  DeviceBuffer<float> &state();
  DeviceBuffer<bf16> &shifts();
  // [L,H,K,V] initial-state gradient of the last backward/backward_packed,
  // summed over lanes.
  const float *state_gradient() const;
  // After backward_packed: device [L,lanes,H,K,V] per-sample initial-state
  // gradients (unused lanes zero). Adding lanes in sample order reproduces
  // per-sample backward() accumulation bit for bit.
  const float *lane_state_gradients() const;
  int lanes() const;
  // Reserve the maximum sequence's boundary checkpoints once. Backward keeps
  // this high-water allocation, including across shorter micro-batches.
  void reserve_sequence(int tokens);
  // Maximum total rows that fit in the stride=1 layer-input cache (0 if unallocated).
  size_t stride1_row_capacity() const;
  // Optional callback invoked on the final backward chunk right after layer `l`
  // finishes backward (layers L-1 down to 0), enabling async AllReduce overlap.
  void set_layer_backward_hook(std::function<void(int)> hook);
  void reset(const float *initial);
  // Last computes only the final token's output head; None advances states
  // without an output head. last_logits() is unavailable after None.
  void forward(const FrozenModelView &, const int *tokens, int count,
               LogitsMode = LogitsMode::All);
  // Advance the actor with the same inference path as score() and BatchDecoder.
  void prefill(const FrozenModelView &, const int *tokens, int count, LogitsMode);
  // Same state advancement as prefill(None), without the output head.
  void prefill_features(const FrozenModelView &, const int *tokens, int count,
                        const ForwardFeatures &features);
  // Host offsets [lanes + 1] delimit consecutive chunks of at most chunk
  // tokens each. Empty lanes keep their state. Optional feature outputs
  // follow the packed token order. No logits or backward tape are produced.
  void prefill_packed(const FrozenModelView &, const int *tokens,
                      const std::vector<int> &offsets,
                      const ForwardFeatures *features = nullptr);
  std::vector<float> last_logits() const;
  // weights[i] applies to tokens[i], predicted from tokens[i-1]. weights[0]
  // is unused. Normalizer is the batch count of selected targets, never the
  // signed sum of advantages. The initial-state gradient remains available.
  float backward(const FrozenModelView &, const std::vector<int> &tokens,
                 const std::vector<float> &weights, const float *initial,
                 size_t normalizer, float temperature = 1.0f,
                 const std::vector<int> *label_ids = nullptr,
                 const std::vector<TokenRklMeta> *rkl_meta = nullptr,
                 const BackwardOptions &options = {},
                 const std::vector<TokenRlMeta> *rl_meta = nullptr,
                 RlBackwardStats *rl_stats = nullptr);
  // Teacher-forced log softmax(logits / temperature) of tokens[i + 1] given
  // tokens[0..i], for every i: tokens.size() - 1 values. Starts from
  // `initial` with zero shifts and uses the same forward as backward().
  // Padding-free micro-batch: sample i runs in lane i (at most lanes()
  // samples). Each chunk step packs every lane's next <= chunk tokens back to
  // back; finished lanes contribute no rows. Equals the sum of backward() over
  // the samples with the same initial state and normalizer, up to summation
  // order. Returns the summed loss.
  float backward_packed(
      const FrozenModelView &, const std::vector<std::vector<int>> &tokens,
      const std::vector<std::vector<float>> &weights, const float *initial,
      size_t normalizer, float temperature = 1.0f,
      const std::vector<std::vector<int>> *label_ids = nullptr,
      const std::vector<std::vector<TokenRklMeta>> *rkl_meta = nullptr,
      const BackwardOptions &options = {},
      const std::vector<std::vector<TokenRlMeta>> *rl_meta = nullptr,
      RlBackwardStats *rl_stats = nullptr);
  // Returns suffix scores in original request order. first[i] is a target
  // index in tokens[i], so the first prediction consumes tokens[i][first-1].
  std::vector<std::vector<float>> score_tree(
      const FrozenModelView &, const std::vector<std::vector<int>> &tokens,
      const std::vector<size_t> &first, const float *initial, float temperature,
      size_t &saved, const ScoreCheckpoints *cache = nullptr,
      bool suffix_head = false);
  // Adapter-only: accumulate into the model's parameter gradients. Returns
  // false without touching gradients when ordinary packed execution is better.
  bool backward_tree(const FrozenModelView &, const std::vector<RlSample> &,
                     const float *initial, size_t normalizer,
                     const BackwardOptions &, RlBackwardStats *, float &loss,
                     size_t &saved);
  std::vector<float> score(const FrozenModelView &,
                           const std::vector<int> &tokens, const float *initial,
                           float temperature = 1.0f,
                           const std::vector<int> *label_ids = nullptr);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Decodes `rows` independent sequences one token per row per step. States are
// carried as [L,rows,H,K,V] and shifts as [L,2,rows,C]; nothing is recorded
// for backward. With set_consistent_forward(true, ...) every GEMM row is
// computed independently of the row count, as in Executor, so each row's
// logits match a batch=1 decode of that sequence bit for bit.
class BatchDecoder {
public:
  BatchDecoder(const FrozenModelView &, int rows, cudaStream_t);
  ~BatchDecoder();
  BatchDecoder(const BatchDecoder &) = delete;
  BatchDecoder &operator=(const BatchDecoder &) = delete;
  int rows() const;
  int capacity() const;
  void reset_rows(int rows);
  // Compacts surviving rows in-place into [0..keep_rows.size()) and opens
  // [keep_rows.size()..target_rows) for newly admitted continuous-batching rows.
  void compact(const std::vector<int> &keep_rows, int target_rows = -1);
  // Copies one sequence's [L,H,K,V] state and [L,2,C] shifts (device memory,
  // e.g. Executor::state()/shifts()) into `row`.
  void load(int row, const float *state, const bf16 *shifts);
  // Returns one row's state and shifts in the single-sequence layouts above.
  void download(int row, std::vector<float> &state,
                std::vector<bf16> &shifts) const;
  void copy_snapshot_row(int row, void* state, void* shifts, bool device) const;
  // Advances every active row by tokens[row].
  void forward(const FrozenModelView &, const int *tokens);
  // Advances every active row by tokens[row] and (when sample_now=true) runs
  // fused GPU online-softmax inverse-CDF sampling, returning only B token IDs
  // and B logprobs over PCIe (zero [B, V] logits D2H). Uses Full CUDA Graph
  // capture on CUDA streams (opt-out via RWKV_RL_CUDA_GRAPH=0).
  void forward_and_sample(const FrozenModelView &, const int *tokens,
                          float temperature, const float *u01, int *out_tokens,
                          float *out_logprobs, bool sample_now = true);
  // Downloads only one row's [vocab] logits from GPU (for prefix caching).
  void row_logits_f32(int row, std::vector<float> &out) const;
  // Drops any cached CUDA Graphs (call when policy adapter snapshots rotate).
  void invalidate_graphs();
  // rows * vocab logits of the last forward, row-major.
  std::vector<float> logits() const;
  // Pinned-host BF16 view of rows * vocab logits of the last forward.
  const bf16 *logits_bf16() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rwkv_bf16_training
