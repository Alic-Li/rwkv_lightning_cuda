#pragma once
#include "types.hpp"

namespace rwkv_online_rl::detail {
class Runtime {
  Options o_;
  bool miss_, nora_;
#ifdef RWKV_NCCL_DP
  rwkv_dp::Group *dp_ = nullptr;
#endif
  // Exactly one Model owns all backbone allocations. Views only borrow them.
  Model model_;
  Stream stream_;
  FrozenModelView learner_;
  DeviceBuffer<float> initial_, gradient_, adam_m_, adam_v_;
  DeviceBuffer<bf16> fixed_adapter_;
  std::shared_ptr<const rwkv7_miss::Package> fixed_package_;
  std::unique_ptr<rwkv_bf16_miss::Trainer> trainer_;
  std::unique_ptr<Executor> actor_exec_, learner_exec_;
  // Batched decode rows of the current completions request size; rebuilt only
  // when a request has a different number of prompts.
  FrozenModelView actor_view_;
  // Fixed-address mirror of the active rollout policy so BatchDecoder CUDA
  // Graphs never need re-capture across publish() or /v1/weights/sync updates.
  DeviceBuffer<float> active_initial_;
  DeviceBuffer<bf16> active_adapter_;
  FrozenModelView active_view_;
  // Dedicated roles own exactly one such view. Do not alias the trainer's
  // repeated weights, which are updated in place after each optimizer step.
  DeviceBuffer<bf16> repeated_b_;
  void refresh_repeated_b(FrozenModelView &view);
  std::vector<rwkv_bf16_miss::HostTensor> actor_adapter_targets_;
  size_t adapter_elems_ = 0;
  std::string layout_hash_;
  uint64_t layout_tag_ = 0;

  static std::string digest(const void *data, size_t size);
  void identify_layout();

  uint8_t *pinned_weights_ = nullptr;
  size_t pinned_weights_bytes_ = 0;
  std::unique_ptr<BatchDecoder> decoder_;
  std::unique_ptr<ActorDecode> fast_;
  rwkv7_server::TrieTokenizer tokenizer_;
  std::unique_ptr<rwkv7_server::PrefixCachePool> cache_;
  std::deque<std::shared_ptr<Policy>> policies_;
  // Startup policy; never retired, so clients can score against it (KL).
  std::shared_ptr<Policy> reference_;
  std::string run_id_ = rwkv7_miss::new_runtime_identity();
  uint64_t step_ = 0, version_ = 0, active_weight_epoch_ = 0;
  bool weights_inconsistent_ = false;

  bool is_actor_only() const { return o_.role == "actor"; }
  bool is_learner_only() const { return o_.role == "learner"; }
  void ensure_pinned_weights(size_t bytes);
  void sync_active_policy_inplace();
  // The frozen reference can outlive the corresponding rollout version.
  uint64_t restored_tokens_ = 0;
  size_t restore_block(const std::string &id, const std::vector<int> &tokens,
                       size_t start, size_t end);
  void save_block(const std::string &id, const std::vector<int> &tokens,
                  size_t n);
  size_t write_weights_shm_file(const std::string &path);
  size_t read_weights_shm_file(const std::string &path);

  void copy(void *to, const void *from, size_t n);
  void sync();
  std::vector<int> tokens(const Json::Value &v, size_t max) const;
  std::shared_ptr<Policy> policy(const Json::Value &r) const;
  std::shared_ptr<Policy> snapshot();
  // row < 0 caches the actor executor's state, otherwise that decoder row.
  void write_snapshot(unsigned char *slot, bool gpu, const float *logits,
                      int row);
  void cache_put(Policy &p, const std::vector<int64_t> &prefix,
                 const float *logits, int row = -1);
  StopRules stop_rules(const Json::Value &r) const;
  // Checks the newest generated token; matches only generated tokens/text.
  bool stopped(const StopRules &rules,
               const rwkv7_server::TextStopMatcher &matcher,
               Rollout &row) const;

  // State-mode optimizer checkpoint: the FP32 trainable state, both Adam
  // moments and the step. MiSS mode uses Trainer::checkpoint() instead.
  std::vector<std::pair<const char *, DeviceBuffer<float> *>>
  state_training_tensors();
  void save_state_training(const std::string &dir);
  uint64_t load_state_training(const std::string &dir);

public:
  Runtime(Options o, bool miss, bool nora
#ifdef RWKV_NCCL_DP
          ,
          rwkv_dp::Group *dp = nullptr
#endif
  );
  ~Runtime();
  Json::Value health() const;
  Json::Value tokenize(const Json::Value &r);
  Json::Value detokenize(const Json::Value &r);

private:
  // Helper: group-deduplicated prompt prefill for a list of (slot, row*) pairs.
  // Identical prompts within the batch (e.g. GRPO G=8 rollouts) are prefilled
  // ONCE and scattered D2D directly into every matching BatchDecoder slot.
  void prefill_dedup_into_decoder(
      Policy &p, const FrozenModelView &view, const float *init_ptr,
      bool use_cache, const std::vector<std::pair<int, Rollout *>> &items,
      std::vector<std::vector<float>> &out_logits, bool load_decoder);

public:
  Json::Value format_completions_response(
      const std::string &policy_ver, uint64_t policy_step,
      uint64_t policy_step_end, float temperature, int requested_max_new,
      const std::vector<Rollout> &rows, Clock::time_point started) const;
  Json::Value weights_export(const Json::Value &r);
  Json::Value weights_sync(const Json::Value &r);
  // Structured request object for continuous-batching rollout across concurrent
  // HTTP /v1/completions calls.
  struct ContinuousReq {
    std::vector<Rollout> rows;
    StopRules rules;
    std::unique_ptr<rwkv7_server::TextStopMatcher> matcher;
    float temperature = 1.0f;
    bool use_cache = true;
    int requested_max_new = 0;
    size_t remaining_rows = 0;
    bool refilled = false;
    int peak_width = 0;
    std::string expected_version, policy_version;
    uint64_t policy_step_start = 0;
    uint64_t policy_step_end = 0;
    Clock::time_point started = Clock::now();
    std::promise<Json::Value> promise;
    std::function<void(const Json::Value &, int)> on_done;
    void resolve(const Json::Value &out) {
      if (on_done) {
        on_done(out, 200);
        on_done = nullptr;
      } else {
        promise.set_value(out);
      }
    }
    void reject(std::exception_ptr e) {
      if (on_done) {
        Json::Value err;
        int code = 500;
        try {
          std::rethrow_exception(e);
        } catch (const HttpError &he) {
          err["error"] = he.what();
          code = he.status;
        } catch (const std::exception &se) {
          err["error"] = se.what();
        } catch (...) {
          err["error"] = "unknown error";
        }
        on_done(err, code);
        on_done = nullptr;
      } else {
        promise.set_exception(e);
      }
    }
  };
  bool can_continuous_batch(const Json::Value &r) const;
  std::shared_ptr<ContinuousReq>
  parse_continuous_req(const Json::Value &r) const;
  struct ActiveSlot {
    std::shared_ptr<ContinuousReq> req;
    int row_idx = 0;
  };
  bool matches_active(const ContinuousReq &req) const;
  bool actor_weights_consistent() const { return !weights_inconsistent_; }
  int max_batch() const { return o_.batch; }
  void continuous_admit_and_step(std::vector<ActiveSlot> &active_slots,
                                 std::deque<ActiveSlot> &pending_slots,
                                 float &active_temp);
  Json::Value completions(const Json::Value &r);
  // Teacher-forced log probabilities under one policy, e.g. the reference
  // policy for a client-side KL penalty.
  Json::Value logprobs(const Json::Value &r);

private:
  // Only one update may be in flight. A new first part discards any abandoned
  // gradient. A failed continuation consumes the cursor, so it cannot commit.
  struct Accumulation {
    std::string signature;
    int next = 0;
    size_t global_seen = 0, local_seen = 0, positions = 0, saved = 0;
    // Loss normalization counts every selected target; diagnostic coverage
    // counts only the terms actually evaluated by the shared GPU kernels.
    size_t expected_is = 0, expected_kl = 0;
    bool any_weight = false;
    float loss = 0;
    double seconds = 0;
    RlBackwardStats stats;
  } pending_update_;
  float accumulate_gradients(const std::vector<Sample> &batch,
                             size_t global_kept,
                             const BackwardOptions &bwd_opts,
                             RlBackwardStats *rl_stats, size_t *prefix_saved,
                             bool clear = true);

public:
  Json::Value train(const Json::Value &r);
  Json::Value publish(const Json::Value &r);
};

} // namespace rwkv_online_rl::detail
