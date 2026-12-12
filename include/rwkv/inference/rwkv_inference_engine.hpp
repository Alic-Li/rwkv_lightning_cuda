#pragma once
#include "rwkv/inference/prefix_cache_capacity.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rwkv/inference/rwkv_sampler.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"

namespace rwkv7_server {

class InferenceEngine {
 public:
  using StreamCallback = std::function<bool(int, const std::string&)>;
  using ControlCallback = std::function<bool()>;

  struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int cached_prompt_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    bool stopped = false;
    bool stop_token = false;
    std::shared_ptr<TokenScores> scores;
    // In original prompt order; each choice may terminate independently.
    std::vector<std::string> finish_reasons;
    std::vector<std::string> matched_stops;
  };

  using StatsCallback = std::function<void(const GenerationStats&)>;

  // Both prefix cache arenas are reserved when the model is loaded.
  InferenceEngine(
      std::shared_ptr<IModelBackend> model,
      std::shared_ptr<TrieTokenizer> tokenizer,
      std::string model_name,
      int prefill_chunk_size = 128,
      PrefixCacheCapacity prompt_cache_capacity = {},
      int max_decode_batch_size = 64);

  std::vector<std::string> batch_generate(
      const std::vector<std::string>& prompts,
      const GenerateOptions& options,
      GenerationStats* stats = nullptr) const;

  std::vector<std::string> batch_generate_with_state(
      const std::vector<std::string>& prompts,
      GenerationState& state,
      const GenerateOptions& options,
      GenerationStats* stats = nullptr,
      const StatsCallback& on_prefill_complete = {}) const;

  std::vector<std::string> batch_generate_state(
      const std::vector<std::string>& prompts,
      GenerationState& state,
      const GenerateOptions& options,
      GenerationStats* stats = nullptr) const;

  GenerationStats batch_generate_stream(
      const std::vector<std::string>& prompts,
      const GenerateOptions& options,
      int chunk_size,
      const StreamCallback& emit,
      const ControlCallback& should_stop = {},
      const StatsCallback& on_prefill_complete = {}) const;

  // A supplied cache state ID (including empty for zero state) enables prefix reuse.
  GenerationStats batch_generate_stream_with_state(
      const std::vector<std::string>& prompts,
      GenerationState& state,
      const GenerateOptions& options,
      int chunk_size,
      const StreamCallback& emit,
      const ControlCallback& should_stop = {},
      const StatsCallback& on_prefill_complete = {},
      const std::optional<std::string>& prompt_cache_state_id = std::nullopt,
      const StatsCallback& on_row_stop = {}) const;

  GenerationStats batch_generate_state_stream(
      const std::vector<std::string>& prompts,
      GenerationState& state,
      const GenerateOptions& options,
      int chunk_size,
      const StreamCallback& emit,
      const ControlCallback& should_stop = {},
      const StatsCallback& on_prefill_complete = {}) const;

  int prefill_prompt(
      const std::string& prompt,
      GenerationState& state,
      DeviceLogits& logits) const;

  GenerationStats generate_from_logits_stream(
      GenerationState& state,
      DeviceLogits& logits,
      const GenerateOptions& options,
      int chunk_size,
      const StreamCallback& emit,
      const ControlCallback& should_stop = {}) const;

  std::string format_openai_prompt(
      const std::string& system,
      const std::vector<std::pair<std::string, std::string>>& messages,
      ThinkType think_type) const;

  std::string format_openai_prompt(
      const std::string& system,
      const std::vector<std::pair<std::string, std::string>>& messages,
      bool enable_think) const;

  int count_tokens(const std::string& text) const;

  struct PrefixCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t used_slots = 0;
    uint64_t capacity_slots = 0;
  };

  struct ThroughputStats {
    uint64_t prompt_tokens = 0;
    uint64_t cached_prompt_tokens = 0;
    uint64_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
  };

  PrefixCacheStats prefix_cache_stats() const;
  ThroughputStats throughput_stats() const;

 std::shared_ptr<IModelBackend> model() const { return model_; }
 std::shared_ptr<TrieTokenizer> tokenizer() const { return tokenizer_; }
 const std::string& model_name() const { return model_name_; }
 int prefill_chunk_size() const { return prefill_chunk_size_; }
 int max_decode_batch_size() const { return max_decode_batch_size_; }
 WorkspaceFootprint resident_prefill_workspace() const;
 bool has_active_work() const;
 void set_prefill_workspace_released_callback(std::function<void()> callback) const;
 void request_prefill_workspace_reclaim() const;

 private:
  void record_prefill_telemetry(uint64_t prompt_tokens, uint64_t cached_tokens,
                                double prefill_seconds) const;
  void record_decode_telemetry(uint64_t generated_tokens,
                               double decode_seconds) const;
  mutable std::atomic<uint64_t> total_prompt_tokens_{0};
  mutable std::atomic<uint64_t> total_cached_prompt_tokens_{0};
  mutable std::atomic<uint64_t> total_generated_tokens_{0};
  mutable std::atomic<uint64_t> total_prefill_us_{0};
  mutable std::atomic<uint64_t> total_decode_us_{0};

  struct Scheduler;
  Scheduler& scheduler() const;
  mutable std::mutex scheduler_mutex_;
  mutable std::shared_ptr<Scheduler> scheduler_;
  mutable std::function<void()> workspace_released_callback_;
  int max_decode_batch_size_ = 64;
  std::vector<int64_t> encode_prompt(const std::string& prompt) const;
  std::vector<std::vector<int64_t>> encode_prompts_sorted(
      const std::vector<std::string>& prompts,
      std::vector<size_t>& sorted_to_original) const;
  void prefill_batch_chunked(
      const std::vector<std::vector<int64_t>>& sorted_prompt_ids,
      GenerationState& state,
      DeviceLogits& logits) const;
  std::string generate_one(
      const std::string& prompt,
      GenerationState& state,
      const GenerateOptions& options,
      const StreamCallback* emit,
      int stream_index,
      int chunk_size,
      const ControlCallback& should_stop,
      GenerationStats* stats = nullptr,
      const StatsCallback& on_prefill_complete = {}) const;

  struct PromptCache;
  std::shared_ptr<PromptCache> prompt_cache_;
  void prefill_cached(
      std::vector<std::vector<int64_t>>& prompt_ids,
      std::vector<size_t>& sorted_to_original,
      GenerationState& state, DeviceLogits& logits,
      const std::string& state_id, const std::string& adapter_id,
      GenerationStats& stats) const;

  std::shared_ptr<IModelBackend> model_;
  std::shared_ptr<TrieTokenizer> tokenizer_;
  std::string model_name_;
  int prefill_chunk_size_ = 128;
};

}  // namespace rwkv7_server
