#pragma once

#include "rwkv/inference/rwkv_inference_engine.hpp"
#include "rwkv/inference/text_stop_matcher.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <future>
#include <mutex>
#include <thread>

namespace rwkv7_server {

// A single GPU owner per engine (one loaded model per server/device). HTTP
// threads only enqueue work and deliver events; no network callback runs here.
struct InferenceEngine::Scheduler {
  // One JSON record per adapter request. TTFT includes admission/H2D/prefill.
  // TPOT measures sample-to-sample wall time.
  struct AdapterMetrics {
    GenerationState& state;
    int tokens = 0;
    std::chrono::steady_clock::time_point first{}, last{};
    explicit AdapterMetrics(GenerationState& s) : state(s) {}
    void token();
    ~AdapterMetrics();
  };
  static bool decode_stats_enabled();

  struct Event {
    int row;
    std::string text;
    std::optional<GenerationStats> stop_stats;
  };
  struct Request {
    GenerationState* state;
    DeviceLogits* logits;
    GenerateOptions options;
    std::unique_ptr<TextStopMatcher> text_stops;
    ControlCallback should_stop;
    std::unique_ptr<AdapterMetrics> metrics;
    int chunk_size;
    bool notify_text_stop = false;
    GenerationStats stats;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Event> events;
    std::atomic<bool> cancelled{false};
    bool done = false;
    std::exception_ptr error;
    int remaining = 0;
  };
  struct Row {
    std::shared_ptr<Request> request;
    int index = 0, step = 0, token = 0;
    int slot = -1;
    bool finished = false, completed = false;
    std::string pending, stop_tail;
    int buffered_tokens = 0;
    std::unique_ptr<SamplerPenaltyState> saved_sampler;
  };
  struct Group {
    std::vector<std::shared_ptr<Row>> rows, incoming;
    // Slot i of state/logits/sampler belongs to rows[i] in legacy mode, or to
    // rows[k]->slot in indexed slot-pool mode (zero physical state compaction).
    int capacity = 0;
    GenerationState state;
    DeviceLogits logits;
    SamplerPenaltyState sampler;
    std::vector<GenerateOptions> options;
    std::vector<int> free_slots;
    std::vector<int> active_slots;
    int pinned_prefill_slots = 0;
    bool wkv32 = false;
    bool decode_inflight = false;
    std::unique_ptr<SpeculativeDecoder> draft;
    bool draft_checked = false;
    // Measure between synchronized sampling boundaries while membership
    // stays fixed. Exclude startup and the partially completed final sweep.
    int passes = 0, first_tokens = 0, last_tokens = 0;
    std::chrono::steady_clock::time_point first_sample{}, last_sample{};
    void record_sample() {
      if (++passes <= 16) return;
      last_sample = std::chrono::steady_clock::now();
      last_tokens = 0;
      for (const auto& row : rows) last_tokens += row->step;
      if (passes == 17) {
        first_sample = last_sample;
        first_tokens = last_tokens;
      }
    }
    void discard_draft() {
      if (passes > 17)
        std::fprintf(stderr, "[decode-window] batch=%zu tokens=%d seconds=%.9f\n", rows.size(),
                     last_tokens - first_tokens,
                     std::chrono::duration<double>(last_sample - first_sample).count());
      passes = 0;
      draft.reset();
      draft_checked = false;
    }
  };
  // Multi-chunk prefill job owned by the scheduler until all prompt tokens
  // finish, eliminating per-chunk HTTP thread ping-pong fragmentation across
  // concurrent long prompts.
  struct PrefillJob {
    const std::vector<std::vector<int64_t>>* tokens = nullptr;
    GenerationState* state = nullptr;
    DeviceLogits* logits = nullptr;
    int offset = 0;
    int total_length = 0;
    int chunk_size = 0;
    int pool_slot = -1;
    std::exception_ptr error;
    std::promise<void> done;
  };
  struct PrefillPassResult {
    std::vector<std::shared_ptr<PrefillJob>> finished;
    std::vector<std::shared_ptr<PrefillJob>> rotated;
  };

  std::shared_ptr<IModelBackend> model;
  std::shared_ptr<TrieTokenizer> tokenizer;
  int device = 0;
  int max_rows;
  // Upper bound on rows x tokens of one merged prefill pass.
  int prefill_token_budget;
  bool prefill_budget_override = false;
  bool use_hybrid_varlen = false;
  std::mutex mutex;
  std::condition_variable changed;
  bool stopping = false;
  std::deque<std::shared_ptr<PrefillJob>> prefill;
  std::deque<std::shared_ptr<Request>> incoming;
  std::vector<std::unique_ptr<Group>> groups;
  std::deque<std::shared_ptr<Row>> pending_rows;
  std::shared_ptr<void> prefill_workspace, decode_workspace;
  // Scratch for merged prefill passes (rows of several requests).
  GenerationState prefill_pack;
  DeviceLogits prefill_logits;
  std::size_t arena_bytes_per_token = 0;
  std::size_t arena_bytes_per_output_row = 0;
  std::chrono::milliseconds prefill_workspace_idle_timeout{15000};
  std::size_t prefill_workspace_reclaim_threshold_bytes{256ull << 20};
  std::chrono::steady_clock::time_point last_prefill_time{};
  std::chrono::steady_clock::time_point last_large_prefill_time{};
  std::atomic<std::size_t> resident_prefill_arena_bytes{0};
  std::atomic<std::size_t> resident_prefill_lt_bytes{0};
  std::atomic<bool> active_work{false};
  std::atomic<bool> reclaim_requested{false};
  std::mutex workspace_cb_mutex;
  std::function<void()> on_workspace_released;
  std::thread worker;

  // Worker lifetime, request admission and scheduling.
  Scheduler(std::shared_ptr<IModelBackend> m, std::shared_ptr<TrieTokenizer> t, int limit,
            int prefill_chunk_size);
  ~Scheduler();
  void admit(const std::shared_ptr<Request>& req);
  void admit_pending();
  void fail(Group& group, std::exception_ptr error);
  void loop();

  // Prefill workspace, queued jobs and packed batches.
  WorkspaceFootprint resident_workspace() const;
  bool has_active_work() const;
  void set_workspace_released_callback(std::function<void()> cb);
  void request_reclaim();
  void record_prefill_workspace_usage(int rows, int T);
  void reclaim_prefill_workspace(const char* reason);
  void forward_prefill(const std::vector<std::vector<int64_t>>& tokens, GenerationState& state,
                       DeviceLogits& logits, int chunk_size = 0);
  static std::string prefill_key(const GenerationState& state);
  PrefillPassResult prefill_pass(const std::vector<std::shared_ptr<PrefillJob>>& queued);
  void prefill_single(PrefillJob& job, int T);
  void prefill_packed(const std::vector<std::shared_ptr<PrefillJob>>& picked, int rows, int T);

  // Request thread, streaming events and completion.
  GenerationStats generate(GenerationState& state, DeviceLogits& logits, const GenerateOptions& options,
                           int chunk_size, const StreamCallback& emit, const ControlCallback& should_stop,
                           const StatsCallback& on_row_stop);
  void event(Row& row, std::string text, bool stop = false);
  void flush(Row& row, bool final);
  void complete(Row& row);
  bool backpressured(Request& req);

  // State and sampler transfers, indexed pools and legacy compaction.
  void queue_state_row(const GenerationState& src, int from, GenerationState& dst, int to,
                       std::vector<DeviceCopy>& out);
  static void queue_logits_row(const DeviceLogits& src, int from, DeviceLogits& dst, int to,
                               std::vector<DeviceCopy>& out);
  void queue_export_row(Group& group, Row& row, int phys_slot, std::vector<DeviceCopy>& out);
  void queue_export(Group& group, int slot, std::vector<DeviceCopy>& out);
  void queue_slot(Group& group, int from, GenerationState& state, DeviceLogits& logits,
                  SamplerPenaltyState& sampler, int to, std::vector<DeviceCopy>& out);
  void sync_group_if_inflight(Group& group);
  void release(Group& group);
  void ensure_group_capacity(Group& group, int extra_free_needed);
  void rebuild_indexed(Group& group, bool allow_pause = false);
  void rebuild(Group& group, bool allow_pause = false);

  // Token selection, accepted prefixes and legacy decode.
  void postprocess_decoded_row(Row& row);
  void postprocess_decoded_rows(Group& group);
  void sample_decode_rows(Group& group);
  void step(Group& group);

  // Indexed decode, MTP verification and mixed prefill.
  static bool is_varlen_eligible_prefill(const PrefillJob& job);
  PrefillPassResult step_hybrid(Group& group,
                                const std::vector<std::shared_ptr<PrefillJob>>& eligible_prefills);
};

}  // namespace rwkv7_server
