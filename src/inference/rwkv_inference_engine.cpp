#include "rwkv/inference/rwkv_inference_engine.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <thread>
#include <unordered_set>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <list>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string_view>
#include <stdexcept>

#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv/inference/text_stop_matcher.hpp"
#include "rwkv/inference/prefix_cache_pool.hpp"
#include "rwkv/inference/utf8.hpp"
#include "rwkv/inference/rwkv_sampler.hpp"

namespace rwkv7_server {
namespace {

bool decode_stats_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("RWKV_DECODE_STATS");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

// One JSON record per adapter request. TTFT includes admission/H2D/prefill;
// TPOT measures sample-to-sample wall time.
struct AdapterMetrics {
  GenerationState &state;
  int tokens = 0;
  std::chrono::steady_clock::time_point first{}, last{};
  explicit AdapterMetrics(GenerationState &s) : state(s) {}
  void token() {
    if (!state.adapter)
      return;
    last = std::chrono::steady_clock::now();
    if (!tokens)
      first = last;
    ++tokens;
  }
  ~AdapterMetrics() {
    if (!state.adapter || !tokens)
      return;
    Json::Value m;
    m["event"] = "miss_request_metrics";
    m["adapter_version"] = state.adapter->package->version;
    m["gpu_cache"] = state.adapter_cold ? "cold" : "hot";
    m["h2d_ms"] = state.adapter_h2d_ms;
    m["ttft_ms"] =
        std::chrono::duration<double, std::milli>(first - state.request_started)
            .count();
    m["tpot_ms"] =
        tokens > 1
            ? std::chrono::duration<double, std::milli>(last - first).count() /
                  (tokens - 1)
            : 0;
    m["sample_steps"] = tokens;
    Json::StreamWriterBuilder w;
    w["indentation"] = "";
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::clog << Json::writeString(w, m) << '\n';
  }
};

void mark_interrupted(InferenceEngine::GenerationStats& stats) {
  stats.stopped = true;
  for (auto& reason : stats.finish_reasons) {
    if (reason == "length") reason = "stop";
  }
}

struct ThinkPromptConfig {
  const char* header = "<think></think";
  const char* user_msg_footer = "";
  bool force_reasoning = false;
};

ThinkPromptConfig think_prompt_config(ThinkType think_type) {
  switch (think_type) {
    case ThinkType::None:
      return {"", "", false};
    case ThinkType::Fast:
      return {"<think></think", "", false};
    case ThinkType::Free:
      return {"<think", "", true};
    case ThinkType::PreferChinese:
      return {"<think>\xE5\x97\xAF", "", true};
    case ThinkType::En:
      return {"<think", " (think)", true};
    case ThinkType::EnShort:
      return {"<think", " (think a bit)", true};
    case ThinkType::EnLong:
      return {"<think", " (think a lot)", true};
  }
  return {"<think></think", "", false};
}


}  // namespace

struct InferenceEngine::PromptCache {
  PrefixRowLayout layout;
  std::mutex mutex;
  PrefixCachePool index;
  static constexpr size_t key_bytes = 65;  // effective_model_key is hex SHA-256
  PromptCache(PrefixCacheCapacity capacity, const IModelBackend& model)
      : layout(capacity.ram || capacity.vram ? model.prefix_row_layout() : PrefixRowLayout{}),
        index(capacity, layout.bytes() + key_bytes + size_t(model.vocab_size()) * sizeof(float)) {
    std::clog << "Prefix cache VRAM=" << capacity.vram << " RAM=" << capacity.ram
              << " entry_bytes=" << index.entry_bytes() << " slots=" << index.capacity() << '\n';
  }

  void transfer(unsigned char* slot, bool gpu, GenerationState& state, size_t row,
                float* logits, size_t vocab, bool save) {
    // Legacy-stream 2D copies + cudaStreamSynchronize(nullptr) must not run
    // while another workspace captures. Callers hold cache.mutex; capture is
    // always taken under cache.mutex on this path.
    [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
    char key[key_bytes]{};
    if (save) {
      if (state.effective_key.size() >= key_bytes) throw std::runtime_error("invalid effective key");
      state.effective_key.copy(key, key_bytes);
      copy_cache_bytes(slot, gpu, key, false, key_bytes);
    } else {
      copy_cache_bytes(key, false, slot, gpu, key_bytes);
      state.effective_key.assign(key);
      state.advanced = true;
    }
    slot += key_bytes;
    const size_t stride = state_row_stride(state);
    const auto kind = gpu ? cudaMemcpyDeviceToDevice
                          : (save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
    auto field = [&](void* base, size_t width, size_t blocks, size_t available) {
      if (!width || !blocks) return;
      if (row >= stride || available / stride != width * blocks)
        throw std::runtime_error("prefix cache state shape mismatch");
      auto* first = static_cast<unsigned char*>(base) + row * width;
      if (save) {
        check_cache_copy(cudaMemcpy2DAsync(slot, width, first, stride * width, width, blocks, kind, nullptr));
      } else {
        check_cache_copy(cudaMemcpy2DAsync(first, stride * width, slot, width, width, blocks, kind, nullptr));
      }
      slot += width * blocks;
    };
    field(state.shift.p, layout.shift_width, layout.shift_blocks, state.shift.n * sizeof(half));
    if (state.wkv32)
      field(state.wkv_state32.p, layout.wkv_width, layout.wkv_blocks, state.wkv_state32.n * sizeof(float));
    else
      field(state.wkv_state.p, layout.wkv_width, layout.wkv_blocks, state.wkv_state.n * sizeof(half));
    field(state.elapsed.p, layout.elapsed_bytes, 1, state.elapsed.n * sizeof(int));
    if (logits) {
      if (save) copy_cache_bytes(slot, gpu, logits, true, vocab * sizeof(float));
      else copy_cache_bytes(logits, true, slot, gpu, vocab * sizeof(float));
    }
    check_cache_copy(cudaStreamSynchronize(nullptr));
  }
};

void InferenceEngine::prefill_cached(
    std::vector<std::vector<int64_t>>& prompt_ids,
    std::vector<size_t>& sorted_to_original,
    GenerationState& state, DeviceLogits& logits,
    const std::string& state_id, const std::string& adapter_id,
    GenerationStats& stats) const {
  if (state.advanced) {
    throw std::runtime_error("prompt cache requires an initial request state");
  }
  const auto initial_identity = state.initial_state_identity;
  const auto adapter_identity = state.adapter_identity;
  auto& cache = *prompt_cache_;
  const size_t count = prompt_ids.size();
  std::unique_lock<std::mutex> lock(cache.mutex);
  std::vector<size_t> offsets(count, 0), order(count);
  // Length-prefixed fields avoid ambiguous namespace concatenations.
  std::string identity;
  for (const auto &part : {state_id, adapter_id, initial_identity, adapter_identity,
                           std::string(state.wkv32 ? "fp32" : "fp16")})
    identity += std::to_string(part.size()) + ":" + part;
  for (size_t i = 0; i < count; ++i) {
    offsets[i] = cache.index.length(cache.index.find(identity, prompt_ids[i], false));
    stats.cached_prompt_tokens += static_cast<int>(offsets[i]);
  }
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return prompt_ids[a].size() - offsets[a] > prompt_ids[b].size() - offsets[b];
  });
  // Full hits occupy the inactive tail and supply their cached terminal logits.
  logits.rows = static_cast<int>(count);
  logits.vocab_size = model_->vocab_size();
  {
    [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
    logits.values.resize(count * logits.vocab_size, "prompt cache batch logits");
  }
  std::vector<std::vector<int64_t>> remaining, reordered;
  std::vector<size_t> original;
  for (size_t row = 0; row < count; ++row) {
    const auto i = order[row];
    const auto hit = cache.index.find(identity, prompt_ids[i]);
    if (hit != PrefixCachePool::none) {
      const bool need_logits = offsets[i] == prompt_ids[i].size() || cache.index.needs_promotion(hit);
      auto* last = need_logits ? logits.values.p + row * logits.vocab_size : nullptr;
      cache.transfer(cache.index.data(hit), cache.index.gpu(hit), state, row, last, logits.vocab_size, false);
      cache.index.promote(hit, [&](unsigned char* hot) {
        cache.transfer(hot, true, state, row, last, logits.vocab_size, true);
      });
    }
    remaining.emplace_back(prompt_ids[i].begin() + offsets[i], prompt_ids[i].end());
    reordered.push_back(std::move(prompt_ids[i]));
    original.push_back(sorted_to_original[i]);
  }
  lock.unlock();
  prompt_ids = std::move(reordered);
  sorted_to_original = std::move(original);
  prefill_batch_chunked(remaining, state, logits);

  // Snapshot before any sampling/decode can mutate the prompt state.
  for (size_t row = 0; row < count; ++row) {
    std::lock_guard<std::mutex> guard(cache.mutex);
    cache.index.put(identity, prompt_ids[row], [&](unsigned char* slot, bool gpu) {
      cache.transfer(slot, gpu, state, row, logits.values.p + row * logits.vocab_size, logits.vocab_size, true);
    });
  }
}

// A single GPU owner per engine (one loaded model per server/device). HTTP
// threads only enqueue work and deliver events; no network callback runs here.
struct InferenceEngine::Scheduler {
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
                     last_tokens - first_tokens, std::chrono::duration<double>(last_sample - first_sample).count());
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

  Scheduler(std::shared_ptr<IModelBackend> m, std::shared_ptr<TrieTokenizer> t, int limit,
            int prefill_chunk_size)
      : model(std::move(m)), tokenizer(std::move(t)), max_rows(limit),
        prefill_token_budget(std::max(4096, 4 * prefill_chunk_size)),
        use_hybrid_varlen(model && model->supports_varlen_forward()) {
    if (const char* env = std::getenv("RWKV_PREFILL_TOKEN_BUDGET"); env && *env) {
      const int v = std::atoi(env);
      if (v >= prefill_chunk_size) {
        prefill_token_budget = v;
        prefill_budget_override = true;
      }
    }
    if (const char* env = std::getenv("RWKV_HYBRID_VARLEN"); env && *env) {
      if (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
        use_hybrid_varlen = false;
      }
    }
    if (const char* env = std::getenv("RWKV_PREFILL_WORKSPACE_IDLE_MS"); env && *env) {
      const int ms = std::atoi(env);
      if (ms > 0) prefill_workspace_idle_timeout = std::chrono::milliseconds(ms);
    }
    if (const char* env = std::getenv("RWKV_PREFILL_WORKSPACE_RECLAIM_MB"); env && *env) {
      const int mb = std::atoi(env);
      if (mb >= 0) prefill_workspace_reclaim_threshold_bytes = static_cast<std::size_t>(mb) << 20;
    }
    const auto cap = model->query_prefill_capacity(prefill_chunk_size);
    arena_bytes_per_token = cap.arena_bytes_per_token;
    arena_bytes_per_output_row = cap.arena_bytes_per_output_row;
    rwkv7_fast_v4::check_cuda(cudaGetDevice(&device), "get scheduler device");
    worker = std::thread([this] { loop(); });
  }
  ~Scheduler() {
    { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
    changed.notify_all();
    worker.join();
  }

  WorkspaceFootprint resident_workspace() const {
    return {
        resident_prefill_arena_bytes.load(std::memory_order_acquire),
        resident_prefill_lt_bytes.load(std::memory_order_acquire),
    };
  }

  bool has_active_work() const {
    return active_work.load(std::memory_order_acquire);
  }

  void set_workspace_released_callback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(workspace_cb_mutex);
    on_workspace_released = std::move(cb);
  }

  void request_reclaim() {
    reclaim_requested.store(true, std::memory_order_release);
    changed.notify_one();
  }

  void record_prefill_workspace_usage(int rows, int T) {
    const auto fp = model->workspace_footprint(prefill_workspace);
    resident_prefill_arena_bytes.store(fp.arena_bytes, std::memory_order_release);
    resident_prefill_lt_bytes.store(fp.lt_workspace_bytes, std::memory_order_release);
    const auto now = std::chrono::steady_clock::now();
    last_prefill_time = now;
    const std::size_t pass_arena_bytes = arena_bytes_per_token > 0
        ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(T) * arena_bytes_per_token +
              static_cast<std::size_t>(rows) * arena_bytes_per_output_row
        : fp.arena_bytes;
    if (pass_arena_bytes + fp.lt_workspace_bytes >= prefill_workspace_reclaim_threshold_bytes) {
      last_large_prefill_time = now;
    }
  }

  void reclaim_prefill_workspace(const char* reason) {
    if (!prefill_workspace) return;
    const auto fp = model->workspace_footprint(prefill_workspace);
    // Clear resident counters before freeing device memory so concurrent admission
    // checks never count freed VRAM alongside stale resident arena capacity.
    resident_prefill_arena_bytes.store(0, std::memory_order_release);
    resident_prefill_lt_bytes.store(0, std::memory_order_release);
    prefill_workspace.reset();
    last_prefill_time = {};
    last_large_prefill_time = {};
    std::printf(
        "[Scheduler] reclaimed prefill_workspace reason=%s arena_bytes=%zu lt_workspace_bytes=%zu total_bytes=%zu\n",
        reason,
        fp.arena_bytes,
        fp.lt_workspace_bytes,
        fp.total_bytes());
    std::fflush(stdout);
    std::function<void()> cb;
    {
      std::lock_guard<std::mutex> lock(workspace_cb_mutex);
      cb = on_workspace_released;
    }
    if (cb) {
      cb();
    }
  }

  void forward_prefill(const std::vector<std::vector<int64_t>>& tokens,
                       GenerationState& state, DeviceLogits& logits,
                       int chunk_size = 0) {
    if (tokens.empty() || state.batch_size != static_cast<int>(tokens.size()))
      throw std::runtime_error("state batch size mismatch");
    for (const auto& row : tokens) {
      if (row.empty() || row.size() != tokens.front().size())
        throw std::runtime_error("all token batches must share the same positive length");
    }
    auto job = std::make_shared<PrefillJob>();
    job->tokens = &tokens;
    job->state = &state;
    job->logits = &logits;
    job->offset = 0;
    job->total_length = static_cast<int>(tokens.front().size());
    job->chunk_size = chunk_size > 0 ? chunk_size : job->total_length;
    auto result = job->done.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (stopping) throw std::runtime_error("scheduler is shutting down");
      prefill.push_back(job);
      active_work.store(true, std::memory_order_release);
    }
    changed.notify_one();
    result.get();
  }

  // Moves one recurrent-state row without identity metadata. The default
  // backend path goes through copy_state_slice, which rewrites the
  // destination's identity, so restore it here.
  void queue_state_row(const GenerationState& src, int from, GenerationState& dst, int to,
                       std::vector<DeviceCopy>& out) {
    auto adapter = dst.adapter;
    auto lease = dst.adapter_gpu;
    auto key = dst.effective_key;
    auto identity = dst.adapter_identity;
    auto initial = dst.initial_state_identity;
    const bool advanced = dst.advanced;
    const auto restore = [&] {
      dst.adapter = std::move(adapter);
      dst.adapter_gpu = std::move(lease);
      dst.effective_key = std::move(key);
      dst.adapter_identity = std::move(identity);
      dst.initial_state_identity = std::move(initial);
      dst.advanced = advanced;
    };
    dst.advanced = false;
    try {
      model->append_state_row_copies(src, from, dst, to, out);
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  static void queue_logits_row(const DeviceLogits& src, int from, DeviceLogits& dst, int to,
                               std::vector<DeviceCopy>& out) {
    const std::size_t vocab = static_cast<std::size_t>(src.vocab_size);
    if (src.vocab_size <= 0 || dst.vocab_size != src.vocab_size || from < 0 || to < 0 ||
        (from + 1) * vocab > src.values.n || (to + 1) * vocab > dst.values.n)
      throw std::runtime_error("logits row copy exceeds buffer");
    out.push_back({src.values.p + from * vocab, dst.values.p + to * vocab, vocab * sizeof(float)});
  }

  static std::string prefill_key(const GenerationState& state) {
    return state.adapter_identity + '\n' + state.initial_state_identity + '\n' +
           std::to_string(reinterpret_cast<std::uintptr_t>(state.adapter_gpu.get())) +
           (state.wkv32 ? "\nfp32" : "\nfp16");
  }
  struct PrefillPassResult {
    std::vector<std::shared_ptr<PrefillJob>> finished;
    std::vector<std::shared_ptr<PrefillJob>> rotated;
  };
  // One forward for queued prefill chunks (at most one pass between decode
  // steps). Multi-chunk prompts remain owned by the scheduler across chunks,
  // packing all compatible concurrent prompts into full Tensor Core sweeps
  // without HTTP thread ping-pong. Unfinished jobs rotate to the back of the
  // prefill queue so concurrent multi-chunk requests advance together instead
  // of staggering early arrivals into fragmented decode waves.
  PrefillPassResult prefill_pass(
      const std::vector<std::shared_ptr<PrefillJob>>& queued) {
    const auto& head = queued.front();
    const int T = std::min(head->chunk_size, head->total_length - head->offset);
    const auto key = prefill_key(*head->state);
    std::vector<std::shared_ptr<PrefillJob>> picked{head};
    int rows = head->state->batch_size;
    for (std::size_t i = 1; i < queued.size(); ++i) {
      const auto& job = queued[i];
      const int n = job->state->batch_size;
      const int job_t = std::min(job->chunk_size, job->total_length - job->offset);
      if (job_t != T || rows + n > max_rows || (rows + n) * T > prefill_token_budget ||
          prefill_key(*job->state) != key)
        continue;
      picked.push_back(job);
      rows += n;
    }
    if (picked.size() == 1) {
      prefill_single(*head, T);
    } else {
      prefill_packed(picked, rows, T);
    }
    PrefillPassResult result;
    for (const auto& job : picked) {
      if (job->error) {
        result.finished.push_back(job);
      } else {
        job->offset += T;
        if (job->offset >= job->total_length)
          result.finished.push_back(job);
        else
          result.rotated.push_back(job);
      }
    }
    return result;
  }

  void prefill_single(PrefillJob& job, int T) {
    try {
      auto& logits = *job.logits;
      logits.backend_workspace = std::move(prefill_workspace);
      try {
        if (job.offset == 0 && T == job.total_length) {
          model->forward_prefill(*job.tokens, *job.state, logits);
        } else {
          std::vector<std::vector<int64_t>> slice;
          slice.reserve(job.tokens->size());
          for (const auto& row : *job.tokens) {
            slice.emplace_back(row.begin() + job.offset, row.begin() + job.offset + T);
          }
          model->forward_prefill(slice, *job.state, logits);
        }
      } catch (...) {
        prefill_workspace = std::move(logits.backend_workspace);
        record_prefill_workspace_usage(static_cast<int>(job.tokens->size()), T);
        throw;
      }
      prefill_workspace = std::move(logits.backend_workspace);
      record_prefill_workspace_usage(static_cast<int>(job.tokens->size()), T);
    } catch (...) {
      job.error = std::current_exception();
    }
  }

  void prefill_packed(const std::vector<std::shared_ptr<PrefillJob>>& picked, int rows, int T) {
    try {
      const auto& lead = *picked.front()->state;
      if (prefill_pack.batch_size == 0 || state_row_stride(prefill_pack) < rows ||
          prefill_pack.wkv32 != lead.wkv32) {
        const int capacity = std::max(rows, std::min(max_rows, 2 * state_row_stride(prefill_pack)));
        prefill_pack = {};
        prefill_pack = model->create_state(capacity);
        prefill_pack.row_capacity = capacity;
      }
      auto& pack = prefill_pack;
      pack.batch_size = rows;
      pack.adapter = lead.adapter;
      pack.adapter_gpu = lead.adapter_gpu;
      pack.adapter_identity = lead.adapter_identity;
      pack.initial_state_identity = lead.initial_state_identity;
      pack.effective_key.clear();
      pack.advanced = false;
      pack.row_adapters.reset();
      std::vector<DeviceCopy> gather, scatter;
      std::vector<std::vector<int64_t>> tokens;
      tokens.reserve(static_cast<std::size_t>(rows));
      const auto now = std::chrono::steady_clock::now();
      int slot = 0;
      for (const auto& job : picked) {
        auto& state = *job->state;
        if (state.request_started == std::chrono::steady_clock::time_point{})
          state.request_started = now;
        for (int r = 0; r < state.batch_size; ++r, ++slot) {
          queue_state_row(state, r, pack, slot, gather);
          const auto& src_row = (*job->tokens)[static_cast<std::size_t>(r)];
          tokens.emplace_back(src_row.begin() + job->offset,
                              src_row.begin() + job->offset + T);
        }
      }
      model->run_device_copies({gather});
      prefill_logits.backend_workspace = std::move(prefill_workspace);
      try {
        model->forward_prefill(tokens, pack, prefill_logits);
      } catch (...) {
        prefill_workspace = std::move(prefill_logits.backend_workspace);
        record_prefill_workspace_usage(rows, T);
        throw;
      }
      prefill_workspace = std::move(prefill_logits.backend_workspace);
      record_prefill_workspace_usage(rows, T);
      slot = 0;
      for (const auto& job : picked) {
        auto& state = *job->state;
        // Same check forward_prefill applies to a state it continues.
        if (state.advanced && state.effective_key != pack.effective_key) {
          job->error = std::make_exception_ptr(std::runtime_error(
              "incompatible model/adapter/initial-state cache identity"));
          slot += state.batch_size;
          continue;
        }
        const bool final_chunk = (job->offset + T >= job->total_length);
        auto& logits = *job->logits;
        if (final_chunk) {
          logits.rows = state.batch_size;
          logits.vocab_size = prefill_logits.vocab_size;
          logits.values.resize(static_cast<std::size_t>(logits.rows) * logits.vocab_size,
                               "allocate prefill logits");
        }
        for (int r = 0; r < state.batch_size; ++r, ++slot) {
          queue_state_row(pack, slot, state, r, scatter);
          if (final_chunk)
            queue_logits_row(prefill_logits, slot, logits, r, scatter);
        }
        state.effective_key = pack.effective_key;
        state.adapter_identity = pack.adapter_identity;
        state.advanced = true;
      }
      model->run_device_copies({scatter});
    } catch (...) {
      for (const auto& job : picked)
        if (!job->error) job->error = std::current_exception();
    }
    // The scratch outlives the pass; do not pin the adapter lease with it.
    prefill_pack.adapter.reset();
    prefill_pack.adapter_gpu.reset();
  }

  GenerationStats generate(GenerationState& state, DeviceLogits& logits,
      const GenerateOptions& options, int chunk_size, const StreamCallback& emit,
      const ControlCallback& should_stop, const StatsCallback& on_row_stop) {
    if (state.batch_size != logits.rows || logits.rows <= 0)
      throw std::invalid_argument("continuous decode state/logits shape mismatch");
    // Validate before admitting the request so one bad request cannot fail its peers.
    if (!(options.temperature >= 0.001 && options.temperature <= 1000))
      throw std::invalid_argument("temperature must be in [0.001, 1000]");
    auto req = std::make_shared<Request>();
    req->state = &state;
    req->logits = &logits;
    req->options = options;
    req->text_stops = std::make_unique<TextStopMatcher>(options.stop.value_or(std::vector<std::string>{}));
    req->should_stop = should_stop;
    req->metrics = std::make_unique<AdapterMetrics>(state);
    req->chunk_size = chunk_size;
    req->notify_text_stop = bool(on_row_stop);
    req->remaining = logits.rows;
    req->stats.finish_reasons.assign(logits.rows, "length");
    req->stats.matched_stops.resize(logits.rows);
    std::exception_ptr callback_error;
    bool accepting = true;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (stopping) throw std::runtime_error("scheduler is shutting down");
      incoming.push_back(req);
      active_work.store(true, std::memory_order_release);
    }
    changed.notify_one();
    // Keep state/logits alive even if a callback throws. Cancellation is observed
    // by the owner before the next step, then all resident rows are exported.
    for (;;) {
      std::deque<Event> events;
      bool done;
      {
        std::unique_lock<std::mutex> lock(req->mutex);
        req->changed.wait_for(lock, std::chrono::milliseconds(10), [&] {
          return req->done || !req->events.empty();
        });
        events.swap(req->events);
        done = req->done;
      }
      changed.notify_one();
      try {
        if (!callback_error) {
          for (const auto& event : events) {
            if (event.stop_stats && on_row_stop) on_row_stop(*event.stop_stats);
            if (accepting && emit && !emit(event.row, event.text)) {
              accepting = false; req->cancelled = true;
            }
          }
        }
      } catch (...) { callback_error = std::current_exception(); req->cancelled = true; }
      if (done) break;
    }
    if (callback_error) std::rethrow_exception(callback_error);
    if (req->error) std::rethrow_exception(req->error);
    if (req->cancelled) mark_interrupted(req->stats);
    return req->stats;
  }

  void event(Row& row, std::string text, bool stop = false) {
    auto& req = *row.request;
    std::lock_guard<std::mutex> lock(req.mutex);
    req.events.push_back({row.index, std::move(text),
                         stop ? std::optional<GenerationStats>(req.stats) : std::nullopt});
    req.changed.notify_one();
  }
  void flush(Row& row, bool final) {
    auto text = take_complete_utf8(row.pending, final);
    row.buffered_tokens = 0;
    if (!text.empty()) event(row, std::move(text));
  }

  // Copies a row's slot back to its request (state + terminal logits).
  void queue_export_row(Group& group, Row& row, int phys_slot, std::vector<DeviceCopy>& out) {
    auto& dst = *row.request->state;
    const bool advanced = dst.advanced || group.state.advanced;
    queue_state_row(group.state, phys_slot, dst, row.index, out);
    dst.advanced = advanced;
    queue_logits_row(group.logits, phys_slot, *row.request->logits, row.index, out);
    if (dst.batch_size == 1) dst.text_stop_tail = row.stop_tail;
  }
  void queue_export(Group& group, int slot, std::vector<DeviceCopy>& out) {
    queue_export_row(group, *group.rows[static_cast<std::size_t>(slot)], slot, out);
  }
  // Moves slot `from` of the group into slot `to` of the given buffers.
  void queue_slot(Group& group, int from, GenerationState& state, DeviceLogits& logits,
                  SamplerPenaltyState& sampler, int to, std::vector<DeviceCopy>& out) {
    queue_state_row(group.state, from, state, to, out);
    queue_logits_row(group.logits, from, logits, to, out);
    append_sampler_row_copies(group.sampler, from, sampler, to, out);
  }
  void complete(Row& row) {
    if (row.completed) return;
    row.completed = true;
    auto& req = *row.request;
    if (req.cancelled) mark_interrupted(req.stats);
    flush(row, true);
    if (req.stats.finish_reasons[row.index] == "stop" && !req.cancelled &&
        (req.notify_text_stop || req.stats.matched_stops[row.index].empty()))
      event(row, {}, true);
    if (--req.remaining == 0) {
      req.metrics.reset();
      req.stats.decode_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - req.start).count();
      if (decode_stats_enabled())
        std::fprintf(stderr, "[decode-request] batch=%zu tokens=%d seconds=%.9f\n",
                     req.stats.finish_reasons.size(), int(req.stats.generated_tokens), req.stats.decode_seconds);
      std::lock_guard<std::mutex> lock(req.mutex);
      req.done = true;
      req.changed.notify_one();
    }
  }

  bool backpressured(Request& req) {
    // The mutex also protects the event queue from the HTTP consumer.
    std::lock_guard<std::mutex> lock(req.mutex);
    return req.events.size() >= 128;
  }

  void sync_group_if_inflight(Group& group) {
    if (group.decode_inflight) {
      group.logits.backend_workspace = decode_workspace;
      model->sync_decode(group.logits);
      group.decode_inflight = false;
    }
  }

  void release(Group& group) {
    sync_group_if_inflight(group);
    group.discard_draft();
    group.rows.clear();
    group.options.clear();
    group.free_slots.clear();
    group.active_slots.clear();
    group.pinned_prefill_slots = 0;
    group.state = {};
    group.logits = {};
    group.sampler = {};
    group.capacity = 0;
  }

  void ensure_group_capacity(Group& group, int extra_free_needed) {
    if (static_cast<int>(group.free_slots.size()) >= extra_free_needed) return;
    sync_group_if_inflight(group);
    const int vocab = model->vocab_size();
    const int used = group.capacity - static_cast<int>(group.free_slots.size());
    const int min_cap = used + extra_free_needed;
    const int target_cap = std::max(min_cap, std::min(max_rows, std::max(4, 2 * group.capacity)));
    GenerationState grown_state = model->create_state(target_cap);
    grown_state.row_capacity = target_cap;
    grown_state.batch_size = target_cap;
    DeviceLogits grown_logits;
    grown_logits.rows = target_cap;
    grown_logits.vocab_size = vocab;
    grown_logits.values.resize(static_cast<std::size_t>(target_cap) * vocab, "allocate slot pool logits");
    SamplerPenaltyState grown_sampler = make_sampler_penalties(vocab, target_cap);

    if (group.capacity > 0) {
      std::vector<char> is_free(static_cast<std::size_t>(group.capacity), 0);
      for (int s : group.free_slots) {
        if (s >= 0 && s < group.capacity) is_free[static_cast<std::size_t>(s)] = 1;
      }
      std::vector<DeviceCopy> moves;
      for (int s = 0; s < group.capacity; ++s) {
        if (is_free[static_cast<std::size_t>(s)]) continue;
        queue_slot(group, s, grown_state, grown_logits, grown_sampler, s, moves);
      }
      model->run_device_copies({moves});
    }
    grown_logits.backend_workspace = std::move(group.logits.backend_workspace);
    grown_state.row_adapters = std::move(group.state.row_adapters);
    grown_state.advanced = group.state.advanced;
    grown_state.effective_key = group.state.effective_key;
    for (int s = target_cap - 1; s >= group.capacity; --s) {
      group.free_slots.push_back(s);
    }
    group.state = std::move(grown_state);
    group.logits = std::move(grown_logits);
    group.sampler = std::move(grown_sampler);
    group.capacity = target_cap;
  }

  // Zero-compaction slot-pool rebuild: finished/paused rows export and return
  // their slots to `free_slots`; arrivals claim free slots; surviving rows
  // NEVER move (0 state/logits/sampler D2D copies, 100% bucketed CUDA Graph hits).
  void rebuild_indexed(Group& group, bool allow_pause = false) {
    std::vector<std::shared_ptr<Row>> kept_rows, leaving, paused, arrivals;
    std::vector<int> freed_slots;
    std::vector<DeviceCopy> exports, appends;
    bool changed = false;
    kept_rows.reserve(group.rows.size() + group.incoming.size());
    for (auto& row_ptr : group.rows) {
      auto& row = *row_ptr;
      if (row.completed) {
        if (row.slot >= 0) {
          freed_slots.push_back(row.slot);
          row.slot = -1;
        }
        changed = true;
        continue;
      }
      if (row.request->cancelled) row.finished = true;
      if (row.finished) {
        queue_export_row(group, row, row.slot, exports);
        freed_slots.push_back(row.slot);
        row.slot = -1;
        leaving.push_back(row_ptr);
      } else if (allow_pause && backpressured(*row.request)) {
        queue_export_row(group, row, row.slot, exports);
        row.saved_sampler = std::make_unique<SamplerPenaltyState>(
            make_sampler_penalties(model->vocab_size()));
        append_sampler_row_copies(group.sampler, row.slot, *row.saved_sampler, 0, exports);
        freed_slots.push_back(row.slot);
        row.slot = -1;
        paused.push_back(row_ptr);
      } else {
        kept_rows.push_back(row_ptr);
      }
    }
    for (auto& row : group.incoming) {
      if (row->request->cancelled || row->request->options.max_tokens <= 0) {
        complete(*row);
      } else {
        arrivals.push_back(row);
      }
    }
    if (!changed && leaving.empty() && paused.empty() && arrivals.empty()) {
      group.incoming.clear();
      return;
    }

    // A changed row order invalidates private KV rings and verified prefixes.
    group.discard_draft();
    const int avail_after_free =
        static_cast<int>(group.free_slots.size() + freed_slots.size());
    const bool needs_grow = static_cast<int>(arrivals.size()) > avail_after_free;
    if (needs_grow || !exports.empty() || !appends.empty() || !arrivals.empty()) {
      sync_group_if_inflight(group);
    }
    if (needs_grow && !exports.empty()) {
      // Finish exports before growing/replacing group buffers.
      model->run_device_copies({exports});
      exports.clear();
    }
    for (int s : freed_slots) group.free_slots.push_back(s);
    if (!arrivals.empty()) {
      ensure_group_capacity(group, static_cast<int>(arrivals.size()));
      for (auto& row_ptr : arrivals) {
        const int slot = group.free_slots.back();
        group.free_slots.pop_back();
        row_ptr->slot = slot;
        auto& request = *row_ptr->request;
        queue_state_row(*request.state, row_ptr->index, group.state, slot, appends);
        queue_logits_row(*request.logits, row_ptr->index, group.logits, slot, appends);
        if (row_ptr->saved_sampler) {
          append_sampler_row_copies(*row_ptr->saved_sampler, 0, group.sampler, slot, appends);
        } else {
          append_sampler_row_reset(group.sampler, slot, appends);
        }
        kept_rows.push_back(row_ptr);
      }
    }
    if (!exports.empty() || !appends.empty()) {
      model->run_device_copies({exports, appends});
    }
    group.incoming.clear();
    for (auto& row : arrivals) row->saved_sampler.reset();
    for (auto& row : leaving) complete(*row);
    for (auto& row : paused) pending_rows.push_back(row);
    if (kept_rows.empty() && group.pinned_prefill_slots == 0) {
      group.rows.clear();
      group.active_slots.clear();
      group.options.clear();
      return;
    }

    group.rows = std::move(kept_rows);
    group.active_slots.clear();
    group.active_slots.reserve(group.rows.size());
    group.options.clear();
    group.options.reserve(group.rows.size());
    auto adapters = std::move(group.state.row_adapters);
    if (!adapters) adapters = std::make_shared<RowAdapters>();
    adapters->leases.clear();
    adapters->scales.clear();
    for (const auto& row : group.rows) {
      group.active_slots.push_back(row->slot);
      group.options.push_back(row->request->options);
      auto& owner = *row->request->state;
      if (owner.adapter && !owner.adapter_gpu) model->prepare_adapter(owner);
      adapters->leases.push_back(owner.adapter ? owner.adapter_gpu : nullptr);
      adapters->scales.push_back(owner.adapter ? owner.adapter->scale : 0.0f);
    }
    adapters->dirty = true;
    group.state.row_adapters = std::move(adapters);
    group.state.adapter.reset();
    group.state.adapter_gpu.reset();
    group.state.adapter_identity.clear();
    group.state.advanced = false;
  }

  static bool is_varlen_eligible_prefill(const PrefillJob& job) {
    return job.state != nullptr && job.state->batch_size == 1 &&
           !job.state->adapter && job.state->initial_state_identity == "zero";
  }

  void postprocess_decoded_row(Row& row) {
    auto& req = *row.request;
    const auto& o = req.options;
    const auto decoded = tokenizer->decode(row.token);
    row.pending += decoded;
    ++row.buffered_tokens;
    if (o.stop) {
      auto matched = req.text_stops->append(row.stop_tail, decoded);
      if (!matched.empty()) {
        req.stats.matched_stops[row.index] = std::move(matched);
        req.stats.finish_reasons[row.index] = "stop";
        row.stop_tail.clear();
      }
    }
    if (req.chunk_size > 0 && (row.step == 1 || row.buffered_tokens >= req.chunk_size))
      flush(row, false);
    if (row.step >= req.options.max_tokens ||
        req.stats.finish_reasons[row.index] == "stop")
      row.finished = true;
  }

  void postprocess_decoded_rows(Group& group) {
    for (auto& row : group.rows) postprocess_decoded_row(*row);
  }

  // A miss already owns its sampled token and penalty update. Hold it until
  // all other rows have exhausted their accepted prefixes, then verify once.
  void sample_decode_rows(Group& group) {
    std::vector<int> active;
    for (int i = 0; i < static_cast<int>(group.rows.size()); ++i) active.push_back(i);
    bool first_pass = true;
    while (!active.empty()) {
      std::vector<int> steps, slots;
      std::vector<GenerateOptions> options;
      const bool subset = active.size() != group.rows.size();
      for (int i : active) {
        steps.push_back(group.rows[i]->step);
        if (subset) {
          slots.push_back(group.rows[i]->slot);
          options.push_back(group.options[i]);
        }
      }
      group.logits.backend_workspace = decode_workspace;
      const auto tokens = sample_rows_indexed(
          group.logits, group.sampler, subset ? slots : group.active_slots,
          subset ? options : group.options, steps, model->decode_stream(group.logits));
      group.decode_inflight = false;
      if (first_pass && decode_stats_enabled()) group.record_sample();
      first_pass = false;
      bool accepted = false;
      std::unordered_set<Request*> sampled;
      std::vector<int> next;
      for (std::size_t j = 0; j < active.size(); ++j) {
        const int i = active[j];
        auto& row = *group.rows[i];
        auto& req = *row.request;
        if (sampled.insert(&req).second) req.metrics->token();
        const auto& o = req.options;
        row.token = tokens[j];
        if (req.cancelled) {
          row.finished = true;
          continue;
        }
        if (!o.stop && std::find(o.stop_tokens.begin(), o.stop_tokens.end(), row.token) != o.stop_tokens.end()) {
          req.stats.stop_token = true;
          req.stats.finish_reasons[row.index] = "stop";
          row.finished = true;
          continue;
        }
        ++row.step;
        ++req.stats.generated_tokens;
        if (group.draft && group.rows.size() > 1 &&
            group.draft->accept(i, row.token, row.slot, group.state, group.logits)) {
          accepted = true;
          postprocess_decoded_row(row);
          if (!row.finished) next.push_back(i);
        }
      }
      if (accepted) group.draft->sync_accepted();
      active.swap(next);
    }
    rebuild_indexed(group);
  }

  // Unified indexed decode + 1D varlen hybrid prefill/decode step.
  // - Ordinary decode uses indexed graphs. MTP verifies private prefixes in batches.
  // - When eligible prefill chunks are queued, arbitrary-length chunks (including
  //   short tails) piggyback onto active decode rows in ONE 32-layer weight sweep.
  PrefillPassResult step_hybrid(
      Group& group, const std::vector<std::shared_ptr<PrefillJob>>& eligible_prefills) {
    PrefillPassResult prefill_res;
    rebuild_indexed(group, true);

    // 1) Sample active decode rows from last step's logits and drop EOS/cancelled rows.
    if (!group.rows.empty()) sample_decode_rows(group);

    // Check whether any active decode row carries a per-row adapter.
    bool any_row_adapter = false;
    if (group.state.row_adapters) {
      for (const auto& lease : group.state.row_adapters->leases) {
        if (lease != nullptr) { any_row_adapter = true; break; }
      }
    }

    // 2) Select variable-length prefill chunks up to `prefill_token_budget`.
    // Prioritize short finishing tails (<= chunk_size/2) so nearly-done prompts
    // never wait an extra full pass, then pack remaining chunks densely.
    struct PickedPrefill {
      std::shared_ptr<PrefillJob> job;
      int len = 0;
    };
    std::vector<PickedPrefill> picked;
    if (!eligible_prefills.empty() && !any_row_adapter) {
      std::vector<std::shared_ptr<PrefillJob>> ordered;
      ordered.reserve(eligible_prefills.size());
      for (const auto& job : eligible_prefills) {
        const int rem = job->total_length - job->offset;
        if (rem <= std::max(64, job->chunk_size / 2)) ordered.push_back(job);
      }
      for (const auto& job : eligible_prefills) {
        const int rem = job->total_length - job->offset;
        if (rem > std::max(64, job->chunk_size / 2)) ordered.push_back(job);
      }
      const int max_prefill_seqs = 32;
      int queued_tokens = 0;
      for (const auto& job : ordered) {
        queued_tokens += std::max(0, job->total_length - job->offset);
      }
      int pass_budget = prefill_token_budget;
      const int total_inflight = static_cast<int>(group.rows.size() + ordered.size());
      if (!prefill_budget_override && max_rows >= 96 &&
          (queued_tokens >= 40960 || (total_inflight >= 80 && queued_tokens >= 8192))) {
        // Under heavy high-concurrency bursts (e.g. C=128), double the varlen token
        // budget to halve hybrid sweeps and minimize active decode interference.
        pass_budget = std::max(pass_budget, 8192);
      }
      int prefill_tokens_used = 0;
      int new_slots_budget =
          std::max(1, max_rows - static_cast<int>(group.rows.size()) - group.pinned_prefill_slots);
      int new_slots_claimed = 0;
      for (const auto& job : ordered) {
        if (static_cast<int>(picked.size()) >= max_prefill_seqs) break;
        if (job->pool_slot < 0 && new_slots_claimed >= new_slots_budget) continue;
        const int rem = job->total_length - job->offset;
        // Absorb a small trailing sliver (<= 64 tokens past chunk_size) into the
        // current chunk so 521-token prompts finish in 1 pass instead of 512 + 9!
        const int want = (rem <= job->chunk_size + 64) ? rem : job->chunk_size;
        const int budget_left = pass_budget - prefill_tokens_used;
        if (budget_left <= 0) break;
        int take = 0;
        if (want <= budget_left) {
          take = want;
        } else if (want == rem && want <= budget_left + 128) {
          // Allow small budget slack (<= 128 tokens) to finish a prompt whole
          // instead of splitting a tiny orphan tail across two full model sweeps.
          take = want;
        } else if (picked.empty()) {
          take = std::min(want, std::max(1, pass_budget));
        } else if (budget_left >= 256 && rem - budget_left > 128) {
          take = budget_left;
        } else {
          continue;
        }
        picked.push_back({job, take});
        prefill_tokens_used += take;
        if (job->pool_slot < 0) ++new_slots_claimed;
      }
    }

    // 3A) Pure indexed decode (Bucketed Full CUDA Graph fast path!).
    if (picked.empty()) {
      if (group.rows.empty()) return prefill_res;
      std::vector<int64_t> decode;
      decode.reserve(group.rows.size());
      for (const auto& row : group.rows) decode.push_back(row->token);
      group.logits.backend_workspace = decode_workspace;
      if (!any_row_adapter && !group.draft_checked) {
        group.draft = model->speculative_decoder(static_cast<int>(group.rows.size()));
        group.draft_checked = true;
      }
      if (group.draft && group.rows.size() > 1)
        group.draft->verify_batch(decode, group.active_slots, group.state, group.logits);
      else if (group.draft)
        group.draft->advance(decode.front(), group.active_slots.front(), group.state, group.logits);
      else
        model->forward_decode_indexed_async(decode, group.active_slots, group.state, group.logits);
      decode_workspace = group.logits.backend_workspace;
      group.decode_inflight = true;
      postprocess_decoded_rows(group);
      bool needs_rebuild = !group.incoming.empty();
      if (!needs_rebuild) {
        for (const auto& row : group.rows) {
          if (row->finished || row->completed || row->request->cancelled) {
            needs_rebuild = true;
            break;
          }
        }
      }
      if (needs_rebuild) {
        sync_group_if_inflight(group);
        rebuild_indexed(group);
      }
      return prefill_res;
    }

    // 3B) Unified 1D varlen hybrid pass (active decode rows + picked prefill chunks in ONE sweep!).
    sync_group_if_inflight(group);
    int new_slots_needed = 0;
    for (const auto& p : picked) {
      if (p.job->pool_slot < 0) ++new_slots_needed;
    }
    ensure_group_capacity(group, new_slots_needed);

    std::vector<DeviceCopy> init_copies;
    const auto now = std::chrono::steady_clock::now();
    for (const auto& p : picked) {
      auto& job = *p.job;
      if (job.pool_slot < 0) {
        const int slot = group.free_slots.back();
        group.free_slots.pop_back();
        job.pool_slot = slot;
        ++group.pinned_prefill_slots;
        auto& st = *job.state;
        if (st.request_started == std::chrono::steady_clock::time_point{})
          st.request_started = now;
        if (!st.advanced && st.initial_state_identity == "zero") {
          model->append_state_row_zero(group.state, slot, init_copies);
        } else {
          queue_state_row(st, 0, group.state, slot, init_copies);
        }
      }
    }
    if (!init_copies.empty()) {
      model->run_device_copies({init_copies});
    }

    VarlenForwardBatch batch;
    const int active_B = static_cast<int>(group.rows.size());
    batch.num_decode_seqs = active_B;
    batch.cu_seqlens.reserve(static_cast<std::size_t>(active_B) + picked.size() + 1);
    batch.slot_indices.reserve(static_cast<std::size_t>(active_B) + picked.size());
    batch.output_seqs.reserve(static_cast<std::size_t>(active_B) + picked.size());
    batch.output_slots.reserve(static_cast<std::size_t>(active_B) + picked.size());
    batch.cu_seqlens.push_back(0);
    for (int i = 0; i < active_B; ++i) {
      batch.tokens.push_back(group.rows[static_cast<std::size_t>(i)]->token);
      batch.cu_seqlens.push_back(static_cast<int32_t>(batch.tokens.size()));
      batch.slot_indices.push_back(group.rows[static_cast<std::size_t>(i)]->slot);
      batch.output_seqs.push_back(i);
      batch.output_slots.push_back(group.rows[static_cast<std::size_t>(i)]->slot);
    }
    for (std::size_t p = 0; p < picked.size(); ++p) {
      auto& job = *picked[p].job;
      const int len = picked[p].len;
      const auto& src_row = (*job.tokens)[0];
      batch.tokens.insert(batch.tokens.end(),
                          src_row.begin() + job.offset,
                          src_row.begin() + job.offset + len);
      batch.cu_seqlens.push_back(static_cast<int32_t>(batch.tokens.size()));
      batch.slot_indices.push_back(job.pool_slot);
      if (job.offset + len >= job.total_length) {
        batch.output_seqs.push_back(active_B + static_cast<int>(p));
        batch.output_slots.push_back(job.pool_slot);
      }
    }

    auto saved_row_adapters = std::move(group.state.row_adapters);
    group.state.adapter.reset();
    group.state.adapter_gpu.reset();
    group.state.adapter_identity.clear();
    group.state.initial_state_identity = "zero";
    group.state.effective_key.clear();
    group.state.advanced = false;
    group.logits.backend_workspace = decode_workspace;
    try {
      group.discard_draft();
      model->forward_varlen_async(batch, group.state, group.logits);
      decode_workspace = group.logits.backend_workspace;
      if (!group.rows.empty()) {
        postprocess_decoded_rows(group);
      }
      model->sync_decode(group.logits);
    } catch (...) {
      group.state.row_adapters = std::move(saved_row_adapters);
      auto err = std::current_exception();
      for (const auto& p : picked) {
        if (p.job->pool_slot >= 0) {
          group.free_slots.push_back(p.job->pool_slot);
          p.job->pool_slot = -1;
          --group.pinned_prefill_slots;
        }
        p.job->error = err;
        prefill_res.finished.push_back(p.job);
      }
      if (!group.rows.empty()) throw;
      return prefill_res;
    }
    group.state.row_adapters = std::move(saved_row_adapters);

    const int vocab = model->vocab_size();
    std::vector<DeviceCopy> export_copies;
    for (const auto& p : picked) {
      auto& job = *p.job;
      job.offset += p.len;
      if (job.offset >= job.total_length) {
        auto& st = *job.state;
        if (st.advanced && st.effective_key != group.state.effective_key) {
          job.error = std::make_exception_ptr(std::runtime_error(
              "incompatible model/adapter/initial-state cache identity"));
        } else {
          auto& dst_logits = *job.logits;
          dst_logits.rows = 1;
          dst_logits.vocab_size = vocab;
          dst_logits.values.resize(static_cast<std::size_t>(vocab), "allocate varlen prefill logits");
          queue_state_row(group.state, job.pool_slot, st, 0, export_copies);
          queue_logits_row(group.logits, job.pool_slot, dst_logits, 0, export_copies);
          st.effective_key = group.state.effective_key;
          st.adapter_identity.clear();
          st.advanced = true;
        }
        group.free_slots.push_back(job.pool_slot);
        job.pool_slot = -1;
        --group.pinned_prefill_slots;
        prefill_res.finished.push_back(p.job);
      } else {
        prefill_res.rotated.push_back(p.job);
      }
    }
    if (!export_copies.empty()) {
      model->run_device_copies({export_copies});
    }
    rebuild_indexed(group);
    return prefill_res;
  }

  // Applies membership changes with one batched copy: finished/paused rows
  // are exported, surviving tail rows fill the holes, arrivals take the slots
  // after them. Rows that stay keep their slot and sampler stream.
  void rebuild(Group& group, bool allow_pause = false) {
    std::vector<std::shared_ptr<Row>> leaving, paused, arrivals;
    std::vector<char> keep(group.rows.size(), 0);
    std::vector<DeviceCopy> exports, moves, appends;
    bool changed = false;
    for (std::size_t i = 0; i < group.rows.size(); ++i) {
      auto& row = *group.rows[i];
      if (row.completed) { changed = true; continue; }
      if (row.request->cancelled) row.finished = true;
      if (row.finished) {
        queue_export(group, int(i), exports);
        leaving.push_back(group.rows[i]);
      } else if (allow_pause && backpressured(*row.request)) {
        queue_export(group, int(i), exports);
        row.saved_sampler = std::make_unique<SamplerPenaltyState>(
            make_sampler_penalties(model->vocab_size()));
        append_sampler_row_copies(group.sampler, int(i), *row.saved_sampler, 0, exports);
        paused.push_back(group.rows[i]);
      } else {
        keep[i] = 1;
      }
    }
    for (auto& row : group.incoming) {
      if (row->request->cancelled || row->request->options.max_tokens <= 0) {
        complete(*row);
      } else {
        arrivals.push_back(row);
      }
    }
    if (!changed && leaving.empty() && paused.empty() && arrivals.empty()) {
      group.incoming.clear();
      return;
    }
    const int kept = static_cast<int>(std::count(keep.begin(), keep.end(), 1));
    const int live = kept + static_cast<int>(arrivals.size());
    const int vocab = model->vocab_size();
    std::vector<std::shared_ptr<Row>> next(static_cast<std::size_t>(live));
    GenerationState grown_state;
    DeviceLogits grown_logits;
    SamplerPenaltyState grown_sampler;
    const bool grow = live > group.capacity;
    int capacity = group.capacity;
    if (live > 0 && grow) {
      capacity = std::max(live, std::min(max_rows, 2 * group.capacity));
      grown_state = model->create_state(capacity);
      grown_state.row_capacity = capacity;
      grown_logits.vocab_size = vocab;
      {
        [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
        grown_logits.values.resize(static_cast<std::size_t>(capacity) * vocab, "allocate decode slot logits");
        grown_sampler = make_sampler_penalties(vocab, capacity);
      }
      int slot = 0;
      for (std::size_t i = 0; i < keep.size(); ++i) {
        if (!keep[i]) continue;
        queue_slot(group, int(i), grown_state, grown_logits, grown_sampler, slot, moves);
        next[static_cast<std::size_t>(slot++)] = group.rows[i];
      }
    } else if (live > 0) {
      int hole = 0;
      for (int i = 0; i < kept; ++i)
        if (keep[static_cast<std::size_t>(i)]) next[static_cast<std::size_t>(i)] = group.rows[static_cast<std::size_t>(i)];
      for (std::size_t i = static_cast<std::size_t>(kept); i < keep.size(); ++i) {
        if (!keep[i]) continue;
        while (next[static_cast<std::size_t>(hole)]) ++hole;
        queue_slot(group, int(i), group.state, group.logits, group.sampler, hole, moves);
        next[static_cast<std::size_t>(hole)] = group.rows[i];
      }
    }
    if (live > 0) {
      auto& state = grow ? grown_state : group.state;
      auto& logits = grow ? grown_logits : group.logits;
      auto& sampler = grow ? grown_sampler : group.sampler;
      // Arrivals fill spare slots past the current live count.
      state.batch_size = std::max(state.batch_size, live);
      for (std::size_t a = 0; a < arrivals.size(); ++a) {
        const int slot = kept + static_cast<int>(a);
        auto& row = *arrivals[a];
        auto& request = *row.request;
        queue_state_row(*request.state, row.index, state, slot, appends);
        queue_logits_row(*request.logits, row.index, logits, slot, appends);
        if (row.saved_sampler) {
          append_sampler_row_copies(*row.saved_sampler, 0, sampler, slot, appends);
        } else {
          append_sampler_row_reset(sampler, slot, appends);
        }
        next[static_cast<std::size_t>(slot)] = arrivals[a];
      }
    }
    model->run_device_copies({exports, moves, appends});
    group.incoming.clear();
    for (auto& row : arrivals) row->saved_sampler.reset();
    for (auto& row : leaving) complete(*row);
    for (auto& row : paused) pending_rows.push_back(row);
    if (live == 0) {
      release(group);
      return;
    }
    // Rows keep their own adapter; the packed state carries only the per-row
    // table, so one base forward serves base and every adapter together.
    // Identity stays with each request (queue_export restores it).
    auto adapters = std::move(group.state.row_adapters);
    if (grow) {
      grown_logits.backend_workspace = std::move(group.logits.backend_workspace);
      group.state = std::move(grown_state);
      group.logits = std::move(grown_logits);
      group.sampler = std::move(grown_sampler);
      group.capacity = capacity;
    }
    auto& state = group.state;
    state.batch_size = live;
    state.row_capacity = group.capacity;
    group.logits.rows = live;
    group.logits.vocab_size = vocab;
    group.sampler.batch_size = live;
    state.adapter.reset();
    state.adapter_gpu.reset();
    state.adapter_identity.clear();
    state.advanced = false;
    if (!adapters) adapters = std::make_shared<RowAdapters>();
    adapters->leases.clear();
    adapters->scales.clear();
    for (const auto& row : next) {
      auto& owner = *row->request->state;
      if (owner.adapter && !owner.adapter_gpu) model->prepare_adapter(owner);
      adapters->leases.push_back(owner.adapter ? owner.adapter_gpu : nullptr);
      adapters->scales.push_back(owner.adapter ? owner.adapter->scale : 0.0f);
    }
    adapters->dirty = true;
    state.row_adapters = std::move(adapters);
    group.rows = std::move(next);
    group.options.clear();
    for (const auto& row : group.rows) group.options.push_back(row->request->options);
  }

  void step(Group& group) {
    rebuild(group, true);
    if (group.rows.empty()) return;
    std::vector<int> steps;
    steps.reserve(group.rows.size());
    for (const auto& row : group.rows) {
      steps.push_back(row->step);
    }
    group.logits.backend_workspace = decode_workspace;
    const auto tokens = sample_rows(group.logits, group.sampler, group.options, steps,
                                    model->decode_stream(group.logits));
    std::unordered_set<Request*> sampled;
    // Fast O(B) pass: filter EOS/cancelled rows immediately; heavy detokenize,
    // TextStopMatcher, UTF-8 framing and SSE flush overlap with GPU decode!
    for (size_t i = 0; i < group.rows.size(); ++i) {
      auto& row = *group.rows[i];
      auto& req = *row.request;
      if (sampled.insert(&req).second) req.metrics->token();
      const auto& o = req.options;
      row.token = tokens[i];
      if (req.cancelled) {
        row.finished = true;
        continue;
      }
      if (!o.stop && std::find(o.stop_tokens.begin(), o.stop_tokens.end(), row.token) != o.stop_tokens.end()) {
        req.stats.stop_token = true;
        req.stats.finish_reasons[row.index] = "stop";
        row.finished = true; // EOS is not fed back into the reusable state.
        continue;
      }
      ++row.step;
      ++req.stats.generated_tokens;
    }
    // Remove EOS/cancelled rows before forwarding. Length/text-stop rows must
    // consume their last visible token before exporting a resumable state.
    rebuild(group);
    if (group.rows.empty()) return;
    std::vector<int64_t> decode;
    decode.reserve(group.rows.size());
    for (const auto& row : group.rows) decode.push_back(row->token);
    group.logits.backend_workspace = decode_workspace;
    model->forward_decode_async(decode, group.state, group.logits);
    decode_workspace = group.logits.backend_workspace;

    // CPU post-processing runs concurrently while GPU executes decode!
    for (auto& row_ptr : group.rows) {
      auto& row = *row_ptr;
      auto& req = *row.request;
      const auto& o = req.options;
      const auto decoded = tokenizer->decode(row.token);
      row.pending += decoded;
      ++row.buffered_tokens;
      if (o.stop) {
        auto matched = req.text_stops->append(row.stop_tail, decoded);
        if (!matched.empty()) {
          req.stats.matched_stops[row.index] = std::move(matched);
          req.stats.finish_reasons[row.index] = "stop";
          row.stop_tail.clear();
        }
      }
      if (req.chunk_size > 0 && (row.step == 1 || row.buffered_tokens >= req.chunk_size))
        flush(row, false);
      if (row.step >= req.options.max_tokens ||
          req.stats.finish_reasons[row.index] == "stop")
        row.finished = true;
    }
    model->sync_decode(group.logits);
    rebuild(group);
  }

  void admit(const std::shared_ptr<Request>& req) {
    for (int i = 0; i < req->state->batch_size; ++i) {
      auto row = std::make_shared<Row>();
      row->request = req;
      row->index = i;
      if (req->state->batch_size == 1) row->stop_tail = req->state->text_stop_tail;
      pending_rows.push_back(std::move(row));
    }
  }
  void admit_pending() {
    size_t occupied = 0;
    for (const auto& group : groups) occupied += group->rows.size() + group->incoming.size();
    for (auto it = pending_rows.begin(); it != pending_rows.end();) {
      auto row = *it;
      const auto& req = row->request;
      if (req->cancelled || req->options.max_tokens <= 0) {
        complete(*row);
        it = pending_rows.erase(it);
        continue;
      }
      if (occupied >= size_t(max_rows) || backpressured(*req)) { ++it; continue; }
      Group* target = nullptr;
      for (auto& group : groups) {
        if (group->wkv32 == req->state->wkv32) {
          target = group.get(); break;
        }
      }
      if (!target) {
        groups.push_back(std::make_unique<Group>());
        target = groups.back().get();
        target->wkv32 = req->state->wkv32;
      }
      target->incoming.push_back(row);
      ++occupied;
      it = pending_rows.erase(it);
    }
  }
  void fail(Group& group, std::exception_ptr error) {
    auto rows = std::move(group.rows);
    rows.insert(rows.end(), group.incoming.begin(), group.incoming.end());
    group.incoming.clear();
    for (auto& row : rows) {
      if (row->completed) continue;
      row->request->error = error;
      row->request->cancelled = true;
      complete(*row);
    }
    release(group);
  }
  void loop() {
    // Device selection is thread-local on CUDA and HIP.
    const auto device_error = cudaSetDevice(device);
    for (;;) {
      std::deque<std::shared_ptr<Request>> arrivals;
      std::vector<std::shared_ptr<PrefillJob>> queued;
      bool shutdown;
      {
        std::unique_lock<std::mutex> lock(mutex);
        auto all_groups_idle = [&]() {
          for (const auto& g : groups) {
            if (!g->rows.empty() || !g->incoming.empty() || g->pinned_prefill_slots > 0)
              return false;
          }
          return true;
        };
        if (all_groups_idle() && incoming.empty() && prefill.empty() && !stopping &&
            !reclaim_requested.load(std::memory_order_acquire)) {
          if (!pending_rows.empty()) {
            changed.wait_for(lock, std::chrono::milliseconds(10));
          } else if (!groups.empty()) {
            // Keep warm slot-pool & bucketed CUDA Graphs across back-to-back
            // prefill->decode handoffs and bursts, releasing VRAM once idle or on reclaim.
            const bool woke = changed.wait_for(
                lock, std::chrono::milliseconds(200),
                [&] {
                  return stopping || !incoming.empty() || !prefill.empty() ||
                         reclaim_requested.load(std::memory_order_acquire);
                });
            if ((!woke || reclaim_requested.load(std::memory_order_acquire)) &&
                incoming.empty() && prefill.empty() && !stopping) {
              lock.unlock();
              for (auto& g : groups) release(*g);
              groups.clear();
              prefill_pack = {};
              prefill_logits = {};
              lock.lock();
            }
          } else {
            const std::size_t resident_total =
                resident_prefill_arena_bytes.load(std::memory_order_acquire) +
                resident_prefill_lt_bytes.load(std::memory_order_acquire);
            if (prefill_workspace && resident_total >= prefill_workspace_reclaim_threshold_bytes) {
              const auto now = std::chrono::steady_clock::now();
              auto deadline = now + prefill_workspace_idle_timeout;
              bool has_deadline = false;
              if (last_prefill_time != std::chrono::steady_clock::time_point{}) {
                deadline = last_prefill_time + prefill_workspace_idle_timeout;
                has_deadline = true;
              }
              if (last_large_prefill_time != std::chrono::steady_clock::time_point{}) {
                const auto peak_deadline = last_large_prefill_time + prefill_workspace_idle_timeout * 2;
                deadline = has_deadline ? std::min(deadline, peak_deadline) : peak_deadline;
                has_deadline = true;
              }
              if (has_deadline && deadline > now) {
                changed.wait_until(lock, deadline, [&] {
                  return stopping || !incoming.empty() || !prefill.empty() ||
                         reclaim_requested.load(std::memory_order_acquire);
                });
              }
            } else {
              changed.wait(lock, [&] {
                return stopping || !incoming.empty() || !prefill.empty() ||
                       reclaim_requested.load(std::memory_order_acquire);
              });
            }
          }
        }
        arrivals.swap(incoming);
        queued.assign(prefill.begin(), prefill.end());
        shutdown = stopping;
      }
      for (auto& req : arrivals) admit(req);
      if (shutdown) for (auto& row : pending_rows) row->request->cancelled = true;
      admit_pending();
      // At most one prefill pass between decode sweeps. New long prompts
      // therefore cannot monopolize the owner while existing rows decode.
      auto apply_prefill_result = [&](const PrefillPassResult& pass) {
        {
          std::lock_guard<std::mutex> lock(mutex);
          for (const auto& job : pass.finished) {
            auto it = std::find(prefill.begin(), prefill.end(), job);
            if (it != prefill.end()) prefill.erase(it);
          }
          for (const auto& job : pass.rotated) {
            auto it = std::find(prefill.begin(), prefill.end(), job);
            if (it != prefill.end()) {
              prefill.erase(it);
              prefill.push_back(job);
            }
          }
        }
        for (const auto& job : pass.finished) {
          if (job->error) job->done.set_exception(job->error);
          else job->done.set_value();
        }
      };

      std::vector<std::shared_ptr<PrefillJob>> varlen_queued;
      std::vector<std::shared_ptr<PrefillJob>> legacy_queued;
      if (use_hybrid_varlen) {
        for (const auto& job : queued) {
          if (is_varlen_eligible_prefill(*job)) varlen_queued.push_back(job);
          else legacy_queued.push_back(job);
        }
      } else {
        legacy_queued = std::move(queued);
      }

      if (!legacy_queued.empty()) {
        apply_prefill_result(prefill_pass(legacy_queued));
      }

      if (use_hybrid_varlen && !varlen_queued.empty()) {
        // Ensure a matching Group exists for each queued wkv32 flavor.
        for (const auto& job : varlen_queued) {
          const bool w32 = job->state->wkv32;
          bool found = false;
          for (const auto& g : groups) {
            if (g->wkv32 == w32) { found = true; break; }
          }
          if (!found) {
            groups.push_back(std::make_unique<Group>());
            groups.back()->wkv32 = w32;
          }
        }
      }

      std::unordered_set<Request*> checked;
      {
        const auto check = [&](const auto& rows) {
          for (auto& row : rows) {
            auto& req = *row->request;
            if (!row->completed && checked.insert(&req).second && req.should_stop && !req.cancelled) {
              try { if (req.should_stop()) req.cancelled = true; }
              catch (...) { req.error = std::current_exception(); req.cancelled = true; }
            }
          }
        };
        for (auto& group : groups) {
          check(group->rows);
          check(group->incoming);
        }
        check(pending_rows);
      }
      for (auto& group : groups) {
        try {
          rwkv7_fast_v4::check_cuda(device_error, "select scheduler device");
          if (shutdown) {
            for (auto& row : group->rows) row->request->cancelled = true;
            for (auto& row : group->incoming) row->request->cancelled = true;
          }
          if (use_hybrid_varlen) {
            std::vector<std::shared_ptr<PrefillJob>> matching;
            for (const auto& job : varlen_queued) {
              if (job->state->wkv32 == group->wkv32) matching.push_back(job);
            }
            const auto pass = step_hybrid(*group, matching);
            if (!pass.finished.empty() || !pass.rotated.empty()) {
              apply_prefill_result(pass);
              if (!pass.finished.empty()) {
                // Give just-finished HTTP threads a brief window (< 500 us) to submit
                // their immediate decode request before the next heavy varlen sweep starts.
                const std::size_t expected = pass.finished.size();
                std::unique_lock<std::mutex> lock(mutex);
                if (!prefill.empty() && incoming.size() < expected && !stopping) {
                  changed.wait_for(lock, std::chrono::microseconds(500), [&] {
                    return stopping || incoming.size() >= expected;
                  });
                }
              }
            } else if (!matching.empty()) {
              // Active decode group had per-row adapters; advance base prefills via fallback.
              apply_prefill_result(prefill_pass(matching));
            }
          } else {
            step(*group);
          }
        } catch (...) { fail(*group, std::current_exception()); }
      }
      const bool reclaim_now = reclaim_requested.load(std::memory_order_acquire);
      bool released_idle_varlen = false;
      if (!use_hybrid_varlen || shutdown || reclaim_now) {
        if (shutdown || reclaim_now) {
          for (auto& g : groups) {
            if (g->rows.empty() && g->incoming.empty() && g->pinned_prefill_slots == 0) {
              release(*g);
              released_idle_varlen = true;
            }
          }
        }
        groups.erase(std::remove_if(groups.begin(), groups.end(), [](const auto& group) {
          return group->rows.empty() && group->incoming.empty() && group->pinned_prefill_slots == 0;
        }), groups.end());
      }
      // Merged-prefill scratch and large prefill workspace are kept across a burst,
      // then released at a safe idle point when no prefill or decode work is active.
      auto all_groups_idle_after = [&]() {
        for (const auto& g : groups) {
          if (!g->rows.empty() || !g->incoming.empty() || g->pinned_prefill_slots > 0)
            return false;
        }
        return true;
      };
      const char* reclaim_reason = nullptr;
      bool release_decode_ws = false;
      if (all_groups_idle_after() && pending_rows.empty()) {
        std::lock_guard<std::mutex> lock(mutex);
        if (prefill.empty() && incoming.empty()) {
          active_work.store(false, std::memory_order_release);
          if (groups.empty() && prefill_pack.batch_size != 0) {
            prefill_pack = {};
            prefill_logits = {};
          }
          const bool pressure = reclaim_requested.exchange(false, std::memory_order_acq_rel);
          if (pressure && groups.empty() && decode_workspace) {
            release_decode_ws = true;
          }
          if (prefill_workspace) {
            const std::size_t ws_total =
                resident_prefill_arena_bytes.load(std::memory_order_acquire) +
                resident_prefill_lt_bytes.load(std::memory_order_acquire);
            const auto now = std::chrono::steady_clock::now();
            if (pressure) {
              reclaim_reason = "vram_pressure";
            } else if (ws_total >= prefill_workspace_reclaim_threshold_bytes &&
                       last_prefill_time != std::chrono::steady_clock::time_point{} &&
                       now - last_prefill_time >= prefill_workspace_idle_timeout) {
              reclaim_reason = "idle_timeout";
            } else if (ws_total >= prefill_workspace_reclaim_threshold_bytes &&
                       last_large_prefill_time != std::chrono::steady_clock::time_point{} &&
                       now - last_large_prefill_time >= prefill_workspace_idle_timeout * 2) {
              reclaim_reason = "downsize_after_peak";
            }
          }
        }
      }
      if (release_decode_ws) {
        decode_workspace.reset();
        released_idle_varlen = true;
      }
      if (reclaim_reason != nullptr) {
        reclaim_prefill_workspace(reclaim_reason);
      } else if (released_idle_varlen && reclaim_now) {
        std::function<void()> cb;
        {
          std::lock_guard<std::mutex> lock(workspace_cb_mutex);
          cb = on_workspace_released;
        }
        if (cb) cb();
      }
      if (shutdown) {
        std::lock_guard<std::mutex> lock(mutex);
        if (groups.empty() && pending_rows.empty() && incoming.empty() && prefill.empty()) break;
      }
    }
  }
};

InferenceEngine::Scheduler& InferenceEngine::scheduler() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (!scheduler_) {
    scheduler_ = std::make_shared<Scheduler>(model_, tokenizer_, max_decode_batch_size_,
                                             prefill_chunk_size_);
    if (workspace_released_callback_) {
      scheduler_->set_workspace_released_callback(workspace_released_callback_);
    }
  }
  return *scheduler_;
}

WorkspaceFootprint InferenceEngine::resident_prefill_workspace() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (!scheduler_) return {};
  return scheduler_->resident_workspace();
}

bool InferenceEngine::has_active_work() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (!scheduler_) return false;
  return scheduler_->has_active_work();
}

void InferenceEngine::set_prefill_workspace_released_callback(std::function<void()> callback) const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  workspace_released_callback_ = callback;
  if (scheduler_) {
    scheduler_->set_workspace_released_callback(std::move(callback));
  }
}

void InferenceEngine::request_prefill_workspace_reclaim() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (scheduler_) {
    scheduler_->request_reclaim();
  }
}

InferenceEngine::InferenceEngine(
    std::shared_ptr<IModelBackend> model,
    std::shared_ptr<TrieTokenizer> tokenizer,
    std::string model_name,
    int prefill_chunk_size,
    PrefixCacheCapacity prompt_cache_capacity,
    int max_decode_batch_size)
    : max_decode_batch_size_(max_decode_batch_size),
      prompt_cache_(std::make_shared<PromptCache>(prompt_cache_capacity, *model)),
      model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      model_name_(std::move(model_name)),
      prefill_chunk_size_(prefill_chunk_size) {
  if (max_decode_batch_size_ <= 0) throw std::invalid_argument("decode batch size must be positive");
  if (prefill_chunk_size_ <= 0) {
    throw std::runtime_error("prefill chunk size must be positive");
  }
  const auto cap = model_->query_prefill_capacity(prefill_chunk_size_);
  if (cap.max_decode_batch_size > 0 && max_decode_batch_size_ > cap.max_decode_batch_size) {
    std::fprintf(
        stderr,
        "[InferenceEngine] requested decode_batch_size=%d exceeds GPU sustainable limit=%d "
        "(free_vram_bytes=%zu reserve_vram_bytes=%zu bytes_per_decode_row=%zu); clamping decode_batch_size to %d\n",
        max_decode_batch_size_,
        cap.max_decode_batch_size,
        cap.free_vram_bytes,
        cap.reserve_vram_bytes,
        cap.bytes_per_decode_row,
        cap.max_decode_batch_size);
    std::fflush(stderr);
    max_decode_batch_size_ = cap.max_decode_batch_size;
  }
}

std::vector<int64_t> InferenceEngine::encode_prompt(const std::string& prompt) const {
  auto ids = tokenizer_->encode(prompt);
  std::vector<int64_t> out(ids.begin(), ids.end());
  if (out.empty()) {
    throw std::runtime_error("prompt is empty after tokenization");
  }
  return out;
}

std::vector<std::vector<int64_t>> InferenceEngine::encode_prompts_sorted(
    const std::vector<std::string>& prompts,
    std::vector<size_t>& sorted_to_original) const {
  std::vector<std::vector<int64_t>> encoded_prompts;
  encoded_prompts.reserve(prompts.size());
  for (const auto& prompt : prompts) {
    encoded_prompts.push_back(encode_prompt(prompt));
  }

  sorted_to_original.resize(prompts.size());
  std::iota(sorted_to_original.begin(), sorted_to_original.end(), 0);
  std::stable_sort(
      sorted_to_original.begin(),
      sorted_to_original.end(),
      [&](size_t lhs, size_t rhs) { return encoded_prompts[lhs].size() > encoded_prompts[rhs].size(); });

  std::vector<std::vector<int64_t>> sorted_prompt_ids;
  sorted_prompt_ids.reserve(prompts.size());
  for (size_t prompt_index : sorted_to_original) {
    sorted_prompt_ids.push_back(std::move(encoded_prompts[prompt_index]));
  }
  return sorted_prompt_ids;
}

void InferenceEngine::prefill_batch_chunked(
    const std::vector<std::vector<int64_t>>& sorted_prompt_ids,
    GenerationState& state,
    DeviceLogits& logits) const {
  const int batch_size = static_cast<int>(sorted_prompt_ids.size());
  if (batch_size <= 0) {
    throw std::runtime_error("prefill batch must not be empty");
  }
  if (state.batch_size != batch_size) {
    throw std::runtime_error("prefill state batch size mismatch");
  }

  bool uniform_nonempty = true;
  const size_t first_len = sorted_prompt_ids.front().size();
  if (first_len == 0) {
    uniform_nonempty = false;
  } else {
    for (int i = 1; i < batch_size; ++i) {
      if (sorted_prompt_ids[static_cast<size_t>(i)].size() != first_len) {
        uniform_nonempty = false;
        break;
      }
    }
  }
  if (uniform_nonempty) {
    // Submit the full multi-chunk prompt once to the scheduler so concurrent
    // long prompts pack into full Tensor Core sweeps with zero thread ping-pong.
    scheduler().forward_prefill(sorted_prompt_ids, state, logits, prefill_chunk_size_);
    return;
  }

  std::vector<int> lengths;
  lengths.reserve(sorted_prompt_ids.size());
  std::vector<int> pos(sorted_prompt_ids.size(), 0);
  for (const auto& prompt_ids : sorted_prompt_ids) {
    lengths.push_back(static_cast<int>(prompt_ids.size()));
  }

  bool initialized_logits = logits.rows == batch_size;
  while (true) {
    int active_count = 0;
    while (active_count < batch_size && pos[static_cast<size_t>(active_count)] < lengths[static_cast<size_t>(active_count)]) {
      ++active_count;
    }
    if (active_count == 0) {
      break;
    }

    int step = lengths[0] - pos[0];
    for (int i = 1; i < active_count; ++i) {
      step = std::min(step, lengths[static_cast<size_t>(i)] - pos[static_cast<size_t>(i)]);
    }
    step = std::min(step, prefill_chunk_size_);

    std::vector<std::vector<int64_t>> chunk_tokens;
    chunk_tokens.reserve(static_cast<size_t>(active_count));
    for (int i = 0; i < active_count; ++i) {
      const auto& prompt_ids = sorted_prompt_ids[static_cast<size_t>(i)];
      const int begin = pos[static_cast<size_t>(i)];
      chunk_tokens.emplace_back(
          prompt_ids.begin() + begin,
          prompt_ids.begin() + begin + step);
    }

    if (active_count == batch_size) {
      scheduler().forward_prefill(chunk_tokens, state, logits);
      initialized_logits = true;
    } else {
      auto sub_state = model_->create_state(active_count);
      model_->copy_state_slice(state, 0, sub_state, 0, active_count);
      DeviceLogits sub_logits;
      scheduler().forward_prefill(chunk_tokens, sub_state, sub_logits);
      model_->copy_state_slice(sub_state, 0, state, 0, active_count);
      if (!initialized_logits) {
        throw std::runtime_error("batched prefill logits were not initialized");
      }
      model_->copy_logits_slice(sub_logits, 0, logits, 0, active_count);
    }

    for (int i = 0; i < active_count; ++i) {
      pos[static_cast<size_t>(i)] += step;
    }
  }
}

std::string InferenceEngine::generate_one(
    const std::string& prompt,
    GenerationState& state,
    const GenerateOptions& options,
    const StreamCallback* emit,
    int stream_index,
    int chunk_size,
    const ControlCallback& should_stop,
    GenerationStats* out_stats,
    const StatsCallback& on_prefill_complete) const {
  bind_adapter(state, options.adapter);
  model_->prepare_adapter(state);
  GenerationStats stats;
  stats.finish_reasons = {"length"};
  stats.matched_stops.resize(1);
  DeviceLogits logits;
  const auto prefill_begin = std::chrono::steady_clock::now();
  stats.prompt_tokens = prefill_prompt(prompt, state, logits);
  stats.prefill_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_begin).count();
  if (on_prefill_complete) {
    on_prefill_complete(stats);
  }

  std::string result;
  const auto decode = scheduler().generate(state, logits, options, chunk_size,
      [&](int, const std::string& text) {
        result += text;
        return !emit || (*emit)(stream_index, text);
      }, should_stop, {});
  record_decode_telemetry(
      static_cast<uint64_t>(std::max(0, decode.generated_tokens)),
      decode.decode_seconds);
  const int prompt_tokens = stats.prompt_tokens;
  stats = decode;
  stats.prompt_tokens = prompt_tokens;
  if (out_stats) *out_stats = std::move(stats);
  return result;
}

std::vector<std::string> InferenceEngine::batch_generate(
    const std::vector<std::string>& prompts,
    const GenerateOptions& options,
    GenerationStats* out_stats) const {
  if (prompts.empty()) {
    if (out_stats) *out_stats = {};
    return {};
  }

  auto state = model_->create_state(static_cast<int>(prompts.size()));
  return batch_generate_with_state(prompts, state, options, out_stats);
}

std::vector<std::string> InferenceEngine::batch_generate_with_state(
    const std::vector<std::string>& prompts,
    GenerationState& state,
    const GenerateOptions& options,
    GenerationStats* out_stats,
    const StatsCallback& on_prefill_complete) const {
  std::vector<std::string> outputs(prompts.size());
  auto stats = batch_generate_stream_with_state(prompts, state, options, 32,
      [&](int row, const std::string& text) { outputs.at(row) += text; return true; },
      {}, on_prefill_complete);
  if (out_stats) *out_stats = std::move(stats);
  return outputs;
}

std::vector<std::string> InferenceEngine::batch_generate_state(
    const std::vector<std::string>& prompts,
    GenerationState& state,
    const GenerateOptions& options,
    GenerationStats* out_stats) const {
  if (prompts.size() != 1 || state.batch_size != 1) {
    throw std::runtime_error("stateful generation only supports single prompt batch");
  }
  return {generate_one(prompts.front(), state, options, nullptr, 0, 0, {}, out_stats)};
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_stream(
    const std::vector<std::string>& prompts,
    const GenerateOptions& options,
    int chunk_size,
    const StreamCallback& emit,
    const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete) const {
  GenerationStats stats;
  if (prompts.empty()) {
    return stats;
  }

  auto state = model_->create_state(static_cast<int>(prompts.size()));
  return batch_generate_stream_with_state(
      prompts, state, options, chunk_size, emit, should_stop, on_prefill_complete);
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_stream_with_state(
    const std::vector<std::string>& prompts,
    GenerationState& state,
    const GenerateOptions& options,
    int chunk_size,
    const StreamCallback& emit,
    const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete,
    const std::optional<std::string>& prompt_cache_state_id,
    const StatsCallback& on_row_stop) const {
  bind_adapter(state, options.adapter);
  model_->prepare_adapter(state);
  GenerationStats stats;
  if (prompts.empty()) {
    return stats;
  }
  stats.finish_reasons.assign(prompts.size(), "length");
  stats.matched_stops.resize(prompts.size());
  const int batch_size = static_cast<int>(prompts.size());
  if (state.batch_size != batch_size) {
    throw std::runtime_error("streaming generation state batch size mismatch");
  }

  std::vector<size_t> sorted_to_original;
  auto sorted_prompt_ids = encode_prompts_sorted(prompts, sorted_to_original);
  for (const auto& prompt_ids : sorted_prompt_ids) {
    stats.prompt_tokens += static_cast<int>(prompt_ids.size());
  }

  DeviceLogits logits;
  const auto prefill_begin = std::chrono::steady_clock::now();
  if (prompt_cache_state_id && prompt_cache_->index.capacity() > 0) {
    prefill_cached(sorted_prompt_ids, sorted_to_original, state, logits,
                   *prompt_cache_state_id, options.adapter_id, stats);
  } else {
    prefill_batch_chunked(sorted_prompt_ids, state, logits);
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  stats.prefill_seconds = std::chrono::duration<double>(prefill_end - prefill_begin).count();
  record_prefill_telemetry(
      static_cast<uint64_t>(std::max(0, stats.prompt_tokens)),
      static_cast<uint64_t>(std::max(0, stats.cached_prompt_tokens)),
      stats.prefill_seconds);
  if (on_prefill_complete) {
    on_prefill_complete(stats);
  }

  const auto remap = [&](GenerationStats decoded) {
    const auto reasons = decoded.finish_reasons;
    const auto stops = decoded.matched_stops;
    for (size_t i = 0; i < sorted_to_original.size(); ++i) {
      decoded.finish_reasons[sorted_to_original[i]] = reasons[i];
      decoded.matched_stops[sorted_to_original[i]] = stops[i];
    }
    decoded.prompt_tokens = stats.prompt_tokens;
    decoded.cached_prompt_tokens = stats.cached_prompt_tokens;
    decoded.prefill_seconds = stats.prefill_seconds;
    return decoded;
  };
  auto decoded = scheduler().generate(state, logits, options, chunk_size,
      [&](int row, const std::string& text) { return emit(int(sorted_to_original[row]), text); },
      should_stop, [&](const GenerationStats& row_decoded) {
        if (on_row_stop) on_row_stop(remap(row_decoded));
      });
  record_decode_telemetry(
      static_cast<uint64_t>(std::max(0, decoded.generated_tokens)),
      decoded.decode_seconds);
  return remap(std::move(decoded));
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_state_stream(
    const std::vector<std::string>& prompts,
    GenerationState& state,
    const GenerateOptions& options,
    int chunk_size,
    const StreamCallback& emit,
    const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete) const {
  if (prompts.size() != 1 || state.batch_size != 1) {
    throw std::runtime_error("stateful generation only supports single prompt batch");
  }
  GenerationStats stats;
  generate_one(prompts.front(), state, options, &emit, 0, chunk_size, should_stop, &stats, on_prefill_complete);
  return stats;
}

int InferenceEngine::prefill_prompt(
    const std::string& prompt,
    GenerationState& state,
    DeviceLogits& logits) const {
  state.text_stop_tail.clear();
  // Callers bind the adapter first; make it resident here, on the request
  // thread, before the prefill is queued to the shared scheduler.
  model_->prepare_adapter(state);
  const auto prompt_ids = encode_prompt(prompt);
  std::vector<std::vector<int64_t>> prefill_batch{prompt_ids};
  const auto prefill_begin = std::chrono::steady_clock::now();
  prefill_batch_chunked(prefill_batch, state, logits);
  const auto prefill_end = std::chrono::steady_clock::now();
  record_prefill_telemetry(
      static_cast<uint64_t>(prompt_ids.size()),
      0,
      std::chrono::duration<double>(prefill_end - prefill_begin).count());
  return static_cast<int>(prompt_ids.size());
}

InferenceEngine::GenerationStats InferenceEngine::generate_from_logits_stream(
    GenerationState& state,
    DeviceLogits& logits,
    const GenerateOptions& options,
    int chunk_size,
    const StreamCallback& emit,
    const ControlCallback& should_stop) const {
  bind_adapter(state, options.adapter);
  model_->prepare_adapter(state);
  if (state.batch_size != 1 || logits.rows != 1) {
    throw std::runtime_error("logit continuation only supports single prompt batch");
  }

  auto stats = scheduler().generate(state, logits, options, chunk_size, emit, should_stop, {});
  record_decode_telemetry(
      static_cast<uint64_t>(std::max(0, stats.generated_tokens)),
      stats.decode_seconds);
  return stats;
}

void InferenceEngine::record_prefill_telemetry(
    uint64_t prompt_tokens, uint64_t cached_tokens,
    double prefill_seconds) const {
  if (prompt_tokens > 0) {
    total_prompt_tokens_.fetch_add(prompt_tokens, std::memory_order_relaxed);
  }
  if (cached_tokens > 0) {
    total_cached_prompt_tokens_.fetch_add(cached_tokens, std::memory_order_relaxed);
  }
  if (prefill_seconds > 0.0) {
    total_prefill_us_.fetch_add(
        static_cast<uint64_t>(prefill_seconds * 1e6), std::memory_order_relaxed);
  }
}

void InferenceEngine::record_decode_telemetry(
    uint64_t generated_tokens, double decode_seconds) const {
  if (generated_tokens > 0) {
    total_generated_tokens_.fetch_add(generated_tokens, std::memory_order_relaxed);
  }
  if (decode_seconds > 0.0) {
    total_decode_us_.fetch_add(
        static_cast<uint64_t>(decode_seconds * 1e6), std::memory_order_relaxed);
  }
}

InferenceEngine::PrefixCacheStats InferenceEngine::prefix_cache_stats() const {
  PrefixCacheStats out;
  if (!prompt_cache_) {
    return out;
  }
  std::lock_guard<std::mutex> lock(prompt_cache_->mutex);
  out.hits = prompt_cache_->index.hits();
  out.misses = prompt_cache_->index.misses();
  out.evictions = prompt_cache_->index.evictions();
  out.used_slots = static_cast<uint64_t>(prompt_cache_->index.size());
  out.capacity_slots = static_cast<uint64_t>(prompt_cache_->index.capacity());
  return out;
}

InferenceEngine::ThroughputStats InferenceEngine::throughput_stats() const {
  ThroughputStats out;
  out.prompt_tokens = total_prompt_tokens_.load(std::memory_order_relaxed);
  out.cached_prompt_tokens = total_cached_prompt_tokens_.load(std::memory_order_relaxed);
  out.generated_tokens = total_generated_tokens_.load(std::memory_order_relaxed);
  out.prefill_ms = static_cast<double>(total_prefill_us_.load(std::memory_order_relaxed)) / 1000.0;
  out.decode_ms = static_cast<double>(total_decode_us_.load(std::memory_order_relaxed)) / 1000.0;
  return out;
}

std::string InferenceEngine::format_openai_prompt(
    const std::string& system,
    const std::vector<std::pair<std::string, std::string>>& messages,
    ThinkType think_type) const {
  const auto think_config = think_prompt_config(think_type);
  size_t footer_index = messages.size();
  if (think_config.user_msg_footer[0] != '\0') {
    for (size_t i = messages.size(); i > 0; --i) {
      if (messages[i - 1].first == "User") {
        footer_index = i - 1;
        break;
      }
    }
  }

  std::ostringstream oss;
  bool has_prefix = false;
  if (!system.empty()) {
    oss << "System: " << system;
    has_prefix = true;
  }
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& [role, content] = messages[i];
    if (has_prefix) {
      oss << "\n\n";
    }
    oss << role << ": " << content;
    if (i == footer_index) {
      oss << think_config.user_msg_footer;
    }
    has_prefix = true;
  }
  if (has_prefix) {
    oss << "\n\n";
  }
  oss << "Assistant: ";
  oss << think_config.header;
  return oss.str();
}

std::string InferenceEngine::format_openai_prompt(
    const std::string& system,
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool enable_think) const {
  return format_openai_prompt(system, messages, enable_think ? ThinkType::Free : ThinkType::Fast);
}

int InferenceEngine::count_tokens(const std::string& text) const {
  return static_cast<int>(tokenizer_->encode(text).size());
}

}  // namespace rwkv7_server
