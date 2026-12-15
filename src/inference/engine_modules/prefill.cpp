#include "scheduler.hpp"
#include <algorithm>
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

namespace rwkv7_server {

WorkspaceFootprint InferenceEngine::Scheduler::resident_workspace() const {
  return {
      resident_prefill_arena_bytes.load(std::memory_order_acquire),
      resident_prefill_lt_bytes.load(std::memory_order_acquire),
  };
}

bool InferenceEngine::Scheduler::has_active_work() const {
  return active_work.load(std::memory_order_acquire);
}

void InferenceEngine::Scheduler::set_workspace_released_callback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(workspace_cb_mutex);
  on_workspace_released = std::move(cb);
}

void InferenceEngine::Scheduler::request_reclaim() {
  reclaim_requested.store(true, std::memory_order_release);
  changed.notify_one();
}

void InferenceEngine::Scheduler::record_prefill_workspace_usage(int rows, int T) {
  const auto fp = model->workspace_footprint(prefill_workspace);
  resident_prefill_arena_bytes.store(fp.arena_bytes, std::memory_order_release);
  resident_prefill_lt_bytes.store(fp.lt_workspace_bytes, std::memory_order_release);
  const auto now = std::chrono::steady_clock::now();
  last_prefill_time = now;
  const std::size_t pass_arena_bytes =
      arena_bytes_per_token > 0
          ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(T) * arena_bytes_per_token +
                static_cast<std::size_t>(rows) * arena_bytes_per_output_row
          : fp.arena_bytes;
  if (pass_arena_bytes + fp.lt_workspace_bytes >= prefill_workspace_reclaim_threshold_bytes) {
    last_large_prefill_time = now;
  }
}

void InferenceEngine::Scheduler::reclaim_prefill_workspace(const char* reason) {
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
      "[Scheduler] reclaimed prefill_workspace reason=%s arena_bytes=%zu lt_workspace_bytes=%zu "
      "total_bytes=%zu\n",
      reason, fp.arena_bytes, fp.lt_workspace_bytes, fp.total_bytes());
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

void InferenceEngine::Scheduler::forward_prefill(const std::vector<std::vector<int64_t>>& tokens,
                                                 GenerationState& state, DeviceLogits& logits,
                                                 int chunk_size) {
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

std::string InferenceEngine::Scheduler::prefill_key(const GenerationState& state) {
  return state.adapter_identity + '\n' + state.initial_state_identity + '\n' +
         std::to_string(reinterpret_cast<std::uintptr_t>(state.adapter_gpu.get())) +
         (state.wkv32 ? "\nfp32" : "\nfp16");
}

// One forward for queued prefill chunks (at most one pass between decode
// steps). Multi-chunk prompts remain owned by the scheduler across chunks,
// packing all compatible concurrent prompts into full Tensor Core sweeps
// without HTTP thread ping-pong. Unfinished jobs rotate to the back of the
// prefill queue so concurrent multi-chunk requests advance together instead
// of staggering early arrivals into fragmented decode waves.
InferenceEngine::Scheduler::PrefillPassResult InferenceEngine::Scheduler::prefill_pass(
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

void InferenceEngine::Scheduler::prefill_single(PrefillJob& job, int T) {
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

void InferenceEngine::Scheduler::prefill_packed(const std::vector<std::shared_ptr<PrefillJob>>& picked,
                                                int rows, int T) {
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
      if (state.request_started == std::chrono::steady_clock::time_point{}) state.request_started = now;
      for (int r = 0; r < state.batch_size; ++r, ++slot) {
        queue_state_row(state, r, pack, slot, gather);
        const auto& src_row = (*job->tokens)[static_cast<std::size_t>(r)];
        tokens.emplace_back(src_row.begin() + job->offset, src_row.begin() + job->offset + T);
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
        job->error = std::make_exception_ptr(
            std::runtime_error("incompatible model/adapter/initial-state cache identity"));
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
        if (final_chunk) queue_logits_row(prefill_logits, slot, logits, r, scatter);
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

}  // namespace rwkv7_server
