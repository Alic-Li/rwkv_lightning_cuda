#include "scheduler.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

namespace rwkv7_server {

InferenceEngine::Scheduler::Scheduler(std::shared_ptr<IModelBackend> m, std::shared_ptr<TrieTokenizer> t,
                                      int limit, int prefill_chunk_size)
    : model(std::move(m)),
      tokenizer(std::move(t)),
      max_rows(limit),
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

InferenceEngine::Scheduler::~Scheduler() {
  {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
  }
  changed.notify_all();
  worker.join();
}

void InferenceEngine::Scheduler::admit(const std::shared_ptr<Request>& req) {
  for (int i = 0; i < req->state->batch_size; ++i) {
    auto row = std::make_shared<Row>();
    row->request = req;
    row->index = i;
    if (req->state->batch_size == 1) row->stop_tail = req->state->text_stop_tail;
    pending_rows.push_back(std::move(row));
  }
}

void InferenceEngine::Scheduler::admit_pending() {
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
    if (occupied >= size_t(max_rows) || backpressured(*req)) {
      ++it;
      continue;
    }
    Group* target = nullptr;
    for (auto& group : groups) {
      if (group->wkv32 == req->state->wkv32) {
        target = group.get();
        break;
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

void InferenceEngine::Scheduler::fail(Group& group, std::exception_ptr error) {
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

void InferenceEngine::Scheduler::loop() {
  // Device selection is thread-local on CUDA and HIP.
  const auto device_error = cudaSetDevice(device);
  using Clock = std::chrono::steady_clock;
  const auto never = Clock::time_point::max();
  auto decode_deadline = never;
  for (;;) {
    std::deque<std::shared_ptr<Request>> arrivals;
    std::vector<std::shared_ptr<PrefillJob>> queued;
    bool shutdown;
    {
      std::unique_lock<std::mutex> lock(mutex);
      auto all_groups_idle = [&]() {
        for (const auto& g : groups) {
          if (!g->rows.empty() || !g->incoming.empty() || g->pinned_prefill_slots > 0) return false;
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
          const bool woke = changed.wait_for(lock, std::chrono::milliseconds(200), [&] {
            return stopping || !incoming.empty() || !prefill.empty() ||
                   reclaim_requested.load(std::memory_order_acquire);
          });
          if ((!woke || reclaim_requested.load(std::memory_order_acquire)) && incoming.empty() &&
              prefill.empty() && !stopping) {
            lock.unlock();
            for (auto& g : groups) release(*g);
            groups.clear();
            prefill_pack = {};
            prefill_logits = {};
            lock.lock();
          }
        } else {
          const std::size_t resident_total = resident_prefill_arena_bytes.load(std::memory_order_acquire) +
                                             resident_prefill_lt_bytes.load(std::memory_order_acquire);
          // Hybrid prefill uses the decode workspace, even when there is no
          // separate prefill arena. Keep it warm only across short idle gaps.
          if (decode_workspace && decode_deadline == never) {
            decode_deadline = Clock::now() + prefill_workspace_idle_timeout;
          }
          auto deadline = decode_deadline;
          if (prefill_workspace && resident_total >= prefill_workspace_reclaim_threshold_bytes) {
            if (last_prefill_time != Clock::time_point{}) {
              deadline = std::min(deadline, last_prefill_time + prefill_workspace_idle_timeout);
            }
            if (last_large_prefill_time != Clock::time_point{}) {
              deadline = std::min(deadline, last_large_prefill_time + prefill_workspace_idle_timeout * 2);
            }
          }
          auto wake = [&] {
            return stopping || !incoming.empty() || !prefill.empty() ||
                   reclaim_requested.load(std::memory_order_acquire);
          };
          if (deadline == never) {
            changed.wait(lock, wake);
          } else {
            changed.wait_until(lock, deadline, wake);
          }
        }
      }
      if (!incoming.empty() || !prefill.empty()) decode_deadline = never;
      arrivals.swap(incoming);
      queued.assign(prefill.begin(), prefill.end());
      shutdown = stopping;
    }
    for (auto& req : arrivals) admit(req);
    if (shutdown)
      for (auto& row : pending_rows) row->request->cancelled = true;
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
        if (job->error)
          job->done.set_exception(job->error);
        else
          job->done.set_value();
      }
    };

    std::vector<std::shared_ptr<PrefillJob>> varlen_queued;
    std::vector<std::shared_ptr<PrefillJob>> legacy_queued;
    if (use_hybrid_varlen) {
      for (const auto& job : queued) {
        if (is_varlen_eligible_prefill(*job))
          varlen_queued.push_back(job);
        else
          legacy_queued.push_back(job);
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
          if (g->wkv32 == w32) {
            found = true;
            break;
          }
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
            try {
              if (req.should_stop()) req.cancelled = true;
            } catch (...) {
              req.error = std::current_exception();
              req.cancelled = true;
            }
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
                changed.wait_for(lock, std::chrono::microseconds(500),
                                 [&] { return stopping || incoming.size() >= expected; });
              }
            }
          } else if (!matching.empty()) {
            // Active decode group had per-row adapters; advance base prefills via fallback.
            apply_prefill_result(prefill_pass(matching));
          }
        } else {
          step(*group);
        }
      } catch (...) {
        fail(*group, std::current_exception());
      }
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
      groups.erase(std::remove_if(groups.begin(), groups.end(),
                                  [](const auto& group) {
                                    return group->rows.empty() && group->incoming.empty() &&
                                           group->pinned_prefill_slots == 0;
                                  }),
                   groups.end());
    }
    // Merged-prefill scratch and large prefill workspace are kept across a burst,
    // then released at a safe idle point when no prefill or decode work is active.
    auto all_groups_idle_after = [&]() {
      for (const auto& g : groups) {
        if (!g->rows.empty() || !g->incoming.empty() || g->pinned_prefill_slots > 0) return false;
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
        if (groups.empty() && decode_workspace && (pressure || Clock::now() >= decode_deadline)) {
          decode_deadline = never;
          release_decode_ws = true;
        }
        if (prefill_workspace) {
          const std::size_t ws_total = resident_prefill_arena_bytes.load(std::memory_order_acquire) +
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
    } else if (released_idle_varlen && (reclaim_now || release_decode_ws)) {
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

}  // namespace rwkv7_server
