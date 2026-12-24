#include "worker.hpp"

namespace rwkv_online_rl::detail {
Worker::Worker(const std::string &gemm_mode, Runtime *runtime,
               bool continuous_batching)
    : continuous_(continuous_batching && runtime != nullptr),
      runtime_(runtime) {
  int dev = 0;
  gpu_check(cudaGetDevice(&dev), "Worker query device");
  const bool consistent = (gemm_mode != "auto");
  const bool tensor_cores = (gemm_mode == "bf16");
  thread_ = std::thread([this, consistent, tensor_cores, dev] {
    gpu_check(cudaSetDevice(dev), "Worker bind device");
    set_consistent_forward(consistent, tensor_cores, kOnlineRlPinnedRows);
    if (!continuous_) {
      for (;;) {
        std::function<void()> job;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
          if (stop_ && queue_.empty())
            return;
          job = std::move(queue_.front());
          queue_.pop_front();
        }
        job();
      }
    }
    // Continuous-batching GPU owner loop.
    std::vector<Runtime::ActiveSlot> active_slots;
    std::deque<Runtime::ActiveSlot> pending_slots;
    float active_temp = 1.0f;
    for (;;) {
      std::deque<std::function<void()>> ctrl_jobs;
      std::deque<std::shared_ptr<Runtime::ContinuousReq>> new_reqs;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.empty() && comp_queue_.empty() && active_slots.empty() &&
            pending_slots.empty()) {
          cv_.wait(lock, [&] {
            return stop_ || !queue_.empty() || !comp_queue_.empty();
          });
        }
        if (stop_ && queue_.empty() && comp_queue_.empty() &&
            active_slots.empty() && pending_slots.empty())
          return;
        // Drain admitted requests, including pending rows, before
        // switching policy or reusing decoder slots in control jobs.
        if (active_slots.empty() && pending_slots.empty())
          ctrl_jobs.swap(queue_);
        if (queue_.empty())
          new_reqs.swap(comp_queue_);
      }
      // 1. Run high-priority control jobs (e.g. /v1/weights/sync, /health,
      // /v1/logprobs, /v1/train, /v1/publish) cleanly between decode steps.
      while (!ctrl_jobs.empty()) {
        auto job = std::move(ctrl_jobs.front());
        ctrl_jobs.pop_front();
        job();
      }
      // 2. Admit newly arrived continuous-batching completion requests.
      while (!new_reqs.empty()) {
        auto req = std::move(new_reqs.front());
        new_reqs.pop_front();
        // Only the decoder thread can validate against the active snapshot.
        // Control jobs drain all admitted rows before any subsequent swap.
        if (!runtime_->actor_weights_consistent()) {
          req->reject(std::make_exception_ptr(HttpError(
              503, "actor weights inconsistent after failed sync; "
                   "retry /v1/weights/sync")));
          continue;
        }
        if (!runtime_->matches_active(*req)) {
          req->reject(
              std::make_exception_ptr(HttpError(409, "actor version changed")));
          continue;
        }
        if (req->remaining_rows == 0) {
          try {
            const auto h = runtime_->health();
            req->resolve(runtime_->format_completions_response(
                h["policy_version"].asString(), h["published_step"].asUInt64(),
                h["published_step"].asUInt64(), req->temperature,
                req->requested_max_new, req->rows, req->started));
          } catch (...) {
            req->reject(std::current_exception());
          }
          continue;
        }
        for (size_t i = 0; i < req->rows.size(); ++i) {
          if (req->rows[i].active)
            pending_slots.push_back({req, int(i)});
        }
      }
      // 3. Step all active + newly admitted rows together by 1 decode token.
      if (!active_slots.empty() || !pending_slots.empty()) {
        try {
          runtime_->continuous_admit_and_step(active_slots, pending_slots,
                                              active_temp);
        } catch (...) {
          auto err = std::current_exception();
          std::set<Runtime::ContinuousReq *> failed;
          auto reject = [&](const auto &slot) {
            if (failed.insert(slot.req.get()).second) {
              try {
                slot.req->reject(err);
              } catch (...) {
              }
            }
          };
          for (auto &s : active_slots)
            reject(s);
          for (auto &s : pending_slots)
            reject(s);
          active_slots.clear();
          pending_slots.clear();
        }
      }
    }
  });
}

Worker::~Worker() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_one();
  thread_.join();
}

bool Worker::enqueue(std::function<void()> job) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (stop_ || queue_.size() >= 64)
    return false;
  queue_.push_back(std::move(job));
  cv_.notify_one();
  return true;
}

bool Worker::enqueue_completion(std::shared_ptr<Runtime::ContinuousReq> req) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (stop_ || !continuous_ || comp_queue_.size() >= 256)
    return false;
  comp_queue_.push_back(std::move(req));
  cv_.notify_one();
  return true;
}
} // namespace rwkv_online_rl::detail
