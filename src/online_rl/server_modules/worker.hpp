#pragma once
#include "runtime.hpp"

namespace rwkv_online_rl::detail {
class Worker {
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::deque<std::shared_ptr<Runtime::ContinuousReq>> comp_queue_;
  bool stop_ = false;
  bool continuous_ = false;
  Runtime *runtime_ = nullptr;
  std::thread thread_;

public:
  Worker(const std::string &gemm_mode, Runtime *runtime = nullptr,
         bool continuous_batching = false);
  ~Worker();
  bool enqueue(std::function<void()> job);
  bool enqueue_completion(std::shared_ptr<Runtime::ContinuousReq> req);
};
} // namespace rwkv_online_rl::detail
