#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server {

class PrefillBatchLimitExceeded : public std::runtime_error {
 public:
  PrefillBatchLimitExceeded(int request_batch_size, int max_batch_size);

  int request_batch_size() const { return request_batch_size_; }
  int max_batch_size() const { return max_batch_size_; }

 private:
  int request_batch_size_ = 0;
  int max_batch_size_ = 0;
};

struct PrefillRequest {
  int batch_size = 1;
  // Token counts per prompt row; empty falls back to batch_size * default_chunk_size.
  std::vector<int> prompt_lengths;
  bool requires_prefill = true;
  std::string label;
};

class PrefillAdmissionController {
 public:
  using CapacityProvider = std::function<PrefillCapacity()>;
  using ResidentWorkspaceProvider = std::function<WorkspaceFootprint()>;
  using ReclaimCallback = std::function<void()>;
  using ActiveWorkProvider = std::function<bool()>;
  using CancelCallback = std::function<bool()>;

  struct Snapshot {
    int hard_max_batch_size = 0;
    int dynamic_max_batch_size = 0;
    int reserved_batch_size = 0;
    std::size_t reserved_vram_bytes = 0;
    std::size_t queued_requests = 0;
    PrefillCapacity capacity;
    WorkspaceFootprint resident_workspace;
  };

  class Permit {
   public:
    Permit() = default;
    Permit(const Permit&) = delete;
    Permit& operator=(const Permit&) = delete;
    Permit(Permit&& other) noexcept;
    Permit& operator=(Permit&& other) noexcept;
    ~Permit();

    explicit operator bool() const { return controller_ != nullptr; }
    int batch_size() const { return batch_size_; }
    std::size_t reserved_bytes() const { return reserved_bytes_; }
    int actual_chunk_len() const { return actual_chunk_len_; }
    std::uint64_t ticket() const { return ticket_; }
    void release();

   private:
    friend class PrefillAdmissionController;
    Permit(
        PrefillAdmissionController* controller,
        int batch_size,
        std::size_t reserved_bytes,
        int actual_chunk_len,
        std::uint64_t ticket);

    PrefillAdmissionController* controller_ = nullptr;
    int batch_size_ = 0;
    std::size_t reserved_bytes_ = 0;
    int actual_chunk_len_ = 0;
    std::uint64_t ticket_ = 0;
  };

  // How long the head of the queue may wait for VRAM while no prefill holds a
  // reservation. Nothing in flight can release capacity then, so a longer wait
  // means the request will never fit and it is rejected instead of hanging.
  static constexpr std::chrono::milliseconds kDefaultIdleStallTimeout{2000};

  explicit PrefillAdmissionController(
      CapacityProvider capacity_provider,
      std::chrono::milliseconds idle_stall_timeout = kDefaultIdleStallTimeout,
      ResidentWorkspaceProvider resident_workspace_provider = {},
      ReclaimCallback reclaim_callback = {},
      ActiveWorkProvider active_work_provider = {});

  std::optional<Permit> acquire(
      const PrefillRequest& request,
      const CancelCallback& should_cancel = {});
  std::optional<Permit> acquire(
      int request_batch_size,
      std::string request_label,
      const CancelCallback& should_cancel = {});
  void notify_workspace_changed();
  Snapshot snapshot(bool refresh_capacity = true);

 private:
  struct QueueEntry {
    std::uint64_t ticket = 0;
    int batch_size = 0;
    std::string label;
  };

  struct RequestEstimate {
    int batch_size = 0;
    int actual_chunk_len = 0;
    std::size_t total_needed_bytes = 0;
    int max_fit_batch_size = 0;
  };

  void release(
      int batch_size,
      std::size_t reserved_bytes,
      int actual_chunk_len,
      std::uint64_t ticket);
  void refresh_capacity_locked();
  std::size_t usable_vram_bytes_locked() const;
  RequestEstimate estimate_request_locked(const PrefillRequest& request) const;
  void remove_ticket_locked(std::uint64_t ticket);

  CapacityProvider capacity_provider_;
  ResidentWorkspaceProvider resident_workspace_provider_;
  ReclaimCallback reclaim_callback_;
  ActiveWorkProvider active_work_provider_;
  std::chrono::milliseconds idle_stall_timeout_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<QueueEntry> queue_;
  PrefillCapacity capacity_;
  WorkspaceFootprint resident_workspace_;
  int hard_max_batch_size_ = 0;
  int dynamic_max_batch_size_ = 0;
  int reserved_batch_size_ = 0;
  std::size_t reserved_vram_bytes_ = 0;
  std::uint64_t next_ticket_ = 0;
};

}  // namespace rwkv7_server
