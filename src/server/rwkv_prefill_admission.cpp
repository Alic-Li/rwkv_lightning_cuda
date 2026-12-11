#include "rwkv/server/rwkv_prefill_admission.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <limits>
#include <utility>

namespace rwkv7_server {

PrefillBatchLimitExceeded::PrefillBatchLimitExceeded(
    int request_batch_size,
    int max_batch_size)
    : std::runtime_error(
          "bsz overflow, Max bsz=" + std::to_string(max_batch_size)),
      request_batch_size_(request_batch_size),
      max_batch_size_(max_batch_size) {}

PrefillAdmissionController::Permit::Permit(
    PrefillAdmissionController* controller,
    int batch_size,
    std::size_t reserved_bytes,
    int actual_chunk_len,
    std::uint64_t ticket)
    : controller_(controller),
      batch_size_(batch_size),
      reserved_bytes_(reserved_bytes),
      actual_chunk_len_(actual_chunk_len),
      ticket_(ticket) {}

PrefillAdmissionController::Permit::Permit(Permit&& other) noexcept
    : controller_(other.controller_),
      batch_size_(other.batch_size_),
      reserved_bytes_(other.reserved_bytes_),
      actual_chunk_len_(other.actual_chunk_len_),
      ticket_(other.ticket_) {
  other.controller_ = nullptr;
  other.reserved_bytes_ = 0;
}

PrefillAdmissionController::Permit& PrefillAdmissionController::Permit::operator=(
    Permit&& other) noexcept {
  if (this != &other) {
    release();
    controller_ = other.controller_;
    batch_size_ = other.batch_size_;
    reserved_bytes_ = other.reserved_bytes_;
    actual_chunk_len_ = other.actual_chunk_len_;
    ticket_ = other.ticket_;
    other.controller_ = nullptr;
    other.reserved_bytes_ = 0;
  }
  return *this;
}

PrefillAdmissionController::Permit::~Permit() {
  release();
}

void PrefillAdmissionController::Permit::release() {
  if (controller_ != nullptr) {
    controller_->release(batch_size_, reserved_bytes_, actual_chunk_len_, ticket_);
    controller_ = nullptr;
    reserved_bytes_ = 0;
  }
}

PrefillAdmissionController::PrefillAdmissionController(
    CapacityProvider capacity_provider,
    std::chrono::milliseconds idle_stall_timeout,
    ResidentWorkspaceProvider resident_workspace_provider,
    ReclaimCallback reclaim_callback,
    ActiveWorkProvider active_work_provider)
    : capacity_provider_(std::move(capacity_provider)),
      resident_workspace_provider_(std::move(resident_workspace_provider)),
      reclaim_callback_(std::move(reclaim_callback)),
      active_work_provider_(std::move(active_work_provider)),
      idle_stall_timeout_(idle_stall_timeout) {
  if (!capacity_provider_) {
    throw std::runtime_error("prefill capacity provider must not be empty");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  refresh_capacity_locked();
  hard_max_batch_size_ = dynamic_max_batch_size_;
  std::printf(
      "[PrefillQueue] initialized reference_hard_max_bsz=%d default_chunk_size=%d "
      "free_vram_bytes=%zu reserve_vram_bytes=%zu bytes_per_bsz=%zu resident_arena_bytes=%zu\n",
      hard_max_batch_size_,
      capacity_.default_chunk_size,
      capacity_.free_vram_bytes,
      capacity_.reserve_vram_bytes,
      capacity_.bytes_per_batch,
      resident_workspace_.arena_bytes);
  std::fflush(stdout);
}

std::optional<PrefillAdmissionController::Permit> PrefillAdmissionController::acquire(
    int request_batch_size,
    std::string request_label,
    const CancelCallback& should_cancel) {
  PrefillRequest req;
  req.batch_size = request_batch_size;
  req.requires_prefill = true;
  req.label = std::move(request_label);
  return acquire(req, should_cancel);
}

std::optional<PrefillAdmissionController::Permit> PrefillAdmissionController::acquire(
    const PrefillRequest& request,
    const CancelCallback& should_cancel) {
  const int batch_size = std::max(1, request.batch_size);
  PrefillRequest normalized = request;
  normalized.batch_size = batch_size;

  std::unique_lock<std::mutex> lock(mutex_);
  const std::uint64_t ticket = next_ticket_++;
  queue_.push_back({ticket, batch_size, normalized.label});
  bool queued_logged = false;
  bool reclaim_triggered = false;
  std::optional<std::chrono::steady_clock::time_point> idle_stall_since;

  try {
    while (true) {
      if (should_cancel && should_cancel()) {
        remove_ticket_locked(ticket);
        condition_.notify_all();
        std::printf(
            "[PrefillQueue] cancelled ticket=%llu path=%s request_bsz=%d\n",
            static_cast<unsigned long long>(ticket),
            normalized.label.c_str(),
            batch_size);
        std::fflush(stdout);
        return std::nullopt;
      }

      const bool is_turn = !queue_.empty() && queue_.front().ticket == ticket;
      if (is_turn) {
        refresh_capacity_locked();
        const RequestEstimate est = estimate_request_locked(normalized);
        const std::size_t usable = usable_vram_bytes_locked();
        const std::size_t available = usable > reserved_vram_bytes_ ? usable - reserved_vram_bytes_ : 0;

        if (est.total_needed_bytes <= available) {
          reserved_batch_size_ += batch_size;
          reserved_vram_bytes_ += est.total_needed_bytes;
          queue_.pop_front();
          condition_.notify_all();
          std::printf(
              "[PrefillQueue] admitted ticket=%llu path=%s request_bsz=%d actual_chunk_len=%d "
              "free_vram_bytes=%zu req_reserved_bytes=%zu total_reserved_bytes=%zu "
              "resident_arena_bytes=%zu reserved_bsz=%d hard_max_bsz=%d\n",
              static_cast<unsigned long long>(ticket),
              normalized.label.c_str(),
              batch_size,
              est.actual_chunk_len,
              capacity_.free_vram_bytes,
              est.total_needed_bytes,
              reserved_vram_bytes_,
              resident_workspace_.arena_bytes,
              reserved_batch_size_,
              hard_max_batch_size_);
          std::fflush(stdout);
          return Permit(this, batch_size, est.total_needed_bytes, est.actual_chunk_len, ticket);
        }

        const bool has_active_work = active_work_provider_ && active_work_provider_();
        if (reserved_vram_bytes_ == 0 && reserved_batch_size_ == 0 && !has_active_work) {
          if (resident_workspace_.total_bytes() > 0 && reclaim_callback_ && !reclaim_triggered) {
            reclaim_triggered = true;
            reclaim_callback_();
          }
          const auto now = std::chrono::steady_clock::now();
          if (!idle_stall_since) {
            idle_stall_since = now;
          } else if (now - *idle_stall_since >= idle_stall_timeout_) {
            std::printf(
                "[PrefillQueue] rejected ticket=%llu path=%s request_bsz=%d actual_chunk_len=%d "
                "free_vram_bytes=%zu req_reserved_bytes=%zu available_vram_bytes=%zu "
                "resident_arena_bytes=%zu reason=insufficient_free_vram_idle_timeout\n",
                static_cast<unsigned long long>(ticket),
                normalized.label.c_str(),
                batch_size,
                est.actual_chunk_len,
                capacity_.free_vram_bytes,
                est.total_needed_bytes,
                available,
                resident_workspace_.arena_bytes);
            std::fflush(stdout);
            throw PrefillBatchLimitExceeded(batch_size, est.max_fit_batch_size);
          }
        } else {
          idle_stall_since.reset();
        }

        if (!queued_logged) {
          const char* reason = reserved_vram_bytes_ > 0
              ? "waiting_inflight_reservations"
              : (has_active_work ? "waiting_active_decode" : "insufficient_free_vram");
          std::printf(
              "[PrefillQueue] queued ticket=%llu path=%s request_bsz=%d actual_chunk_len=%d "
              "requests_ahead=%zu free_vram_bytes=%zu req_reserved_bytes=%zu "
              "total_reserved_bytes=%zu resident_arena_bytes=%zu reserved_bsz=%d reason=%s\n",
              static_cast<unsigned long long>(ticket),
              normalized.label.c_str(),
              batch_size,
              est.actual_chunk_len,
              queue_.empty() ? 0 : queue_.size() - 1,
              capacity_.free_vram_bytes,
              est.total_needed_bytes,
              reserved_vram_bytes_,
              resident_workspace_.arena_bytes,
              reserved_batch_size_,
              reason);
          std::fflush(stdout);
          queued_logged = true;
        }
      } else if (!queued_logged) {
        refresh_capacity_locked();
        const RequestEstimate est = estimate_request_locked(normalized);
        std::printf(
            "[PrefillQueue] queued ticket=%llu path=%s request_bsz=%d actual_chunk_len=%d "
            "requests_ahead=%zu free_vram_bytes=%zu req_reserved_bytes=%zu "
            "total_reserved_bytes=%zu resident_arena_bytes=%zu reserved_bsz=%d reason=fifo_ahead\n",
            static_cast<unsigned long long>(ticket),
            normalized.label.c_str(),
            batch_size,
            est.actual_chunk_len,
            queue_.empty() ? 0 : queue_.size() - 1,
            capacity_.free_vram_bytes,
            est.total_needed_bytes,
            reserved_vram_bytes_,
            resident_workspace_.arena_bytes,
            reserved_batch_size_);
        std::fflush(stdout);
        queued_logged = true;
      }
      condition_.wait_for(lock, std::chrono::milliseconds(100));
    }
  } catch (...) {
    remove_ticket_locked(ticket);
    condition_.notify_all();
    throw;
  }
}

void PrefillAdmissionController::notify_workspace_changed() {
  condition_.notify_all();
}

PrefillAdmissionController::Snapshot PrefillAdmissionController::snapshot(
    bool refresh_capacity) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (refresh_capacity) {
    refresh_capacity_locked();
  }
  Snapshot out;
  out.hard_max_batch_size = hard_max_batch_size_;
  out.dynamic_max_batch_size = dynamic_max_batch_size_;
  out.reserved_batch_size = reserved_batch_size_;
  out.reserved_vram_bytes = reserved_vram_bytes_;
  out.queued_requests = queue_.size();
  out.capacity = capacity_;
  out.resident_workspace = resident_workspace_;
  return out;
}

void PrefillAdmissionController::release(
    int batch_size,
    std::size_t reserved_bytes,
    int actual_chunk_len,
    std::uint64_t ticket) {
  std::lock_guard<std::mutex> lock(mutex_);
  reserved_batch_size_ = std::max(0, reserved_batch_size_ - batch_size);
  reserved_vram_bytes_ =
      reserved_vram_bytes_ > reserved_bytes ? reserved_vram_bytes_ - reserved_bytes : 0;
  refresh_capacity_locked();
  std::printf(
      "[PrefillQueue] released ticket=%llu request_bsz=%d actual_chunk_len=%d "
      "free_vram_bytes=%zu released_bytes=%zu total_reserved_bytes=%zu "
      "resident_arena_bytes=%zu reserved_bsz=%d\n",
      static_cast<unsigned long long>(ticket),
      batch_size,
      actual_chunk_len,
      capacity_.free_vram_bytes,
      reserved_bytes,
      reserved_vram_bytes_,
      resident_workspace_.arena_bytes,
      reserved_batch_size_);
  std::fflush(stdout);
  condition_.notify_all();
}

void PrefillAdmissionController::refresh_capacity_locked() {
  capacity_ = capacity_provider_();
  resident_workspace_ =
      resident_workspace_provider_ ? resident_workspace_provider_() : WorkspaceFootprint{};
  dynamic_max_batch_size_ = std::max(0, capacity_.max_batch_size);
}

std::size_t PrefillAdmissionController::usable_vram_bytes_locked() const {
  if (capacity_.arena_bytes_per_token == 0 && capacity_.free_vram_bytes == 0 &&
      capacity_.total_vram_bytes == 0) {
    return static_cast<std::size_t>(std::max(0, capacity_.max_batch_size)) *
           capacity_.bytes_per_batch;
  }
  return capacity_.free_vram_bytes > capacity_.reserve_vram_bytes
      ? capacity_.free_vram_bytes - capacity_.reserve_vram_bytes
      : 0;
}

PrefillAdmissionController::RequestEstimate PrefillAdmissionController::estimate_request_locked(
    const PrefillRequest& request) const {
  RequestEstimate est;
  const int B = std::max(1, request.batch_size);
  est.batch_size = B;

  const int max_chunk = capacity_.default_chunk_size > 0 ? capacity_.default_chunk_size : 1;
  if (capacity_.arena_bytes_per_token == 0) {
    int max_len = max_chunk;
    if (!request.prompt_lengths.empty()) {
      max_len = 1;
      for (int len : request.prompt_lengths) {
        max_len = std::max(max_len, len);
      }
    }
    est.actual_chunk_len = request.requires_prefill ? std::min(max_chunk, max_len) : 0;
    est.total_needed_bytes = static_cast<std::size_t>(B) * capacity_.bytes_per_batch;
    const std::size_t usable = usable_vram_bytes_locked();
    const std::size_t fit = capacity_.bytes_per_batch > 0
        ? usable / capacity_.bytes_per_batch
        : static_cast<std::size_t>(std::max(0, capacity_.max_batch_size));
    est.max_fit_batch_size = static_cast<int>(
        std::min<std::size_t>(fit, static_cast<std::size_t>(std::numeric_limits<int>::max())));
    return est;
  }

  const std::size_t usable = usable_vram_bytes_locked();
  if (!request.requires_prefill) {
    est.actual_chunk_len = 0;
    const std::size_t per_row =
        capacity_.state_bytes_per_row + capacity_.logits_bytes_per_row +
        capacity_.sampler_bytes_per_row;
    est.total_needed_bytes = static_cast<std::size_t>(B) * per_row;
    const std::size_t fit = per_row > 0 ? usable / per_row : 0;
    est.max_fit_batch_size = static_cast<int>(
        std::min<std::size_t>(fit, static_cast<std::size_t>(std::numeric_limits<int>::max())));
    return est;
  }

  std::vector<int> lengths;
  lengths.reserve(static_cast<std::size_t>(B));
  if (request.prompt_lengths.empty()) {
    lengths.assign(static_cast<std::size_t>(B), max_chunk);
  } else {
    for (std::size_t i = 0; i < static_cast<std::size_t>(B); ++i) {
      const int len = i < request.prompt_lengths.size() ? request.prompt_lengths[i] : 1;
      lengths.push_back(std::max(1, len));
    }
  }
  std::sort(lengths.begin(), lengths.end(), std::greater<int>());
  est.actual_chunk_len = std::min(max_chunk, lengths.front());

  // Mirror prefill_batch_chunked's exact active-row / step-length schedule so a
  // single long row does not price every shorter row at the full chunk length.
  std::size_t peak_arena = 0;
  std::size_t peak_phase_extra = 0;
  int active = B;
  int pos = 0;
  while (active > 0) {
    while (active > 0 && pos >= lengths[static_cast<std::size_t>(active - 1)]) {
      --active;
    }
    if (active == 0) {
      break;
    }
    const int rem = lengths[static_cast<std::size_t>(active - 1)] - pos;
    const int step = std::min(rem, max_chunk);
    const std::size_t arena =
        static_cast<std::size_t>(active) * static_cast<std::size_t>(step) *
            capacity_.arena_bytes_per_token +
        static_cast<std::size_t>(active) * capacity_.arena_bytes_per_output_row;
    const std::size_t inc_arena =
        arena > resident_workspace_.arena_bytes ? arena - resident_workspace_.arena_bytes : 0;
    const std::size_t sub_bytes =
        active < B
            ? static_cast<std::size_t>(active) *
                  (capacity_.state_bytes_per_row + capacity_.logits_bytes_per_row)
            : 0;
    peak_arena = std::max(peak_arena, arena);
    peak_phase_extra = std::max(peak_phase_extra, inc_arena + sub_bytes);
    pos += step;
  }

  const std::size_t inc_lt =
      (peak_arena > 0 && resident_workspace_.lt_workspace_bytes == 0)
          ? capacity_.cublas_lt_workspace_bytes
          : 0;
  const std::size_t base_per_row =
      capacity_.state_bytes_per_row + capacity_.logits_bytes_per_row;
  est.total_needed_bytes =
      static_cast<std::size_t>(B) * base_per_row + peak_phase_extra + inc_lt;

  const std::size_t variable = est.total_needed_bytes > inc_lt ? est.total_needed_bytes - inc_lt : 0;
  const std::size_t per_row_effective = std::max<std::size_t>(1, variable / static_cast<std::size_t>(B));
  const std::size_t fit = usable > inc_lt ? (usable - inc_lt) / per_row_effective : 0;
  est.max_fit_batch_size = static_cast<int>(
      std::min<std::size_t>(fit, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  return est;
}

void PrefillAdmissionController::remove_ticket_locked(std::uint64_t ticket) {
  const auto it = std::find_if(queue_.begin(), queue_.end(), [&](const QueueEntry& entry) {
    return entry.ticket == ticket;
  });
  if (it != queue_.end()) {
    queue_.erase(it);
  }
}

}  // namespace rwkv7_server
