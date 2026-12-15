#include "rwkv/inference/rwkv_inference_engine.hpp"
#include "engine_modules/scheduler.hpp"
#include "engine_modules/prompt_cache.hpp"
#include <algorithm>
#include <cstdio>

namespace rwkv7_server {

InferenceEngine::Scheduler& InferenceEngine::scheduler() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  if (!scheduler_) {
    scheduler_ = std::make_shared<Scheduler>(model_, tokenizer_, max_decode_batch_size_, prefill_chunk_size_);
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

InferenceEngine::InferenceEngine(std::shared_ptr<IModelBackend> model,
                                 std::shared_ptr<TrieTokenizer> tokenizer, std::string model_name,
                                 int prefill_chunk_size, PrefixCacheCapacity prompt_cache_capacity,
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
    std::fprintf(stderr,
                 "[InferenceEngine] requested decode_batch_size=%d exceeds GPU sustainable limit=%d "
                 "(free_vram_bytes=%zu reserve_vram_bytes=%zu bytes_per_decode_row=%zu); clamping "
                 "decode_batch_size to %d\n",
                 max_decode_batch_size_, cap.max_decode_batch_size, cap.free_vram_bytes,
                 cap.reserve_vram_bytes, cap.bytes_per_decode_row, cap.max_decode_batch_size);
    std::fflush(stderr);
    max_decode_batch_size_ = cap.max_decode_batch_size;
  }
}

void InferenceEngine::record_prefill_telemetry(uint64_t prompt_tokens, uint64_t cached_tokens,
                                               double prefill_seconds) const {
  if (prompt_tokens > 0) {
    total_prompt_tokens_.fetch_add(prompt_tokens, std::memory_order_relaxed);
  }
  if (cached_tokens > 0) {
    total_cached_prompt_tokens_.fetch_add(cached_tokens, std::memory_order_relaxed);
  }
  if (prefill_seconds > 0.0) {
    total_prefill_us_.fetch_add(static_cast<uint64_t>(prefill_seconds * 1e6), std::memory_order_relaxed);
  }
}

void InferenceEngine::record_decode_telemetry(uint64_t generated_tokens, double decode_seconds) const {
  if (generated_tokens > 0) {
    total_generated_tokens_.fetch_add(generated_tokens, std::memory_order_relaxed);
  }
  if (decode_seconds > 0.0) {
    total_decode_us_.fetch_add(static_cast<uint64_t>(decode_seconds * 1e6), std::memory_order_relaxed);
  }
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

}  // namespace rwkv7_server
