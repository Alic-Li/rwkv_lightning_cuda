#include "prompt_cache.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>

namespace rwkv7_server {

InferenceEngine::PromptCache::PromptCache(PrefixCacheCapacity capacity, const IModelBackend& model)
    : layout(capacity.ram || capacity.vram ? model.prefix_row_layout() : PrefixRowLayout{}),
      index(capacity, layout.bytes() + key_bytes + size_t(model.vocab_size()) * sizeof(float)) {
  std::clog << "Prefix cache VRAM=" << capacity.vram << " RAM=" << capacity.ram
            << " entry_bytes=" << index.entry_bytes() << " slots=" << index.capacity() << '\n';
}

void InferenceEngine::PromptCache::transfer(unsigned char* slot, bool gpu, GenerationState& state, size_t row,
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
  const auto kind = gpu ? cudaMemcpyDeviceToDevice : (save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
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
    if (save)
      copy_cache_bytes(slot, gpu, logits, true, vocab * sizeof(float));
    else
      copy_cache_bytes(logits, true, slot, gpu, vocab * sizeof(float));
  }
  check_cache_copy(cudaStreamSynchronize(nullptr));
}

void InferenceEngine::prefill_cached(std::vector<std::vector<int64_t>>& prompt_ids,
                                     std::vector<size_t>& sorted_to_original, GenerationState& state,
                                     DeviceLogits& logits, const std::string& state_id,
                                     const std::string& adapter_id, GenerationStats& stats) const {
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
  for (const auto& part :
       {state_id, adapter_id, initial_identity, adapter_identity, std::string(state.wkv32 ? "fp32" : "fp16")})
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
      cache.transfer(slot, gpu, state, row, logits.values.p + row * logits.vocab_size, logits.vocab_size,
                     true);
    });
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

}  // namespace rwkv7_server
