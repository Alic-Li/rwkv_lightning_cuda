#include "scheduler.hpp"
#include "prompt_cache.hpp"
#include <algorithm>
#include <numeric>

namespace rwkv7_server {

void InferenceEngine::prefill_batch_chunked(const std::vector<std::vector<int64_t>>& sorted_prompt_ids,
                                            GenerationState& state, DeviceLogits& logits) const {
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
    while (active_count < batch_size &&
           pos[static_cast<size_t>(active_count)] < lengths[static_cast<size_t>(active_count)]) {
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
      chunk_tokens.emplace_back(prompt_ids.begin() + begin, prompt_ids.begin() + begin + step);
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

std::string InferenceEngine::generate_one(const std::string& prompt, GenerationState& state,
                                          const GenerateOptions& options, const StreamCallback* emit,
                                          int stream_index, int chunk_size,
                                          const ControlCallback& should_stop, GenerationStats* out_stats,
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
  auto decode_options = options;
  if (model_->wants_history())
    decode_options.history = std::make_shared<const std::vector<int64_t>>(encode_prompt(prompt));
  const auto decode = scheduler().generate(state, logits, decode_options, chunk_size,
                                           [&](int, const std::string& text) {
                                             result += text;
                                             return !emit || (*emit)(stream_index, text);
                                           },
                                           should_stop, {});
  record_decode_telemetry(static_cast<uint64_t>(std::max(0, decode.generated_tokens)), decode.decode_seconds);
  const int prompt_tokens = stats.prompt_tokens;
  const double prefill_seconds = stats.prefill_seconds;
  stats = decode;
  stats.prompt_tokens = prompt_tokens;
  stats.prefill_seconds = prefill_seconds;
  if (out_stats) *out_stats = std::move(stats);
  return result;
}

std::vector<std::string> InferenceEngine::batch_generate(const std::vector<std::string>& prompts,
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
    const std::vector<std::string>& prompts, GenerationState& state, const GenerateOptions& options,
    GenerationStats* out_stats, const StatsCallback& on_prefill_complete) const {
  std::vector<std::string> outputs(prompts.size());
  auto stats = batch_generate_stream_with_state(
      prompts, state, options, 32,
      [&](int row, const std::string& text) {
        outputs.at(row) += text;
        return true;
      },
      {}, on_prefill_complete);
  if (out_stats) *out_stats = std::move(stats);
  return outputs;
}

std::vector<std::string> InferenceEngine::batch_generate_state(const std::vector<std::string>& prompts,
                                                               GenerationState& state,
                                                               const GenerateOptions& options,
                                                               GenerationStats* out_stats) const {
  if (prompts.size() != 1 || state.batch_size != 1) {
    throw std::runtime_error("stateful generation only supports single prompt batch");
  }
  return {generate_one(prompts.front(), state, options, nullptr, 0, 0, {}, out_stats)};
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_stream(
    const std::vector<std::string>& prompts, const GenerateOptions& options, int chunk_size,
    const StreamCallback& emit, const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete) const {
  GenerationStats stats;
  if (prompts.empty()) {
    return stats;
  }

  auto state = model_->create_state(static_cast<int>(prompts.size()));
  return batch_generate_stream_with_state(prompts, state, options, chunk_size, emit, should_stop,
                                          on_prefill_complete);
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_stream_with_state(
    const std::vector<std::string>& prompts, GenerationState& state, const GenerateOptions& options,
    int chunk_size, const StreamCallback& emit, const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete, const std::optional<std::string>& prompt_cache_state_id,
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
    prefill_cached(sorted_prompt_ids, sorted_to_original, state, logits, *prompt_cache_state_id,
                   options.adapter_id, stats);
  } else {
    prefill_batch_chunked(sorted_prompt_ids, state, logits);
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  stats.prefill_seconds = std::chrono::duration<double>(prefill_end - prefill_begin).count();
  record_prefill_telemetry(static_cast<uint64_t>(std::max(0, stats.prompt_tokens)),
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
  auto decode_options = options;
  if (batch_size == 1 && model_->wants_history())
    decode_options.history = std::make_shared<const std::vector<int64_t>>(sorted_prompt_ids.front());
  auto decoded = scheduler().generate(
      state, logits, decode_options, chunk_size,
      [&](int row, const std::string& text) { return emit(int(sorted_to_original[row]), text); }, should_stop,
      [&](const GenerationStats& row_decoded) {
        if (on_row_stop) on_row_stop(remap(row_decoded));
      });
  record_decode_telemetry(static_cast<uint64_t>(std::max(0, decoded.generated_tokens)),
                          decoded.decode_seconds);
  return remap(std::move(decoded));
}

InferenceEngine::GenerationStats InferenceEngine::batch_generate_state_stream(
    const std::vector<std::string>& prompts, GenerationState& state, const GenerateOptions& options,
    int chunk_size, const StreamCallback& emit, const ControlCallback& should_stop,
    const StatsCallback& on_prefill_complete) const {
  if (prompts.size() != 1 || state.batch_size != 1) {
    throw std::runtime_error("stateful generation only supports single prompt batch");
  }
  GenerationStats stats;
  generate_one(prompts.front(), state, options, &emit, 0, chunk_size, should_stop, &stats,
               on_prefill_complete);
  return stats;
}

int InferenceEngine::prefill_prompt(const std::string& prompt, GenerationState& state,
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
  record_prefill_telemetry(static_cast<uint64_t>(prompt_ids.size()), 0,
                           std::chrono::duration<double>(prefill_end - prefill_begin).count());
  return static_cast<int>(prompt_ids.size());
}

InferenceEngine::GenerationStats InferenceEngine::generate_from_logits_stream(
    GenerationState& state, DeviceLogits& logits, const GenerateOptions& options, int chunk_size,
    const StreamCallback& emit, const ControlCallback& should_stop) const {
  bind_adapter(state, options.adapter);
  model_->prepare_adapter(state);
  if (state.batch_size != 1 || logits.rows != 1) {
    throw std::runtime_error("logit continuation only supports single prompt batch");
  }

  auto stats = scheduler().generate(state, logits, options, chunk_size, emit, should_stop, {});
  record_decode_telemetry(static_cast<uint64_t>(std::max(0, stats.generated_tokens)), stats.decode_seconds);
  return stats;
}

}  // namespace rwkv7_server
