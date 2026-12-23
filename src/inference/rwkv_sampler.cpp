#include "rwkv/inference/rwkv_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <stdexcept>

#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

#include "sampling.h"

namespace rwkv7_server {
namespace {

std::uint64_t make_sampler_seed() {
  std::random_device rd;
  const auto time_seed = static_cast<std::uint64_t>(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
  return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()) ^ time_seed;
}

template <class T>
T* ensure_pinned_host(std::shared_ptr<T>& ptr, std::size_t& cap, std::size_t need) {
  if (need == 0) return ptr.get();
  if (ptr && cap >= need) return ptr.get();
  T* raw = nullptr;
  if (cudaHostAlloc(reinterpret_cast<void**>(&raw), need * sizeof(T),
                    cudaHostAllocDefault) == cudaSuccess &&
      raw != nullptr) {
    ptr.reset(raw, [](T* p) {
      if (p) (void)cudaFreeHost(p);
    });
    cap = need;
    return ptr.get();
  }
  (void)cudaGetLastError();
  return nullptr;
}

}  // namespace

SamplerPenaltyState make_sampler_penalties(int vocab_size, int batch_size) {
  if (vocab_size <= 0) {
    throw std::runtime_error("invalid sampler vocab size");
  }
  if (batch_size <= 0) {
    throw std::runtime_error("invalid sampler batch size");
  }

  SamplerPenaltyState state;
  state.batch_size = batch_size;
  state.vocab_size = vocab_size;
  state.penalties.resize(static_cast<std::size_t>(batch_size) * vocab_size, "alloc sampler penalties");
  state.probs.resize(static_cast<std::size_t>(batch_size) * vocab_size, "alloc sampler probs");
  state.outputs.resize(batch_size, "alloc sampler outputs");
  state.rand_states.resize(rwkv_sampling::rand_state_bytes(batch_size), "alloc sampler rand states");
  state.penalties.zero("zero sampler penalties");

  rwkv7_fast_v4::check_cuda(
      rwkv_sampling::setup_rand_raw(state.rand_states.p, make_sampler_seed(), batch_size, 0),
      "setup sampler rand state");
  rwkv7_fast_v4::check_cuda(cudaStreamSynchronize(0), "sync sampler rand state");
  return state;
}

std::vector<int> sample_batch_repetition_temperature_topk_topp(
    const DeviceLogits& logits,
    SamplerPenaltyState& penalties,
    const GenerateOptions& options) {
  if (logits.rows <= 0) {
    throw std::runtime_error("sampler expects at least one logits row");
  }
  if (logits.vocab_size <= 0 || logits.values.p == nullptr) {
    throw std::runtime_error("empty device logits");
  }
  if (penalties.vocab_size != logits.vocab_size) {
    throw std::runtime_error("sampler logits size does not match sampler state");
  }
  if (penalties.batch_size != logits.rows) {
    throw std::runtime_error("sampler batch size does not match logits rows");
  }

  if (options.constraint) {
    if (logits.rows != 1) throw std::invalid_argument("token constraint requires a single output row");
    return sample_rows(logits, penalties, {options}, {0});
  }
  const bool use_repetition_penalty =
      options.alpha_presence != 0.0 || options.alpha_frequency != 0.0;
  if (use_repetition_penalty) {
    rwkv7_fast_v4::check_cuda(
        rwkv_sampling::batch_sampling_repetition_temperature_topk_topp_raw(
            logits.values.p,
            penalties.penalties.p,
            penalties.outputs.p,
            penalties.rand_states.p,
            penalties.probs.p,
            logits.rows,
            1,
            logits.vocab_size,
            options.alpha_presence,
            options.alpha_frequency,
            options.alpha_decay,
            options.temperature,
            options.top_k,
            options.top_p,
            0),
        "launch sampler repetition kernel");
  } else {
    rwkv7_fast_v4::check_cuda(
        rwkv_sampling::batch_sampling_temperature_topk_topp_raw(
            logits.values.p,
            penalties.outputs.p,
            penalties.rand_states.p,
            penalties.probs.p,
            logits.rows,
            1,
            logits.vocab_size,
            options.temperature,
            options.top_k,
            options.top_p,
            0),
        "launch sampler kernel");
  }

  std::vector<int> tokens(static_cast<std::size_t>(logits.rows));
  {
    [[maybe_unused]] HipCaptureGuard capture_guard;
    int* pinned_out = ensure_pinned_host(penalties.pinned_outputs_host,
                                         penalties.pinned_outputs_cap,
                                         tokens.size());
    if (pinned_out != nullptr) {
      rwkv7_fast_v4::check_cuda(
          cudaMemcpyAsync(pinned_out, penalties.outputs.p,
                          tokens.size() * sizeof(int), cudaMemcpyDeviceToHost, 0),
          "copy sampled tokens to pinned host");
      rwkv7_fast_v4::check_cuda(cudaStreamSynchronize(0), "sync sampled tokens");
      std::memcpy(tokens.data(), pinned_out, tokens.size() * sizeof(int));
    } else {
      rwkv7_fast_v4::check_cuda(
          cudaMemcpy(
              tokens.data(),
              penalties.outputs.p,
              static_cast<std::size_t>(logits.rows) * sizeof(int),
              cudaMemcpyDeviceToHost),
          "copy sampled tokens to host");
    }
  }
  return tokens;
}

std::vector<int> sample_rows_indexed(
    const DeviceLogits& logits, SamplerPenaltyState& penalties,
    const std::vector<int>& slot_indices,
    const std::vector<GenerateOptions>& options, const std::vector<int>& steps,
    cudaStream_t stream) {
  const int batch = static_cast<int>(options.size());
  const bool indexed = !slot_indices.empty();
  if (batch <= 0 || logits.vocab_size != penalties.vocab_size ||
      steps.size() != options.size() ||
      (indexed && static_cast<int>(slot_indices.size()) != batch))
    throw std::invalid_argument("row sampler shape mismatch");
  const int slot_cap = sampler_row_capacity(penalties);
  const std::size_t logits_rows_cap =
      logits.vocab_size > 0 ? logits.values.n / static_cast<std::size_t>(logits.vocab_size) : 0;
  if (!indexed && (logits.rows != penalties.batch_size || batch != logits.rows))
    throw std::invalid_argument("row sampler shape mismatch");
  std::vector<rwkv_sampling::RowSamplingOptions> rows;
  rows.reserve(options.size());
  bool scoring = false;
  for (size_t i = 0; i < options.size(); ++i) {
    const int slot = indexed ? slot_indices[i] : static_cast<int>(i);
    if (slot < 0 || slot >= slot_cap || static_cast<std::size_t>(slot) >= logits_rows_cap)
      throw std::invalid_argument("row sampler slot out of range");
    const auto& o = options[i];
    auto row = rwkv_sampling::sampling_options(logits.vocab_size, o.temperature, o.top_k,
        o.top_p, o.alpha_presence, o.alpha_frequency, o.alpha_decay);
    const int step = o.force_reasoning_token_offset + steps[i];
    row.force_reasoning_mask = o.force_reasoning && step >= 1 && step <= 2;
    row.slot_index = slot;
    rows.push_back(row);
    if (o.scores) {
      scoring = true;
      rows.back().score_target = o.scores->targets.empty() ? -1 : o.scores->targets.at(steps[i]);
    }
  }
  // Keep masks independent of physical slots, including MTP subset passes.
  const std::size_t words = (logits.vocab_size + 31) / 32;
  std::vector<std::uint32_t> masks;
  for (const auto& o : options) {
    if (!o.constraint) continue;
    const auto& mask = o.constraint->allowed_tokens();
    if (mask.size() != words) throw std::invalid_argument("invalid token mask size");
    masks.insert(masks.end(), mask.begin(), mask.end());
  }
  if (!masks.empty()) {
    penalties.token_masks.resize(masks.size(), "allocate token masks");
    auto* mask = penalties.token_masks.p;
    rwkv7_fast_v4::check_cuda(cudaMemcpyAsync(mask, masks.data(), masks.size() * sizeof(*mask),
        cudaMemcpyHostToDevice, stream), "upload token masks");
    for (size_t i = 0; i < options.size(); ++i) {
      if (!options[i].constraint) continue;
      rows[i].allowed = mask;
      mask += words;
    }
  }
  const std::size_t opt_bytes = rows.size() * sizeof(rows[0]);
  const bool options_changed =
      penalties.cached_row_options_bytes.size() != opt_bytes ||
      penalties.row_options.n < opt_bytes ||
      (opt_bytes > 0 &&
       std::memcmp(penalties.cached_row_options_bytes.data(), rows.data(),
                   opt_bytes) != 0);
  if (options_changed) {
    penalties.row_options.resize(opt_bytes, "allocate row sampling options");
    std::uint8_t* pinned_opts = ensure_pinned_host(penalties.pinned_options_host,
                                                   penalties.pinned_options_cap,
                                                   opt_bytes);
    if (pinned_opts != nullptr && opt_bytes > 0) {
      std::memcpy(pinned_opts, rows.data(), opt_bytes);
      rwkv7_fast_v4::check_cuda(
          cudaMemcpyAsync(penalties.row_options.p, pinned_opts, opt_bytes,
                          cudaMemcpyHostToDevice, stream),
          "upload row sampling options");
    } else {
      rwkv7_fast_v4::check_cuda(
          cudaMemcpyAsync(penalties.row_options.p, rows.data(), opt_bytes,
                          cudaMemcpyHostToDevice, stream),
          "upload row sampling options");
    }
    penalties.cached_row_options_bytes.resize(opt_bytes);
    if (opt_bytes > 0)
      std::memcpy(penalties.cached_row_options_bytes.data(), rows.data(),
                  opt_bytes);
  }
  penalties.probs.resize(static_cast<std::size_t>(batch) * logits.vocab_size, "alloc sampler probs");
  penalties.outputs.resize(static_cast<std::size_t>(batch), "alloc sampler outputs");
  rwkv7_fast_v4::check_cuda(rwkv_sampling::sample_rows_raw(logits.values.p,
      penalties.penalties.p, penalties.outputs.p, penalties.rand_states.p, penalties.probs.p,
      batch, logits.vocab_size,
      reinterpret_cast<const rwkv_sampling::RowSamplingOptions*>(penalties.row_options.p), stream),
      "sample independent rows");
  std::vector<float> scores;
  float* pinned_scores = nullptr;
  if (scoring) {
    scores.resize(batch);
    penalties.scores.resize(batch, "allocate scores");
    rwkv7_fast_v4::check_cuda(rwkv_sampling::score_rows_raw(
        logits.values.p, penalties.outputs.p, penalties.scores.p, batch, logits.vocab_size,
        reinterpret_cast<const rwkv_sampling::RowSamplingOptions*>(penalties.row_options.p),
        stream), "score selected tokens");
    pinned_scores = ensure_pinned_host(penalties.pinned_scores_host,
                                       penalties.pinned_scores_cap,
                                       static_cast<std::size_t>(batch));
    rwkv7_fast_v4::check_cuda(
        cudaMemcpyAsync(pinned_scores ? pinned_scores : scores.data(),
                        penalties.scores.p, batch * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "download scores");
  }
  std::vector<int> tokens(static_cast<std::size_t>(batch));
  int* pinned_out = ensure_pinned_host(penalties.pinned_outputs_host,
                                       penalties.pinned_outputs_cap,
                                       tokens.size());
  if (pinned_out != nullptr) {
    rwkv7_fast_v4::check_cuda(
        cudaMemcpyAsync(pinned_out, penalties.outputs.p,
                        tokens.size() * sizeof(int), cudaMemcpyDeviceToHost, stream),
        "download row samples async");
    rwkv7_fast_v4::check_cuda(cudaStreamSynchronize(stream), "sync row samples");
    std::memcpy(tokens.data(), pinned_out, tokens.size() * sizeof(int));
  } else {
    rwkv7_fast_v4::check_cuda(
        cudaMemcpyAsync(tokens.data(), penalties.outputs.p,
                        tokens.size() * sizeof(int), cudaMemcpyDeviceToHost, stream),
        "download row samples");
    rwkv7_fast_v4::check_cuda(cudaStreamSynchronize(stream), "sync row samples");
  }
  if (scoring) {
    if (pinned_scores != nullptr) {
      std::memcpy(scores.data(), pinned_scores,
                  static_cast<std::size_t>(batch) * sizeof(float));
    }
    for (int i = 0; i < batch; ++i) {
      if (auto trace = options[i].scores) {
        trace->ids.push_back(tokens[i]);
        trace->logprobs.push_back(scores[i]);
      }
    }
  }
  return tokens;
}

std::vector<int> sample_rows(
    const DeviceLogits& logits, SamplerPenaltyState& penalties,
    const std::vector<GenerateOptions>& options, const std::vector<int>& steps,
    cudaStream_t stream) {
  return sample_rows_indexed(logits, penalties, {}, options, steps, stream);
}

void copy_sampler_row(const SamplerPenaltyState& src, int src_row,
                      SamplerPenaltyState& dst, int dst_row) {
  if (src.vocab_size != dst.vocab_size || src_row < 0 || src_row >= src.batch_size ||
      dst_row < 0 || dst_row >= dst.batch_size)
    throw std::invalid_argument("invalid sampler row copy");
  [[maybe_unused]] HipCaptureGuard capture_guard;
  rwkv7_fast_v4::check_cuda(cudaMemcpy(dst.penalties.p + size_t(dst_row) * dst.vocab_size,
      src.penalties.p + size_t(src_row) * src.vocab_size,
      src.vocab_size * sizeof(rwkv_sampling::TokenHistory), cudaMemcpyDeviceToDevice), "move row penalties");
  const auto bytes = rwkv_sampling::rand_state_bytes(1);
  rwkv7_fast_v4::check_cuda(cudaMemcpy(dst.rand_states.p + dst_row * bytes,
      src.rand_states.p + src_row * bytes, bytes, cudaMemcpyDeviceToDevice), "move row RNG");
}

int sampler_row_capacity(const SamplerPenaltyState& state) {
  const std::size_t bytes = rwkv_sampling::rand_state_bytes(1);
  if (state.vocab_size <= 0 || bytes == 0) return 0;
  return static_cast<int>(std::min(state.penalties.n / static_cast<std::size_t>(state.vocab_size),
                                   state.rand_states.n / bytes));
}

void append_sampler_row_copies(const SamplerPenaltyState& src, int src_row,
                               SamplerPenaltyState& dst, int dst_row,
                               std::vector<DeviceCopy>& out) {
  if (src.vocab_size != dst.vocab_size || src_row < 0 || src_row >= sampler_row_capacity(src) ||
      dst_row < 0 || dst_row >= sampler_row_capacity(dst))
    throw std::invalid_argument("invalid sampler row copy");
  const std::size_t vocab = static_cast<std::size_t>(src.vocab_size);
  const std::size_t bytes = rwkv_sampling::rand_state_bytes(1);
  out.push_back({src.penalties.p + src_row * vocab, dst.penalties.p + dst_row * vocab,
                 vocab * sizeof(rwkv_sampling::TokenHistory)});
  out.push_back({src.rand_states.p + src_row * bytes, dst.rand_states.p + dst_row * bytes, bytes});
}

void append_sampler_row_reset(SamplerPenaltyState& dst, int dst_row, std::vector<DeviceCopy>& out) {
  if (dst_row < 0 || dst_row >= sampler_row_capacity(dst))
    throw std::invalid_argument("invalid sampler row reset");
  const std::size_t vocab = static_cast<std::size_t>(dst.vocab_size);
  out.push_back({nullptr, dst.penalties.p + dst_row * vocab, vocab * sizeof(rwkv_sampling::TokenHistory)});
}

int sample_repetition_temperature_topk_topp(
    const DeviceLogits& logits,
    SamplerPenaltyState& penalties,
    const GenerateOptions& options) {
  if (logits.rows != 1) {
    throw std::runtime_error("sampler currently expects a single logits row");
  }
  return sample_batch_repetition_temperature_topk_topp(logits, penalties, options).front();
}

}  // namespace rwkv7_server
