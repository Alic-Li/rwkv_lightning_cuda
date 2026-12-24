#include "session.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace rwkv_tune {

namespace {
double compute_median(const std::deque<double> &hist) {
  std::vector<double> vals(hist.begin(), hist.end());
  const std::size_t n = vals.size();
  const std::size_t mid = n / 2;
  std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
  double med = vals[mid];
  if (n % 2 == 0) {
    const double lo = *std::max_element(vals.begin(), vals.begin() + mid);
    med = 0.5 * (lo + med);
  }
  return med;
}
} // namespace

StepMetrics TrainingSession::train_step(PrefetchedBatch &cur) {
  StepMetrics step;
  pending_nonfinite_ = false;
  auto &batch = cur.batch;
  step.global_batch_size = batch.size();
  step.batch_tokens = cur.batch_tokens;
  step.batch_positions = cur.batch_positions;
#ifdef RWKV_NCCL_DP
  const auto rank_step = partition(batch, step);
#endif
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
#ifdef RWKV_NCCL_DP
  check(cudaMemsetAsync(buffers.state_gradient.p, 0,
                        state_count * sizeof(float), stream.value),
        "zero DP state gradient");
#else
  std::fill(accumulated.begin(), accumulated.end(), 0.0f);
#endif
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  const auto groups =
      adapter_groups(batch, micro_bsz, executor.stride1_row_capacity(),
                     rwkv_bf16_training::consistent_forward_enabled());
#else
  const auto groups = state_groups(batch, micro_bsz);
#endif
  step.batch_loss = backward(batch, groups, cur.batch_tokens);
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE) &&                    \
    !defined(RWKV_NCCL_DP)
  check(cudaMemcpyAsync(buffers.state_gradient.p, accumulated.data(),
                        state_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream.value),
        "copy batch gradient");
#endif
  const auto next_opt_step = optimizer_step_ + 1;
  const bool is_wsd =
      (options.lr_schedule == "wsd" || options.lr_schedule == "wsd_1sqrt");
  const std::uint64_t decay_start_step =
      options.warmup_steps + (is_wsd ? options.stable_steps : 0);
  const std::uint64_t eff_decay_start_tokens =
      decay_start_recorded_
          ? decay_start_tokens_
          : (next_opt_step > decay_start_step ? total_trained_tokens_ : 0ULL);
  step.lr = compute_scheduled_lr(
      options, next_opt_step, lr_planned(),
      total_trained_tokens_ + cur.batch_tokens, eff_decay_start_tokens);
#ifdef RWKV_NCCL_DP
  reduce(rank_step, step);
#else
  if (!std::isfinite(step.batch_loss))
    step.nonfinite_detected = true;
#endif
  step.step_grad_norm = update(step.lr, next_opt_step, step);
  if (!step.spike_skipped) {
    if (!decay_start_recorded_ && next_opt_step > decay_start_step) {
      decay_start_tokens_ = total_trained_tokens_;
      decay_start_recorded_ = true;
    }
    ++optimizer_step_;
  }
  step.optimizer_step = optimizer_step_;
  return step;
}

float TrainingSession::backward(const std::vector<Sample> &batch,
                                const MicroGroups &micro_groups,
                                std::size_t batch_tokens) {
  float batch_loss = 0;
  rwkv_bf16_training::BackwardOptions bwd_opts;
  bwd_opts.soft_unlikelihood = true;
  bwd_opts.rkl_clip = options.rkl_clip;
  bwd_opts.allow_nonfinite_loss = spike_guard_enabled();
#if defined(RWKV_NCCL_DP) &&                                                   \
    (defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE))
  next_bucket = 0;
#endif
  for (std::size_t mg_idx = 0; mg_idx < micro_groups.size(); ++mg_idx) {
    const auto &grp = micro_groups[mg_idx];
#if defined(RWKV_NCCL_DP) &&                                                   \
    (defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE))
    if (use_async_ar && mg_idx + 1 == micro_groups.size()) {
      executor.set_layer_backward_hook(
          [this](int layer) { enqueue_buckets(layer); });
    } else {
      executor.set_layer_backward_hook({});
    }
#endif
    if (micro_bsz == 1) {
      const auto &sample = batch[grp.front()];
      batch_loss += executor.backward(
          frozen, sample.tokens, sample.weights, buffers.time_state.p,
          batch_tokens, 1.0f, &sample.labels,
          sample.has_rkl ? &sample.rkl : nullptr, bwd_opts);
    } else {
      std::vector<std::vector<int>> tokens, labels;
      std::vector<std::vector<float>> weights;
      tokens.reserve(grp.size());
      labels.reserve(grp.size());
      weights.reserve(grp.size());
      bool any_rkl = false;
      for (const std::size_t i : grp) {
        tokens.push_back(batch[i].tokens);
        labels.push_back(batch[i].labels);
        weights.push_back(batch[i].weights);
        any_rkl |= batch[i].has_rkl;
      }
      std::vector<std::vector<rwkv_bf16_training::TokenRklMeta>> rkl_batch;
      if (any_rkl) {
        rkl_batch.reserve(grp.size());
        for (const std::size_t i : grp) {
          if (batch[i].has_rkl)
            rkl_batch.push_back(batch[i].rkl);
          else
            rkl_batch.emplace_back(batch[i].tokens.size());
        }
      }
      batch_loss += executor.backward_packed(
          frozen, tokens, weights, buffers.time_state.p, batch_tokens, 1.0f,
          &labels, any_rkl ? &rkl_batch : nullptr, bwd_opts);
    }
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
    accumulate_state(grp.size());
#endif
  }
  return batch_loss;
}

#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
void TrainingSession::accumulate_state(std::size_t samples) {
  const bool use_reduced_state_grad =
      micro_bsz == 1 || !rwkv_bf16_training::consistent_forward_enabled();
#ifdef RWKV_NCCL_DP
  // In consistent mode, accumulate per-lane gradients in sample order;
  // in auto mode (LPT virtual-stream packing), executor.state_gradient()
  // already holds the exact reduced sum across all virtual streams.
  if (use_reduced_state_grad) {
    for (int l = 0; l < L; ++l)
      rwkv_bf16_training::reduce_state_gradient_f32(
          stream.value, 1, H, N,
          executor.state_gradient() + size_t(l) * state_lane,
          buffers.state_gradient.p + size_t(l) * state_lane, true);
  } else {
    for (int l = 0; l < L; ++l)
      rwkv_bf16_training::reduce_state_gradient_f32(
          stream.value, int(samples), H, N,
          executor.lane_state_gradients() +
              size_t(l) * executor.lanes() * state_lane,
          buffers.state_gradient.p + size_t(l) * state_lane, true);
  }
#else
  if (use_reduced_state_grad) {
    host_gradient.resize(state_count);
    check(cudaMemcpyAsync(host_gradient.data(), executor.state_gradient(),
                          host_gradient.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream.value),
          "validate initial state gradient");
    check(cudaStreamSynchronize(stream.value), "read state gradient");
    const bool guard = spike_guard_enabled();
    for (std::size_t i = 0; i < state_count; ++i) {
      const float g = host_gradient[i];
      if (!std::isfinite(g)) {
        if (guard) {
          pending_nonfinite_ = true;
          return;
        }
        throw std::runtime_error("nonfinite dState at layer " +
                                 std::to_string(i / state_lane) +
                                 "; optimizer not executed");
      }
      accumulated[i] += g;
      if (!std::isfinite(accumulated[i]) ||
          std::abs(accumulated[i]) >
              std::sqrt(std::numeric_limits<float>::max())) {
        if (guard) {
          pending_nonfinite_ = true;
          return;
        }
        throw std::runtime_error("batch gradient overflow before optimizer");
      }
    }
  } else {
    // Per-sample gradients [L,lanes,H,K,V] are added in sample order,
    // exactly like single-sample steps, so --micro-bsz changes no bits.
    const std::size_t lanes = executor.lanes();
    host_gradient.resize(state_count * lanes);
    check(cudaMemcpyAsync(host_gradient.data(), executor.lane_state_gradients(),
                          host_gradient.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream.value),
          "validate initial state gradient");
    check(cudaStreamSynchronize(stream.value), "read state gradient");
    const bool guard = spike_guard_enabled();
    for (std::size_t b = 0; b < samples; ++b)
      for (std::size_t i = 0; i < state_count; ++i) {
        const float g =
            host_gradient[(i / state_lane * lanes + b) * state_lane +
                          i % state_lane];
        if (!std::isfinite(g)) {
          if (guard) {
            pending_nonfinite_ = true;
            return;
          }
          throw std::runtime_error("nonfinite dState at layer " +
                                   std::to_string(i / state_lane) +
                                   "; optimizer not executed");
        }
        accumulated[i] += g;
        if (!std::isfinite(accumulated[i]) ||
            std::abs(accumulated[i]) >
                std::sqrt(std::numeric_limits<float>::max())) {
          if (guard) {
            pending_nonfinite_ = true;
            return;
          }
          throw std::runtime_error("batch gradient overflow before optimizer");
        }
      }
  }
#endif
}
#endif

double TrainingSession::update(float lr, std::uint64_t next_step,
                               StepMetrics &step) {
  const bool guard = spike_guard_enabled();
  double step_grad_norm = 0.0;
  bool grad_finite = !pending_nonfinite_ && !step.nonfinite_detected;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  if (!guard) {
    if (!grad_finite)
      throw std::runtime_error(
          "nonfinite/overflow loss or adapter gradient; optimizer not executed");
    step_grad_norm = miss.update(lr, next_step, options.max_grad_norm);
    check(cudaStreamSynchronize(stream.value), "optimizer update");
    return step_grad_norm;
  }
  double checked_norm = 0.0;
  if (!miss.check_gradient(checked_norm))
    grad_finite = false;
  else
    step_grad_norm = checked_norm;
#else
  if (grad_finite) {
    double state_grad_norm_sq = 0.0;
    for (float g : accumulated)
      state_grad_norm_sq += static_cast<double>(g) * g;
    step_grad_norm = std::sqrt(state_grad_norm_sq);
    if (!std::isfinite(step_grad_norm))
      grad_finite = false;
  }
  if (!guard) {
    if (!grad_finite)
      throw std::runtime_error(
          "nonfinite/overflow state gradient; optimizer not executed");
    const float state_grad_scale =
        (options.max_grad_norm > 0.0f &&
         step_grad_norm > static_cast<double>(options.max_grad_norm))
            ? static_cast<float>(static_cast<double>(options.max_grad_norm) /
                                 step_grad_norm)
            : 1.0f;
    if (options.optimizer == "muon") {
      rwkv_bf16_training::MuonConfig muon;
      muon.learning_rate = lr;
      muon.weight_decay = options.weight_decay;
      muon.grad_scale = state_grad_scale;
      rwkv_bf16_training::muon_update_state_f32(
          stream.value, buffers.time_state.p, buffers.state_gradient.p,
          buffers.adam_m.p, state_count, muon, true);
    } else {
      rwkv_bf16_training::AdamConfig adam;
      adam.learning_rate = lr;
      adam.weight_decay = options.weight_decay;
      adam.grad_scale = state_grad_scale;
      rwkv_bf16_training::adam_update_state_f32(
          stream.value, buffers.time_state.p, buffers.state_gradient.p,
          buffers.adam_m.p, buffers.adam_v.p, state_count, next_step, adam,
          true);
    }
    check(cudaStreamSynchronize(stream.value), "optimizer update");
    return step_grad_norm;
  }
#endif

  // Spike Guard decision: all-reduce nonfinite across all DP ranks first, then
  // broadcast both decision and rank-0 step_grad_norm so every rank applies the
  // bit-identical skip/damp decision and gradient clip scale.
#ifdef RWKV_NCCL_DP
  if (dp.allreduce_max_u64(grad_finite ? 0ULL : 1ULL, stream.value) != 0ULL)
    grad_finite = false;
#endif
  constexpr std::size_t kMinHist = 10;
  constexpr std::size_t kMaxHist = 50;
  const double rolling_med =
      gnorm_hist_.size() >= kMinHist ? compute_median(gnorm_hist_) : 0.0;
  step.gnorm_median = rolling_med;

  std::uint64_t decision = 0; // 0 = normal, 1 = skip, 2 = damp
  if (primary) {
    const double thresh = compute_spike_threshold(
        options.grad_spike_factor, options.grad_spike_abs_max,
        gnorm_hist_.size(), kMinHist, rolling_med);
    const bool is_spike =
        grad_finite && thresh > 0.0 && step_grad_norm > thresh;
    if (!grad_finite) {
      decision = 1;
    } else if (is_spike) {
      if (options.grad_spike_mode == "skip" &&
          consecutive_spikes_ < options.grad_spike_max_consecutive) {
        decision = 1;
      } else {
        decision = 2;
      }
    }
  }
#ifdef RWKV_NCCL_DP
  {
    std::array<std::uint64_t, 2> pkt{decision, 0ULL};
    if (primary) {
      const double safe_norm = grad_finite ? step_grad_norm : 0.0;
      std::memcpy(&pkt[1], &safe_norm, sizeof(double));
    }
    dp.broadcast_u64(pkt.data(), pkt.size(), stream.value);
    decision = pkt[0];
    std::memcpy(&step_grad_norm, &pkt[1], sizeof(double));
  }
#endif

  if (decision == 1) {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    miss.zero_gradient();
#else
    check(cudaMemsetAsync(buffers.state_gradient.p, 0,
                          state_count * sizeof(float), stream.value),
          "zero skipped state gradient");
#endif
    check(cudaStreamSynchronize(stream.value), "skip optimizer update");
    ++consecutive_spikes_;
    ++spikes_total_;
    step.spike_skipped = true;
    step.spikes_total = spikes_total_;
    return grad_finite ? step_grad_norm : std::numeric_limits<double>::quiet_NaN();
  }

  const float extra_scale = (decision == 2) ? 0.25f : 1.0f;
  if (decision == 2) {
    ++spikes_total_;
    step.spike_damped = true;
    step.spikes_total = spikes_total_;
  }
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  miss.apply_update(lr, next_step, options.max_grad_norm, step_grad_norm,
                    extra_scale);
#else
  float state_grad_scale =
      (options.max_grad_norm > 0.0f &&
       step_grad_norm > static_cast<double>(options.max_grad_norm))
          ? static_cast<float>(static_cast<double>(options.max_grad_norm) /
                               step_grad_norm)
          : 1.0f;
  state_grad_scale *= extra_scale;
  if (options.optimizer == "muon") {
    rwkv_bf16_training::MuonConfig muon;
    muon.learning_rate = lr;
    muon.weight_decay = options.weight_decay;
    muon.grad_scale = state_grad_scale;
    rwkv_bf16_training::muon_update_state_f32(
        stream.value, buffers.time_state.p, buffers.state_gradient.p,
        buffers.adam_m.p, state_count, muon, true);
  } else {
    rwkv_bf16_training::AdamConfig adam;
    adam.learning_rate = lr;
    adam.weight_decay = options.weight_decay;
    adam.grad_scale = state_grad_scale;
    rwkv_bf16_training::adam_update_state_f32(
        stream.value, buffers.time_state.p, buffers.state_gradient.p,
        buffers.adam_m.p, buffers.adam_v.p, state_count, next_step, adam, true);
  }
#endif
  check(cudaStreamSynchronize(stream.value), "optimizer update");
  consecutive_spikes_ = 0;
  if (decision == 0 && grad_finite &&
      (options.warmup_steps == 0 || next_step > options.warmup_steps)) {
    gnorm_hist_.push_back(step_grad_norm);
    if (gnorm_hist_.size() > kMaxHist)
      gnorm_hist_.pop_front();
  }
  return step_grad_norm;
}

} // namespace rwkv_tune
