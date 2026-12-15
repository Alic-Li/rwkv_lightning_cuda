#include "session.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace rwkv_tune {

namespace {
float learning_rate(const Options &o, std::uint64_t next_step,
                    std::uint64_t planned_steps) {
  if (o.warmup_steps && next_step <= o.warmup_steps)
    return o.lr * static_cast<float>(next_step) /
           static_cast<float>(o.warmup_steps);
  const std::uint64_t after_warmup =
      planned_steps > o.warmup_steps ? planned_steps - o.warmup_steps : 1;
  const std::uint64_t position =
      next_step > o.warmup_steps ? next_step - o.warmup_steps : 0;
  const float progress = std::min(1.0f, static_cast<float>(position) /
                                            static_cast<float>(after_warmup));
  return std::exp(std::log(o.lr) +
                  (std::log(o.lr_final) - std::log(o.lr)) * progress);
}
} // namespace

StepMetrics TrainingSession::train_step(PrefetchedBatch &cur) {
  StepMetrics step;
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
  const auto next_step = global_step + 1;
  step.lr = learning_rate(options, next_step, planned);
#ifdef RWKV_NCCL_DP
  reduce(rank_step, step);
#endif
  step.step_grad_norm = update(step.lr, next_step);
  return step;
}

float TrainingSession::backward(const std::vector<Sample> &batch,
                                const MicroGroups &micro_groups,
                                std::size_t batch_tokens) {
  float batch_loss = 0;
  rwkv_bf16_training::BackwardOptions bwd_opts;
  bwd_opts.soft_unlikelihood = true;
  bwd_opts.rkl_clip = options.rkl_clip;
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
    for (std::size_t i = 0; i < state_count; ++i) {
      const float g = host_gradient[i];
      if (!std::isfinite(g))
        throw std::runtime_error("nonfinite dState at layer " +
                                 std::to_string(i / state_lane) +
                                 "; optimizer not executed");
      accumulated[i] += g;
      if (!std::isfinite(accumulated[i]) ||
          std::abs(accumulated[i]) >
              std::sqrt(std::numeric_limits<float>::max()))
        throw std::runtime_error("batch gradient overflow before optimizer");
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
    for (std::size_t b = 0; b < samples; ++b)
      for (std::size_t i = 0; i < state_count; ++i) {
        const float g =
            host_gradient[(i / state_lane * lanes + b) * state_lane +
                          i % state_lane];
        if (!std::isfinite(g))
          throw std::runtime_error("nonfinite dState at layer " +
                                   std::to_string(i / state_lane) +
                                   "; optimizer not executed");
        accumulated[i] += g;
        if (!std::isfinite(accumulated[i]) ||
            std::abs(accumulated[i]) >
                std::sqrt(std::numeric_limits<float>::max()))
          throw std::runtime_error("batch gradient overflow before optimizer");
      }
  }
#endif
}
#endif

double TrainingSession::update(float lr, std::uint64_t next_step) {
  double step_grad_norm = 0.0;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  step_grad_norm = miss.update(lr, next_step, options.max_grad_norm);
#else
  double state_grad_norm_sq = 0.0;
  for (float g : accumulated)
    state_grad_norm_sq += static_cast<double>(g) * g;
  const double state_grad_norm = std::sqrt(state_grad_norm_sq);
  step_grad_norm = state_grad_norm;
  const float state_grad_scale =
      (options.max_grad_norm > 0.0f &&
       state_grad_norm > static_cast<double>(options.max_grad_norm))
          ? static_cast<float>(static_cast<double>(options.max_grad_norm) /
                               state_grad_norm)
          : 1.0f;
  if (options.optimizer == "muon") {
    rwkv_bf16_training::MuonConfig muon;
    muon.learning_rate = lr;
    muon.grad_scale = state_grad_scale;
    rwkv_bf16_training::muon_update_state_f32(
        stream.value, buffers.time_state.p, buffers.state_gradient.p,
        buffers.adam_m.p, state_count, muon, true);
  } else {
    rwkv_bf16_training::AdamConfig adam;
    adam.learning_rate = lr;
    adam.grad_scale = state_grad_scale;
    rwkv_bf16_training::adam_update_state_f32(
        stream.value, buffers.time_state.p, buffers.state_gradient.p,
        buffers.adam_m.p, buffers.adam_v.p, state_count, next_step, adam, true);
  }
#endif
  check(cudaStreamSynchronize(stream.value), "optimizer update");
  return step_grad_norm;
}

} // namespace rwkv_tune
