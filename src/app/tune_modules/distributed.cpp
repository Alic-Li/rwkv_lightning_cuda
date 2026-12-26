#include "session.hpp"
#include "dp_batch.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rwkv_tune {

void TrainingSession::prepare_dp() {
  dp_inv_speeds.assign(rwkv_dp::size(), 1.0);
  dp.barrier(stream.value);
  size_t free_bytes = 0, total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "DP memory report");
  std::fprintf(
      stderr, "DP rank=%d reserved workspace; GPU used=%zu MiB, free=%zu MiB\n",
      rwkv_dp::rank(), (total_bytes - free_bytes) / (1024 * 1024),
      free_bytes / (1024 * 1024));

#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  if (dp.async_allreduce() && miss.num_layers() > 0) {
    constexpr int kLayersPerBucket = 4;
    for (int l_hi = miss.num_layers() - 1; l_hi >= 0;
         l_hi -= kLayersPerBucket) {
      const int l_lo = std::max(0, l_hi - kLayersPerBucket + 1);
      const auto r_lo = miss.layer_grad_range(l_lo);
      const auto r_hi = miss.layer_grad_range(l_hi);
      const std::size_t off = r_lo.first;
      const std::size_t end = r_hi.first + r_hi.second;
      if (end > off)
        grad_buckets.push_back({l_lo, off, end - off, 0, 0});
    }
  }
  use_async_ar = dp.async_allreduce() && !grad_buckets.empty();
  if (use_async_ar) {
    std::size_t max_bucket_elems = 0;
    for (const auto &b : grad_buckets)
      max_bucket_elems = std::max(max_bucket_elems, b.count);
    dp.reserve_bf16_allreduce(max_bucket_elems);
  }
#elif defined(RWKV_FULL_TUNE)
  const auto &gs = full.groups();
  std::size_t max_padded = 0;
  for (const auto &g : gs)
    max_padded = std::max(max_padded, g.padded_elems);
  if (dp.async_allreduce()) {
    for (int i = static_cast<int>(gs.size()) - 1; i >= 0; --i) {
      const auto &g = gs[i];
      // Head group (layer_id == L) is ready before layer L-1 finishes; trigger
      // it alongside layer L-1 so every rank issues identical bucket order.
      const int trig = (g.layer_id >= L) ? (L - 1) : g.layer_id;
      grad_buckets.push_back(
          {trig, g.offset, g.padded_elems, g.owned_begin, g.shard_elems});
    }
  }
  use_async_ar = dp.async_allreduce() && !grad_buckets.empty();
  // Always pre-allocate bounded 32 MiB BF16 scratch in both sync & async modes.
  if (max_padded > 0)
    dp.reserve_bf16_allreduce(max_padded);
#endif
}

#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
void TrainingSession::enqueue_buckets(int layer) {
  while (next_bucket < grad_buckets.size() &&
         layer <= grad_buckets[next_bucket].trigger_layer) {
    const auto &b = grad_buckets[next_bucket];
    dp.sum_grads_async(miss.gradient_data() + b.offset, b.count, stream.value,
                       static_cast<int>(next_bucket));
    ++next_bucket;
  }
}
#elif defined(RWKV_FULL_TUNE)
void TrainingSession::enqueue_buckets(int layer) {
  while (next_bucket < grad_buckets.size() &&
         layer <= grad_buckets[next_bucket].trigger_layer) {
    const auto &b = grad_buckets[next_bucket];
    dp.reduce_scatter_grads_async(
        full.grad_f32_data() + b.offset, full.grad_f32_data() + b.recv_offset,
        b.shard_count, stream.value, static_cast<int>(next_bucket));
    ++next_bucket;
  }
}
void TrainingSession::all_gather_full_weights() {
  dp.begin_group();
  for (const auto &g : full.groups()) {
    dp.all_gather_bf16(full.weights_bf16_data() + g.owned_begin,
                       full.weights_bf16_data() + g.offset, g.shard_elems,
                       stream.value);
  }
  dp.end_group();
}
#endif

TrainingSession::RankStep TrainingSession::partition(std::vector<Sample> &batch,
                                                     StepMetrics &step) {
  RankStep rank_step;
  partition_batch(batch, options.dp_partition, micro_bsz,
                  dp_ema_ready ? &dp_inv_speeds : nullptr, rank_step.loads);
  step.local_samples = batch.size();
  const bool collect_rank_metrics = metrics.profile_rank();
  for (const auto &sample : batch) {
    step.local_positions += sample.tokens.size() - 1;
    if (collect_rank_metrics) {
      for (std::size_t i = 1; i < sample.weights.size(); ++i)
        if (sample.weights[i] != 0.0f)
          ++step.local_supervised_tokens;
    }
  }
  rank_step.compute_started = std::chrono::steady_clock::now();
  // Empty ranks in the last partial batch still reduce a zero gradient.
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  miss.zero_gradient();
#elif defined(RWKV_FULL_TUNE)
  full.zero_gradient();
#endif
  return rank_step;
}

void TrainingSession::reduce(const RankStep &rank_step, StepMetrics &step) {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  executor.set_layer_backward_hook({});
  if (use_async_ar) {
    // Ensure empty/zero-active ranks enqueue the identical bucket sequence.
    enqueue_buckets(0);
  }
#elif defined(RWKV_FULL_TUNE)
  executor.set_layer_backward_hook({});
  if (use_async_ar) {
    enqueue_buckets(-1);
  }
#endif
  check(cudaStreamSynchronize(stream.value), "DP local gradient ready");
  const auto reduce_started = std::chrono::steady_clock::now();
  // Backward already divides by GLOBAL trained tokens. Sum, never
  // average again by world size (also correct for unequal/empty ranks).
  const bool guard = spike_guard_enabled();
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  if (use_async_ar)
    dp.wait_async_grads(stream.value);
  else
    dp.sum_grads(miss.gradient_data(), miss.gradient_size(), stream.value);
#elif defined(RWKV_FULL_TUNE)
  if (use_async_ar) {
    dp.wait_async_grads(stream.value);
  } else if (!dp.bf16_allreduce()) {
    dp.begin_group();
    for (const auto &g : full.groups()) {
      dp.reduce_scatter_grads(full.grad_f32_data() + g.offset,
                              full.grad_f32_data() + g.owned_begin,
                              g.shard_elems, stream.value);
    }
    dp.end_group();
  } else {
    for (const auto &g : full.groups()) {
      dp.reduce_scatter_grads(full.grad_f32_data() + g.offset,
                              full.grad_f32_data() + g.owned_begin,
                              g.shard_elems, stream.value);
    }
  }
#else
  dp.sum(buffers.state_gradient.p, state_count, stream.value);
  check(cudaMemcpyAsync(accumulated.data(), buffers.state_gradient.p,
                        state_count * sizeof(float), cudaMemcpyDeviceToHost,
                        stream.value),
        "DP validate reduced state gradient");
  check(cudaStreamSynchronize(stream.value), "DP state reduction");
  for (float g : accumulated)
    if (!std::isfinite(g) || std::abs(g) > 1e18f) {
      if (guard) {
        step.nonfinite_detected = true;
        break;
      }
      throw std::runtime_error("nonfinite/overflow global state gradient");
    }
#endif
  step.local_compute_s =
      std::chrono::duration<double>(reduce_started - rank_step.compute_started)
          .count();
  std::vector<float> rank_compute_s;
  step.batch_loss = dp.sum_loss_and_times(
      step.batch_loss, static_cast<float>(step.local_compute_s), rank_compute_s,
      stream.value);
  if (!std::isfinite(step.batch_loss)) {
    if (guard)
      step.nonfinite_detected = true;
    else
      throw std::runtime_error("nonfinite global loss; optimizer not executed");
  }
  if (options.dp_partition == "packed_cost_v1" && !step.nonfinite_detected)
    rwkv_dp::update_speed_model(rank_step.loads, rank_compute_s, dp_inv_speeds,
                                dp_ema_ready);
  if (metrics.profile_rank()) {
    size_t free_bytes = 0, total_bytes = 0;
    const auto reduced = std::chrono::steady_clock::now();
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "DP profile memory");
    step.reduce_and_sync_s =
        std::chrono::duration<double>(reduced - reduce_started).count();
    step.used_mib = (total_bytes - free_bytes) / (1024 * 1024);
  }
}

} // namespace rwkv_tune
