#include "session.hpp"
#include "token_partition.hpp"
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
        grad_buckets.push_back({l_lo, off, end - off});
    }
  }
  use_async_ar = dp.async_allreduce() && !grad_buckets.empty();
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
#endif

TrainingSession::RankStep TrainingSession::partition(std::vector<Sample> &batch,
                                                     StepMetrics &step) {
  RankStep rank_step;
  std::vector<size_t> lengths;
  for (const auto &sample : batch)
    lengths.push_back(sample.tokens.size() - 1);
  auto &rank_loads = rank_step.loads;
  const bool balance_tokens = options.dp_partition != "packed_cost_v1";
  const auto owners =
      balance_tokens ? rwkv_dp::assign_by_tokens(lengths, rwkv_dp::size(),
                                                 options.dp_partition ==
                                                     "balanced_count_v1")
                     : rwkv_dp::assign(lengths, rwkv_dp::size(), micro_bsz,
                                       dp_ema_ready ? &dp_inv_speeds : nullptr,
                                       &rank_loads);
  std::vector<Sample> local;
  for (size_t i = 0; i < batch.size(); ++i)
    if (owners[i] == rwkv_dp::rank())
      local.push_back(std::move(batch[i]));
  std::stable_sort(local.begin(), local.end(),
                   [](const Sample &a, const Sample &b) {
                     return a.tokens.size() > b.tokens.size();
                   });
  batch = std::move(local);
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
#endif
  check(cudaStreamSynchronize(stream.value), "DP local gradient ready");
  const auto reduce_started = std::chrono::steady_clock::now();
  // Backward already divides by GLOBAL trained tokens. Sum, never
  // average again by world size (also correct for unequal/empty ranks).
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  if (use_async_ar)
    dp.wait_async_grads(stream.value);
  else
    dp.sum_grads(miss.gradient_data(), miss.gradient_size(), stream.value);
#else
  dp.sum(buffers.state_gradient.p, state_count, stream.value);
  check(cudaMemcpyAsync(accumulated.data(), buffers.state_gradient.p,
                        state_count * sizeof(float), cudaMemcpyDeviceToHost,
                        stream.value),
        "DP validate reduced state gradient");
  check(cudaStreamSynchronize(stream.value), "DP state reduction");
  for (float g : accumulated)
    if (!std::isfinite(g) || std::abs(g) > 1e18f)
      throw std::runtime_error("nonfinite/overflow global state gradient");
#endif
  step.local_compute_s =
      std::chrono::duration<double>(reduce_started - rank_step.compute_started)
          .count();
  std::vector<float> rank_compute_s;
  step.batch_loss = dp.sum_loss_and_times(
      step.batch_loss, static_cast<float>(step.local_compute_s), rank_compute_s,
      stream.value);
  if (!std::isfinite(step.batch_loss))
    throw std::runtime_error("nonfinite global loss; optimizer not executed");
  if (options.dp_partition == "packed_cost_v1")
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
