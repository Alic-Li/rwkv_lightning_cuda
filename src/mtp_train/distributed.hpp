#pragma once

#include "dp_batch.hpp"
#include "mtp.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <json/json.h>

namespace mtp_train {

// Construct the process group before any teacher or drafter allocations.
class DataParallel {
  using Clock = std::chrono::steady_clock;
  rwkv_dp::Group group;
  std::vector<double> inv_speeds;
  bool ema_ready = false;
  std::vector<size_t> loads;
  Clock::time_point started;
  DeviceBuffer<float> stats;
  std::ofstream profile;

public:
  const bool primary = rwkv_dp::rank() == 0;

  DataParallel(const std::filesystem::path &output, bool dp_profile) {
    stats.resize(K + rwkv_dp::size(), "MTP DP metrics");
    const char *env = std::getenv("RWKV_RANK_METRICS_DIR");
    if (dp_profile || (env && *env)) {
      const auto dir =
          env && *env ? std::filesystem::path(env) : output / "rank_metrics";
      std::filesystem::create_directories(dir);
      profile.exceptions(std::ios::failbit | std::ios::badbit);
      profile.open(dir / ("rank_" + std::to_string(rwkv_dp::rank()) + ".jsonl"),
                   std::ios::app);
    }
  }

  void broadcast(uint64_t &planned) {
    group.broadcast_u64(&planned, 1, nullptr);
  }
  void barrier() { group.barrier(nullptr); }

  void partition(std::vector<rwkv_tune::Sample> &batch, const std::string &mode,
                 int micro) {
    if (rwkv_dp::size() > 1)
      rwkv_tune::partition_batch(batch, mode, micro,
                                 ema_ready ? &inv_speeds : nullptr, loads);
    started = Clock::now();
  }

  // losses() has synchronized the default stream. The backward pass already
  // divided by global target counts, so sum even when the local batch is empty.
  void reduce(Weights &params, std::array<float, K> &kl,
              const std::vector<rwkv_tune::Sample> &batch, uint64_t step) {
    using rwkv_bf16_training::gpu_check;
    const auto ready = Clock::now();
    const double compute_s =
        std::chrono::duration<double>(ready - started).count();
    if (rwkv_dp::size() > 1) {
      group.sum_grads(params.grad.p, params.grad.n, nullptr);
      // Reduce all depths and gather rank timings in one small collective.
      std::vector<float> values(stats.n, 0.f);
      std::copy(kl.begin(), kl.end(), values.begin());
      values[K + rwkv_dp::rank()] = float(compute_s);
      gpu_check(cudaMemcpy(stats.p, values.data(), stats.n * sizeof(float),
                           cudaMemcpyHostToDevice),
                "upload DP metrics");
      group.sum(stats.p, stats.n, nullptr);
      gpu_check(cudaMemcpy(values.data(), stats.p, stats.n * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "download DP metrics");
      std::copy_n(values.begin(), K, kl.begin());
      if (!loads.empty())
        rwkv_dp::update_speed_model(loads, {values.begin() + K, values.end()},
                                    inv_speeds, ema_ready);
    }
    if (profile.is_open()) {
      Json::Value record;
      record["step"] = Json::UInt64(step);
      record["rank"] = rwkv_dp::rank();
      record["compute_s"] = compute_s;
      record["reduce_and_sync_s"] =
          std::chrono::duration<double>(Clock::now() - ready).count();
      record["samples"] = Json::UInt64(batch.size());
      size_t positions = 0, free = 0, total = 0;
      for (const auto &s : batch)
        positions += s.tokens.size() - 1;
      record["positions"] = Json::UInt64(positions);
      gpu_check(cudaMemGetInfo(&free, &total), "MTP DP profile memory");
      record["used_mib"] = Json::UInt64((total - free) / (1024 * 1024));
      Json::StreamWriterBuilder writer;
      writer["indentation"] = "";
      profile << Json::writeString(writer, record) << std::endl;
    }
  }
};

} // namespace mtp_train
