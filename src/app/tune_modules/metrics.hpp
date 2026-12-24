#pragma once

#include "options.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <json/json.h>
#include <string>
#include <utility>
#include <vector>

namespace rwkv_tune {

std::array<std::uint64_t, 2> make_session_parts() noexcept;

class JsonlMetricsWriter {
public:
  bool open(const std::filesystem::path &path);
  bool is_open() const { return enabled_; }
  void write(const Json::Value &record);

private:
  void warn_once(const std::string &reason);
  std::filesystem::path path_;
  std::ofstream stream_;
  bool enabled_ = false;
  bool warned_ = false;
};

struct StepMetrics {
  float lr = 0, batch_loss = 0;
  double step_grad_norm = 0;
  std::size_t batch_tokens = 0, batch_positions = 0, global_batch_size = 0;
  std::uint64_t optimizer_step = 0;
  std::uint64_t total_trained_tokens = 0;
  bool nonfinite_detected = false;
  bool spike_skipped = false;
  bool spike_damped = false;
  double gnorm_median = 0.0;
  std::uint64_t spikes_total = 0;
  bool has_eval = false;
  double eval_nll = 0.0;
  std::vector<std::pair<std::string, double>> eval_buckets;
#ifdef RWKV_NCCL_DP
  std::size_t local_samples = 0, local_positions = 0,
              local_supervised_tokens = 0;
  double local_compute_s = 0, reduce_and_sync_s = 0;
  std::size_t used_mib = 0;
#endif
};

class Metrics {
public:
  void open(const Options &options, bool primary,
            const std::array<std::uint64_t, 2> &session_parts, bool resumed,
            std::uint64_t initial_step);
  void record(const Options &options, bool primary, const StepMetrics &step,
              int epoch, std::uint64_t global_step, std::uint64_t planned);
  void record_eval_only(
      bool primary, std::uint64_t global_step, double eval_nll,
      const std::vector<std::pair<std::string, double>> &eval_buckets);
#ifdef RWKV_NCCL_DP
  bool profile_rank() const { return rank_metrics_writer.is_open(); }
#endif
private:
  JsonlMetricsWriter train_metrics_writer;
#ifdef RWKV_NCCL_DP
  JsonlMetricsWriter rank_metrics_writer;
#endif
  std::chrono::steady_clock::time_point started;
  std::uint64_t start_step = 0, processed_tokens = 0;
  bool is_resumed = false;
  std::string session_id;
};

} // namespace rwkv_tune
