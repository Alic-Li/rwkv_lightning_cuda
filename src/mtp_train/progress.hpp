#pragma once

#include "mtp.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>

namespace mtp_train {

struct StepMetrics {
  uint64_t step;
  int epoch;
  uint64_t row;
  Counts targets;
  std::array<float, K> kl;
  double grad_norm;
  float lr;

  float loss() const { return (kl[0] + kl[1] + kl[2]) / K; }
  std::string log_line() const;
};

// Keep the cursor below the two live lines so errors and Ctrl+C start on
// a fresh line. Redirected stdout stays a plain stream of per-step records.
class Progress {
public:
  Progress(const std::filesystem::path &output, uint64_t total, int epochs);
  void record(const StepMetrics &metrics, size_t positions);

private:
  using Clock = std::chrono::steady_clock;
  std::ofstream log_;
  const uint64_t total_;
  const int epochs_;
  const Clock::time_point started_;
  uint64_t positions_ = 0;
  bool live_ = false;
};

} // namespace mtp_train
