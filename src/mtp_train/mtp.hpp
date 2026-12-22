#pragma once
#include "mtp_config.hpp"
#include "rwkv/bf16_training/training.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

namespace mtp_train {
using namespace rwkv7_server::modeling::mtp;
using rwkv_bf16_training::DeviceBuffer;
constexpr int K =
    3; // trained depths in v1, independent of the inference default
using Counts = std::array<size_t, K>;

// One-based AdamW updates, independent of sample count and epoch boundaries.
struct LearningRateSchedule {
  float peak, final_lr;
  uint64_t warmup_steps, total_steps;

  uint64_t peak_step() const { return warmup_steps ? warmup_steps : 1; }

  float operator()(uint64_t step) const {
    if (step < warmup_steps)
      return peak * (float(step) / float(warmup_steps));
    if (step <= peak_step() || peak == final_lr)
      return peak;
    if (step >= total_steps)
      return final_lr;
    constexpr double pi = 3.14159265358979323846;
    const double t = double(step - peak_step()) / double(total_steps - peak_step());
    return float(final_lr + (double(peak) - final_lr) * 0.5 * (1 + std::cos(pi * t)));
  }
};

struct Tensor {
  bf16 *x;
  float *g;
};

struct Weights {
  struct Entry {
    size_t offset, size;
    std::vector<int> shape;
  };
  std::map<std::string, Entry> entries;
  std::vector<int64_t> vocab;
  DeviceBuffer<bf16> value;
  DeviceBuffer<float> master, grad, m, v;
  DeviceBuffer<double> norm;
  DeviceBuffer<int> bad;
  explicit Weights(const std::string &path);
  Tensor operator[](const std::string &name) {
    auto offset = entries.at(name).offset;
    return {value.p + offset, grad.p + offset};
  }
  double update(float lr, uint64_t step, float clip);
  void save(const std::string &dir, const std::string &base_hash, uint64_t step,
            size_t tokens) const;
};

// Each query can see committed depth-0 history and only its own continuation.
struct Branch {
  Tensor key[K], value[K];
};
struct PackedRow {
  int begin, position;
};
inline size_t attend_backward_scratch_elements(int rows) {
  return static_cast<size_t>(rows) * H * (Window + D);
}
void attend(bool backward, int rows, int depth, Branch branch, Tensor query,
            Tensor gate, Tensor output, float *probs, const PackedRow *layout,
            float *backward_scratch = nullptr);

// One independent window per active lane. The first skip rows are history.
struct DraftTile {
  rwkv_bf16_training::ForwardFeatures features;
  int rows, skip, available;
  const float *weights;
  int position;
  int valid_rows(int depth) const {
    return std::max(0, std::min(rows, available - 2 - depth));
  }
};

struct Drafter {
  struct Impl;
  std::unique_ptr<Impl> impl;
  Drafter(Weights &weights, const bf16 *frozen_head);
  ~Drafter();
  void reset();
  // Counts normalize over the entire optimizer batch across all micro-batches.
  void train(const std::vector<DraftTile> &tiles, Counts counts);
  std::array<float, K> losses();
};
} // namespace mtp_train
