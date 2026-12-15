#pragma once
#include "mtp_config.hpp"
#include "rwkv/bf16_training/training.hpp"
#include <array>
#include <map>
#include <memory>
#include <vector>

namespace mtp_train {
using namespace rwkv7_server::modeling::mtp;
using rwkv_bf16_training::DeviceBuffer;
constexpr int K =
    3; // trained depths in v1, independent of the inference default
using Counts = std::array<size_t, K>;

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
void attend(bool backward, int rows, int depth, Branch branch, Tensor query,
            Tensor gate, Tensor output, float *probs);

struct Drafter {
  struct Impl;
  std::unique_ptr<Impl> impl;
  Drafter(Weights &weights, const bf16 *frozen_head);
  ~Drafter();
  void reset();
  // Input contains available tokens. The first skip anchors supply window
  // history only. Counts normalize over the entire optimizer batch.
  void train(rwkv_bf16_training::ForwardFeatures features, int rows, int skip,
             int available, const float *weights, Counts counts, int position);
  std::array<float, K> losses();
};
} // namespace mtp_train
