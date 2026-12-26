#pragma once
#include "rwkv/bf16_training/training.hpp"
#include <cstdint>
#include <map>
#include <vector>
namespace rwkv_bf16_training {
class Model {
public:
  struct PassthroughTensor {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bf16_bytes;
  };

private:
  std::map<std::string, DeviceBuffer<bf16>> weights_;
  std::map<std::string, std::vector<std::int64_t>> shapes_;
  std::vector<PassthroughTensor> passthrough_;
  std::vector<uint16_t> embeddings_;
  FrozenModelView view_;
  std::string fingerprint_;

public:
  explicit Model(const std::string &path, bool keep_gpu_emb = false);
  FrozenModelView state_tuning_model_view() const { return view_; }
  const std::string &base_fingerprint() const { return fingerprint_; }
  DeviceBuffer<float> load_state(const std::string &path) const;
  bool has_weight(const std::string &name) const {
    return weights_.count(name) > 0;
  }
  const std::vector<std::int64_t> &weight_shape(const std::string &name) const;
  const std::vector<PassthroughTensor> &passthrough_tensors() const {
    return passthrough_;
  }
  DeviceBuffer<bf16> take_weight(const std::string &name);
  void release_gpu_weights();
};
void transpose_bf16(int rows, int cols, const bf16 *input, bf16 *output);
} // namespace rwkv_bf16_training
