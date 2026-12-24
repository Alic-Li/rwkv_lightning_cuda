#pragma once
#include "rwkv/bf16_training/format.hpp"
#include "rwkv/bf16_training/training.hpp"
namespace rwkv7_miss { struct Package; }
namespace rwkv_bf16_miss {
class Trainer {
public:
  Trainer(rwkv_bf16_training::FrozenModelView &, int rank, float alpha,
          const std::string &targets, int time, Json::Value config,
          cudaStream_t stream);
  void bind_tapes(std::vector<rwkv_bf16_training::BlockTapeView> &);
  // Checks accumulated FP32 gradients on device. Returns false if any entry is
  // non-finite or overflows; otherwise stores the global L2 norm in `out_grad_norm`.
  bool check_gradient(double &out_grad_norm);
  // Applies AdamW update using pre-checked `grad_norm` and optional extra damping
  // factor (damps both effective learning rate / weight decay and post-clip
  // gradients), then syncs BF16 weights.
  void apply_update(float lr, std::uint64_t step, float max_grad_norm,
                    double grad_norm, float extra_scale = 1.0f);
  double update(float lr, std::uint64_t step, float max_grad_norm = 0.0f);
  void zero_gradient();
  // Contiguous FP32 trainable gradients, reduced before optimizer execution.
  float *gradient_data() { return gradient_.p; }
  std::size_t gradient_size() const { return gradient_.n; }
  // Contiguous BF16 forward adapter weights (for millisecond /dev/shm delta sync).
  const bf16 *forward_data() const { return forward_.p; }
  std::size_t forward_size() const { return forward_.n; }
  const std::vector<HostTensor> &targets() const { return targets_; }
  bool is_nora() const { return nora_; }
  double last_grad_norm_b() const { return last_grad_norm_b_; }
  double last_grad_norm_a() const { return last_grad_norm_a_; }
  float scale() const { return alpha_ / float(rank_); }
  void bind_buffer_to_view(rwkv_bf16_training::FrozenModelView &model,
                           bf16 *buf) const;
  static std::size_t build_layout(const rwkv_bf16_training::FrozenModelView &model,
                                  int rank, const std::string &targets,
                                  bool nora, std::vector<HostTensor> &out_targets);
  static void bind_layout_to_view(rwkv_bf16_training::FrozenModelView &model,
                                  const std::vector<HostTensor> &targets,
                                  int rank, float alpha, bool nora, bf16 *buf);
  int num_layers() const {
    return layer_offsets_.empty() ? 0 : static_cast<int>(layer_offsets_.size()) - 1;
  }
  // Contiguous [offset, count) slice of gradient_data() owned by `layer`.
  std::pair<std::size_t, std::size_t> layer_grad_range(int layer) const {
    if (layer < 0 || static_cast<std::size_t>(layer + 1) >= layer_offsets_.size())
      return {0, 0};
    return {layer_offsets_[layer],
            layer_offsets_[layer + 1] - layer_offsets_[layer]};
  }
  // Load validated package into the existing FP32 master/BF16 forward weights.
  // Cold starts intentionally zero Adam moments; resume() restores optimizer state.
  void load_adapter(const rwkv7_miss::Package &);
  // Only adapter tensors are copied. Frozen backbone pointers remain shared.
  rwkv_bf16_training::DeviceBuffer<bf16>
  snapshot(rwkv_bf16_training::FrozenModelView &) const;
  void checkpoint(const std::string &, std::uint64_t step, int epoch,
                  std::uint64_t row, const float *initial, std::size_t states,
                  const Json::Value *extra_meta = nullptr);
  void set_planned_steps(std::uint64_t planned_steps) {
    planned_steps_override_ = planned_steps;
  }
  std::uint64_t planned_steps() const {
    if (planned_steps_override_ > 0)
      return planned_steps_override_;
    if (config_.isObject() && config_.isMember("planned_steps") &&
        config_["planned_steps"].isUInt64())
      return config_["planned_steps"].asUInt64();
    return 0;
  }
  void resume(const std::string &, std::uint64_t &step, int &epoch,
              std::uint64_t &row, float *initial, std::size_t states,
              Json::Value *out_extra_meta = nullptr);
  void export_adapter(const std::string &);
  void print_adapter_health(const std::string &tag);

private:
  struct Native {
    std::string name;
    int channels, rank;
    size_t offset;
    const bf16 **first, **second;
    float **grad;
  };
  std::vector<Native> native_;
  float mult_b_ = 1.0f, mult_gate_ = 1.0f;
  void sync_forward_weights();
  cudaStream_t stream_;
  // Missing optional-key reads must not change later checkpoint configs.
  const Json::Value config_;
  std::uint64_t planned_steps_override_ = 0;
  bool nora_;
  int rank_;
  float alpha_;
  std::string lora_init_ = "paper";
  float lr_a_mult_ = 1.0f;
  float adam_eps_ = 1.0e-8f;
  float weight_decay_ = 0.0f;
  double last_grad_norm_b_ = 0.0;
  double last_grad_norm_a_ = 0.0;
  int a_init_sample_layer_ = -1;
  std::vector<float> a_init_sample_;
  std::vector<HostTensor> targets_;
  std::vector<std::size_t> layer_offsets_;
  rwkv_bf16_training::DeviceBuffer<float> master_, gradient_, m_, v_;
  rwkv_bf16_training::DeviceBuffer<double> norm_sq_;
  rwkv_bf16_training::DeviceBuffer<int> bad_flag_;
  rwkv_bf16_training::DeviceBuffer<rwkv_bf16_training::GradNormSegment>
      grad_segments_;
  rwkv_bf16_training::DeviceBuffer<bf16> forward_, forward_twice_;
  std::vector<std::array<rwkv_bf16_training::DeviceBuffer<float>, TargetCount>>
      reduced_;
};
} // namespace rwkv_bf16_miss
