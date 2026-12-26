#pragma once

#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/bf16_training/training.hpp"
#include <cstddef>
#include <cstdint>
#include <json/json.h>
#include <string>
#include <utility>
#include <vector>

namespace rwkv_bf16_training {

struct FullTrainerConfig {
  float weight_decay = 0.01f;
  float w0_lr_scale = 1.0f;
  float ln0_lr_scale = 0.5f;
  float adam_beta1 = 0.9f;
  float adam_beta2 = 0.99f;
  float adam_eps = 1.0e-18f;
  float l2wrap_factor = 1.0e-4f;
  int dp_rank = 0;
  int dp_world_size = 1;
};

// ZeRO-1 full-parameter BF16 + FP32-master AdamW trainer for RWKV-7 (x070).
// - Owns contiguous per-group BF16 forward weights (replaces Model map storage
//   to avoid duplicating 14.5 GB on 7.2B).
// - Accumulates exact FP32 gradients across chunks and micro-batches.
// - Shards FP32 master weights and AdamW m/v moments evenly across DP ranks
//   (10.9 GB/GPU on 8x GPUs for 7.2B), with differential LR & WD and streaming
//   BlinkDL `.pth` export.
class FullTrainer {
public:
  struct ParamSlice {
    std::string name;
    std::vector<int> pth_shape;
    int group_idx = 0;
    std::size_t offset = 0; // element offset in weights_bf16_ / grad_f32_
    std::size_t numel = 0;
    float lr_scale = 1.0f;
    bool use_weight_decay = false;
    bool transposed_runtime = false; // true for ffn.value.weight ([F,C] runtime vs [C,F] pth)
    int runtime_rows = 0;
    int runtime_cols = 0;
  };

  struct GroupSpan {
    int layer_id = 0; // -1 = emb+ln0, 0..L-1 = block l, L = ln_out+head
    std::size_t offset = 0;
    std::size_t raw_elems = 0;
    std::size_t padded_elems = 0;
    std::size_t shard_elems = 0;
    std::size_t shard_offset_in_opt = 0;
    std::size_t owned_begin = 0;
    std::size_t owned_end = 0;
  };

  FullTrainer(Model &model, FrozenModelView &view, const FullTrainerConfig &cfg,
              Json::Value checkpoint_config, cudaStream_t stream);

  void zero_gradient();

  // Computes exact local FP64 sum-of-squares and non-finite flag over this
  // rank's owned reduced gradient shards.
  bool check_local_gradient(double &out_local_norm_sq);

  // Applies AdamW strictly on this rank's owned shards, zeros owned gradients,
  // and casts updated master shards back into this rank's slice of
  // `weights_bf16_`. Callers in DP mode must subsequently all-gather BF16
  // weights across ranks via `groups()` + `weights_bf16_data()`.
  void apply_update(float lr, std::uint64_t step, float grad_scale);

  // Casts all owned FP32 master shards into `weights_bf16_` (used on resume).
  void sync_owned_bf16_from_master();

  // Streams all parameters in standard BlinkDL BF16 `.pth` format using bounded
  // host memory (~1 tensor). Only rank 0 needs to call this.
  void export_model(const std::string &path) const;

  // Resumable ZeRO-1 checkpointing:
  // 1) All ranks call `save_rank_optim(tmp_dir)`.
  // 2) Rank 0 calls `save_primary_meta(tmp_dir, ...)` (writes model.pth +
  //    checkpoint.json).
  // 3) After DP barrier, rank 0 renames `tmp_dir` -> `dir`.
  void save_rank_optim(const std::string &tmp_dir) const;
  void save_primary_meta(const std::string &tmp_dir, std::uint64_t step,
                         int epoch, std::uint64_t row,
                         const Json::Value *extra_meta = nullptr) const;
  void resume(const std::string &dir, std::uint64_t &step, int &epoch,
              std::uint64_t &row, Json::Value *out_extra_meta = nullptr);

  void set_planned_steps(std::uint64_t planned) {
    planned_steps_override_ = planned;
  }
  std::uint64_t planned_steps() const { return planned_steps_override_; }

  int dp_rank() const { return cfg_.dp_rank; }
  int dp_world_size() const { return cfg_.dp_world_size; }
  std::size_t total_params() const { return total_raw_params_; }
  std::size_t total_padded_elems() const { return total_padded_elems_; }
  std::size_t total_shard_elems() const { return total_shard_elems_; }
  const std::vector<GroupSpan> &groups() const { return groups_; }
  const std::vector<ParamSlice> &slices() const { return slices_; }

  bf16 *weights_bf16_data() { return weights_bf16_.p; }
  const bf16 *weights_bf16_data() const { return weights_bf16_.p; }
  float *grad_f32_data() { return grad_f32_.p; }
  const float *grad_f32_data() const { return grad_f32_.p; }

  // Debug / test helper: copies one named parameter's FP32 gradient to host
  // (in runtime layout, or transposed back to PTH layout if untranspose=true).
  std::vector<float> download_grad_f32(const std::string &name,
                                       bool untranspose = false) const;

private:
  cudaStream_t stream_ = nullptr;
  FullTrainerConfig cfg_;
  Json::Value config_;
  std::uint64_t planned_steps_override_ = 0;

  struct PassthroughExport {
    std::string name;
    std::vector<int> pth_shape;
    std::vector<std::uint8_t> bf16_bytes;
  };

  std::vector<GroupSpan> groups_;
  std::vector<ParamSlice> slices_;
  std::vector<PassthroughExport> passthrough_;
  std::size_t total_raw_params_ = 0;
  std::size_t total_padded_elems_ = 0;
  std::size_t total_shard_elems_ = 0;

  DeviceBuffer<bf16> weights_bf16_;
  DeviceBuffer<float> grad_f32_;
  DeviceBuffer<float> master_shard_f32_;
  DeviceBuffer<float> m_shard_f32_;
  DeviceBuffer<float> v_shard_f32_;
  DeviceBuffer<double> norm_sq_dev_;
  DeviceBuffer<int> bad_flag_dev_;
  DeviceBuffer<GradNormSegment> grad_norm_segs_;
  int num_grad_norm_segs_ = 0;

  FullModelGrads model_grads_{};
  std::vector<FullBlockGrads> block_grads_;
};

} // namespace rwkv_bf16_training
