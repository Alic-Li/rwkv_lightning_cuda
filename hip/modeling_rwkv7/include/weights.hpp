#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

struct WeightLoadPipeline;

struct HipWeights {
  bool strict_batch_parity = false;
  bool gfx90a = false;
  ModelDims dims;
  std::unordered_map<std::string, std::unique_ptr<GpuTensor>> tensors;
  std::vector<LayerWeights> layers;
  const GpuTensor* ln_out_w = nullptr;
  const GpuTensor* ln_out_b = nullptr;
  const GpuTensor* head_w = nullptr;
  int optional_loaded = 0;
  int t_copy_count = 0;
  std::size_t cpu_emb_bytes = 0;
  std::vector<std::uint16_t> cpu_emb_ln0_f16;
  DeviceBuffer<half> gpu_emb_ln0_f16;

  const GpuTensor* optional(const std::string& key) const;

  const GpuTensor* require(const std::string& key) const;

  GpuTensor* require_mutable(const std::string& key);

  bool allocate(
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      bool required);

  void upload(
      const llm_infer::PthArchive& archive,
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      WeightLoadPipeline& pipeline);

  void load(
      const llm_infer::PthArchive& archive,
      const std::unordered_map<std::string, const llm_infer::TensorRecord*>& by_name,
      const std::string& key,
      bool required,
      WeightLoadPipeline& pipeline);

  void allocate_t_copy(const std::string& key);

  void launch_t_copy(const std::string& key);

  std::size_t bytes() const;

  LayerWeights layer_view(int layer) const;

  void build_global_view();
};

HipWeights load_backend_weights(const std::string& model_path, bool chunk_load);

void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw);

}  // namespace rwkv7_server::modeling
