#pragma once

#include "packed_projection.vk.hpp"
#include "rwkv/runtime/cmix_policy.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

struct WeightLoadPipeline;

// The FFN may reuse a weight row for zero multipliers only if every
// value weight is finite after conversion from the checkpoint.
bool bf16_fits_finite_f16(const void* data, std::size_t count);

struct VulkanWeights {
  bool finite_ffn_value = false;
  bool coop_f16 = false;
  ModelDims dims;
  std::vector<int> cmix_sparse_max_rows_by_layer;
  std::unordered_map<std::string, std::unique_ptr<GpuTensor>> tensors;
  std::vector<LayerWeights> layers;
  // Optional NK copies owned by tensors. Keep the original KN layout
  // available for sparse projections and for smaller batches.
  std::vector<const half*> ffn_value_nk;
  PackedCache gemv_cache, gemm_cache;
  const PackedCache* decode_cache(int rows) const {
    if (rows <= 7 && !gemv_cache.layers.empty()) return &gemv_cache;
    if (rows >= 8 && rows <= 16 && !gemm_cache.layers.empty()) return &gemm_cache;
    return nullptr;
  }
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

VulkanWeights load_backend_weights(const std::string& model_path, bool chunk_load, bool sparse);

void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw);

}  // namespace rwkv7_server::modeling
