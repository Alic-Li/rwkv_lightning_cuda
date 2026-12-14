#pragma once

#include <atomic>
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

struct WeightLoadPipeline;

constexpr int kDefaultQuantizedCmixSparseMaxRows = 32;

// Device addresses can be recycled after a model is unloaded.
inline std::atomic<std::uint64_t> next_weight_generation{1};

struct CudaWeights {
  bool strict_batch_parity = false;
  std::uint64_t generation = next_weight_generation.fetch_add(1, std::memory_order_relaxed);
  struct CmixStatsBuffers {
    bool enabled = false;
    DeviceBuffer<unsigned long long> nonzero;
    DeviceBuffer<unsigned long long> total;
    DeviceBuffer<unsigned int> max_bits;

    void initialize(int layers) {
      enabled = true;
      nonzero.resize(static_cast<std::size_t>(layers), "alloc cmix stats nonzero");
      total.resize(static_cast<std::size_t>(layers), "alloc cmix stats total");
      max_bits.resize(static_cast<std::size_t>(layers), "alloc cmix stats max");
      nonzero.zero("zero cmix stats nonzero");
      total.zero("zero cmix stats total");
      max_bits.zero("zero cmix stats max");
      check_cuda(cudaDeviceSynchronize(), "sync cmix stats init");
    }
  };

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
  // Optional GPU-resident copy of emb+ln0 (auto-enabled when free VRAM permits
  // or via RWKV_GPU_EMBEDDING=1) so decode gathers tokens inside the CUDA Graph
  // with zero per-step host embedding gather / PCIe H2D.
  DeviceBuffer<std::uint16_t> gpu_emb_ln0_f16;
  CmixStatsBuffers cmix_stats;
  int cmix_sparse_max_rows = kDefaultQuantizedCmixSparseMaxRows;
  std::vector<int> cmix_sparse_max_rows_by_layer;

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

CudaWeights load_backend_weights(const std::string& model_path, bool chunk_load);

void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw);

}  // namespace rwkv7_server::modeling
