#pragma once

#include "weights.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server::modeling {

struct ForwardEmbedInput {
  const half* d_embeds = nullptr;
  int B = 0;
  int T = 0;
  bool apply_ln0 = false;
  half* d_hidden_out = nullptr;
  cudaStream_t stream = nullptr;
};

void run_backend_forward(
    const CudaWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = true,
    const ForwardEmbedInput* embed_in = nullptr);

void run_backend_forward_indexed_decode(
    const CudaWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = false);

void run_backend_forward_varlen(
    const CudaWeights& weights,
    const VarlenForwardBatch& batch,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = false);

void sync_backend_workspace(const DeviceLogits& out);
cudaStream_t backend_workspace_stream(const DeviceLogits& out);
WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace);

}  // namespace rwkv7_server::modeling
