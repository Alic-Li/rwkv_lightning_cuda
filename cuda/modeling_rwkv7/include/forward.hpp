#pragma once

#include "weights.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server::modeling {

void run_backend_forward(
    const CudaWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = true);

void sync_backend_workspace(const DeviceLogits& out);
cudaStream_t backend_workspace_stream(const DeviceLogits& out);
WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace);

}  // namespace rwkv7_server::modeling
