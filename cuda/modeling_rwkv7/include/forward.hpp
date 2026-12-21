#pragma once

#include "weights.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

struct Rwkv7WkvDelta;

namespace rwkv7_server::modeling {

struct MtpWeights;
std::shared_ptr<MtpWeights> load_mtp(const MtpOptions&, const CudaWeights&);
std::unique_ptr<SpeculativeDecoder> make_decoder(
    const ModelBackend&, const CudaWeights&, const MtpWeights&, const std::string& sparse, int batch_size);

// Dedicated, fixed-address workspace for batched verification graphs.
struct VerifyOutputs {
  half* features;  // [3, B, T, C]: ln_out, block 9 and block 19
  half* shifts;    // [2 * layers, B, T, C]
  Rwkv7WkvDelta* deltas;  // [layers, B, T, heads], relative to the sweep's input state
  int max_width;  // K+1, including during the T=1 warmup
};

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
    const ForwardEmbedInput* embed_in = nullptr,
    const VerifyOutputs* verify = nullptr);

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
