#pragma once

#include "weights.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <mutex>

namespace rwkv7_server::modeling {

struct ForwardWorkspace {
  HalfArena arena;
  DeviceBuffer<unsigned char> lt;
  hipStream_t stream = nullptr;

  ForwardWorkspace() {
    check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create backend stream");
  }
  ~ForwardWorkspace() {
    rwkv_gpu::check_cleanup(hipStreamDestroy(stream), "destroy backend stream");
  }
};

// Keep one completed decode workspace per model. Overlapping calls get independent
// storage, and large prefill arenas are released as soon as the call finishes.
struct DecodeWorkspaceCache {
  std::mutex mutex;
  std::unique_ptr<ForwardWorkspace> idle;

  std::unique_ptr<ForwardWorkspace> acquire() {
    std::lock_guard<std::mutex> lock(mutex);
    return std::move(idle);
  }
  void release(std::unique_ptr<ForwardWorkspace> workspace) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!idle) idle = std::move(workspace);
  }
};

struct ForwardEmbedInput {
  const half* d_embeds = nullptr;
  int B = 0;
  int T = 0;
  bool apply_ln0 = false;
  half* d_hidden_out = nullptr;
  hipStream_t stream = nullptr;
};

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const HipWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in = nullptr);

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace);

}  // namespace rwkv7_server::modeling
