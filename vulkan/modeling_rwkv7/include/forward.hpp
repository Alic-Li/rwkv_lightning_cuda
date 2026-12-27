#pragma once

#include "adapter_table.hpp"
#include "weights.hpp"
#include "rwkv/runtime/rwkv_miss.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace rwkv7_server::modeling {

struct PinnedHostBuffer {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  ~PinnedHostBuffer() { release(); }

  void release() {
    if (p) rwkv_gpu::check_cleanup(cudaFreeHost(p), "free backend host buffer");
    p = nullptr;
    n = 0;
  }

  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    release();
    rwkv7_fast_v4::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes), "alloc backend host buffer");
    n = bytes;
  }
};

struct PrefillGraph;

struct ForwardWorkspace {
  std::shared_ptr<PrefillGraph> prefill_graph;
  HalfArena arena;
  HalfArena varlen_arena;
  PinnedHostBuffer host_x;
  PinnedHostBuffer host_meta[2];
  std::size_t meta_slot = 0;
  PinnedHostBuffer host_token_ids;
  DeviceBuffer<std::int32_t> dev_token_ids;
  DeviceBuffer<unsigned char> lt;
  cudaStream_t stream = nullptr;
  DeviceBuffer<std::int32_t> d_tokens;
  DeviceBuffer<std::int32_t> d_slot_indices;
  DeviceBuffer<std::int32_t> v_tokens;
  DeviceBuffer<std::int32_t> d_cu_seqlens;
  DeviceBuffer<std::int32_t> v_slot_indices;
  DeviceBuffer<std::int32_t> d_token_prev_slot;
  DeviceBuffer<std::int32_t> d_seq_last_tok;
  DeviceBuffer<std::int32_t> d_output_tok_indices;
  DeviceBuffer<std::int32_t> d_output_slots;
  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<half> sparse_partials;
  DeviceBuffer<rwkv7_miss::Linear> uniform_adapter_table;
  std::uint64_t uniform_adapter_hash = 0;
  bool uniform_adapter_valid = false;
  std::uint64_t adapter_epoch = 0;

  ForwardWorkspace() {
    rwkv7_fast_v4::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create backend stream");
  }
  ForwardWorkspace(const ForwardWorkspace&) = delete;
  ForwardWorkspace& operator=(const ForwardWorkspace&) = delete;
  ~ForwardWorkspace() {
    prefill_graph.reset();
    if (stream != nullptr) {
      rwkv_gpu::check_cleanup(cudaStreamDestroy(stream), "destroy backend stream");
    }
  }
};

struct DecodeWorkspaceCache {
  std::mutex mutex;
  std::shared_ptr<ForwardWorkspace> idle;

  std::shared_ptr<ForwardWorkspace> acquire() {
    std::lock_guard<std::mutex> lock(mutex);
    return std::move(idle);
  }
  void release(std::shared_ptr<ForwardWorkspace> workspace) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!idle) idle = std::move(workspace);
  }
};

struct MtpWeights;
std::shared_ptr<MtpWeights> load_mtp(const MtpOptions&, const VulkanWeights&);
std::unique_ptr<SpeculativeDecoder> make_decoder(
    const ModelBackend&, const VulkanWeights&, const MtpWeights&, const std::string& sparse, int batch_size);

struct VerifyOutputs {
  half* features = nullptr;  // [3, B, T, C]: ln_out, block 9 and block 19
  half* shifts = nullptr;    // [2 * layers, B, T, C]
  half* wkv = nullptr;       // [layers, B, T, C, head_size]
  int max_width = 0;
};

struct ForwardEmbedInput {
  const half* d_embeds = nullptr;
  int B = 0;
  int T = 0;
  bool apply_ln0 = false;
  half* d_hidden_out = nullptr;
  cudaStream_t stream = nullptr;
};

bool backend_async_decode_enabled();

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const VulkanWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in = nullptr,
    bool sync_stream = true,
    const VerifyOutputs* verify = nullptr);

void run_backend_forward_indexed_decode(
    const VulkanWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<std::int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = true);

void run_backend_forward_varlen(
    const VulkanWeights& weights,
    const VarlenForwardBatch& batch,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = true);

void sync_backend_workspace(const DeviceLogits& logits);
cudaStream_t backend_workspace_stream(const DeviceLogits& logits);
WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace);

}  // namespace rwkv7_server::modeling
