#pragma once

#include "weights.hpp"
#include "rwkv/runtime/rwkv_miss.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace rwkv7_server::modeling {

// Decode reuses one workspace per worker, so the state/workspace pointers stay
// stable across steps. Anything that changes the batch shape, the workspace
// allocation or the resident weights retires the cached graph through the key.
struct DecodeGraphKey {
  const void* head_data_ptr = nullptr;
  int B = 0;
  int S = 0;
  bool use_wkv32 = false;
  std::string cmix_sparse;
  const void* x0_p = nullptr;
  const void* shift_p = nullptr;
  const void* wkv_p = nullptr;
  const void* elapsed_p = nullptr;
  const void* lt_ws_p = nullptr;
  const void* out_p = nullptr;
  // Adapter identity. The captured launches bake in the table pointer, the
  // row-slot map pointer, the fused/legacy and packed/uniform mode, the target
  // presence bitmap and the ranks. Graphs may only be replayed when all of them
  // match; table *contents* (adapter weights, scale, per-row slot map) are
  // re-uploaded eagerly before every call, so switching adapters inside the same
  // shape reuses the graph and still reads the current table.
  int adapter_mode = 0;
  const void* adapter_table_p = nullptr;
  const void* adapter_row_slot_p = nullptr;
  const void* adapter_latent_p = nullptr;
  std::uint64_t adapter_signature = 0;
  const void* d_tokens_p = nullptr;
  const void* d_slot_indices_p = nullptr;
  const void* gpu_emb_p = nullptr;
  int verify_rows = 0;
  const void* features = nullptr;
  const void* shifts = nullptr;
  const void* prefixes = nullptr;
  const void* partials = nullptr;
  bool operator==(const DecodeGraphKey& o) const {
    return head_data_ptr == o.head_data_ptr &&
           B == o.B && S == o.S && use_wkv32 == o.use_wkv32 &&
           x0_p == o.x0_p && shift_p == o.shift_p && wkv_p == o.wkv_p &&
           elapsed_p == o.elapsed_p && lt_ws_p == o.lt_ws_p &&
           out_p == o.out_p && cmix_sparse == o.cmix_sparse &&
           adapter_mode == o.adapter_mode &&
           adapter_table_p == o.adapter_table_p &&
           adapter_row_slot_p == o.adapter_row_slot_p &&
           adapter_latent_p == o.adapter_latent_p &&
           adapter_signature == o.adapter_signature &&
           d_tokens_p == o.d_tokens_p &&
           d_slot_indices_p == o.d_slot_indices_p &&
           gpu_emb_p == o.gpu_emb_p && verify_rows == o.verify_rows &&
           features == o.features && shifts == o.shifts && prefixes == o.prefixes &&
           partials == o.partials;
  }
};

struct DecodeGraphKeyHash {
  std::size_t operator()(const DecodeGraphKey& k) const {
    std::size_t h = std::hash<std::string>{}(k.cmix_sparse);
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(reinterpret_cast<std::size_t>(k.head_data_ptr));
    mix(static_cast<std::size_t>(k.B) | (static_cast<std::size_t>(k.S) << 16) |
        (static_cast<std::size_t>(k.use_wkv32) << 32));
    mix(reinterpret_cast<std::size_t>(k.x0_p));
    mix(reinterpret_cast<std::size_t>(k.shift_p));
    mix(reinterpret_cast<std::size_t>(k.wkv_p));
    mix(reinterpret_cast<std::size_t>(k.elapsed_p));
    mix(reinterpret_cast<std::size_t>(k.lt_ws_p));
    mix(reinterpret_cast<std::size_t>(k.out_p));
    mix(static_cast<std::size_t>(k.adapter_mode));
    mix(reinterpret_cast<std::size_t>(k.adapter_table_p));
    mix(reinterpret_cast<std::size_t>(k.adapter_row_slot_p));
    mix(reinterpret_cast<std::size_t>(k.adapter_latent_p));
    mix(static_cast<std::size_t>(k.adapter_signature));
    mix(reinterpret_cast<std::size_t>(k.d_tokens_p));
    mix(reinterpret_cast<std::size_t>(k.d_slot_indices_p));
    mix(reinterpret_cast<std::size_t>(k.gpu_emb_p));
    mix(reinterpret_cast<std::size_t>(k.partials));
    if (k.verify_rows) {
      mix(k.verify_rows);
      mix(reinterpret_cast<std::size_t>(k.features));
      mix(reinterpret_cast<std::size_t>(k.shifts));
      mix(reinterpret_cast<std::size_t>(k.prefixes));
    }
    return h;
  }
};

// The embedding rows are staged here so an asynchronous decode can return
// while the H2D copy is still in flight. The caller must finish the workspace
// (sync_backend_workspace / sync_decode) before the next async decode reuses it.
struct PinnedHostBuffer {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  ~PinnedHostBuffer() { release(); }

  void release() {
    if (p) rwkv_gpu::check_cleanup(hipHostFree(p), "free backend host buffer");
    p = nullptr;
    n = 0;
  }

  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    release();
    check_hip(hipHostMalloc(reinterpret_cast<void**>(&p), bytes), "alloc backend host buffer");
    n = bytes;
  }
};

struct ForwardWorkspace {
  HalfArena arena;
  HalfArena varlen_arena;
  PinnedHostBuffer host_x;
  PinnedHostBuffer host_meta[2];
  std::size_t meta_slot = 0;
  PinnedHostBuffer host_token_ids;
  DeviceBuffer<std::int32_t> dev_token_ids;
  DeviceBuffer<unsigned char> lt;
  hipStream_t stream = nullptr;
  // Persistent metadata buffers for indexed decode & varlen hybrid forward.
  DeviceBuffer<int32_t> d_tokens;
  DeviceBuffer<int32_t> d_slot_indices;
  DeviceBuffer<int32_t> v_tokens;
  DeviceBuffer<int32_t> d_cu_seqlens;
  DeviceBuffer<int32_t> v_slot_indices;
  DeviceBuffer<int32_t> d_token_prev_slot;
  DeviceBuffer<int32_t> d_seq_last_tok;
  DeviceBuffer<int32_t> d_output_tok_indices;
  DeviceBuffer<int32_t> d_output_slots;
  // Adapter scratch referenced by captured launches. A replayed graph keeps the
  // pointer it was recorded with, so this scratch lives in the workspace (not in
  // the forward call frame) and is only grown outside a capture.
  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<half> sparse_partials;
  DeviceBuffer<rwkv7_miss::Linear> uniform_adapter_table;
  std::uint64_t uniform_adapter_hash = 0;
  bool uniform_adapter_valid = false;
  // Adapter-table epoch this workspace has evicted against. A structural table
  // change anywhere in the process retires these graphs on the next call.
  std::uint64_t adapter_epoch = 0;
  // Decode graphs captured for this workspace; bounded like the CUDA backend.
  std::unordered_map<DecodeGraphKey, hipGraphExec_t, DecodeGraphKeyHash> decode_graphs;
  std::unordered_map<DecodeGraphKey, hipGraphExec_t, DecodeGraphKeyHash> indexed_decode_graphs;
  std::unordered_map<DecodeGraphKey, int, DecodeGraphKeyHash> seen_verify;
  DecodeGraphKey last_eager_key;
  std::thread::id last_eager_thread{};
  bool has_last_eager = false;
  bool graph_capture_failed = false;
  DecodeGraphKey last_indexed_eager_key;
  std::thread::id last_indexed_eager_thread{};
  bool has_last_indexed_eager = false;
  bool indexed_graph_capture_failed = false;

  ForwardWorkspace() {
    check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create backend stream");
  }
  ForwardWorkspace(const ForwardWorkspace&) = delete;
  ForwardWorkspace& operator=(const ForwardWorkspace&) = delete;
  ~ForwardWorkspace() {
    for (auto& item : decode_graphs) {
      if (item.second != nullptr) (void)hipGraphExecDestroy(item.second);
    }
    decode_graphs.clear();
    for (auto& item : indexed_decode_graphs) {
      if (item.second != nullptr) (void)hipGraphExecDestroy(item.second);
    }
    indexed_decode_graphs.clear();
    if (stream != nullptr) {
      rwkv_gpu::check_cleanup(hipStreamDestroy(stream), "destroy backend stream");
    }
  }
};

// Keep one completed decode workspace per model. Overlapping calls get independent
// storage, and large prefill arenas are released as soon as the call finishes.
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
std::shared_ptr<MtpWeights> load_mtp(const MtpOptions&, const HipWeights&);
std::unique_ptr<SpeculativeDecoder> make_decoder(
    const ModelBackend&, const HipWeights&, const MtpWeights&, const std::string& sparse, int batch_size);

// Private outputs for batched verification.
struct VerifyOutputs {
  half* features;  // [3, B, T, C]: ln_out, block 9 and block 19
  half* shifts;    // [2 * layers, B, T, C]
  half* wkv;       // [layers, B, T, C, head_size]
  int max_width = 0;  // K+1, keeping workspace pointers stable across variable T
};

struct ForwardEmbedInput {
  const half* d_embeds = nullptr;
  int B = 0;
  int T = 0;
  bool apply_ln0 = false;
  half* d_hidden_out = nullptr;
  hipStream_t stream = nullptr;
};

// Async decode is opt-in. A synchronous decode waits before returning.
bool backend_async_decode_enabled();

// Adapter corrections join capture when the profile or feature is enabled.
// The default keeps the eager adapter path, so no behaviour changes without an
// explicit opt-in; RWKV_HIP_DECODE_GRAPH=0 still disables all decode graphs.
bool backend_adapter_graphs_enabled();

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const HipWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in = nullptr, bool sync_stream = true,
    const VerifyOutputs* verify = nullptr);

void run_backend_forward_indexed_decode(
    const HipWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream = false);

void run_backend_forward_varlen(
    const HipWeights& weights,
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
