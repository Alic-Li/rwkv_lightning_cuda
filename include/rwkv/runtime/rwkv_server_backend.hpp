#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "rwkv/runtime/mtp_options.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server {

struct WorkspaceFootprint {
  std::size_t arena_bytes = 0;
  std::size_t lt_workspace_bytes = 0;
  std::size_t total_bytes() const { return arena_bytes + lt_workspace_bytes; }
};

struct PrefillCapacity {
  std::size_t free_vram_bytes = 0;
  std::size_t total_vram_bytes = 0;
  std::size_t reserve_vram_bytes = 0;
  std::size_t bytes_per_batch = 0;
  int max_batch_size = 0;

  // Detailed per-component memory model (0 when unpopulated by mock backends).
  std::size_t state_bytes_per_row = 0;
  std::size_t logits_bytes_per_row = 0;
  std::size_t sampler_bytes_per_row = 0;
  std::size_t arena_bytes_per_token = 0;
  std::size_t arena_bytes_per_output_row = 0;
  std::size_t cublas_lt_workspace_bytes = 0;
  std::size_t bytes_per_decode_row = 0;
  int max_decode_batch_size = 0;
  int default_chunk_size = 0;
};

enum class ThinkType {
  None,
  Fast,
  Free,
  PreferChinese,
  En,
  EnShort,
  EnLong,
};

// Single-request trace. Token IDs include sampled terminators before text filtering.
struct TokenScores {
  std::vector<int> prompt, targets, ids;
  std::vector<float> logprobs;
};

// One cursor per constrained decode row, owned by the scheduler during generation.
struct TokenConstraint {
  virtual ~TokenConstraint() = default;
  virtual const std::vector<std::uint32_t>& allowed_tokens() = 0;
  virtual bool advance(const std::string& bytes) = 0;  // true at the end of a document
};

struct GenerateOptions {
  std::string adapter_id;
  std::shared_ptr<const rwkv7_miss::AdapterHandle> adapter;
  int max_tokens = 8192;
  std::vector<int64_t> stop_tokens{0, 261, 24281};
  // Presence selects text matching, including an explicitly empty list.
  std::optional<std::vector<std::string>> stop;
  double temperature = 1.0;
  int top_k = 500;
  double top_p = 0.5;
  double alpha_presence = 1.0;
  double alpha_frequency = 0.1;
  double alpha_decay = 0.99;
  bool force_reasoning = false;
  int force_reasoning_token_offset = 0;
  std::shared_ptr<TokenScores> scores;
  std::shared_ptr<TokenConstraint> constraint;
  // Prompt tokens of a single-row request, for copying speculation.
  std::shared_ptr<const std::vector<int64_t>> history;
};

// Adapter selection for a packed continuous-decode batch. Rows are independent
// requests, so each row names its own GPU lease (null = base weights) and the
// backend applies every adapter in one pass over the shared base forward.
struct RowAdapters {
  std::vector<std::shared_ptr<const rwkv7_miss::GpuLease>> leases;
  std::vector<float> scales;
  // Set whenever leases/scales change; the backend then refreshes its device
  // mirror (row -> slot map and per-layer/target slot table) once.
  bool dirty = true;
  int slots = 0;
  int max_rank = 0;
  std::vector<std::uint8_t> present;  // [layer * TargetCount + target]
  rwkv7_fast_v4::DeviceBuffer<int> row_slot;
  rwkv7_fast_v4::DeviceBuffer<rwkv7_miss::Linear> table;
  // Structural identity of the device mirror above, published by the backend on
  // every rebuild; decode graphs captured against an older mirror are retired.
  std::uint64_t graph_signature = 0;
  bool graph_signature_valid = false;
  std::vector<rwkv7_miss::Linear> direct_table;
  std::uint64_t direct_signature = 0;
};

struct GenerationState {
  std::shared_ptr<const rwkv7_miss::AdapterHandle> adapter;
  std::shared_ptr<const rwkv7_miss::GpuLease> adapter_gpu;
  std::string effective_key;
  std::string adapter_identity;
  std::string initial_state_identity = "zero";
  bool advanced = false;
  // Bounded decoded suffix retained across pause/resume of logit generation.
  std::string text_stop_tail;
  bool adapter_cold = false;
  double adapter_h2d_ms = 0;
  std::chrono::steady_clock::time_point request_started{};
  int batch_size = 0;
  // Physical rows per layer block of the device buffers; 0 means batch_size.
  // A packed decode group keeps a larger capacity so rows stay in their slots
  // while the live row count changes.
  int row_capacity = 0;
  bool wkv32 = false;
  rwkv7_fast_v4::DeviceBuffer<half> shift;
  rwkv7_fast_v4::DeviceBuffer<half> wkv_state;
  rwkv7_fast_v4::DeviceBuffer<float> wkv_state32;
  rwkv7_fast_v4::DeviceBuffer<int> elapsed;
  // Packed decode groups only; when set it replaces `adapter` in forward.
  std::shared_ptr<RowAdapters> row_adapters;

  GenerationState() = default;
  GenerationState(const GenerationState&) = delete;
  GenerationState& operator=(const GenerationState&) = delete;
  GenerationState(GenerationState&&) noexcept = default;
  GenerationState& operator=(GenerationState&&) noexcept = default;
};

inline int state_row_stride(const GenerationState& state) {
  return state.row_capacity > 0 ? state.row_capacity : state.batch_size;
}

// One device-to-device copy; a null source zero-fills the destination.
struct DeviceCopy {
  const void* src = nullptr;
  void* dst = nullptr;
  std::size_t bytes = 0;
};

// Runs each phase after the previous one and waits for completion. Copies in
// one phase may run concurrently, so they must not overlap. This portable
// fallback issues one synchronous call per copy.
inline void run_device_copies_serially(const std::vector<std::vector<DeviceCopy>>& phases) {
  for (const auto& phase : phases) {
    for (const auto& copy : phase) {
      if (copy.bytes == 0) continue;
      [[maybe_unused]] HipCaptureGuard capture_guard;
      rwkv7_fast_v4::check_cuda(
          copy.src ? cudaMemcpy(copy.dst, copy.src, copy.bytes, cudaMemcpyDeviceToDevice)
                   : cudaMemset(copy.dst, 0, copy.bytes),
          "run device copy");
    }
  }
}

inline void
bind_adapter(GenerationState &state,
             const std::shared_ptr<const rwkv7_miss::AdapterHandle> &adapter) {
  const auto id = adapter ? adapter->identity : std::string{};
  if (state.advanced && state.adapter_identity != id)
    throw std::runtime_error("state belongs to another adapter/version/scale");
  if (state.adapter_identity != id)
    state.adapter_gpu.reset();
  state.adapter = adapter;
  state.adapter_identity = id;
}

struct DeviceLogits {
  int rows = 0;
  int vocab_size = 0;
  rwkv7_fast_v4::DeviceBuffer<float> values;
  // Backend-owned scratch follows the logits/request lifetime. This keeps
  // prefill/decode reuse without leaving a high-water allocation per worker.
  std::shared_ptr<void> backend_workspace;

  DeviceLogits() = default;
  DeviceLogits(const DeviceLogits&) = delete;
  DeviceLogits& operator=(const DeviceLogits&) = delete;
  DeviceLogits(DeviceLogits&&) noexcept = default;
  DeviceLogits& operator=(DeviceLogits&&) noexcept = default;
};

// Variable-length 1D packed forward request supporting mixed prefill + decode
// sequences in a single 32-layer sweep, indexing directly into a persistent
// state/logits slot pool with zero physical state compaction.
struct VarlenForwardBatch {
  std::vector<int64_t> tokens;        // flat [total_tokens]
  std::vector<int32_t> cu_seqlens;    // [num_seqs + 1], cu_seqlens[0]=0, back=total_tokens
  std::vector<int32_t> slot_indices;  // [num_seqs], physical slot index in `state` (>=0)
  std::vector<int32_t> output_seqs;   // sequence indices whose last token writes FP32 logits
  std::vector<int32_t> output_slots;  // destination row in `logits.values` (empty => dense [0..N))
  int num_decode_seqs = 0;            // first `num_decode_seqs` seqs all have length == 1
};

// Physical blocks interleave batch rows. Each shift block contains one
// channel vector and each WKV block contains one layer's recurrent state.
struct PrefixRowLayout {
  size_t shift_width = 0, shift_blocks = 0;
  size_t wkv_width = 0, wkv_blocks = 0;
  size_t elapsed_bytes = 0;
  size_t bytes() const {
    return shift_width * shift_blocks + wkv_width * wkv_blocks + elapsed_bytes;
  }
};

// A decoder belongs to one stable, ordered set of scheduler rows.
// Each accepted token publishes only its own prefix and next logits.
struct SpeculativeDecoder {
  virtual ~SpeculativeDecoder() = default;
  // Consume verified hits independently, then verify all remaining misses together.
  // Call sync_accepted before sampling or exporting any updated slots.
  virtual bool accept(int row, int token, int slot, GenerationState&, DeviceLogits&) { return false; }
  virtual void sync_accepted() {}
  virtual void verify_batch(const std::vector<int64_t>& tokens, const std::vector<int>& slots,
                            GenerationState&, DeviceLogits&) {
    throw std::logic_error("batched speculation unavailable");
  }
  // Prompt of a single row, before the first advance. When contiguous is false,
  // some reply tokens between the prompt and the next one are unknown.
  virtual void history(const std::vector<int64_t>& prompt, bool contiguous) {}
  // Returns true if the sampled token matched a previously verified draft.
  virtual bool advance(int token, int slot, GenerationState&, DeviceLogits&) = 0;
};

class IModelBackend {
 public:
  virtual ~IModelBackend() = default;
  virtual std::unique_ptr<SpeculativeDecoder> speculative_decoder(int = 1) const { return {}; }
  virtual bool wants_history() const { return false; }

  virtual GenerationState create_state(int batch_size) const = 0;
  // Simple backends store a contiguous state per row.
  virtual PrefixRowLayout prefix_row_layout() const {
    auto row = create_state(1);
    return {row.shift.n * sizeof(half), 1,
            row.wkv_state.n * sizeof(half) + row.wkv_state32.n * sizeof(float), 1,
            row.elapsed.n * sizeof(int)};
  }
  // Load a serialized PyTorch state. Backends that do not support this format
  // retain the normal zero-initialized state behavior only when no path is set.
  virtual GenerationState load_state_from_pth(const std::string&, int batch_size) const {
    throw std::runtime_error("PTH state loading is not supported by this backend");
  }
  // Validate the bound adapter against this model and make it GPU resident.
  // Callers run this on the request thread so a cold H2D upload, cudaMalloc
  // or base-model hashing never stalls the shared decode loop.
  virtual void prepare_adapter(GenerationState&) const {}
  virtual void forward_prefill(
      const std::vector<std::vector<int64_t>>& token_batches,
      GenerationState& state,
      DeviceLogits& logits) const = 0;
  virtual void forward_decode(
      const std::vector<int64_t>& token_batch,
      GenerationState& state,
      DeviceLogits& logits) const = 0;
  // Optional non-blocking decode hooks so the scheduler can overlap CPU
  // detokenization/stop-matching/SSE flush with GPU decode execution.
  virtual void forward_decode_async(
      const std::vector<int64_t>& token_batch,
      GenerationState& state,
      DeviceLogits& logits) const {
    forward_decode(token_batch, state, logits);
  }
  virtual void sync_decode(const DeviceLogits&) const {}
  virtual cudaStream_t decode_stream(const DeviceLogits&) const { return nullptr; }
  virtual bool supports_varlen_forward() const { return false; }
  virtual void forward_decode_indexed_async(
      const std::vector<int64_t>& token_batch,
      const std::vector<int32_t>& slot_indices,
      GenerationState& state,
      DeviceLogits& logits) const {
    (void)token_batch; (void)slot_indices; (void)state; (void)logits;
    throw std::runtime_error("indexed decode is not supported by this backend");
  }
  virtual void forward_varlen_async(
      const VarlenForwardBatch& batch,
      GenerationState& state,
      DeviceLogits& logits) const {
    (void)batch; (void)state; (void)logits;
    throw std::runtime_error("varlen forward is not supported by this backend");
  }
  virtual void append_state_row_zero(
      GenerationState& dst, int dst_row,
      std::vector<DeviceCopy>& out) const {
    (void)dst; (void)dst_row; (void)out;
    throw std::runtime_error("state row zero is not supported by this backend");
  }
  virtual void copy_state_slice(
      const GenerationState& src,
      int src_offset,
      GenerationState& dst,
      int dst_offset,
      int count) const = 0;
  virtual void copy_logits_slice(
      const DeviceLogits& src,
      int src_offset,
      DeviceLogits& dst,
      int dst_offset,
      int count) const = 0;
  // Appends the copies that move one recurrent-state row (no identity
  // metadata) for a later run_device_copies. The default copies immediately
  // through copy_state_slice, which keeps only the order among state rows;
  // callers preserve the destination metadata themselves.
  virtual void append_state_row_copies(
      const GenerationState& src, int src_row,
      GenerationState& dst, int dst_row,
      std::vector<DeviceCopy>&) const {
    copy_state_slice(src, src_row, dst, dst_row, 1);
  }
  virtual void run_device_copies(const std::vector<std::vector<DeviceCopy>>& phases) const {
    run_device_copies_serially(phases);
  }
  virtual PrefillCapacity query_prefill_capacity(int prefill_chunk_size) const = 0;
  virtual WorkspaceFootprint workspace_footprint(const std::shared_ptr<void>&) const {
    return {};
  }

  virtual int vocab_size() const = 0;
  virtual int hidden_size() const { return 0; }
  virtual int num_layers() const { return 0; }
  virtual const half* raw_embedding_table_gpu() const {
    throw std::runtime_error("raw GPU embedding table is not supported by this backend");
  }
  virtual const half* ln0_weight_gpu() const {
    throw std::runtime_error("blocks.0.ln0 GPU weight is not supported by this backend");
  }
  virtual const half* ln0_bias_gpu() const {
    throw std::runtime_error("blocks.0.ln0 GPU bias is not supported by this backend");
  }
  virtual void forward_embeds(
      const half*,
      int,
      int,
      bool,
      GenerationState&,
      DeviceLogits&,
      half* = nullptr,
      cudaStream_t = nullptr) const {
    throw std::runtime_error("embedding-input forward is not supported by this backend");
  }
  virtual const std::string& model_path() const = 0;
  virtual const std::string& model_name() const = 0;
  virtual std::string runtime_identity() const { return model_path(); }
};

class ModelBackend final : public IModelBackend {
 public:
  explicit ModelBackend(
      std::string model_path,
      bool use_wkv32 = false,
      bool chunk_load = false,
      std::string cmix_sparse = "no-fc",
      std::string tune_cache = {},
      bool retune = false,
      std::string tune_cache_directory = {},
      const MtpOptions& mtp = {});
  PrefixRowLayout prefix_row_layout() const override;
  ~ModelBackend() override;

  ModelBackend(const ModelBackend&) = delete;
  ModelBackend& operator=(const ModelBackend&) = delete;
  ModelBackend(ModelBackend&&) noexcept;
  ModelBackend& operator=(ModelBackend&&) noexcept;

  GenerationState create_state(int batch_size) const override;
  GenerationState load_state_from_pth(const std::string& path, int batch_size) const override;
  void prepare_adapter(GenerationState& state) const override;
  void forward_prefill(
      const std::vector<std::vector<int64_t>>& token_batches,
      GenerationState& state,
      DeviceLogits& logits) const override;
  void forward_decode(
      const std::vector<int64_t>& token_batch,
      GenerationState& state,
      DeviceLogits& logits) const override;
  void forward_decode_async(
      const std::vector<int64_t>& token_batch,
      GenerationState& state,
      DeviceLogits& logits) const override;
  void sync_decode(const DeviceLogits& logits) const override;
  cudaStream_t decode_stream(const DeviceLogits& logits) const override;
  std::unique_ptr<SpeculativeDecoder> speculative_decoder(int batch_size = 1) const override;
  bool wants_history() const override;
  bool supports_varlen_forward() const override;
  void forward_decode_indexed_async(
      const std::vector<int64_t>& token_batch,
      const std::vector<int32_t>& slot_indices,
      GenerationState& state,
      DeviceLogits& logits) const override;
  void forward_varlen_async(
      const VarlenForwardBatch& batch,
      GenerationState& state,
      DeviceLogits& logits) const override;
  void append_state_row_zero(
      GenerationState& dst, int dst_row,
      std::vector<DeviceCopy>& out) const override;
  void copy_state_slice(
      const GenerationState& src,
      int src_offset,
      GenerationState& dst,
      int dst_offset,
      int count) const override;
  void copy_logits_slice(
      const DeviceLogits& src,
      int src_offset,
      DeviceLogits& dst,
      int dst_offset,
      int count) const override;
  void append_state_row_copies(
      const GenerationState& src, int src_row,
      GenerationState& dst, int dst_row,
      std::vector<DeviceCopy>& out) const override;
  void run_device_copies(const std::vector<std::vector<DeviceCopy>>& phases) const override;
  PrefillCapacity query_prefill_capacity(int prefill_chunk_size) const override;
  WorkspaceFootprint workspace_footprint(const std::shared_ptr<void>& workspace) const override;

  int vocab_size() const override;
  int hidden_size() const override;
  int num_layers() const override;
  const half* raw_embedding_table_gpu() const override;
  const half* ln0_weight_gpu() const override;
  const half* ln0_bias_gpu() const override;
  void forward_embeds(
      const half* d_embeds,
      int batch_size,
      int seq_len,
      bool apply_ln0,
      GenerationState& state,
      DeviceLogits& logits,
      half* d_hidden_out = nullptr,
      cudaStream_t stream = nullptr) const override;
  const std::string& model_path() const override;
  const std::string& model_name() const override;
  std::string runtime_identity() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rwkv7_server
