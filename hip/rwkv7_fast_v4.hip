#include "adapter_table.hpp"
#include "backend_impl.hpp"

namespace rwkv7_server {

using namespace modeling;

ModelBackend::ModelBackend(std::string model_path, bool use_wkv32, bool chunk_load, std::string cmix_sparse,
                           std::string tune_cache, bool retune, std::string tune_cache_directory)
    : impl_(std::make_unique<Impl>(std::move(model_path), use_wkv32, chunk_load, std::move(cmix_sparse))) {}

ModelBackend::~ModelBackend() = default;

ModelBackend::ModelBackend(ModelBackend&&) noexcept = default;

ModelBackend& ModelBackend::operator=(ModelBackend&&) noexcept = default;

void ModelBackend::prepare_adapter(GenerationState& state) const {
  if (!state.adapter) {
    state.adapter_gpu.reset();
    return;
  }
  if (state.adapter_gpu) return;
  validate_adapter_dims(*state.adapter, impl_->weights.dims);
  if (state.adapter->package->base != impl_->fingerprint())
    throw std::runtime_error("adapter base fingerprint mismatch");
  check_hip(hipSetDevice(impl_->device), "select adapter device");
  state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
  if (state.adapter_cold) state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
}

void ModelBackend::forward_prefill(
    const std::vector<std::vector<int64_t>>& token_batches,
    GenerationState& state,
    DeviceLogits& logits) const {
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  run_backend_forward(impl_->decode_workspace, impl_->weights, token_batches, impl_->use_wkv32, impl_->cmix_sparse, state, logits);
}

void ModelBackend::forward_decode(
    const std::vector<int64_t>& token_batch,
    GenerationState& state,
    DeviceLogits& logits) const {
  forward_decode_async(token_batch, state, logits);
  if (backend_async_decode_enabled()) sync_backend_workspace(logits);
}

void ModelBackend::forward_decode_async(
    const std::vector<int64_t>& token_batch,
    GenerationState& state,
    DeviceLogits& logits) const {
  std::vector<std::vector<int64_t>> batch;
  batch.reserve(token_batch.size());
  for (int64_t token : token_batch) {
    batch.push_back({token});
  }
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  // Same contract as CUDA: kernels are queued, not waited for. The caller runs
  // CPU work and then calls sync_decode() before consuming the logits.
  // RWKV_HIP_ASYNC_DECODE=0 keeps the identical kernels but waits per step, so
  // an A/B run can compare token streams and timings on the same binary.
  const bool async = backend_async_decode_enabled();
  run_backend_forward(impl_->decode_workspace, impl_->weights, batch, impl_->use_wkv32, impl_->cmix_sparse, state, logits, nullptr, !async);
}

void ModelBackend::sync_decode(const DeviceLogits& logits) const {
  if (backend_async_decode_enabled()) sync_backend_workspace(logits);
}

cudaStream_t ModelBackend::decode_stream(const DeviceLogits& logits) const {
  return backend_async_decode_enabled() ? backend_workspace_stream(logits) : nullptr;
}

bool ModelBackend::supports_varlen_forward() const {
  return false;
}

void ModelBackend::forward_decode_indexed_async(
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    GenerationState& state,
    DeviceLogits& logits) const {
  IModelBackend::forward_decode_indexed_async(token_batch, slot_indices, state, logits);
}

void ModelBackend::forward_varlen_async(
    const VarlenForwardBatch& batch,
    GenerationState& state,
    DeviceLogits& logits) const {
  IModelBackend::forward_varlen_async(batch, state, logits);
}

void ModelBackend::append_state_row_zero(
    GenerationState& dst, int dst_row,
    std::vector<DeviceCopy>& out) const {
  IModelBackend::append_state_row_zero(dst, dst_row, out);
}

int ModelBackend::vocab_size() const {
  return impl_->weights.dims.vocab;
}

int ModelBackend::hidden_size() const {
  return impl_->weights.dims.channels;
}

int ModelBackend::num_layers() const {
  return impl_->weights.dims.layers;
}

const half* ModelBackend::raw_embedding_table_gpu() const {
  return impl_->ensure_raw_emb_gpu();
}

const half* ModelBackend::ln0_weight_gpu() const {
  if (impl_->weights.layers.empty() || !impl_->weights.layers[0].ln0_w) {
    throw std::runtime_error("blocks.0.ln0.weight is not loaded");
  }
  return hp(impl_->weights.layers[0].ln0_w);
}

const half* ModelBackend::ln0_bias_gpu() const {
  if (impl_->weights.layers.empty() || !impl_->weights.layers[0].ln0_b) {
    throw std::runtime_error("blocks.0.ln0.bias is not loaded");
  }
  return hp(impl_->weights.layers[0].ln0_b);
}

void ModelBackend::forward_embeds(
    const half* d_embeds,
    int batch_size,
    int seq_len,
    bool apply_ln0,
    GenerationState& state,
    DeviceLogits& logits,
    half* d_hidden_out,
    cudaStream_t stream) const {
  if (state.request_started == std::chrono::steady_clock::time_point{})
    state.request_started = std::chrono::steady_clock::now();
  const auto key = rwkv7_miss::effective_model_key(
      impl_->runtime_identity, state.adapter.get(),
      state.initial_state_identity, state.wkv32);
  if (state.advanced && state.effective_key != key)
    throw std::runtime_error(
        "incompatible model/adapter/initial-state cache identity");
  if (state.adapter && !state.adapter_gpu) prepare_adapter(state);
  state.effective_key = key;
  state.advanced = true;
  state.adapter_identity =
      state.adapter ? state.adapter->identity : std::string{};
  ForwardEmbedInput embed_in;
  embed_in.d_embeds = d_embeds;
  embed_in.B = batch_size;
  embed_in.T = seq_len;
  embed_in.apply_ln0 = apply_ln0;
  embed_in.d_hidden_out = d_hidden_out;
  embed_in.stream = stream;
  run_backend_forward(
      impl_->decode_workspace, impl_->weights, {}, impl_->use_wkv32, impl_->cmix_sparse,
      state, logits, &embed_in);
}

WorkspaceFootprint ModelBackend::workspace_footprint(const std::shared_ptr<void>& workspace) const {
  return backend_workspace_footprint(workspace);
}

const std::string& ModelBackend::model_path() const {
  return impl_->model_path;
}

std::string ModelBackend::runtime_identity() const {
  return impl_->runtime_identity + (impl_->use_wkv32 ? ":fp32" : ":fp16");
}

const std::string& ModelBackend::model_name() const {
  return impl_->model_name;
}

}  // namespace rwkv7_server
