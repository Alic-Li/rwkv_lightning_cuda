#include "adapter_table.hpp"
#include "backend_impl.hpp"

namespace rwkv7_server {

using namespace modeling;

ModelBackend::ModelBackend(std::string model_path, bool use_wkv32, bool chunk_load, std::string cmix_sparse,
                           std::string tune_cache, bool retune, std::string tune_cache_directory)
    : impl_(std::make_unique<Impl>(std::move(model_path), use_wkv32, chunk_load,
                                   std::move(cmix_sparse), std::move(tune_cache), retune,
                                   std::move(tune_cache_directory))) {}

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
  check_cuda(cudaSetDevice(impl_->device), "select adapter device");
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
  run_backend_forward(impl_->weights, token_batches, impl_->use_wkv32, impl_->cmix_sparse, state, logits);
}

void ModelBackend::forward_decode(
    const std::vector<int64_t>& token_batch,
    GenerationState& state,
    DeviceLogits& logits) const {
  forward_decode_async(token_batch, state, logits);
  sync_backend_workspace(logits);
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
  run_backend_forward(impl_->weights, batch, impl_->use_wkv32, impl_->cmix_sparse, state, logits, false);
}

void ModelBackend::sync_decode(const DeviceLogits& logits) const {
  sync_backend_workspace(logits);
}

cudaStream_t ModelBackend::decode_stream(const DeviceLogits& logits) const {
  return backend_workspace_stream(logits);
}

bool ModelBackend::supports_varlen_forward() const {
  return true;
}

void ModelBackend::forward_decode_indexed_async(
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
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
  run_backend_forward_indexed_decode(
      impl_->weights, token_batch, slot_indices,
      impl_->use_wkv32, impl_->cmix_sparse, state, logits, false);
}

void ModelBackend::forward_varlen_async(
    const VarlenForwardBatch& batch,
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
  run_backend_forward_varlen(
      impl_->weights, batch, impl_->use_wkv32, impl_->cmix_sparse, state, logits, false);
}

WorkspaceFootprint ModelBackend::workspace_footprint(const std::shared_ptr<void>& workspace) const {
  return backend_workspace_footprint(workspace);
}

int ModelBackend::vocab_size() const {
  return impl_->weights.dims.vocab;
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
