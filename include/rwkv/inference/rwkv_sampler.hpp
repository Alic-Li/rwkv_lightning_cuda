#pragma once

#include <cstdint>
#include <vector>

#include "rwkv/inference/sampling_history.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server {

struct SamplerPenaltyState {
  rwkv7_fast_v4::DeviceBuffer<std::uint8_t> row_options;
  rwkv7_fast_v4::DeviceBuffer<std::uint32_t> token_masks;
  std::vector<std::uint8_t> cached_row_options_bytes;
  std::shared_ptr<std::uint8_t> pinned_options_host;
  std::size_t pinned_options_cap = 0;
  std::shared_ptr<float> pinned_scores_host;
  std::size_t pinned_scores_cap = 0;
  std::shared_ptr<int> pinned_outputs_host;
  std::size_t pinned_outputs_cap = 0;
  int batch_size = 0;
  int vocab_size = 0;
  rwkv7_fast_v4::DeviceBuffer<rwkv_sampling::TokenHistory> penalties;
  rwkv7_fast_v4::DeviceBuffer<float> probs;
  rwkv7_fast_v4::DeviceBuffer<float> scores;
  rwkv7_fast_v4::DeviceBuffer<int> outputs;
  rwkv7_fast_v4::DeviceBuffer<std::uint8_t> rand_states;
};

SamplerPenaltyState make_sampler_penalties(int vocab_size, int batch_size = 1);

int sample_repetition_temperature_topk_topp(
    const DeviceLogits& logits,
    SamplerPenaltyState& penalties,
    const GenerateOptions& options);

std::vector<int> sample_batch_repetition_temperature_topk_topp(
    const DeviceLogits& logits,
    SamplerPenaltyState& penalties,
    const GenerateOptions& options);

std::vector<int> sample_rows(
    const DeviceLogits& logits, SamplerPenaltyState& penalties,
    const std::vector<GenerateOptions>& options, const std::vector<int>& steps,
    cudaStream_t stream = nullptr);

std::vector<int> sample_rows_indexed(
    const DeviceLogits& logits, SamplerPenaltyState& penalties,
    const std::vector<int>& slot_indices,
    const std::vector<GenerateOptions>& options, const std::vector<int>& steps,
    cudaStream_t stream = nullptr);

void copy_sampler_row(const SamplerPenaltyState& src, int src_row,
                      SamplerPenaltyState& dst, int dst_row);

// Appends the penalty-history and RNG copies of one row for
// IModelBackend::run_device_copies. Rows are checked against capacity, not
// batch_size, so a packed decode group can move rows between spare slots.
void append_sampler_row_copies(const SamplerPenaltyState& src, int src_row,
                               SamplerPenaltyState& dst, int dst_row,
                               std::vector<DeviceCopy>& out);
// Clears one row's penalty history; the row keeps its own RNG stream.
void append_sampler_row_reset(SamplerPenaltyState& dst, int dst_row,
                              std::vector<DeviceCopy>& out);
int sampler_row_capacity(const SamplerPenaltyState& state);

}  // namespace rwkv7_server
