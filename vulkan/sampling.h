#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "rwkv/inference/sampling_history.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

namespace rwkv_sampling {

// One independent configuration per live row; uploaded once per sampling step.
// Layout matches std430 GLSL struct in vulkan/shaders/sampling/sample_rows.comp
// and vulkan/shaders/sampling/score_rows.comp (48 bytes total).
struct RowSamplingOptions {
  float presence, frequency, decay, temperature;
  int top_k;
  float top_p;
  int force_reasoning_mask;
  // Physical slot in penalties/states/logits (>= 0). Negative uses dense row index b.
  int slot_index;
  // Non-zero when presence == 0 && frequency == 0 and penalties are clean (skips HBM read/write).
  int skip_penalties;
  int score_target = -2;  // -2 disabled, -1 sampled, >=0 specified token
  const std::uint32_t* allowed = nullptr;  // optional bitset over vocabulary IDs
};

inline void validate_temperature(double temperature) {
  if (!std::isfinite(temperature) || temperature > 1000)
    throw std::invalid_argument("temperature must be finite and at most 1000");
}

// Albatross faster3a_2607/app4b.py, with the caller's configurable top_k.
inline RowSamplingOptions sampling_options(int vocab, double temperature, int top_k,
                                           double top_p, double presence = 0,
                                           double frequency = 0, double decay = 1) {
  validate_temperature(temperature);
  if (top_k <= 0 || top_k > vocab) top_k = vocab;
  if (temperature <= 0 || top_p <= 0) top_k = 1;
  return {float(presence), float(frequency), float(decay),
          float(temperature < 0.2 ? 0.2 : temperature), top_k, float(top_p),
          0, -1, presence == 0 && frequency == 0};
}

cudaError_t score_rows_raw(const float* logits, int* tokens, float* result,
    int rows, int vocab, const RowSamplingOptions* opts, cudaStream_t stream);

cudaError_t sample_rows_raw(
    const float* logits, TokenHistory* penalties, int* outputs, void* states,
    float* probs, int batch_size, int vocab_size,
    const RowSamplingOptions* options, cudaStream_t stream);

std::size_t rand_state_bytes(int batch_size);

cudaError_t setup_rand_raw(
    void* states,
    std::uint64_t seed,
    int batch_size,
    cudaStream_t stream);

// Sample only the last step of [B,T,V]. Scratch is B*V floats, penalties
// are B*V zero-initialized TokenHistory entries, outputs B ints. Concurrent calls need separate
// outputs, scratch, penalties and RNG states.
cudaError_t batch_sampling_repetition_temperature_topk_topp_raw(
    const float* logits,
    TokenHistory* penalties,
    int* outputs,
    void* states,
    float* probs,
    int batch_size,
    int time_steps,
    int vocab_size,
    double presence_penalty,
    double frequency_penalty,
    double penalty_decay,
    double temperature,
    int top_k,
    double top_p,
    cudaStream_t stream);

// logits is [B,T,V], probs is [B,V], outputs is [B].
cudaError_t batch_sampling_temperature_topk_topp_raw(
    const float* logits,
    int* outputs,
    void* states,
    float* probs,
    int batch_size,
    int time_steps,
    int vocab_size,
    double temperature,
    int top_k,
    double top_p,
    cudaStream_t stream);

}  // namespace rwkv_sampling
