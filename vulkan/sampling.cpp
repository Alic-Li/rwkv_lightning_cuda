#include "sampling.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {

static const std::uint32_t kSetupRandSpv[] = {
#include "sampling_setup_rand.spv.inc"
};

static const std::uint32_t kScoreRowsSpv[] = {
#include "sampling_score_rows.spv.inc"
};

static const std::uint32_t kSampleRowsSpv[] = {
#include "sampling_sample_rows.spv.inc"
};

static const std::uint32_t kScoreRowsSg[] = {
#include "sampling_score_rows_sg.spv.inc"
};
static const std::uint32_t kSampleRowsSg[] = {
#include "sampling_sample_rows_sg.spv.inc"
};
static const std::uint32_t kSampleRowsHalf[] = {
#include "sampling_sample_rows_half.spv.inc"
};

bool wide_sampling(const rwkv::vk::DeviceCaps& caps) {
  return caps.subgroup_arithmetic && caps.max_wg_size_x >= 512 &&
         (caps.subgroup_size == 32 || caps.subgroup_size == 64);
}

struct alignas(8) SetupRandPush {
  std::uint64_t states;
  std::uint64_t seed;
  std::int32_t batch_size;
  std::int32_t pad;
};
static_assert(sizeof(SetupRandPush) == 24);
static_assert(sizeof(SetupRandPush) <= 128);

struct alignas(8) ScoreRowsPush {
  std::uint64_t logits;
  std::uint64_t tokens;
  std::uint64_t result;
  std::uint64_t opts;
  std::int32_t vocab;
  std::int32_t pad;
};
static_assert(sizeof(ScoreRowsPush) == 40);
static_assert(sizeof(ScoreRowsPush) <= 128);

struct alignas(8) SampleRowsPush {
  std::uint64_t logits;
  std::uint64_t history;
  std::uint64_t outputs;
  std::uint64_t states;
  std::uint64_t scratch;
  std::uint64_t rows;
  std::int32_t steps;
  std::int32_t vocab;
  float def_presence;
  float def_frequency;
  float def_decay;
  float def_temperature;
  std::int32_t def_top_k;
  float def_top_p;
  std::int32_t def_force_reasoning_mask;
  std::int32_t def_slot_index;
  std::int32_t def_skip_penalties;
  std::int32_t pad0;
};
static_assert(sizeof(SampleRowsPush) == 96);
static_assert(sizeof(SampleRowsPush) <= 128);

// Verify C++ RowSamplingOptions matches GLSL std430 struct layout exactly.
static_assert(sizeof(rwkv_sampling::RowSamplingOptions) == 48);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, presence) == 0);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, frequency) == 4);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, decay) == 8);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, temperature) == 12);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, top_k) == 16);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, top_p) == 20);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, force_reasoning_mask) == 24);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, slot_index) == 28);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, skip_penalties) == 32);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, score_target) == 36);
static_assert(offsetof(rwkv_sampling::RowSamplingOptions, allowed) == 40);

constexpr std::size_t kRandStateBytesPerSlot = 2 * sizeof(std::uint64_t);  // PCG32 {state, inc}

rwkv::vk::PipelineHandle setup_rand_pipe() {
  return rwkv::vk::get_pipeline(
      "sampling_setup_rand",
      kSetupRandSpv,
      sizeof(kSetupRandSpv) / sizeof(std::uint32_t),
      sizeof(SetupRandPush),
      false);
}

rwkv::vk::PipelineHandle score_rows_pipe() {
  if (wide_sampling(rwkv::vk::caps()))
    return rwkv::vk::get_pipeline("sampling_score_rows_sg", kScoreRowsSg,
                                  std::size(kScoreRowsSg), sizeof(ScoreRowsPush));
  return rwkv::vk::get_pipeline(
      "sampling_score_rows",
      kScoreRowsSpv,
      sizeof(kScoreRowsSpv) / sizeof(std::uint32_t),
      sizeof(ScoreRowsPush),
      false);
}

rwkv::vk::PipelineHandle sample_rows_pipe() {
  const auto& caps = rwkv::vk::caps();
  if (caps.shader_f16 && wide_sampling(caps) && caps.shared_memory_bytes >= 40 * 1024)
    return rwkv::vk::get_pipeline("sampling_sample_rows_sg", kSampleRowsSg,
                                  std::size(kSampleRowsSg), sizeof(SampleRowsPush));
  if (caps.shader_f16)
    return rwkv::vk::get_pipeline("sampling_sample_rows_half", kSampleRowsHalf,
                                  std::size(kSampleRowsHalf), sizeof(SampleRowsPush));
  return rwkv::vk::get_pipeline(
      "sampling_sample_rows",
      kSampleRowsSpv,
      sizeof(kSampleRowsSpv) / sizeof(std::uint32_t),
      sizeof(SampleRowsPush),
      false);
}

cudaError_t launch(const float* logits, rwkv_sampling::TokenHistory* penalties,
                   int* outputs, void* states, float* probs, int batch, int steps,
                   int vocab, rwkv_sampling::RowSamplingOptions defaults,
                   const rwkv_sampling::RowSamplingOptions* rows,
                   cudaStream_t stream) {
  if (batch <= 0 || steps <= 0 || vocab <= 0 || vocab > 1048576) {
    throw std::invalid_argument("invalid sampler shape");
  }
  SampleRowsPush pc{};
  pc.logits = rwkv::vk::bda(logits);
  pc.history = rwkv::vk::bda(penalties);
  pc.outputs = rwkv::vk::bda(outputs);
  pc.states = rwkv::vk::bda(states);
  pc.scratch = rwkv::vk::bda(probs);
  pc.rows = rwkv::vk::bda(rows);
  pc.steps = steps;
  pc.vocab = vocab;
  pc.def_presence = defaults.presence;
  pc.def_frequency = defaults.frequency;
  pc.def_decay = defaults.decay;
  pc.def_temperature = defaults.temperature;
  pc.def_top_k = defaults.top_k;
  pc.def_top_p = defaults.top_p;
  pc.def_force_reasoning_mask = defaults.force_reasoning_mask;
  pc.def_slot_index = defaults.slot_index;
  pc.def_skip_penalties = defaults.skip_penalties;
  pc.pad0 = 0;

  rwkv::vk::dispatch(stream, sample_rows_pipe(), &pc, sizeof(pc),
                     static_cast<std::uint32_t>(batch));
  return cudaGetLastError();
}

}  // namespace

namespace rwkv_sampling {

std::size_t rand_state_bytes(int batch_size) {
  return batch_size > 0 ? kRandStateBytesPerSlot * static_cast<std::size_t>(batch_size) : 0;
}

cudaError_t setup_rand_raw(void* states, std::uint64_t seed, int batch_size, cudaStream_t stream) {
  if (batch_size <= 0) return cudaSuccess;
  SetupRandPush pc{};
  pc.states = rwkv::vk::bda(states);
  pc.seed = seed;
  pc.batch_size = batch_size;
  pc.pad = 0;

  const std::uint32_t gx = static_cast<std::uint32_t>((batch_size + 63) / 64);
  rwkv::vk::dispatch(stream, setup_rand_pipe(), &pc, sizeof(pc), gx);
  return cudaGetLastError();
}

cudaError_t score_rows_raw(const float* logits, int* tokens, float* result,
    int rows, int vocab, const RowSamplingOptions* opts, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (vocab <= 0 || vocab > 1048576) {
    throw std::invalid_argument("invalid sampler shape");
  }
  ScoreRowsPush pc{};
  pc.logits = rwkv::vk::bda(logits);
  pc.tokens = rwkv::vk::bda(tokens);
  pc.result = rwkv::vk::bda(result);
  pc.opts = rwkv::vk::bda(opts);
  pc.vocab = vocab;
  pc.pad = 0;

  rwkv::vk::dispatch(stream, score_rows_pipe(), &pc, sizeof(pc),
                     static_cast<std::uint32_t>(rows));
  return cudaGetLastError();
}

cudaError_t sample_rows_raw(const float* logits, TokenHistory* penalties, int* outputs,
    void* states, float* probs, int batch_size, int vocab_size,
    const RowSamplingOptions* options, cudaStream_t stream) {
  return launch(logits, penalties, outputs, states, probs, batch_size, 1, vocab_size,
                {}, options, stream);
}

cudaError_t batch_sampling_repetition_temperature_topk_topp_raw(
    const float* logits, TokenHistory* penalties, int* outputs, void* states,
    float* probs, int batch_size, int time_steps, int vocab_size,
    double presence_penalty, double frequency_penalty, double penalty_decay,
    double temperature, int top_k, double top_p, cudaStream_t stream) {
  const auto opts = sampling_options(
      vocab_size, temperature, top_k, top_p,
      presence_penalty, frequency_penalty, penalty_decay);
  return launch(logits, penalties, outputs, states, probs, batch_size, time_steps,
                vocab_size, opts, nullptr, stream);
}

cudaError_t batch_sampling_temperature_topk_topp_raw(
    const float* logits, int* outputs, void* states, float* probs,
    int batch_size, int time_steps, int vocab_size,
    double temperature, int top_k, double top_p, cudaStream_t stream) {
  const auto opts = sampling_options(vocab_size, temperature, top_k, top_p);
  return launch(logits, nullptr, outputs, states, probs, batch_size, time_steps,
                vocab_size, opts, nullptr, stream);
}

}  // namespace rwkv_sampling
