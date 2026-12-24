#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rwkv_tune {

inline constexpr const char *program_name =
#ifdef RWKV_NORA_TUNE
    "rwkv_nora_tune"
#elif defined(RWKV_MISS_TUNE)
    "rwkv_miss_tune"
#else
    "rwkv_state_tune"
#endif
#ifdef RWKV_NCCL_DP
    "_dp"
#endif
    ;

struct Options {
#ifdef RWKV_NCCL_DP
  std::string devices = "0";
  std::string dp_partition = "packed_cost_v1";
  bool dp_profile = false;
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  std::string state, resume, targets = "all";
  int rank = 16;
  float alpha = -1;
#endif
  std::string model;
  std::string data;
  std::string output;
  std::string vocab = RWKV_STATE_TUNE_DEFAULT_VOCAB;
  std::string optimizer = "adam";
  std::string gemm_mode = "bf16";
  bool chunk_load = false;
  std::string native_gates;
  float lr_b_mult = 1.0f, lr_gate_mult = 1.0f;
  bool nora_fast_bf16 = false;
#ifdef RWKV_NORA_TUNE
  std::string lora_init = "paper";
  float lr_a_mult = 1.0f;
  bool lr_a_mult_set = false;
  float adam_eps = 1.0e-8f;
  bool adam_eps_set = false;
#endif
  int ctx = 128;
  int chunk = 64;
  int epochs = 1;
  int batch_size = 1;
  int micro_bsz = 1;
  std::uint64_t max_steps = 0;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  float lr = 1.0e-3f;
  float lr_final = 1.0e-4f;
#else
  float lr = 1.0f;
  float lr_final = 0.01f;
#endif
  std::uint64_t warmup_steps = 10;
  std::uint64_t stable_steps = 0;
  std::uint64_t lr_steps = 0;
  std::string lr_schedule = "exp";
  std::uint64_t target_tokens = 0;
  float weight_decay = 0.0f;
  std::uint64_t save_every = 0;
  std::uint64_t seed = 1234;
  bool shuffle = false;
  float rkl_clip = 2.0f;
  float max_grad_norm = 1.0f;
  float grad_spike_factor = 0.0f;
  float grad_spike_abs_max = 0.0f;
  std::string grad_spike_mode = "skip";
  std::uint64_t grad_spike_max_consecutive = 8;
  std::string eval_data;
  std::uint64_t eval_every = 0;
  bool eval_at_start = false;
};

Options parse(int argc, char **argv);
void train(const Options &options);

// Exposed for unit testing: returns the active Spike Guard threshold (> 0 when
// active). Keeps `spike_abs_max` active during warmup and the first `min_hist`
// steps even when `spike_factor > 0`.
inline double compute_spike_threshold(float spike_factor, float spike_abs_max,
                                      std::size_t hist_size,
                                      std::size_t min_hist,
                                      double rolling_med) {
  if (spike_factor > 0.0f && hist_size >= min_hist) {
    return std::max(static_cast<double>(spike_abs_max),
                    static_cast<double>(spike_factor) * rolling_med);
  }
  if (spike_abs_max > 0.0f)
    return static_cast<double>(spike_abs_max);
  return 0.0;
}

// Exposed for unit testing: computes scheduled learning rate for `next_step`
// under exp (legacy), cosine, wsd (warmup -> stable -> cosine decay), or
// wsd_1sqrt (warmup -> stable -> 1-sqrt decay), using exact token progress
// when `options.target_tokens > 0`.
inline float compute_scheduled_lr(const Options &o, std::uint64_t next_step,
                                  std::uint64_t planned_steps,
                                  std::uint64_t done_tokens = 0,
                                  std::uint64_t decay_start_tokens = 0) {
  const bool is_wsd = (o.lr_schedule == "wsd" || o.lr_schedule == "wsd_1sqrt");
  if (o.warmup_steps && next_step <= o.warmup_steps)
    return o.lr * static_cast<float>(next_step) /
           static_cast<float>(o.warmup_steps);
  if (is_wsd && o.stable_steps && next_step <= o.warmup_steps + o.stable_steps)
    return o.lr;

  float progress = 0.0f;
  if (o.target_tokens > 0 && o.lr_schedule != "exp") {
    if (decay_start_tokens >= o.target_tokens) {
      progress = 1.0f;
    } else {
      const std::uint64_t span = o.target_tokens - decay_start_tokens;
      const std::uint64_t pos =
          done_tokens > decay_start_tokens ? (done_tokens - decay_start_tokens)
                                           : 0;
      progress = std::min(1.0f, static_cast<float>(pos) /
                                    static_cast<float>(span));
    }
  } else {
    const std::uint64_t schedule_steps = o.lr_steps ? o.lr_steps : planned_steps;
    const std::uint64_t decay_start_step =
        o.warmup_steps + (is_wsd ? o.stable_steps : 0);
    const std::uint64_t after_start =
        schedule_steps > decay_start_step ? (schedule_steps - decay_start_step)
                                          : 1;
    const std::uint64_t position =
        next_step > decay_start_step ? (next_step - decay_start_step) : 0;
    progress = std::min(1.0f, static_cast<float>(position) /
                                  static_cast<float>(after_start));
  }

  if (o.lr_schedule == "wsd_1sqrt") {
    return o.lr_final + (o.lr - o.lr_final) * (1.0f - std::sqrt(progress));
  }
  if (o.lr_schedule == "cosine" || o.lr_schedule == "wsd") {
    constexpr float kPi = 3.14159265358979323846f;
    return o.lr_final +
           0.5f * (o.lr - o.lr_final) * (1.0f + std::cos(kPi * progress));
  }
  return std::exp(std::log(o.lr) +
                  (std::log(o.lr_final) - std::log(o.lr)) * progress);
}

} // namespace rwkv_tune
