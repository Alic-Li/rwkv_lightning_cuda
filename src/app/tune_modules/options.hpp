#pragma once

#include "rwkv/bf16_training/anchor_opd.hpp"
#include <algorithm>
#include <cmath>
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
  bool config_only = false;
  bool alpha_set = false;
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
  std::string lr_schedule = "exp";
  std::uint64_t target_tokens = 0;
  std::uint64_t save_every = 0;
  std::uint64_t seed = 1234;
  float rkl_clip = 2.0f;
  rwkv_bf16_training::AnchorOpdConfig opd;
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
#ifdef RWKV_NORA_TUNE
void validate_tune_options(Options &options, const char *program);
#endif
void train(const Options &options);
// Exposed for unit testing: computes scheduled learning rate for `next_step`
// under exp (legacy), cosine, or WSD (warmup -> stable -> cosine decay), using
// exact token progress when `options.target_tokens > 0`.
inline float compute_scheduled_lr(const Options &o, std::uint64_t next_step,
                                  std::uint64_t planned_steps,
                                  std::uint64_t done_tokens = 0,
                                  std::uint64_t decay_start_tokens = 0) {
  if (o.warmup_steps && next_step <= o.warmup_steps)
    return o.lr * static_cast<float>(next_step) /
           static_cast<float>(o.warmup_steps);
  if (o.lr_schedule == "wsd" && o.stable_steps &&
      next_step <= o.warmup_steps + o.stable_steps)
    return o.lr;

  float progress = 0.0f;
  if (o.target_tokens > 0 && o.lr_schedule != "exp") {
    const std::uint64_t base_tok =
        decay_start_tokens < o.target_tokens ? decay_start_tokens : 0;
    const std::uint64_t span =
        o.target_tokens > base_tok ? (o.target_tokens - base_tok) : 1;
    const std::uint64_t pos =
        done_tokens > base_tok ? (done_tokens - base_tok) : 0;
    progress = std::min(1.0f, static_cast<float>(pos) /
                                  static_cast<float>(span));
  } else {
    const std::uint64_t decay_start_step =
        o.warmup_steps + (o.lr_schedule == "wsd" ? o.stable_steps : 0);
    const std::uint64_t after_start =
        planned_steps > decay_start_step ? (planned_steps - decay_start_step)
                                         : 1;
    const std::uint64_t position =
        next_step > decay_start_step ? (next_step - decay_start_step) : 0;
    progress = std::min(1.0f, static_cast<float>(position) /
                                  static_cast<float>(after_start));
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
