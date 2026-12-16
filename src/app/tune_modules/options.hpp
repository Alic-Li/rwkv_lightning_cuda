#pragma once

#include <string>
#include <cstdint>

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
  std::uint64_t save_every = 0;
  std::uint64_t seed = 1234;
  float rkl_clip = 2.0f;
  float max_grad_norm = 1.0f;
};

Options parse(int argc, char **argv);
void train(const Options &options);

} // namespace rwkv_tune
