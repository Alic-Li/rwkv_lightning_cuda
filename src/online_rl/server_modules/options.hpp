#pragma once
#include "common.hpp"

namespace rwkv_online_rl::detail {
struct Options {
  std::string model, adapter, state, resume, host = "127.0.0.1",
                                             output = "online-rl-output";
  std::string role = "colocated"; // colocated | actor | learner
  std::string decode_model;
  std::string weights_shm; // optional /dev/shm path for fast delta sync
#ifdef RWKV_NCCL_DP
  std::string devices;
#endif
  std::string vocab = RWKV_STATE_TUNE_DEFAULT_VOCAB, targets = "all";
  std::string gemm_mode = "bf16";
  std::string lora_init = "ortho";
  std::vector<std::string> stop = {"</tool_call>", "</answer>", "\n\nUser:"};
  int port = 8848, chunk = 64, ctx = 4096, batch = 32, versions = 2, rank = 16,
      max_tokens = 1024, micro_bsz = 1, max_policy_lag = 0;
  rwkv7_server::PrefixCacheCapacity cache_capacity;
  float alpha = 16;
  float lr_a_mult = 2.0f;
  float adam_eps = 1.0e-10f;
  float max_grad_norm = 1.0f;
  bool rank_set = false, alpha_set = false, targets_set = false,
       lora_init_set = false, lr_a_mult_set = false, adam_eps_set = false,
       continuous_batching = false, aligned_prefixes = false,
       cache_nora_b = false;
  float ppo_clip_low = 0.0f, ppo_clip_high = 0.0f, ppo_dual_clip = 3.0f,
        tis_cap = 0.0f;
  float kl_beta = 0.0f, kl_exp_cap = 10.0f;
  AnchorOpdConfig opd;
  AdvantageEquilibriumConfig adv_eq;
};
Options parse(int argc, char **argv, bool miss, bool nora);

} // namespace rwkv_online_rl::detail
