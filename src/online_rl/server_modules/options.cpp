#include "options.hpp"

namespace rwkv_online_rl::detail {
Options parse(int argc, char **argv, bool miss, bool nora) {
  Options o;
  if (!miss)
    o.port = 8849;
  if (nora)
    o.port = 8850;
  if (const char *env = std::getenv("RWKV_MAX_GRAD_NORM"); env && *env) {
    size_t used = 0;
    float n = std::stof(env, &used);
    if (used != std::string(env).size() || !std::isfinite(n) || n < 0.0f)
      throw std::invalid_argument("invalid RWKV_MAX_GRAD_NORM");
    o.max_grad_norm = n;
  }
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " --model MODEL.pth [--adapter ADAPTER.pth] [--state STATE.pth]\n"
#ifdef RWKV_NCCL_DP
             "  [--devices 0,1,... (per-rank HTTP port = port + rank)]\n"
#endif
             "  --host 127.0.0.1 --port "
          << o.port
          << " --chunk 64 --ctx 4096 --max-batch 32\n"
             "  --micro-bsz 1 (train samples packed per pass without padding;\n"
             "    learner activation memory scales with micro-bsz * chunk)\n"
             "  --prefix-cache-capacity vram:0G,ram:2G --keep-versions 2 "
             "--output online-rl-output\n"
             "  learning_rate is required in every POST /v1/train request\n"
             "  --gemm-mode bf16|auto|strict (default: bf16 pinned Tensor "
             "Cores; auto = dynamic)\n"
             "  --role colocated|actor|learner (default: colocated; "
             "actor/learner splits GPUs)\n"
             "  --max-policy-lag INT (allow stale rollouts up to N steps "
             "behind learner, default 0)\n"
             "  --decode-model PATH (CUDA/HIP NoRA actor only, BF16 prefill + "
             "FP16/W8 continuation)\n"
             "  --weights-shm PATH (optional /dev/shm binary file for "
             "millisecond delta weight sync)\n"
             "  --cache-aligned-prefixes (split roles, VRAM-only chunk "
             "checkpoints)\n"
             "  --cache-nora-b (pre-expand BF16 B for dedicated actors and "
             "references)\n"
             "  --continuous-batching (merge concurrent /v1/completions "
             "dynamically; auto-on in actor)\n"
             "  --ppo-clip-low FLOAT --ppo-clip-high FLOAT --ppo-dual-clip FLOAT "
             "(default 3.0; 0 disables)\n"
             "  --tis-cap FLOAT (off-policy IS/PPO/GRPO)\n"
             "  --kl-beta FLOAT --kl-exp-cap FLOAT (exact Schulman k3 KL "
             "penalty when ref_logprobs given)\n"
             "  --opd-lambda FLOAT (default 0; e.g. 0.35 enables native "
             "RWKV-AnchorOPD modulation)\n"
             "  --opd-z-clip FLOAT --opd-min-std FLOAT --opd-min-factor FLOAT "
             "--opd-max-factor FLOAT\n"
             "  --opd-pmi-clip FLOAT --opd-min-class-tokens INT "
             "[--opd-no-class-wise]\n"
             "  --adv-length-norm none|seq|sqrt (default: none; episode "
             "length-balanced advantage norm)\n"
             "  --adv-length-min-scale FLOAT --adv-length-max-scale FLOAT "
             "(default: 0.1..1.5)\n"
             "  --adv-neg-scale FLOAT (default: 1.0; scale negative advantages, "
             "0.0=Online RFT)\n"
             "  --adv-max-neg-pos-ratio FLOAT (default: 0.0=off; cap global "
             "neg_mass <= ratio * pos_mass)\n"
             "  --adv-neg-damp-floor FLOAT (default: 0.35; safety floor on "
             "negative damping factor)\n"
             "  [--adv-no-l1-cap] (disable scale-preserving L1 advantage mass "
             "cap)\n"
             "  --max-grad-norm FLOAT (global FP32 L2 gradient clip, default "
             "1.0; 0 disables; or RWKV_MAX_GRAD_NORM)\n"
             "  --max-tokens 1024 (generation safety cap, not a target "
             "length)\n"
             "  --stop JSON (default: "
             "[\"</tool_call>\",\"</answer>\",\"\\n\\nUser:\"])\n"
             "  --vocab PATH --rank 16 --alpha 16 --targets all (inferred from "
             "cold adapter)\n"
             "  --version, -v prints the version and exits\n";
      if (nora)
        std::cout << "  NoRA-init: zero B; trains A and B. alpha must equal rank.\n"
                  << "  --lora-init ortho|scaled|paper (default: ortho; inferred on --resume)\n"
                  << "  --lr-a-mult FLOAT (default: 2.0 for ortho/scaled, 1.0 for paper; 0 freezes A)\n"
                  << "  --adam-eps FLOAT (default: 1e-10 for ortho/scaled, 1e-8 for paper)\n";
      std::exit(0);
    }
    if (rwkv::is_version_flag(key))
      std::exit(rwkv::print_version(
#ifdef RWKV_NCCL_DP
          nora   ? "rwkv_nora_tune_server_dp"
          : miss ? "rwkv_miss_tune_server_dp"
                 : "rwkv_state_tune_server_dp"
#else
          nora   ? "rwkv_nora_tune_server"
          : miss ? "rwkv_miss_tune_server"
                 : "rwkv_state_tune_server"
#endif
          ));
    if (key == "--lr")
      throw std::invalid_argument("--lr was removed; send learning_rate in "
                                  "every POST /v1/train request");
    if (key == "--cache-nora-b") {
      o.cache_nora_b = true;
      continue;
    }
    if (key == "--cache-aligned-prefixes") {
      o.aligned_prefixes = true;
      continue;
    }
    if (key == "--continuous-batching") {
      o.continuous_batching = true;
      continue;
    }
    if (key == "--opd-no-class-wise") {
      o.opd.class_wise = false;
      continue;
    }
    if (key == "--adv-no-l1-cap") {
      o.adv_eq.preserve_l1_cap = false;
      continue;
    }
    if (++i >= argc)
      throw std::invalid_argument("missing value for " + key);
    std::string v = argv[i];
    auto integer = [&] {
      size_t used = 0;
      int n = std::stoi(v, &used);
      if (used != v.size())
        throw std::invalid_argument(key);
      return n;
    };
    auto floating = [&] {
      size_t used = 0;
      float n = std::stof(v, &used);
      if (used != v.size() || !std::isfinite(n))
        throw std::invalid_argument(key);
      return n;
    };
    if (key == "--model")
      o.model = v;
    else if (key == "--adapter")
      o.adapter = v;
    else if (key == "--state")
      o.state = v;
    else if (key == "--resume")
      o.resume = v;
    else if (key == "--vocab")
      o.vocab = v;
#ifdef RWKV_NCCL_DP
    else if (key == "--devices")
      o.devices = v;
#endif
    else if (key == "--host")
      o.host = v;
    else if (key == "--output")
      o.output = v;
    else if (key == "--gemm-mode")
      o.gemm_mode = v;
    else if (key == "--role")
      o.role = v;
    else if (key == "--decode-model")
      o.decode_model = v;
    else if (key == "--weights-shm")
      o.weights_shm = v;
    else if (key == "--max-policy-lag")
      o.max_policy_lag = integer();
    else if (key == "--ppo-clip-low")
      o.ppo_clip_low = floating();
    else if (key == "--ppo-clip-high")
      o.ppo_clip_high = floating();
    else if (key == "--ppo-dual-clip")
      o.ppo_dual_clip = floating();
    else if (key == "--tis-cap")
      o.tis_cap = floating();
    else if (key == "--kl-beta")
      o.kl_beta = floating();
    else if (key == "--kl-exp-cap")
      o.kl_exp_cap = floating();
    else if (key == "--opd-lambda")
      o.opd.lambda = floating();
    else if (key == "--opd-z-clip")
      o.opd.z_clip = floating();
    else if (key == "--opd-min-std")
      o.opd.min_std = floating();
    else if (key == "--opd-min-factor")
      o.opd.min_factor = floating();
    else if (key == "--opd-max-factor")
      o.opd.max_factor = floating();
    else if (key == "--opd-pmi-clip")
      o.opd.pmi_clip = floating();
    else if (key == "--opd-min-class-tokens")
      o.opd.min_class_tokens = integer();
    else if (key == "--adv-length-norm")
      o.adv_eq.length_norm = v;
    else if (key == "--adv-length-min-scale")
      o.adv_eq.length_min_scale = floating();
    else if (key == "--adv-length-max-scale")
      o.adv_eq.length_max_scale = floating();
    else if (key == "--adv-neg-scale")
      o.adv_eq.neg_scale = floating();
    else if (key == "--adv-max-neg-pos-ratio")
      o.adv_eq.max_neg_pos_ratio = floating();
    else if (key == "--adv-neg-damp-floor")
      o.adv_eq.neg_damp_floor = floating();
    else if (key == "--max-grad-norm")
      o.max_grad_norm = floating();
    else if (key == "--max-tokens")
      o.max_tokens = integer();
    else if (key == "--stop") {
      Json::Value stops;
      std::istringstream input(v);
      if (!(input >> stops))
        throw std::invalid_argument("--stop requires JSON strings");
      o.stop = text_stops(stops);
    } else if (key == "--port")
      o.port = integer();
    else if (key == "--chunk")
      o.chunk = integer();
    else if (key == "--ctx")
      o.ctx = integer();
    else if (key == "--max-batch")
      o.batch = integer();
    else if (key == "--micro-bsz")
      o.micro_bsz = integer();
    else if (key == "--prefix-cache-capacity")
      o.cache_capacity = rwkv7_server::parse_prefix_cache_capacity(v);
    else if (key == "--keep-versions")
      o.versions = integer();
    else if (key == "--rank") {
      o.rank = integer();
      o.rank_set = true;
    } else if (key == "--alpha") {
      o.alpha = floating();
      o.alpha_set = true;
    } else if (key == "--targets") {
      o.targets = v;
      o.targets_set = true;
    } else if (key == "--lora-init") {
      if (!nora)
        throw std::invalid_argument("--lora-init is only valid in NoRA mode");
      o.lora_init = v;
      o.lora_init_set = true;
    } else if (key == "--lr-a-mult") {
      if (!nora)
        throw std::invalid_argument("--lr-a-mult is only valid in NoRA mode");
      o.lr_a_mult = floating();
      o.lr_a_mult_set = true;
    } else if (key == "--adam-eps") {
      if (!nora)
        throw std::invalid_argument("--adam-eps is only valid in NoRA mode");
      o.adam_eps = floating();
      o.adam_eps_set = true;
    } else
      throw std::invalid_argument("unknown option: " + key);
  }
  if (const char *env = std::getenv("RWKV_RL_CONTINUOUS_BATCH"); env && *env) {
    const std::string val(env);
    if (val == "1" || val == "true" || val == "on")
      o.continuous_batching = true;
  }
  if (o.role == "actor")
    o.continuous_batching = true;
  if (o.max_policy_lag > 0 && o.versions < o.max_policy_lag + 2)
    o.versions = std::min(32, o.max_policy_lag + 2);
  if (o.model.empty() || o.port < 1 || o.port > 65535 || o.chunk < 1 ||
      o.ctx < 2 || o.chunk > o.ctx || o.chunk > 65535 || o.ctx > 1048576 ||
      o.batch < 1 || o.batch > 1024 || o.micro_bsz < 1 ||
      int64_t(o.chunk) * o.micro_bsz > 65535 || o.versions < 1 ||
      o.versions > 32 || o.rank < 1 || o.rank > 1024 ||
      (o.gemm_mode != "bf16" && o.gemm_mode != "auto" &&
       o.gemm_mode != "strict") ||
      (o.role != "colocated" && o.role != "actor" && o.role != "learner") ||
      o.max_policy_lag < 0 || o.max_policy_lag > 30 || o.ppo_clip_low < 0.0f ||
      o.ppo_clip_low >= 1.0f || o.ppo_clip_high < 0.0f ||
      (o.ppo_dual_clip != 0.0f && o.ppo_dual_clip <= 1.0f) ||
      o.tis_cap < 0.0f ||
      o.kl_beta < 0.0f || o.kl_exp_cap < 1.0f || o.max_tokens < 1 ||
      o.max_tokens > 1048576 || o.max_grad_norm < 0.0f)
    throw std::invalid_argument(
        "invalid "
        "model/port/chunk/ctx/batch/micro-bsz/versions/rank/gemm-mode/role/lag/"
        "max-tokens/max-grad-norm");
  o.opd.validate();
  o.adv_eq.validate();
  if (o.aligned_prefixes &&
      (o.role == "colocated" || !o.cache_capacity.vram || o.cache_capacity.ram))
    throw std::invalid_argument(
        "aligned prefixes need a dedicated role and VRAM-only cache");
  if (!o.decode_model.empty()) {
    if (!miss || !nora || o.role != "actor" || !o.aligned_prefixes)
      throw std::invalid_argument(
          "--decode-model requires an aligned NoRA actor");
  }
  if (!o.alpha_set)
    o.alpha = float(o.rank);
  if (nora) {
    if (o.lora_init != "ortho" && o.lora_init != "scaled" &&
        o.lora_init != "paper")
      throw std::invalid_argument(
          "lora-init must be ortho, scaled, or paper");
    if (!o.lr_a_mult_set)
      o.lr_a_mult = (o.lora_init == "paper") ? 1.0f : 2.0f;
    if (!o.adam_eps_set)
      o.adam_eps = (o.lora_init == "paper") ? 1.0e-8f : 1.0e-10f;
    if (o.lr_a_mult < 0.0f)
      throw std::invalid_argument("lr-a-mult must be non-negative");
    if (o.adam_eps <= 0.0f)
      throw std::invalid_argument("adam-eps must be positive");
  }
  if (nora && o.alpha_set &&
      (o.rank_set || (o.adapter.empty() && o.resume.empty())) &&
      o.alpha != o.rank)
    throw std::invalid_argument("NoRA requires alpha/rank = 1");
  return o;
}
} // namespace rwkv_online_rl::detail
