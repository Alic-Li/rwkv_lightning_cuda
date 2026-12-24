#include "options.hpp"
#include "rwkv/version.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <algorithm>

namespace rwkv_tune {

namespace {
[[noreturn]] void usage(const char *program, const std::string &error = {}) {
  if (!error.empty())
    std::cerr << "error: " << error << "\n\n";
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
#ifdef RWKV_NORA_TUNE
  std::cerr << "NoRA-init: --rank 16 --alpha RANK --targets "
               "all|comma-separated-weight-names\n"
            << "  --native-gates wagv --lr-gate-mult N --lr-a-mult N --lr-b-mult N (0 freezes factor)\n"
            << "  Random column-normalized A, zero B; Adam trains A and B. "
               "alpha must equal rank.\n"
            << "  --state initial.pth --resume checkpoint-directory\n"
            << "  default lr=0.001 lr-final=0.0001\n";
#else
  std::cerr << "MiSS: --rank 16 --alpha RANK --targets "
               "all|comma-separated-weight-names\n"
            << "      --state initial.pth --resume checkpoint-directory\n"
            << "      default lr=0.001 lr-final=0.0001; Adam updates only D\n";
#endif
#endif
  std::cerr
      << "Usage: " << program << " --model MODEL.pth --data TRAIN.jsonl "
      << "--output DIR [options]\n"
#ifdef RWKV_NCCL_DP
      << "  --devices 0,1,...     GPU indices (default 0); batch-size is "
         "global,\n"
         "                        micro-bsz is per GPU; one process per "
         "device\n"
      << "  --dp-profile         write per-rank JSONL metrics to "
         "<output>/rank_metrics/rank_<r>.jsonl\n"
         "                        (or $RWKV_RANK_METRICS_DIR/rank_<r>.jsonl, "
         "which also enables\n"
         "                        per-rank logging without --dp-profile; use a "
         "per-run directory)\n"
#endif
      << "  --wkv_tape            accepted for compatibility; tape replay is "
         "always enabled\n"
      << "  --chunk-load          accepted for compatibility; BF16 loading "
         "always streams\n"
      << "  --vocab PATH          RWKV vocab file\n"
      << "  --ctx N               maximum tokens per JSONL sample (default "
         "128)\n"
      << "  --chunk N             recompute chunk length (default "
         "64)\n"
      << "  --epochs N            dataset passes (default 1)\n"
      << "  --batch-size N        samples per update (default 1)\n"
      << "  --micro-bsz N         samples run together, packed without padding "
         "(default 1;\n"
      << "                        activation memory scales with N * chunk)\n"
#ifdef RWKV_NCCL_DP
      << "  --dp-partition MODE   packed_cost_v1 (default), "
         "balanced_tokens_v1, or balanced_count_v1\n"
#endif
      << "  --max-steps N         stop after N optimizer updates\n"
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      << "  --optimizer adam      adapter optimizer\n"
      << "  --lr FLOAT            initial learning rate (default 0.001)\n"
      << "  --lr-final FLOAT      final learning rate (default 0.0001)\n"
#else
      << "  --optimizer adam|muon optimizer (default adam)\n"
      << "  --lr FLOAT            initial learning rate (default 1.0)\n"
      << "  --lr-final FLOAT      final learning rate (default 0.01)\n"
#endif
#ifdef RWKV_NORA_TUNE
      << "  --nora-fast-bf16      opt-in single-BF16 NoRA latent path (2x "
         "faster\n"
         "                        NoRA GEMMs & lower VRAM; or "
         "RWKV_NORA_FAST_BF16=1)\n"
      << "  --lora-init MODE      paper (default: legacy unit-column ||A[:,k]||_2=1),\n"
         "                        ortho (exact row-orthonormal AA^T=I_r), or\n"
         "                        scaled (||A[:,k]||_2=sqrt(r/d_in))\n"
      << "  --lr-a-mult FLOAT     learning-rate multiplier for A vs B (0 freezes A;\n"
         "                        default 1.0 for paper, 2.0 for ortho/scaled)\n"
      << "  --adam-eps FLOAT      Adam epsilon (default 1e-8 for paper,\n"
         "                        1e-10 for ortho/scaled)\n"
#endif
      << "  --gemm-mode MODE      bf16 (default): one pinned GEMM kernel per "
         "shape,\n"
         "                        so rows (and --micro-bsz packing) never "
         "change\n"
         "                        results; strict: same with pedantic FP32;\n"
         "                        auto: cuBLAS picks per call (previous "
         "default)\n"
      << "  --warmup-steps N      linear warmup updates (default 10)\n"
      << "  --stable-steps N      constant peak-LR plateau steps for WSD (default 0)\n"
      << "  --lr-schedule MODE    exp (default), cosine, or wsd (warmup->stable->cosine)\n"
      << "  --target-tokens N     stop once cumulative supervised tokens reach N (0=off)\n"
      << "  --save-every N        periodic checkpoint interval (default 0)\n"
      << "  --seed N              deterministic run seed (default 1234)\n"
      << "  --rkl-clip FLOAT      Reverse-KL advantage clip bound in "
         "nats/token "
         "(default 2.0)\n"
      << "  --opd-lambda FLOAT    native RWKV-AnchorOPD modulation strength "
         "(default 0 = off; e.g. 0.35)\n"
      << "  --opd-z-clip FLOAT    within-episode z-score clip (default 2.0)\n"
      << "  --opd-min-std FLOAT   minimum PMI std floor (default 0.15)\n"
      << "  --opd-min-factor FLOAT sign-preserving lower factor (default 0.15)\n"
      << "  --opd-max-factor FLOAT sign-preserving upper factor (default 1.85)\n"
      << "  --opd-pmi-clip FLOAT  raw PMI clamp (default 6.0)\n"
      << "  --opd-min-class-tokens N minimum tokens per class for class-wise norm (default 16)\n"
      << "  --opd-no-class-wise   use episode-wide PMI normalization instead of class-wise\n"
      << "  --max-grad-norm FLOAT global FP32 L2 gradient clip norm (default "
         "1.0;\n"
         "                        0 disables; or RWKV_MAX_GRAD_NORM)\n"
      << "  --grad-spike-factor F skip/damp step when gnorm > max(abs-max, F * rolling_median)\n"
         "                        (default 0=off; also enables graceful non-finite skip)\n"
      << "  --grad-spike-abs-max M absolute grad_norm floor for Spike Guard (default 0)\n"
      << "  --grad-spike-mode MODE skip (default) or damp (0.25x post-clip damping)\n"
      << "  --grad-spike-max-consecutive K max consecutive spike skips before damping (default 8)\n"
      << "  --eval-data PATH      held-out JSONL file or directory of <bucket>.jsonl probes\n"
      << "  --eval-every N        evaluate decoupled held-out NLL buckets every N steps (default 0)\n"
      << "  --eval-at-start       also run step-0 baseline eval before step 1\n"
      << "  --version, -v         print the version and exit\n"
      << "JSONL rows: {\"text\": ...} trains every token; "
         "{\"segments\": [{\"text\": ..., \"train\": bool, ...}, ...]}\n"
      << "supports optional signed \"weight\"/\"advantage\" (negative = "
         "soft-damped Unlikelihood)\n"
      << "and optional \"teacher_logp\" (<= 0, online byte-span Reverse-KL)\n";
  std::exit(error.empty() ? 0 : 2);
}

std::string value(int &i, int argc, char **argv) {
  if (++i >= argc)
    usage(argv[0], std::string("missing value for ") + argv[i - 1]);
  return argv[i];
}

template <typename T> T integer(const std::string &text, const char *name) {
  if (text.empty() || text.front() == '-')
    usage("rwkv_state_tune", std::string("invalid ") + name);
  std::size_t used = 0;
  unsigned long long parsed = 0;
  try {
    parsed = std::stoull(text, &used);
  } catch (...) {
    usage("rwkv_state_tune", std::string("invalid ") + name);
  }
  if (used != text.size() ||
      parsed > static_cast<unsigned long long>(std::numeric_limits<T>::max()))
    usage("rwkv_state_tune", std::string("invalid ") + name);
  return static_cast<T>(parsed);
}

float real(const std::string &text, const char *name) {
  std::size_t used = 0;
  float parsed = 0;
  try {
    parsed = std::stof(text, &used);
  } catch (...) {
    usage("rwkv_state_tune", std::string("invalid ") + name);
  }
  if (used != text.size() || !std::isfinite(parsed))
    usage("rwkv_state_tune", std::string("invalid ") + name);
  return parsed;
}
} // namespace

Options parse(int argc, char **argv) {
  Options out;
  if (const char *env = std::getenv("RWKV_MAX_GRAD_NORM"); env && *env)
    out.max_grad_norm = real(env, "RWKV_MAX_GRAD_NORM");
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h")
      usage(argv[0]);
    else if (rwkv::is_version_flag(arg))
      std::exit(rwkv::print_version(program_name));
    else if (arg == "--wkv_tape")
      continue; // Compatibility flag: shared WKV tape is always enabled.
    else if (arg == "--chunk-load")
      out.chunk_load = true;
#ifdef RWKV_NCCL_DP
    else if (arg == "--devices")
      out.devices = value(i, argc, argv);
    else if (arg == "--dp-profile")
      out.dp_profile = true;
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    else if (arg == "--state")
      out.state = value(i, argc, argv);
    else if (arg == "--resume")
      out.resume = value(i, argc, argv);
    else if (arg == "--targets")
      out.targets = value(i, argc, argv);
    else if (arg == "--rank")
      out.rank = integer<int>(value(i, argc, argv), "rank");
    else if (arg == "--alpha")
      out.alpha = real(value(i, argc, argv), "alpha");
#endif
    else if (arg == "--model")
      out.model = value(i, argc, argv);
    else if (arg == "--data")
      out.data = value(i, argc, argv);
    else if (arg == "--output")
      out.output = value(i, argc, argv);
    else if (arg == "--vocab")
      out.vocab = value(i, argc, argv);
    else if (arg == "--ctx")
      out.ctx = integer<int>(value(i, argc, argv), "ctx");
    else if (arg == "--chunk")
      out.chunk = integer<int>(value(i, argc, argv), "chunk");
    else if (arg == "--epochs")
      out.epochs = integer<int>(value(i, argc, argv), "epochs");
    else if (arg == "--batch-size" || arg == "--batch")
      out.batch_size = integer<int>(value(i, argc, argv), "batch-size");
    else if (arg == "--micro-bsz")
      out.micro_bsz = integer<int>(value(i, argc, argv), "micro-bsz");
#ifdef RWKV_NCCL_DP
    else if (arg == "--dp-partition") {
      out.dp_partition = value(i, argc, argv);
      if (out.dp_partition != "packed_cost_v1" &&
          out.dp_partition != "balanced_tokens_v1" &&
          out.dp_partition != "balanced_count_v1")
        usage(argv[0], "invalid --dp-partition");
    }
#endif
    else if (arg == "--max-steps")
      out.max_steps = integer<std::uint64_t>(value(i, argc, argv), "max-steps");
    else if (arg == "--optimizer")
      out.optimizer = value(i, argc, argv);
    else if (arg == "--gemm-mode")
      out.gemm_mode = value(i, argc, argv);
#ifdef RWKV_NORA_TUNE
    else if (arg == "--native-gates")
      out.native_gates = value(i, argc, argv);
    else if (arg == "--lr-b-mult")
      out.lr_b_mult = real(value(i, argc, argv), "lr-b-mult");
    else if (arg == "--lr-gate-mult")
      out.lr_gate_mult = real(value(i, argc, argv), "lr-gate-mult");
    else if (arg == "--nora-fast-bf16")
      out.nora_fast_bf16 = true;
    else if (arg == "--lora-init")
      out.lora_init = value(i, argc, argv);
    else if (arg == "--lr-a-mult") {
      out.lr_a_mult = real(value(i, argc, argv), "lr-a-mult");
      out.lr_a_mult_set = true;
    } else if (arg == "--adam-eps") {
      out.adam_eps = real(value(i, argc, argv), "adam-eps");
      out.adam_eps_set = true;
    }
#endif
    else if (arg == "--lr")
      out.lr = real(value(i, argc, argv), "lr");
    else if (arg == "--lr-final")
      out.lr_final = real(value(i, argc, argv), "lr-final");
    else if (arg == "--warmup-steps")
      out.warmup_steps =
          integer<std::uint64_t>(value(i, argc, argv), "warmup-steps");
    else if (arg == "--stable-steps")
      out.stable_steps =
          integer<std::uint64_t>(value(i, argc, argv), "stable-steps");
    else if (arg == "--lr-schedule")
      out.lr_schedule = value(i, argc, argv);
    else if (arg == "--target-tokens")
      out.target_tokens =
          integer<std::uint64_t>(value(i, argc, argv), "target-tokens");
    else if (arg == "--save-every")
      out.save_every =
          integer<std::uint64_t>(value(i, argc, argv), "save-every");
    else if (arg == "--seed")
      out.seed = integer<std::uint64_t>(value(i, argc, argv), "seed");
    else if (arg == "--rkl-clip")
      out.rkl_clip = real(value(i, argc, argv), "rkl-clip");
    else if (arg == "--opd-lambda")
      out.opd.lambda = real(value(i, argc, argv), "opd-lambda");
    else if (arg == "--opd-z-clip")
      out.opd.z_clip = real(value(i, argc, argv), "opd-z-clip");
    else if (arg == "--opd-min-std")
      out.opd.min_std = real(value(i, argc, argv), "opd-min-std");
    else if (arg == "--opd-min-factor")
      out.opd.min_factor = real(value(i, argc, argv), "opd-min-factor");
    else if (arg == "--opd-max-factor")
      out.opd.max_factor = real(value(i, argc, argv), "opd-max-factor");
    else if (arg == "--opd-pmi-clip")
      out.opd.pmi_clip = real(value(i, argc, argv), "opd-pmi-clip");
    else if (arg == "--opd-min-class-tokens")
      out.opd.min_class_tokens =
          integer<int>(value(i, argc, argv), "opd-min-class-tokens");
    else if (arg == "--opd-no-class-wise")
      out.opd.class_wise = false;
    else if (arg == "--max-grad-norm")
      out.max_grad_norm = real(value(i, argc, argv), "max-grad-norm");
    else if (arg == "--grad-spike-factor")
      out.grad_spike_factor = real(value(i, argc, argv), "grad-spike-factor");
    else if (arg == "--grad-spike-abs-max")
      out.grad_spike_abs_max = real(value(i, argc, argv), "grad-spike-abs-max");
    else if (arg == "--grad-spike-mode")
      out.grad_spike_mode = value(i, argc, argv);
    else if (arg == "--grad-spike-max-consecutive")
      out.grad_spike_max_consecutive = integer<std::uint64_t>(
          value(i, argc, argv), "grad-spike-max-consecutive");
    else if (arg == "--eval-data")
      out.eval_data = value(i, argc, argv);
    else if (arg == "--eval-every")
      out.eval_every =
          integer<std::uint64_t>(value(i, argc, argv), "eval-every");
    else if (arg == "--eval-at-start")
      out.eval_at_start = true;
    else
      usage(argv[0], "unknown option: " + arg);
  }
  if (out.optimizer != "adam" && out.optimizer != "muon")
    usage(argv[0], "optimizer must be adam or muon");
  if (out.gemm_mode != "bf16" && out.gemm_mode != "strict" &&
      out.gemm_mode != "auto")
    usage(argv[0], "gemm-mode must be bf16, strict or auto");
  if (out.lr_schedule != "exp" && out.lr_schedule != "cosine" &&
      out.lr_schedule != "wsd")
    usage(argv[0], "lr-schedule must be exp, cosine or wsd");
  if (out.grad_spike_mode != "skip" && out.grad_spike_mode != "damp")
    usage(argv[0], "grad-spike-mode must be skip or damp");
  if (out.grad_spike_factor < 0.0f || out.grad_spike_abs_max < 0.0f ||
      out.grad_spike_max_consecutive == 0)
    usage(argv[0], "grad-spike-factor/abs-max must be >= 0 and "
                   "grad-spike-max-consecutive >= 1");
  if ((out.eval_every > 0 || out.eval_at_start) && out.eval_data.empty())
    usage(argv[0], "--eval-every/--eval-at-start requires --eval-data");
  if (out.model.empty() || out.data.empty() || out.output.empty())
    usage(argv[0], "--model, --data and --output are required");
  if (out.ctx <= 0 || out.chunk <= 0 || out.epochs <= 0 ||
      out.batch_size <= 0 || out.micro_bsz <= 0 || out.lr <= 0 ||
      out.lr_final <= 0 || out.rkl_clip <= 0 || out.max_grad_norm < 0)
    usage(argv[0], "ctx/chunk/epochs/batch/lr/rkl-clip must be positive and "
                   "max-grad-norm >= 0");
  try {
    out.opd.validate();
  } catch (const std::exception &e) {
    usage(argv[0], e.what());
  }
  out.micro_bsz = std::min(out.micro_bsz, out.batch_size);
  if (static_cast<long long>(std::min(out.ctx, out.chunk)) * out.micro_bsz >
      65535)
    usage(argv[0], "micro-bsz * chunk must not exceed 65535 rows");
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  if (out.rank < 1 || out.rank > 1024 || out.optimizer != "adam")
    usage(argv[0], "adapter tuning requires rank 1..1024 and Adam");
  if (out.alpha == -1)
    out.alpha = out.rank;
#ifdef RWKV_NORA_TUNE
  if (out.alpha != out.rank)
    usage(argv[0], "NoRA requires alpha/rank = 1");
  if (out.lora_init != "ortho" && out.lora_init != "scaled" &&
      out.lora_init != "paper")
    usage(argv[0], "lora-init must be paper, scaled or ortho");
  if (!out.lr_a_mult_set)
    out.lr_a_mult = (out.lora_init == "paper") ? 1.0f : 2.0f;
  if (!out.adam_eps_set)
    out.adam_eps = (out.lora_init == "paper") ? 1.0e-8f : 1.0e-10f;
  if (out.lr_a_mult < 0.0f)
    usage(argv[0], "lr-a-mult must be non-negative");
  if (out.adam_eps <= 0.0f)
    usage(argv[0], "adam-eps must be positive");
#endif
#endif
  return out;
}

} // namespace rwkv_tune
