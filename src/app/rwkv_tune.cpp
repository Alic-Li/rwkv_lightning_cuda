#include "rwkv/bf16_training/opt_in.hpp"
#include "dataset.hpp"
#ifdef RWKV_NCCL_DP
#include "nccl_dp.hpp"
#include "token_partition.hpp"
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
#include "rwkv/bf16_training/trainer.hpp"
#endif
#ifdef RWKV_NORA_TUNE
#include "rwkv/bf16_training/nora.hpp"
#endif
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/version.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <json/json.h>

#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using rwkv_bf16_training::DeviceBuffer;

std::array<std::uint64_t, 2> make_session_parts() noexcept {
  const auto ms = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  std::uint64_t nonce = 0;
  try {
    std::random_device rd;
    nonce = static_cast<std::uint64_t>(rd());
  } catch (...) {
    nonce = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()) &
            0xffffffffULL;
  }
  return {ms, nonce};
}

std::string format_session_id(const std::array<std::uint64_t, 2> &parts) {
  std::ostringstream oss;
  oss << parts[0] << '_' << std::hex << std::setw(8) << std::setfill('0')
      << (parts[1] & 0xffffffffULL);
  return oss.str();
}

Json::Value finite_json_number(double v, bool &had_nonfinite) {
  if (!std::isfinite(v)) {
    had_nonfinite = true;
    return Json::nullValue;
  }
  return Json::Value(v);
}

std::string serialize_compact_json(const Json::Value &root) {
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  builder["precision"] = std::numeric_limits<double>::max_digits10;
  builder["precisionType"] = "significant";
  return Json::writeString(builder, root);
}

// Single-writer append-only JSONL sink opened once per process.
// Never throws on I/O error so a rank-local logging failure cannot strand DP collectives.
class JsonlMetricsWriter {
public:
  bool open(const std::filesystem::path &path) {
    path_ = path;
    enabled_ = false;
    warned_ = false;
    if (path_.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(path_.parent_path(), ec);
      if (ec) {
        warn_once("create_directories failed: " + ec.message());
        return false;
      }
    }
    stream_.open(path_, std::ios::app);
    if (!stream_.is_open()) {
      warn_once("failed to open for append");
      return false;
    }
    enabled_ = true;
    return true;
  }

  bool is_open() const { return enabled_; }

  void write(const Json::Value &record) {
    if (!enabled_)
      return;
    const std::string line = serialize_compact_json(record);
    stream_ << line << '\n';
    stream_.flush();
    if (!stream_.good()) {
      warn_once("write/flush failed; disabling metrics writer");
      enabled_ = false;
    }
  }

private:
  void warn_once(const std::string &reason) {
    if (warned_)
      return;
    warned_ = true;
    std::fprintf(stderr, "warning: metrics writer (%s): %s\n",
                 path_.string().c_str(), reason.c_str());
  }

  std::filesystem::path path_;
  std::ofstream stream_;
  bool enabled_ = false;
  bool warned_ = false;
};

constexpr const char *program_name =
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

// Target i of a sample predicts tokens[i + 1]; weights[i + 1] gives its signed
// supervision weight (0 = masked, >0 = SFT / weighted RKL, <0 = soft-damped
// Unlikelihood). Untrained prefixes still run forward and backward because the
// tuned initial state receives its gradient through them.
struct Sample {
  std::vector<int> tokens;
  std::vector<int> labels;
  std::vector<float> weights;
  std::vector<rwkv_bf16_training::TokenRklMeta> rkl;
  bool has_rkl = false;
};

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
  bool nora_fast_bf16 = false;
  int ctx = 128;
  int chunk = 64;
  int epochs = 1;
  int batch_size = 1;
  int micro_bsz = 1;
  std::uint64_t max_steps = 0;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  float lr = 1.0e-3f;
#else
  float lr = 1.0f;
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  float lr_final = 1.0e-4f;
#else
  float lr_final = 0.01f;
#endif
  std::uint64_t warmup_steps = 10;
  std::uint64_t save_every = 0;
  std::uint64_t seed = 1234;
  float rkl_clip = 2.0f;
  float max_grad_norm = 1.0f;
};

[[noreturn]] void usage(const char *program, const std::string &error = {}) {
  if (!error.empty())
    std::cerr << "error: " << error << "\n\n";
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
#ifdef RWKV_NORA_TUNE
  std::cerr << "NoRA-init: --rank 16 --alpha RANK --targets "
               "all|comma-separated-weight-names\n"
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
      << "  --dp-partition MODE   packed_cost_v1 (default), balanced_tokens_v1, or balanced_count_v1\n"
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
      << "  --nora-fast-bf16      opt-in single-BF16 NoRA latent path (2x faster\n"
         "                        NoRA GEMMs & lower VRAM; or RWKV_NORA_FAST_BF16=1)\n"
#endif
      << "  --gemm-mode MODE      bf16 (default): one pinned GEMM kernel per "
         "shape,\n"
         "                        so rows (and --micro-bsz packing) never "
         "change\n"
         "                        results; strict: same with pedantic FP32;\n"
         "                        auto: cuBLAS picks per call (previous "
         "default)\n"
      << "  --warmup-steps N      linear warmup updates (default 10)\n"
      << "  --save-every N        periodic checkpoint interval (default 0)\n"
      << "  --seed N              deterministic run seed (default 1234)\n"
      << "  --rkl-clip FLOAT      Reverse-KL advantage clip bound in nats/token "
         "(default 2.0)\n"
      << "  --max-grad-norm FLOAT global FP32 L2 gradient clip norm (default "
         "1.0;\n"
         "                        0 disables; or RWKV_MAX_GRAD_NORM)\n"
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
          out.dp_partition != "balanced_tokens_v1" && out.dp_partition != "balanced_count_v1")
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
    else if (arg == "--nora-fast-bf16")
      out.nora_fast_bf16 = true;
#endif
    else if (arg == "--lr")
      out.lr = real(value(i, argc, argv), "lr");
    else if (arg == "--lr-final")
      out.lr_final = real(value(i, argc, argv), "lr-final");
    else if (arg == "--warmup-steps")
      out.warmup_steps =
          integer<std::uint64_t>(value(i, argc, argv), "warmup-steps");
    else if (arg == "--save-every")
      out.save_every =
          integer<std::uint64_t>(value(i, argc, argv), "save-every");
    else if (arg == "--seed")
      out.seed = integer<std::uint64_t>(value(i, argc, argv), "seed");
    else if (arg == "--rkl-clip")
      out.rkl_clip = real(value(i, argc, argv), "rkl-clip");
    else if (arg == "--max-grad-norm")
      out.max_grad_norm = real(value(i, argc, argv), "max-grad-norm");
    else
      usage(argv[0], "unknown option: " + arg);
  }
  if (out.optimizer != "adam" && out.optimizer != "muon")
    usage(argv[0], "optimizer must be adam or muon");
  if (out.gemm_mode != "bf16" && out.gemm_mode != "strict" &&
      out.gemm_mode != "auto")
    usage(argv[0], "gemm-mode must be bf16, strict or auto");
  if (out.model.empty() || out.data.empty() || out.output.empty())
    usage(argv[0], "--model, --data and --output are required");
  if (out.ctx <= 0 || out.chunk <= 0 || out.epochs <= 0 ||
      out.batch_size <= 0 || out.micro_bsz <= 0 || out.lr <= 0 ||
      out.lr_final <= 0 || out.rkl_clip <= 0 || out.max_grad_norm < 0)
    usage(argv[0],
          "ctx/chunk/epochs/batch/lr/rkl-clip must be positive and "
          "max-grad-norm >= 0");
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
#endif
#endif
  return out;
}

void check(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(error));
}

struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
          "create training stream");
  }
  ~Stream() {
    if (value)
      rwkv_gpu::check_cleanup(cudaStreamDestroy(value), "cudaStreamDestroy");
  }
};

float learning_rate(const Options &o, std::uint64_t next_step,
                    std::uint64_t planned_steps) {
  if (o.warmup_steps && next_step <= o.warmup_steps)
    return o.lr * static_cast<float>(next_step) /
           static_cast<float>(o.warmup_steps);
  const std::uint64_t after_warmup =
      planned_steps > o.warmup_steps ? planned_steps - o.warmup_steps : 1;
  const std::uint64_t position =
      next_step > o.warmup_steps ? next_step - o.warmup_steps : 0;
  const float progress = std::min(1.0f, static_cast<float>(position) /
                                            static_cast<float>(after_warmup));
  return std::exp(std::log(o.lr) +
                  (std::log(o.lr_final) - std::log(o.lr)) * progress);
}

std::string checkpoint_name(const std::filesystem::path &directory,
                            std::uint64_t step) {
  std::ostringstream name;
  name << "state-step-" << std::setw(8) << std::setfill('0') << step << ".pth";
  return (directory / name.str()).string();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse(argc, argv);
#ifdef RWKV_NCCL_DP
    const int launch_status = rwkv_dp::launch(options.devices);
    if (launch_status >= 0)
      return launch_status;
    rwkv_dp::Group dp;
    const bool primary = rwkv_dp::rank() == 0;
    // Allow unequal sample counts across thermally/architecturally unequal DP
    // ranks up to --micro-bsz without spilling to a second micro-batch.
    const int micro_bsz = std::min(options.micro_bsz, options.batch_size);
#else
    const bool primary = true;
    const int micro_bsz = options.micro_bsz;
#endif
    // Thread-local policy: all training GEMMs run on this thread. Kernels are
    // chosen for wide prefill-like GEMMs (no decode to keep fast) at a fixed
    // row count, so --chunk and --micro-bsz never change which kernel runs.
    rwkv_bf16_training::set_consistent_forward(
        options.gemm_mode != "auto", options.gemm_mode == "bf16", 2048);
    const int max_time = std::min(options.ctx, options.chunk);
    const std::size_t dataset_rows =
        rwkv7_state_tuning::count_jsonl_rows(options.data);
    if (!dataset_rows)
      throw std::runtime_error("dataset has no JSONL rows");
    std::uint64_t planned =
        static_cast<std::uint64_t>(options.epochs) *
        ((dataset_rows + options.batch_size - 1) / options.batch_size);
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
    if (options.max_steps)
      planned = std::min(planned, options.max_steps);
#endif

    rwkv7_server::TrieTokenizer tokenizer;
    if (tokenizer.load(options.vocab) != rwkv7_server::kTokenizerSuccess)
      throw std::runtime_error("failed to load tokenizer: " + options.vocab);
    rwkv_bf16_training::Model model(options.model);
    auto frozen = model.state_tuning_model_view();
    const int L = frozen.layers;
    const int C = frozen.channels;
    const int H = frozen.heads;
    const int V = frozen.vocab;
    if (L <= 0 || C <= 0 || H <= 0 || V <= 0 || C % H != 0 ||
        frozen.blocks.size() != static_cast<std::size_t>(L) ||
        frozen.cpu_emb_ln0_elements != static_cast<std::size_t>(V) * C) {
      throw std::runtime_error("invalid model dimensions for state tuning");
    }
    const int N = C / H;
    if (N != 64)
      throw std::runtime_error("state tuning currently requires head size 64");
    const std::size_t state_lane = static_cast<std::size_t>(H) * N * N;

    Stream stream;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    Json::Value config;
    config["base_fingerprint"] = model.base_fingerprint();
    config["data_fingerprint"] = rwkv7_miss::fingerprint_file(options.data);
    config["vocab_fingerprint"] = rwkv7_miss::fingerprint_file(options.vocab);
    config["state_fingerprint"] =
        options.state.empty() ? "zero"
                              : rwkv7_miss::fingerprint_file(options.state);
    config["rank"] = options.rank;
    config["alpha"] = options.alpha;
    config["targets"] = options.targets;
    config["ctx"] = options.ctx;
    config["chunk"] = options.chunk;
    config["batch_size"] = options.batch_size;
    config["epochs"] = options.epochs;
    config["lr"] = options.lr;
    config["lr_final"] = options.lr_final;
    config["warmup_steps"] = Json::UInt64(options.warmup_steps);
    config["planned_steps"] = Json::UInt64(planned);
    config["seed"] = Json::UInt64(options.seed);
    config["training_dtype"] = "bfloat16";
    config["max_grad_norm"] = options.max_grad_norm;
    if (options.rkl_clip != 2.0f)
      config["rkl_clip"] = options.rkl_clip;
#ifdef RWKV_NCCL_DP
    config["dp_world_size"] = rwkv_dp::size();
    config["dp_micro_bsz"] = micro_bsz;
    config["dp_partition"] = options.dp_partition;
    config["gemm_mode"] = options.gemm_mode;
    if (dp.bf16_allreduce())
      config["dp_bf16_allreduce"] = true;
#endif
#ifdef RWKV_NORA_TUNE
    config["method"] = "nora";
    config["initialization"] = "nora_init";
    bool fast_nora = options.nora_fast_bf16;
    if (!fast_nora)
      fast_nora = rwkv_training_opt_in("RWKV_NORA_FAST_BF16");
    rwkv_bf16_nora::set_fast_bf16(fast_nora);
    if (fast_nora)
      config["nora_fast_bf16"] = true;
#endif
    // Adapter latent tapes hold one packed micro-batch chunk.
    rwkv_bf16_miss::Trainer miss(frozen, options.rank, options.alpha,
                                 options.targets, max_time * micro_bsz, config,
                                 stream.value);
#endif
    const std::size_t state_count = static_cast<std::size_t>(L) * state_lane;
    DeviceBuffer<float> time_state, state_gradient, adam_m, adam_v;
    time_state.resize(state_count, "tune time_state");
    state_gradient.resize(state_count, "tune dState");
    time_state.zero("zero tune time_state");
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
    adam_m.resize(state_count, "tune Adam m");
    adam_m.zero("zero tune Adam m");
    if (options.optimizer == "adam") {
      adam_v.resize(state_count, "tune Adam v");
      adam_v.zero("zero tune Adam v");
    }
#else
    if (!options.state.empty()) time_state = model.load_state(options.state);
#endif
    rwkv_bf16_training::Executor executor(frozen, max_time, stream.value,
                                          micro_bsz);
#ifdef RWKV_NCCL_DP
    executor.reserve_sequence(options.ctx);
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    miss.bind_tapes(executor.tapes());
#endif
    if (primary)
      std::cout << "Optimizer: " << options.optimizer << '\n'
                << "GEMM mode: " << options.gemm_mode << '\n'
#ifdef RWKV_NORA_TUNE
                << "NoRA fast BF16: "
                << (rwkv_bf16_nora::fast_bf16_enabled() ? "on" : "off") << '\n'
#endif
#ifdef RWKV_NCCL_DP
                << "DP partition: " << options.dp_partition << '\n'
#endif
                << "Micro-bsz: " << micro_bsz << " packed lanes (no padding)\n"
                << "WKV tape: shared across layers (recompute)\n";
    if (primary)
      std::filesystem::create_directories(options.output);

    std::uint64_t global_step = 0;
    std::size_t skipped = 0;
    bool stop = false;
    std::uint64_t processed_tokens = 0;
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
    std::vector<float> host_gradient(state_count), accumulated(state_count);
#endif
    int resume_epoch = 1;
    std::uint64_t resume_row = 0;
    std::uint64_t start_step = 0;
    bool is_resumed = false;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    if (!options.resume.empty()) {
      miss.resume(options.resume, global_step, resume_epoch, resume_row,
                  time_state.p, state_count);
      start_step = global_step;
      is_resumed = true;
      if (dataset_rows >= resume_row) {
        const std::uint64_t rem_cur =
            (dataset_rows - resume_row + options.batch_size - 1) / options.batch_size;
        const std::uint64_t rem_eps =
            static_cast<std::uint64_t>(std::max(0, options.epochs - resume_epoch)) *
            ((dataset_rows + options.batch_size - 1) / options.batch_size);
        planned = global_step + rem_cur + rem_eps;
      }
    }
    if (options.max_steps && global_step >= options.max_steps)
      stop = true;
#endif
#ifdef RWKV_NCCL_DP
    std::vector<double> dp_inv_speeds(rwkv_dp::size(), 1.0);
    bool dp_ema_ready = false;
    dp.barrier(stream.value);
    size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "DP memory report");
    std::fprintf(
        stderr,
        "DP rank=%d reserved workspace; GPU used=%zu MiB, free=%zu MiB\n",
        rwkv_dp::rank(), (total_bytes - free_bytes) / (1024 * 1024),
        free_bytes / (1024 * 1024));
#endif
#if defined(RWKV_NCCL_DP) && (defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE))
    struct GradBucket {
      int trigger_layer = 0;
      std::size_t offset = 0;
      std::size_t count = 0;
    };
    std::vector<GradBucket> grad_buckets;
    if (dp.async_allreduce() && miss.num_layers() > 0) {
      constexpr int kLayersPerBucket = 4;
      for (int l_hi = miss.num_layers() - 1; l_hi >= 0;
           l_hi -= kLayersPerBucket) {
        const int l_lo = std::max(0, l_hi - kLayersPerBucket + 1);
        const auto r_lo = miss.layer_grad_range(l_lo);
        const auto r_hi = miss.layer_grad_range(l_hi);
        const std::size_t off = r_lo.first;
        const std::size_t end = r_hi.first + r_hi.second;
        if (end > off)
          grad_buckets.push_back({l_lo, off, end - off});
      }
    }
#endif
    std::array<std::uint64_t, 2> session_parts{0, 0};
    if (primary)
      session_parts = make_session_parts();
#ifdef RWKV_NCCL_DP
    dp.broadcast_u64(session_parts.data(), session_parts.size(), stream.value);
#endif
    const std::string session_id = format_session_id(session_parts);
    JsonlMetricsWriter train_metrics_writer;
    if (primary)
      train_metrics_writer.open(std::filesystem::path(options.output) /
                                "train_metrics.jsonl");
#ifdef RWKV_NCCL_DP
    JsonlMetricsWriter rank_metrics_writer;
    const char *rank_metrics_env = std::getenv("RWKV_RANK_METRICS_DIR");
    if (options.dp_profile || (rank_metrics_env && rank_metrics_env[0])) {
      const std::filesystem::path rank_dir =
          (rank_metrics_env && rank_metrics_env[0])
              ? std::filesystem::path(rank_metrics_env)
              : (std::filesystem::path(options.output) / "rank_metrics");
      rank_metrics_writer.open(
          rank_dir / ("rank_" + std::to_string(rwkv_dp::rank()) + ".jsonl"));
    }
#endif
    const auto started = std::chrono::steady_clock::now();
    for (int epoch = resume_epoch; epoch <= options.epochs && !stop; ++epoch) {
      rwkv7_state_tuning::JsonlTextReader dataset(options.data);
      std::uint64_t data_row = 0;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      if (epoch == resume_epoch) {
        std::vector<rwkv7_state_tuning::TextSegment> skipped_row;
        while (data_row < resume_row) {
          if (!dataset.next(skipped_row))
            throw std::runtime_error("resume data progress exceeds dataset");
          ++data_row;
        }
      }
#endif
      struct PrefetchedBatch {
        std::vector<Sample> batch;
        // batch_tokens counts loss targets and normalises the gradient;
        // batch_positions counts every position run through the model.
        std::size_t batch_tokens = 0;
        std::size_t batch_positions = 0;
        std::uint64_t end_row = 0;
        std::size_t skipped_rows = 0;
        bool exhausted = false;
      };
      std::uint64_t reader_row = data_row;
      auto read_next_batch = [&]() -> PrefetchedBatch {
        PrefetchedBatch out;
        while (out.batch.size() < static_cast<std::size_t>(options.batch_size)) {
          std::vector<rwkv7_state_tuning::TextSegment> segments;
          if (!dataset.next(segments)) {
            out.exhausted = true;
            break;
          }
          ++reader_row;
          // Segments are tokenized independently so the mask and byte-span
          // Reverse-KL boundaries align exactly.
          Sample sample;
          std::vector<std::size_t> eos_positions;
          const rwkv_bf16_training::TokenRklMeta no_rkl{};
          for (const auto &segment : segments) {
            const auto encoded = tokenizer.encode(segment.text);
            sample.tokens.insert(sample.tokens.end(), encoded.begin(),
                                 encoded.end());
            const float seg_w = segment.train ? segment.weight : 0.0f;
            sample.weights.insert(sample.weights.end(), encoded.size(), seg_w);
            if (segment.train && seg_w != 0.0f && segment.has_teacher_logp &&
                !encoded.empty()) {
              sample.has_rkl = true;
              const int span_len = static_cast<int>(encoded.size());
              for (int k = 0; k < span_len; ++k)
                sample.rkl.push_back({segment.teacher_logp, span_len, k});
            } else {
              sample.rkl.insert(sample.rkl.end(), encoded.size(), no_rkl);
            }
            if (segment.end_target == 0)
              eos_positions.push_back(sample.tokens.size());
          }
          sample.labels = sample.tokens;
          for (const auto position : eos_positions) {
            if (position >= sample.tokens.size() ||
                sample.weights[position] != 0.0f)
              throw std::runtime_error("EOS label collides with trained input or missing boundary");
            sample.labels[position] = 0;
            sample.weights[position] = 1.0f;
            sample.rkl[position] = no_rkl;
          }
          if (sample.tokens.size() > static_cast<std::size_t>(options.ctx) + 1)
            throw std::runtime_error("Training row exceeds ctx; use a longer context bucket (truncation forbidden)");
          std::size_t count = sample.tokens.size();
          // Positions after the last trained target carry no gradient.
          while (count >= 2 && sample.weights[count - 1] == 0.0f)
            --count;
          if (count < 2) {
            ++out.skipped_rows;
            continue;
          }
          sample.tokens.resize(count);
          sample.labels.resize(count);
          sample.weights.resize(count);
          if (sample.has_rkl)
            sample.rkl.resize(count);
          else
            sample.rkl.clear();
          out.batch_tokens += static_cast<std::size_t>(
              std::count_if(sample.weights.begin() + 1, sample.weights.end(),
                            [](float w) { return w != 0.0f; }));
          out.batch_positions += count - 1;
          out.batch.push_back(std::move(sample));
        }
        out.end_row = reader_row;
        return out;
      };
      std::future<PrefetchedBatch> next_batch_fut =
          std::async(std::launch::async, read_next_batch);
      bool exhausted = false;
      while (!exhausted && next_batch_fut.valid()) {
        PrefetchedBatch cur = next_batch_fut.get();
        exhausted = cur.exhausted;
        data_row = cur.end_row;
        skipped += cur.skipped_rows;
        std::vector<Sample> batch = std::move(cur.batch);
        const std::size_t batch_tokens = cur.batch_tokens;
        const std::size_t batch_positions = cur.batch_positions;
        if (batch.empty())
          break;
        const bool will_continue =
            !exhausted &&
            (!options.max_steps || global_step + 1 < options.max_steps);
        if (will_continue)
          next_batch_fut = std::async(std::launch::async, read_next_batch);
        const size_t global_batch_size = batch.size();
#ifdef RWKV_NCCL_DP
        std::vector<size_t> lengths;
        for (const auto &sample : batch)
          lengths.push_back(sample.tokens.size() - 1);
        std::vector<size_t> rank_loads;
        const bool balance_tokens = options.dp_partition != "packed_cost_v1";
        const auto owners = balance_tokens
            ? rwkv_dp::assign_by_tokens(lengths, rwkv_dp::size(),
                                        options.dp_partition == "balanced_count_v1")
            : rwkv_dp::assign(lengths, rwkv_dp::size(), micro_bsz,
                              dp_ema_ready ? &dp_inv_speeds : nullptr, &rank_loads);
        std::vector<Sample> local;
        for (size_t i = 0; i < batch.size(); ++i)
          if (owners[i] == rwkv_dp::rank())
            local.push_back(std::move(batch[i]));
        std::stable_sort(local.begin(), local.end(),
                         [](const Sample &a, const Sample &b) {
                           return a.tokens.size() > b.tokens.size();
                         });
        batch = std::move(local);
        size_t local_positions = 0;
        size_t local_supervised_tokens = 0;
        const bool collect_rank_metrics = rank_metrics_writer.is_open();
        for (const auto &sample : batch) {
          local_positions += sample.tokens.size() - 1;
          if (collect_rank_metrics) {
            for (std::size_t i = 1; i < sample.weights.size(); ++i)
              if (sample.weights[i] != 0.0f)
                ++local_supervised_tokens;
          }
        }
        const auto compute_started = std::chrono::steady_clock::now();
        // Empty ranks in the last partial batch still reduce a zero gradient.
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
        miss.zero_gradient();
#endif
#endif
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
#ifdef RWKV_NCCL_DP
        check(cudaMemsetAsync(state_gradient.p, 0, state_count * sizeof(float),
                              stream.value),
              "zero DP state gradient");
#else
        std::fill(accumulated.begin(), accumulated.end(), 0.0f);
#endif
#endif
        float batch_loss = 0.0f;
        std::vector<std::vector<std::size_t>> micro_groups;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
        const std::size_t cap_s1 = executor.stride1_row_capacity();
        if (micro_bsz == 1) {
          micro_groups.reserve(batch.size());
          for (std::size_t i = 0; i < batch.size(); ++i)
            micro_groups.push_back({i});
        } else if (!rwkv_bf16_training::consistent_forward_enabled()) {
          // Partition local samples into balanced LPT micro-batches that try to
          // stay within the executor's stride=1 layer-input cache, WITHOUT ever
          // shrinking average group size below --micro-bsz (on VRAM-tight 24GB
          // GPUs, splitting micro-bsz=4 down to 1 quadruples weight sweeps and
          // costs far more than stride=2 recomputation).
          const std::size_t max_per_group = std::max<std::size_t>(
              1, static_cast<std::size_t>(micro_bsz) * 2);
          const std::size_t max_s1_groups =
              (batch.size() + static_cast<std::size_t>(micro_bsz) - 1) /
              static_cast<std::size_t>(micro_bsz);
          std::vector<std::size_t> order(batch.size());
          std::size_t total_rows = 0;
          for (std::size_t i = 0; i < batch.size(); ++i) {
            order[i] = i;
            total_rows += batch[i].tokens.size() - 1;
          }
          std::stable_sort(order.begin(), order.end(),
                           [&](std::size_t a, std::size_t b) {
                             return batch[a].tokens.size() >
                                    batch[b].tokens.size();
                           });
          std::size_t num_groups =
              (batch.size() + max_per_group - 1) / max_per_group;
          if (cap_s1 > 0 && total_rows > cap_s1) {
            num_groups = std::max(
                num_groups, (total_rows + cap_s1 - 1) / cap_s1);
          }
          num_groups = std::min(num_groups, max_s1_groups);
          for (; num_groups <= max_s1_groups; ++num_groups) {
            std::vector<std::vector<std::size_t>> cand(num_groups);
            std::vector<std::size_t> cand_rows(num_groups, 0);
            for (const std::size_t idx : order) {
              std::size_t best = num_groups;
              for (std::size_t g = 0; g < num_groups; ++g) {
                if (cand[g].size() >= max_per_group)
                  continue;
                if (best == num_groups || cand_rows[g] < cand_rows[best])
                  best = g;
              }
              if (best == num_groups) {
                best = 0;
                for (std::size_t g = 1; g < num_groups; ++g)
                  if (cand_rows[g] < cand_rows[best])
                    best = g;
              }
              cand[best].push_back(idx);
              cand_rows[best] += batch[idx].tokens.size() - 1;
            }
            bool overflow = false;
            if (cap_s1 > 0 && num_groups < max_s1_groups) {
              for (std::size_t g = 0; g < num_groups; ++g) {
                if (cand[g].size() > 1 && cand_rows[g] > cap_s1) {
                  overflow = true;
                  break;
                }
              }
            }
            if (!overflow) {
              for (auto &g : cand)
                if (!g.empty())
                  micro_groups.push_back(std::move(g));
              break;
            }
          }
        } else {
          // Consistent mode preserves sequential sample order while still
          // staying inside stride=1 capacity whenever possible.
          const std::size_t max_per_group = static_cast<std::size_t>(micro_bsz);
          for (std::size_t i = 0; i < batch.size();) {
            std::vector<std::size_t> grp;
            std::size_t rows_acc = 0;
            while (i < batch.size() && grp.size() < max_per_group) {
              const std::size_t r = batch[i].tokens.size() - 1;
              if (!grp.empty() && cap_s1 > 0 && rows_acc + r > cap_s1)
                break;
              grp.push_back(i++);
              rows_acc += r;
            }
            micro_groups.push_back(std::move(grp));
          }
        }
#else
        const std::size_t step_bsz = static_cast<std::size_t>(micro_bsz);
        for (std::size_t first = 0; first < batch.size(); first += step_bsz) {
          const std::size_t last = std::min(batch.size(), first + step_bsz);
          std::vector<std::size_t> grp;
          grp.reserve(last - first);
          for (std::size_t i = first; i < last; ++i)
            grp.push_back(i);
          micro_groups.push_back(std::move(grp));
        }
#endif
        rwkv_bf16_training::BackwardOptions bwd_opts;
        bwd_opts.soft_unlikelihood = true;
        bwd_opts.rkl_clip = options.rkl_clip;
#if defined(RWKV_NCCL_DP) && (defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE))
        std::size_t next_bucket = 0;
        const bool use_async_ar = dp.async_allreduce() && !grad_buckets.empty();
#endif
        for (std::size_t mg_idx = 0; mg_idx < micro_groups.size(); ++mg_idx) {
          const auto &grp = micro_groups[mg_idx];
#if defined(RWKV_NCCL_DP) && (defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE))
          if (use_async_ar && mg_idx + 1 == micro_groups.size()) {
            executor.set_layer_backward_hook([&](int l) {
              while (next_bucket < grad_buckets.size() &&
                     l <= grad_buckets[next_bucket].trigger_layer) {
                const auto &b = grad_buckets[next_bucket];
                dp.sum_grads_async(miss.gradient_data() + b.offset, b.count,
                                   stream.value, static_cast<int>(next_bucket));
                ++next_bucket;
              }
            });
          } else {
            executor.set_layer_backward_hook({});
          }
#endif
          const std::size_t first = grp.front();
          const std::size_t last = first + grp.size();
          (void)last;
          if (micro_bsz == 1) {
            const auto &sample = batch[first];
            batch_loss += executor.backward(
                frozen, sample.tokens, sample.weights, time_state.p,
                batch_tokens, 1.0f, &sample.labels,
                sample.has_rkl ? &sample.rkl : nullptr, bwd_opts);
          } else {
            std::vector<std::vector<int>> tokens, labels;
            std::vector<std::vector<float>> weights;
            tokens.reserve(grp.size());
            labels.reserve(grp.size());
            weights.reserve(grp.size());
            bool any_rkl = false;
            for (const std::size_t i : grp) {
              tokens.push_back(batch[i].tokens);
              labels.push_back(batch[i].labels);
              weights.push_back(batch[i].weights);
              any_rkl |= batch[i].has_rkl;
            }
            std::vector<std::vector<rwkv_bf16_training::TokenRklMeta>> rkl_batch;
            if (any_rkl) {
              rkl_batch.reserve(grp.size());
              for (const std::size_t i : grp) {
                if (batch[i].has_rkl)
                  rkl_batch.push_back(batch[i].rkl);
                else
                  rkl_batch.emplace_back(batch[i].tokens.size());
              }
            }
            batch_loss += executor.backward_packed(
                frozen, tokens, weights, time_state.p, batch_tokens, 1.0f,
                &labels, any_rkl ? &rkl_batch : nullptr, bwd_opts);
          }
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
          const bool use_reduced_state_grad =
              micro_bsz == 1 ||
              !rwkv_bf16_training::consistent_forward_enabled();
#ifdef RWKV_NCCL_DP
          // In consistent mode, accumulate per-lane gradients in sample order;
          // in auto mode (LPT virtual-stream packing), executor.state_gradient()
          // already holds the exact reduced sum across all virtual streams.
          if (use_reduced_state_grad) {
            for (int l = 0; l < L; ++l)
              rwkv_bf16_training::reduce_state_gradient_f32(
                  stream.value, 1, H, N,
                  executor.state_gradient() + size_t(l) * state_lane,
                  state_gradient.p + size_t(l) * state_lane, true);
          } else {
            for (int l = 0; l < L; ++l)
              rwkv_bf16_training::reduce_state_gradient_f32(
                  stream.value, int(last - first), H, N,
                  executor.lane_state_gradients() +
                      size_t(l) * executor.lanes() * state_lane,
                  state_gradient.p + size_t(l) * state_lane, true);
          }
#else
          if (use_reduced_state_grad) {
            host_gradient.resize(state_count);
            check(cudaMemcpyAsync(host_gradient.data(),
                                  executor.state_gradient(),
                                  host_gradient.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream.value),
                  "validate initial state gradient");
            check(cudaStreamSynchronize(stream.value), "read state gradient");
            for (std::size_t i = 0; i < state_count; ++i) {
              const float g = host_gradient[i];
              if (!std::isfinite(g))
                throw std::runtime_error("nonfinite dState at layer " +
                                         std::to_string(i / state_lane) +
                                         "; optimizer not executed");
              accumulated[i] += g;
              if (!std::isfinite(accumulated[i]) ||
                  std::abs(accumulated[i]) >
                      std::sqrt(std::numeric_limits<float>::max()))
                throw std::runtime_error(
                    "batch gradient overflow before optimizer");
            }
          } else {
            // Per-sample gradients [L,lanes,H,K,V] are added in sample order,
            // exactly like single-sample steps, so --micro-bsz changes no bits.
            const std::size_t lanes = executor.lanes();
            host_gradient.resize(state_count * lanes);
            check(cudaMemcpyAsync(host_gradient.data(),
                                  executor.lane_state_gradients(),
                                  host_gradient.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream.value),
                  "validate initial state gradient");
            check(cudaStreamSynchronize(stream.value), "read state gradient");
            for (std::size_t b = 0; b < last - first; ++b)
              for (std::size_t i = 0; i < state_count; ++i) {
                const float g =
                    host_gradient[(i / state_lane * lanes + b) * state_lane +
                                  i % state_lane];
                if (!std::isfinite(g))
                  throw std::runtime_error("nonfinite dState at layer " +
                                           std::to_string(i / state_lane) +
                                           "; optimizer not executed");
                accumulated[i] += g;
                if (!std::isfinite(accumulated[i]) ||
                    std::abs(accumulated[i]) >
                        std::sqrt(std::numeric_limits<float>::max()))
                  throw std::runtime_error(
                      "batch gradient overflow before optimizer");
              }
          }
#endif
#endif
        }
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE) &&                    \
    !defined(RWKV_NCCL_DP)
        check(cudaMemcpyAsync(state_gradient.p, accumulated.data(),
                              state_count * sizeof(float),
                              cudaMemcpyHostToDevice, stream.value),
              "copy batch gradient");
#endif
        const std::uint64_t next_step = global_step + 1;
        const float lr = learning_rate(options, next_step, planned);
#ifdef RWKV_NCCL_DP
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
        executor.set_layer_backward_hook({});
        if (use_async_ar) {
          // Ensure empty/zero-active ranks enqueue the identical bucket sequence.
          while (next_bucket < grad_buckets.size()) {
            const auto &b = grad_buckets[next_bucket];
            dp.sum_grads_async(miss.gradient_data() + b.offset, b.count,
                               stream.value, static_cast<int>(next_bucket));
            ++next_bucket;
          }
        }
#endif
        check(cudaStreamSynchronize(stream.value), "DP local gradient ready");
        const auto reduce_started = std::chrono::steady_clock::now();
        // Backward already divides by GLOBAL trained tokens. Sum, never
        // average again by world size (also correct for unequal/empty ranks).
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
        if (use_async_ar)
          dp.wait_async_grads(stream.value);
        else
          dp.sum_grads(miss.gradient_data(), miss.gradient_size(), stream.value);
#else
        dp.sum(state_gradient.p, state_count, stream.value);
        check(cudaMemcpyAsync(accumulated.data(), state_gradient.p,
                              state_count * sizeof(float),
                              cudaMemcpyDeviceToHost, stream.value),
              "DP validate reduced state gradient");
        check(cudaStreamSynchronize(stream.value), "DP state reduction");
        for (float g : accumulated)
          if (!std::isfinite(g) || std::abs(g) > 1e18f)
            throw std::runtime_error(
                "nonfinite/overflow global state gradient");
#endif
        const double local_compute_s =
            std::chrono::duration<double>(reduce_started - compute_started)
                .count();
        std::vector<float> rank_compute_s;
        batch_loss = dp.sum_loss_and_times(
            batch_loss, static_cast<float>(local_compute_s), rank_compute_s,
            stream.value);
        if (!std::isfinite(batch_loss))
          throw std::runtime_error(
              "nonfinite global loss; optimizer not executed");
        if (!balance_tokens)
          rwkv_dp::update_speed_model(rank_loads, rank_compute_s, dp_inv_speeds,
                                      dp_ema_ready);
        bool have_rank_profile = false;
        double reduce_and_sync_s = 0.0;
        std::size_t used_mib = 0;
        if (rank_metrics_writer.is_open()) {
          const auto reduced = std::chrono::steady_clock::now();
          check(cudaMemGetInfo(&free_bytes, &total_bytes), "DP profile memory");
          reduce_and_sync_s =
              std::chrono::duration<double>(reduced - reduce_started).count();
          used_mib = (total_bytes - free_bytes) / (1024 * 1024);
          have_rank_profile = true;
        }
#endif
        double step_grad_norm = 0.0;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
        step_grad_norm = miss.update(lr, next_step, options.max_grad_norm);
#else
        double state_grad_norm_sq = 0.0;
        for (float g : accumulated)
          state_grad_norm_sq += static_cast<double>(g) * g;
        const double state_grad_norm = std::sqrt(state_grad_norm_sq);
        step_grad_norm = state_grad_norm;
        const float state_grad_scale =
            (options.max_grad_norm > 0.0f &&
             state_grad_norm > static_cast<double>(options.max_grad_norm))
                ? static_cast<float>(
                      static_cast<double>(options.max_grad_norm) /
                      state_grad_norm)
                : 1.0f;
        if (options.optimizer == "muon") {
          rwkv_bf16_training::MuonConfig muon;
          muon.learning_rate = lr;
          muon.grad_scale = state_grad_scale;
          rwkv_bf16_training::muon_update_state_f32(stream.value, time_state.p,
                                                    state_gradient.p, adam_m.p,
                                                    state_count, muon, true);
        } else {
          rwkv_bf16_training::AdamConfig adam;
          adam.learning_rate = lr;
          adam.grad_scale = state_grad_scale;
          rwkv_bf16_training::adam_update_state_f32(
              stream.value, time_state.p, state_gradient.p, adam_m.p, adam_v.p,
              state_count, next_step, adam, true);
        }
#endif
        check(cudaStreamSynchronize(stream.value), "optimizer update");
#ifdef RWKV_NCCL_DP
        if (have_rank_profile) {
          bool had_nonfinite = false;
          Json::Value rec(Json::objectValue);
          rec["session_id"] = session_id;
          rec["resumed_from_step"] =
              is_resumed ? Json::Value(static_cast<Json::UInt64>(start_step))
                         : Json::nullValue;
          rec["step"] = static_cast<Json::UInt64>(next_step);
          rec["rank"] = rwkv_dp::rank();
          rec["samples"] = static_cast<Json::UInt64>(batch.size());
          rec["positions"] = static_cast<Json::UInt64>(local_positions);
          rec["supervised_tokens"] =
              static_cast<Json::UInt64>(local_supervised_tokens);
          rec["compute_s"] = finite_json_number(local_compute_s, had_nonfinite);
          rec["reduce_and_sync_s"] =
              finite_json_number(reduce_and_sync_s, had_nonfinite);
          rec["used_mib"] = static_cast<Json::UInt64>(used_mib);
          if (had_nonfinite)
            rec["nonfinite"] = true;
          rank_metrics_writer.write(rec);
        }
#endif
        if (primary && train_metrics_writer.is_open()) {
          bool had_nonfinite = false;
          Json::Value rec(Json::objectValue);
          rec["session_id"] = session_id;
          rec["resumed_from_step"] =
              is_resumed ? Json::Value(static_cast<Json::UInt64>(start_step))
                         : Json::nullValue;
          rec["step"] = static_cast<Json::UInt64>(next_step);
          rec["epoch"] = epoch;
          rec["lr"] = finite_json_number(lr, had_nonfinite);
          rec["loss"] = finite_json_number(batch_loss, had_nonfinite);
          rec["grad_norm"] = finite_json_number(step_grad_norm, had_nonfinite);
          rec["batch_tokens"] = static_cast<Json::UInt64>(batch_tokens);
          rec["batch_positions"] = static_cast<Json::UInt64>(batch_positions);
          if (had_nonfinite)
            rec["nonfinite"] = true;
          train_metrics_writer.write(rec);
        }
        global_step = next_step;
        processed_tokens += batch_positions;
        const double elapsed = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - started)
                                   .count();
        const std::uint64_t display_steps =
            options.max_steps ? std::min(planned, options.max_steps) : planned;
        const double fraction =
            std::min(1.0, static_cast<double>(global_step) / display_steps);
        const int filled = static_cast<int>(fraction * 24);
        const std::uint64_t steps_since_start =
            std::max<std::uint64_t>(1, global_step - start_step);
        if (primary)
          std::cout << '\r' << '[' << std::string(filled, '=')
                    << std::string(24 - filled, ' ') << "] " << global_step
                    << '/' << display_steps << " epoch=" << epoch << '/'
                    << options.epochs << " loss=" << std::fixed
                    << std::setprecision(4) << batch_loss
                    << " batch=" << global_batch_size
                    << " tokens=" << batch_positions
                    << " trained=" << batch_tokens
                    << " lr=" << std::setprecision(6) << lr
                    << " tok/s=" << std::setprecision(1)
                    << processed_tokens / elapsed
                    << " ETA=" << std::setprecision(0)
                    << elapsed / steps_since_start *
                           (display_steps > global_step
                                ? display_steps - global_step
                                : 0)
                    << "s   " << std::flush;
        if (options.save_every && global_step % options.save_every == 0) {
          if (primary) {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
            const auto path = (std::filesystem::path(options.output) /
                               ("checkpoint-" + std::to_string(global_step)))
                                  .string();
            miss.checkpoint(path, global_step, epoch, data_row, time_state.p,
                            state_count);
#else
            const auto path = checkpoint_name(options.output, global_step);
            rwkv_bf16_training::save_state_checkpoint_pth(path, stream.value, L,
                                                          H, N, time_state.p);
#endif
            std::cout << "\nsaved: " << path << '\n';
          }
#ifdef RWKV_NCCL_DP
          dp.barrier(stream.value);
#endif
        }
        if (options.max_steps && global_step >= options.max_steps) {
          stop = true;
          break;
        }
      }
    }
    if (primary) {
      std::cout << '\n';
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      const std::string final_path =
          (std::filesystem::path(options.output) / "adapter-final.pth")
              .string();
      miss.export_adapter(final_path);
#else
      const std::string final_path =
          (std::filesystem::path(options.output) / "state-final.pth").string();
      rwkv_bf16_training::save_state_checkpoint_pth(final_path, stream.value, L,
                                                    H, N, time_state.p);
#endif
      std::cout << "saved: " << std::filesystem::absolute(final_path).string()
                << '\n';
      std::cout << "complete: steps=" << global_step
                << " skipped_short_samples=" << skipped
                << " seed=" << options.seed << '\n';
    }
#ifdef RWKV_NCCL_DP
    dp.barrier(stream.value);
#endif
  } catch (const std::exception &error) {
    std::cerr << '\n' << program_name << ": " << error.what() << '\n';
    return 1;
  }
  return 0;
}
