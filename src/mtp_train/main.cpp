#include "batch.hpp"
#include "progress.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/version.hpp"
#include "windows.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <optional>
#ifdef RWKV_NCCL_DP
#include "distributed.hpp"
#endif
#ifdef _WIN32
#include <windows.h>
#endif

namespace mtp_train {
using namespace rwkv_bf16_training;
namespace fs = std::filesystem;

// Release archives put the vocabulary next to the executable. Keep the
// source-tree path as a fallback for running directly from a build directory.
std::string default_vocab(const char *argv0) {
  fs::path executable(argv0);
  std::error_code ec;
#ifdef _WIN32
  std::wstring path(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (n && n < path.size())
    executable = path.substr(0, n);
#elif defined(__linux__)
  auto path = fs::read_symlink("/proc/self/exe", ec);
  if (!ec)
    executable = path;
#endif
  const auto vocab =
      executable.parent_path() / fs::path(RWKV_MTP_DEFAULT_VOCAB).filename();
  return fs::is_regular_file(vocab, ec) ? vocab.string() : RWKV_MTP_DEFAULT_VOCAB;
}

#ifdef RWKV_NCCL_DP
constexpr const char *program_name = "rwkv_mtp_train_dp";
#else
constexpr const char *program_name = "rwkv_mtp_train";
#endif

struct Options {
#ifdef RWKV_NCCL_DP
  std::string devices = "0", dp_partition = "packed_cost_v1";
  bool dp_profile = false;
#endif
  std::string model, mtp, data, output, vocab;
  int ctx = 32768, chunk = 512, batch = 1, micro = 1, epochs = 1, max_steps = 0,
      save_every = 0, warmup_steps = 0;
  float lr = 1e-5f, lr_final = -1.f, clip = 1.f;
  bool check = false;
};

void usage() {
  std::cout
      << program_name << R"( --model BASE.pth --mtp-init MTP.safetensors --data TRAIN.jsonl --output DIR
  Fine-tune an existing OpenMOSE v1 drafter with a frozen 7.2B BF16 teacher.
  --mtp-init PATH        required for training, loads weights only (no random init)
                         optimizer, warm-up and data position restart each run
  Fine-tuning example    --lr 2e-5 --lr-final 2e-6 --warmup-steps 10
  The OpenMOSE 1e-3 / 200-step recipe is a reference for training from scratch.
  --vocab PATH           RWKV vocabulary (defaults to the bundled file)
  --version, -v          print the version and exit
  --ctx N                maximum positions per JSONL row (32768)
  --chunk N              backbone prefill rows per lane (512)
  --batch-size N         total samples accumulated per AdamW update (1)
  --micro-bsz N          samples packed together on GPU (1, alias --micro-batch-size)
                         capped at batch-size, micro * min(chunk, ctx) <= 65535
)"
#ifdef RWKV_NCCL_DP
      << R"(  --devices 0,1,...      one worker per GPU (default 0)
                         batch-size is global, micro-bsz is per GPU
  --dp-partition MODE    packed_cost_v1 (default), balanced_tokens_v1 or balanced_count_v1
  --dp-profile           write per-rank metrics in DIR/rank_metrics/
)"
#endif
      << R"(  --lr X                 peak rate, used on step 1 without warm-up (1e-5)
  --lr-final X           cosine decay to X on the last update (0 < X <= lr)
                         omit to hold the peak after warm-up
  --warmup-steps N       linear warm-up in AdamW updates, 0 disables (0)
  --max-grad-norm X      global gradient clipping, 0 disables (1)
  --epochs N             dataset passes (1)
  --max-steps N          stop after N updates, 0 for all (0)
  --save-every N         export step-N/ every N updates (0)
  --output DIR           exports and full per-update history in DIR/train.log
  --check-data           validate/tokenize --data without a GPU or weights
  --depth 3              fixed trained depth (alias --mtp-k)
  --window 512           fixed attention window
  --loss teacher-kl      use the base distribution, ignoring scalar teacher_logp
)";
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (rwkv::is_version_flag(arg))
      std::exit(rwkv::print_version(program_name));
    if (arg == "--help" || arg == "-h") {
      usage();
      std::exit(0);
    }
    if (arg == "--check-data") {
      o.check = true;
      continue;
    }
#ifdef RWKV_NCCL_DP
    if (arg == "--dp-profile") {
      o.dp_profile = true;
      continue;
    }
#endif
    if (++i == argc)
      throw std::invalid_argument("missing value for " + arg);
    std::string val = argv[i];
    auto integer = [&] {
      size_t n;
      int x = std::stoi(val, &n);
      if (n != val.size() || x < 0)
        throw std::invalid_argument("invalid " + arg);
      return x;
    };
    auto number = [&] {
      size_t n;
      float x = std::stof(val, &n);
      if (n != val.size() || !std::isfinite(x) || x < 0)
        throw std::invalid_argument("invalid " + arg);
      return x;
    };
    if (arg == "--model")
      o.model = val;
    else if (arg == "--mtp-init" || arg == "--mtp-path")
      o.mtp = val;
    else if (arg == "--data")
      o.data = val;
    else if (arg == "--vocab")
      o.vocab = val;
    else if (arg == "--output")
      o.output = val;
#ifdef RWKV_NCCL_DP
    else if (arg == "--devices")
      o.devices = val;
    else if (arg == "--dp-partition") {
      if (val != "packed_cost_v1" && val != "balanced_tokens_v1" &&
          val != "balanced_count_v1")
        throw std::invalid_argument("invalid --dp-partition");
      o.dp_partition = val;
    }
#endif
    else if (arg == "--ctx")
      o.ctx = integer();
    else if (arg == "--chunk")
      o.chunk = integer();
    else if (arg == "--batch-size")
      o.batch = integer();
    else if (arg == "--micro-batch-size" || arg == "--micro-bsz")
      o.micro = integer();
    else if (arg == "--epochs")
      o.epochs = integer();
    else if (arg == "--max-steps")
      o.max_steps = integer();
    else if (arg == "--save-every")
      o.save_every = integer();
    else if (arg == "--lr")
      o.lr = number();
    else if (arg == "--lr-final")
      o.lr_final = number();
    else if (arg == "--warmup-steps")
      o.warmup_steps = integer();
    else if (arg == "--max-grad-norm")
      o.clip = number();
    else if (arg == "--depth" || arg == "--mtp-k") {
      if (integer() != K)
        throw std::invalid_argument("OpenMOSE 7.2B training requires K=3");
    } else if (arg == "--window") {
      if (integer() != Window)
        throw std::invalid_argument("v1 requires window=512");
    } else if (arg == "--loss") {
      if (val != "teacher-kl")
        throw std::invalid_argument("expected teacher-kl");
    } else
      throw std::invalid_argument("unknown option " + arg);
  }
  if (o.data.empty() ||
      (!o.check && (o.mtp.empty() || o.output.empty() || o.model.empty())))
    throw std::invalid_argument("missing required path, see --help");
  if (!o.ctx || !o.chunk || o.chunk > 65535 || !o.batch || !o.epochs || !o.lr)
    throw std::invalid_argument(
        "positive ctx, chunk (<=65535), batch-size, epochs and lr required");
  if (!o.micro)
    throw std::invalid_argument("--micro-bsz / --micro-batch-size must be positive");
  o.micro = std::min(o.micro, o.batch);
  if (int64_t(o.micro) * std::min(o.chunk, o.ctx) > 65535)
    throw std::invalid_argument("micro-bsz * min(chunk, ctx) exceeds 65535");
  if (o.lr_final < 0)
    o.lr_final = o.lr;
  if (o.lr_final == 0 || o.lr_final > o.lr)
    throw std::invalid_argument("expected 0 < --lr-final <= --lr");
  if (o.vocab.empty())
    o.vocab = default_vocab(argv[0]);
  return o;
}

void add(Counts &sum, Counts counts) {
  for (int d = 0; d < K; ++d)
    sum[d] += counts[d];
}
Counts validate(const rwkv_tune::Sample &s) {
  if (s.tokens != s.labels)
    throw std::invalid_argument(
        "MTP needs original tokens, end_target overrides unsupported");
  return targets(s.weights);
}
uint64_t scan_data(const Options &o, const rwkv7_server::TrieTokenizer &tokenizer) {
  rwkv_tune::BatchReader reader(o.data, tokenizer, o.batch, o.ctx, 0);
  Counts total{};
  uint64_t updates = 0;
  size_t longest = 0, trained = 0, rows = 0, rkl = 0, skipped = 0;
  while (true) {
    auto batch = reader.next();
    skipped += batch.skipped_rows;
    Counts counts{};
    for (const auto &s : batch.batch) {
      add(counts, validate(s));
      ++rows;
      rkl += s.has_rkl;
      longest = std::max(longest, s.tokens.size());
    }
    add(total, counts);
    if (counts[0])
      ++updates;
    // A capped training run does not need to read beyond its last update.
    if (!o.check && o.max_steps && updates >= o.max_steps)
      return updates;
    trained += batch.batch_tokens;
    if (batch.exhausted)
      break;
  }
  if (o.check)
    std::cout << "rows=" << rows << " skipped=" << skipped
              << " batch_size=" << o.batch << " micro_batch_size=" << o.micro
              << " updates_per_epoch=" << updates
              << " longest_after_trim=" << longest << " trained=" << trained
              << " rows_with_ignored_teacher_logp=" << rkl
              << " targets=" << total[0] << "," << total[1] << "," << total[2]
              << std::endl;
  if (!total[0])
    throw std::runtime_error("no MTP training targets");
  return updates;
}

struct Teacher {
  FrozenModelView view;
  Executor executor;
  DeviceBuffer<float> initial, mask;
  DeviceBuffer<bf16> features, packed;
  int chunk;
  Teacher(const FrozenModelView &m, int time, int micro)
      : view(m), executor(m, time, nullptr, micro), chunk(time) {
    initial.resize(size_t(Layers) * C * HeadSize, "teacher WKV");
    initial.zero("reset WKV");
  }

  static ForwardFeatures at(bf16 *base, size_t plane) {
    return {FirstTap,     SecondTap,        base,
            base + plane, base + 2 * plane, base + 3 * plane};
  }

  struct Lane {
    const rwkv_tune::Sample &sample;
    size_t base;
  };

  void prefill(const std::vector<Lane> &lanes, size_t plane) {
    // Pack the next chunk of each lane without padding. Offsets for finished
    // and unused lanes repeat, keeping the WKV/shift slot indices stable.
    executor.reset(initial.p);
    std::vector<int> input, offsets(executor.lanes() + 1);
    for (size_t pos = 0;; pos += chunk) {
      input.clear();
      bool capture = false;
      for (int b = 0; b < executor.lanes(); ++b) {
        if (size_t(b) < lanes.size() &&
            pos < lanes[b].sample.tokens.size() - 1) {
          const auto &s = lanes[b].sample;
          size_t end = std::min(pos + chunk, s.tokens.size() - 1);
          input.insert(input.end(), s.tokens.begin() + pos,
                       s.tokens.begin() + end);
          capture |=
              std::any_of(s.weights.begin() + pos, s.weights.begin() + end,
                          [](float w) { return w > 0; });
        }
        offsets[b + 1] = int(input.size());
      }
      if (input.empty())
        break;
      if (!capture) {
        executor.prefill_packed(view, input.data(), offsets);
        continue;
      }
      if (lanes.size() == 1) {
        auto dst = at(features.p + pos * C, plane);
        executor.prefill_packed(view, input.data(), offsets, &dst);
        continue;
      }
      const size_t stride = input.size() * C;
      if (packed.n < 4 * stride)
        packed.resize(4 * stride, "packed teacher features");
      auto dst = at(packed.p, stride);
      executor.prefill_packed(view, input.data(), offsets, &dst);
      // Restore contiguous per-sequence history for MTP windows spanning
      // chunks.
      for (size_t b = 0; b < lanes.size(); ++b) {
        const size_t width = size_t(offsets[b + 1] - offsets[b]) * C;
        if (!width)
          continue;
        // A plane can exceed the CUDA 2D pitch limit for long micro-batches.
        for (size_t i = 0; i < 4; ++i)
          gpu_check(cudaMemcpyAsync(
                        features.p + i * plane + (lanes[b].base + pos) * C,
                        packed.p + i * stride + size_t(offsets[b]) * C,
                        width * sizeof(bf16), cudaMemcpyDeviceToDevice),
                    "unpack teacher features");
      }
    }
  }

  void train(const std::vector<rwkv_tune::Sample> &batch,
             const std::vector<size_t> &group, Drafter &drafter,
             Counts counts) {
    std::vector<Lane> lanes;
    size_t tokens = 0;
    for (size_t idx : group) {
      const auto &s = batch[idx];
      if (!targets(s.weights)[0])
        continue;
      lanes.push_back({s, tokens});
      tokens += s.tokens.size();
    }
    if (lanes.empty())
      return;

    const size_t plane = tokens * C;
    if (features.n < 4 * plane)
      features.resize(4 * plane, "frozen teacher features");
    if (mask.n < tokens)
      mask.resize(tokens, "KL weights");

    // Each wave contains at most one independent draft window per lane.
    std::vector<std::vector<DraftTile>> waves;
    for (const auto &lane : lanes) {
      const auto &s = lane.sample;
      const size_t base = lane.base;
      gpu_check(cudaMemcpyAsync(mask.p + base, s.weights.data(),
                                s.weights.size() * sizeof(float),
                                cudaMemcpyHostToDevice),
                "upload mask");
      size_t wave = 0;
      runs(s.weights, [&](int start, int end) {
        tiles(start, end, [&](int first, int rows, int skip, int available) {
          if (waves.size() == wave)
            waves.emplace_back();
          size_t i = base + first;
          waves[wave++].push_back({at(features.p + i * C, plane), rows, skip,
                                   available, mask.p + i, first - start});
        });
      });
    }

    prefill(lanes, plane);
    for (const auto &wave : waves)
      drafter.train(wave, counts);
  }
};

void run(const Options &o) {
  rwkv7_server::TrieTokenizer tokenizer;
  if (tokenizer.load(o.vocab) != rwkv7_server::kTokenizerSuccess)
    throw std::runtime_error("cannot load vocabulary: " + o.vocab);
  if (o.check) {
    scan_data(o, tokenizer);
    return;
  }
#ifdef RWKV_NCCL_DP
  DataParallel dp(o.output, o.dp_profile);
  const bool primary = dp.primary;
#else
  constexpr bool primary = true;
#endif
  // Only rank 0 scans the dataset for the schedule while loading weights.
  std::future<uint64_t> scan;
  if (primary) {
    if (fs::exists(fs::path(o.output) / "mtp.safetensors") ||
        fs::exists(fs::path(o.output) / "mtp.json"))
      throw std::runtime_error(
          "output contains an MTP export, choose a new directory");
    fs::create_directories(o.output);
    scan = std::async(std::launch::async, [&] { return scan_data(o, tokenizer); });
  }
  // Use the offline NoRA BF16 policy so changing packed row counts does not
  // change the GEMM algorithm used for teacher and draft activations.
  set_consistent_forward(true, true, 2048);
  Weights params(o.mtp);
  Model model(o.model);
  auto m = model.state_tuning_model_view();
  if (m.channels != C || m.vocab != V || m.layers != Layers ||
      m.heads * HeadSize != C)
    throw std::invalid_argument("expected G1l 7.2B backbone");
  Teacher teacher(m, std::min(o.chunk, o.ctx), o.micro);
  Drafter drafter(params, m.head_weight_orig);
  uint64_t planned = primary ? scan.get() * o.epochs : 0;
#ifdef RWKV_NCCL_DP
  dp.broadcast(planned);
#endif
  if (o.max_steps)
    planned = std::min<uint64_t>(planned, o.max_steps);
  const LearningRateSchedule schedule{o.lr, o.lr_final, uint64_t(o.warmup_steps),
                                      planned};
  std::optional<Progress> progress;
  if (primary) {
    if (o.lr_final < o.lr && planned <= schedule.peak_step())
      std::cerr << "Warning: no steps for cosine decay after the scheduled peak"
                << " at step " << schedule.peak_step() << std::endl;
    std::cout << "MTP fine-tuning from " << o.mtp
              << " (weights only, fresh optimizer)" << std::endl;
    std::cout << "BF16 frozen backbone K=" << K << " taps=" << FirstTap << ","
              << SecondTap << " window=" << Window << " params=" << params.value.n
              << " batch_size=" << o.batch << " micro_batch_size=" << o.micro
#ifdef RWKV_NCCL_DP
              << " world_size=" << rwkv_dp::size() << " dp_partition=" << o.dp_partition
#endif
              << " loss=teacher-kl"
              << " lr_schedule=" << (o.lr_final < o.lr ? "cosine" : "constant")
              << " peak_lr=" << o.lr << " lr_final=" << o.lr_final
              << " warmup_steps=" << o.warmup_steps
              << " max_grad_norm=" << o.clip
              << " scalar_teacher_logp=ignored"
              << " steps=" << planned << " log=" << o.output << "/train.log" << std::endl;
    progress.emplace(o.output, planned, o.epochs);
  }
  auto save = [&](const fs::path &dir, uint64_t step, size_t tokens) {
    if (primary)
      params.save(dir.string(), model.base_fingerprint(), step, tokens);
#ifdef RWKV_NCCL_DP
    dp.barrier();
#endif
  };
  uint64_t step = 0;
  size_t tokens = 0;
  for (int e = 0; e < o.epochs; ++e) {
    rwkv_tune::BatchReader reader(o.data, tokenizer, o.batch, o.ctx, 0);
    while (true) {
      auto batch = reader.next();
      Counts counts{};
      for (auto &s : batch.batch)
        add(counts, validate(s));
      if (counts[0]) {
#ifdef RWKV_NCCL_DP
        // Keep the three global normalizers, including for partial batches.
        dp.partition(batch.batch, o.dp_partition, o.micro);
#endif
        drafter.reset();
        const auto groups = rwkv_tune::adapter_groups(
            batch.batch, o.micro, teacher.executor.stride1_row_capacity(),
            consistent_forward_enabled());
        for (const auto &group : groups)
          teacher.train(batch.batch, group, drafter, counts);
        auto kl = drafter.losses();
#ifdef RWKV_NCCL_DP
        dp.reduce(params, kl, batch.batch, step + 1);
#endif
        for (float x : kl)
          if (!std::isfinite(x))
            throw std::runtime_error("nonfinite MTP loss");
        ++step;
        const float lr = schedule(step);
        double norm = params.update(lr, step, o.clip);
        tokens += batch.batch_tokens;
        if (progress)
          progress->record({step, e + 1, batch.end_row, counts, kl, norm, lr},
                           batch.batch_positions);
        if (o.save_every && step % o.save_every == 0)
          save(fs::path(o.output) / ("step-" + std::to_string(step)), step, tokens);
      }
      if (batch.exhausted || (o.max_steps && step >= o.max_steps))
        break;
    }
    if (o.max_steps && step >= o.max_steps)
      break;
  }
  if (!step)
    throw std::runtime_error("no MTP training targets");
  save(o.output, step, tokens);
  if (primary)
    std::cout << "saved " << o.output << "/mtp.safetensors" << std::endl;
}
} // namespace mtp_train

int main(int argc, char **argv) {
  try {
    const auto options = mtp_train::parse(argc, argv);
#ifdef RWKV_NCCL_DP
    // --check-data remains a single CPU-only pass, even in the DP binary.
    if (!options.check) {
      const int status = rwkv_dp::launch(options.devices);
      if (status >= 0)
        return status;
    }
#endif
    mtp_train::run(options);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << mtp_train::program_name << ": " << e.what() << '\n';
    return 1;
  }
}
