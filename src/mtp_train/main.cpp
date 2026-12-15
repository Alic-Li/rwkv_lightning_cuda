#include "batch.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/version.hpp"
#include "windows.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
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

struct Options {
  std::string model, mtp, data, output, vocab;
  int ctx = 32768, chunk = 512, batch = 1, epochs = 1, max_steps = 0,
      save_every = 0;
  float lr = 1e-5f, clip = 1.f;
  bool check = false;
};

void usage() {
  std::cout
      << R"(rwkv_mtp_train --model BASE.pth --mtp-init MTP.safetensors --data TRAIN.jsonl --output DIR
  Frozen G1l 7.2B BF16 teacher, shared OpenMOSE v1 drafter, fixed K=3 and window=512.
  --vocab PATH           RWKV vocabulary (defaults to the bundled file)
  --version, -v          print the version and exit
  --ctx N                maximum positions per JSONL row (32768)
  --chunk N              backbone prefill rows per call (512)
  --batch-size N         samples accumulated per AdamW update (1)
  --lr X                 constant learning rate (1e-5)
  --max-grad-norm X      global gradient clipping, 0 disables (1)
  --epochs N             dataset passes (1)
  --max-steps N          stop after N updates, 0 for all (0)
  --save-every N         export step-N/ every N updates (0)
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
      std::exit(rwkv::print_version("rwkv_mtp_train"));
    if (arg == "--help" || arg == "-h") {
      usage();
      std::exit(0);
    }
    if (arg == "--check-data") {
      o.check = true;
      continue;
    }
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
    else if (arg == "--ctx")
      o.ctx = integer();
    else if (arg == "--chunk")
      o.chunk = integer();
    else if (arg == "--batch-size")
      o.batch = integer();
    else if (arg == "--epochs")
      o.epochs = integer();
    else if (arg == "--max-steps")
      o.max_steps = integer();
    else if (arg == "--save-every")
      o.save_every = integer();
    else if (arg == "--lr")
      o.lr = number();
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
void check_data(const Options &o,
                const rwkv7_server::TrieTokenizer &tokenizer) {
  rwkv_tune::BatchReader reader(o.data, tokenizer, o.batch, o.ctx, 0);
  Counts total{};
  size_t longest = 0, trained = 0, rows = 0, rkl = 0, skipped = 0;
  while (true) {
    auto batch = reader.next();
    skipped += batch.skipped_rows;
    for (const auto &s : batch.batch) {
      add(total, validate(s));
      ++rows;
      rkl += s.has_rkl;
      longest = std::max(longest, s.tokens.size());
    }
    trained += batch.batch_tokens;
    if (batch.exhausted)
      break;
  }
  std::cout << "rows=" << rows << " skipped=" << skipped
            << " longest_after_trim=" << longest << " trained=" << trained
            << " rows_with_ignored_teacher_logp=" << rkl
            << " targets=" << total[0] << "," << total[1] << "," << total[2]
            << std::endl;
  if (!total[0])
    throw std::runtime_error("no MTP training targets");
}

struct Teacher {
  FrozenModelView view;
  Executor executor;
  DeviceBuffer<float> initial, mask;
  DeviceBuffer<bf16> features;
  int chunk;
  Teacher(const FrozenModelView &m, int time)
      : view(m), executor(m, time, nullptr), chunk(time) {
    initial.resize(size_t(Layers) * C * HeadSize, "teacher WKV");
    initial.zero("reset WKV");
  }
  void train(const rwkv_tune::Sample &s, Drafter &drafter, Counts counts) {
    const int n = int(s.tokens.size()) - 1;
    const size_t plane = size_t(n) * C;
    if (features.n < plane * 4)
      features.resize(plane * 4, "frozen teacher features");
    if (mask.n < s.weights.size())
      mask.resize(s.weights.size(), "KL weights");
    gpu_check(cudaMemcpy(mask.p, s.weights.data(),
                         s.weights.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              "upload mask");
    auto at = [&](int i) {
      bf16 *base = features.p + size_t(i) * C;
      return ForwardFeatures{FirstTap,     SecondTap,        base,
                             base + plane, base + 2 * plane, base + 3 * plane};
    };
    executor.reset(initial.p);
    for (int i = 0; i < n; i += chunk) {
      int size = std::min(chunk, n - i);
      if (std::any_of(s.weights.begin() + i, s.weights.begin() + i + size,
                      [](float w) { return w > 0; }))
        executor.prefill_features(view, s.tokens.data() + i, size, at(i));
      else
        executor.prefill(view, s.tokens.data() + i, size, LogitsMode::None);
    }
    runs(s.weights, [&](int start, int end) {
      tiles(start, end, [&](int first, int rows, int skip, int available) {
        drafter.train(at(first), rows, skip, available, mask.p + first, counts,
                      first - start);
      });
    });
  }
};

void run(const Options &o) {
  rwkv7_server::TrieTokenizer tokenizer;
  if (tokenizer.load(o.vocab) != rwkv7_server::kTokenizerSuccess)
    throw std::runtime_error("cannot load vocabulary: " + o.vocab);
  if (o.check) {
    check_data(o, tokenizer);
    return;
  }
  if (fs::exists(fs::path(o.output) / "mtp.safetensors") ||
      fs::exists(fs::path(o.output) / "mtp.json"))
    throw std::runtime_error(
        "output contains an MTP export, choose a new directory");
  fs::create_directories(o.output);
  Weights params(o.mtp);
  Model model(o.model);
  auto m = model.state_tuning_model_view();
  if (m.channels != C || m.vocab != V || m.layers != Layers ||
      m.heads * HeadSize != C)
    throw std::invalid_argument("expected G1l 7.2B backbone");
  Teacher teacher(m, std::min(o.chunk, o.ctx));
  Drafter drafter(params, m.head_weight_orig);
  std::cout << "BF16 frozen backbone K=" << K << " taps=" << FirstTap << ","
            << SecondTap << " window=" << Window << " params=" << params.value.n
            << " loss=teacher-kl"
            << " scalar_teacher_logp=ignored" << std::endl;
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
        drafter.reset();
        for (auto &s : batch.batch)
          if (targets(s.weights)[0])
            teacher.train(s, drafter, counts);
        auto kl = drafter.losses();
        for (float x : kl)
          if (!std::isfinite(x))
            throw std::runtime_error("nonfinite MTP loss");
        double norm = params.update(o.lr, ++step, o.clip);
        tokens += batch.batch_tokens;
        std::cout << "step=" << step << " epoch=" << e + 1
                  << " row=" << batch.end_row << " targets=" << counts[0] << ","
                  << counts[1] << "," << counts[2] << " kl=" << kl[0] << ","
                  << kl[1] << "," << kl[2]
                  << " loss=" << (kl[0] + kl[1] + kl[2]) / K
                  << " grad_norm=" << norm << std::endl;
        if (o.save_every && step % o.save_every == 0)
          params.save(
              (fs::path(o.output) / ("step-" + std::to_string(step))).string(),
              model.base_fingerprint(), step, tokens);
      }
      if (batch.exhausted || (o.max_steps && step >= o.max_steps))
        break;
    }
    if (o.max_steps && step >= o.max_steps)
      break;
  }
  if (!step)
    throw std::runtime_error("no MTP training targets");
  params.save(o.output, model.base_fingerprint(), step, tokens);
  std::cout << "saved " << o.output << "/mtp.safetensors" << std::endl;
}
} // namespace mtp_train

int main(int argc, char **argv) {
  try {
    mtp_train::run(mtp_train::parse(argc, argv));
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "rwkv_mtp_train: " << e.what() << '\n';
    return 1;
  }
}
