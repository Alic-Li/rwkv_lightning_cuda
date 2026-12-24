#define RWKV_STATE_TUNE_DEFAULT_VOCAB ""
#include "app/tune_modules/batch.hpp"
#include "app/tune_modules/options.hpp"
#include "bf16_model_fixture.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace rwkv_tune;

void require(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}

void near(double a, double b, double tol, const char *label) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol)
    throw std::runtime_error(std::string(label) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}

void test_lr_schedules() {
  // 1. Legacy exp schedule exact parity
  Options exp_opt;
  exp_opt.lr = 1.0e-3f;
  exp_opt.lr_final = 1.0e-4f;
  exp_opt.warmup_steps = 10;
  exp_opt.lr_schedule = "exp";
  near(compute_scheduled_lr(exp_opt, 1, 100), 1.0e-4f, 1e-7, "exp warmup 1");
  near(compute_scheduled_lr(exp_opt, 10, 100), 1.0e-3f, 1e-7, "exp warmup end");
  near(compute_scheduled_lr(exp_opt, 55, 100),
       std::sqrt(1.0e-3 * 1.0e-4), 1e-6, "exp midpoint");
  near(compute_scheduled_lr(exp_opt, 100, 100), 1.0e-4f, 1e-7, "exp end");

  // 2. WSD step-space: warmup -> constant plateau -> cosine decay
  Options wsd_opt = exp_opt;
  wsd_opt.lr_schedule = "wsd";
  wsd_opt.warmup_steps = 10;
  wsd_opt.stable_steps = 40;
  near(compute_scheduled_lr(wsd_opt, 5, 100), 5.0e-4f, 1e-7, "wsd warmup");
  near(compute_scheduled_lr(wsd_opt, 11, 100), 1.0e-3f, 1e-7, "wsd stable start");
  near(compute_scheduled_lr(wsd_opt, 50, 100), 1.0e-3f, 1e-7, "wsd stable end");
  near(compute_scheduled_lr(wsd_opt, 75, 100), 0.5f * (1.0e-3f + 1.0e-4f),
       1e-6, "wsd cosine midpoint");
  near(compute_scheduled_lr(wsd_opt, 100, 100), 1.0e-4f, 1e-7, "wsd end");

  // 3. WSD token-space progress hits lr_final at exact target_tokens
  Options tok_opt = wsd_opt;
  tok_opt.target_tokens = 10000;
  near(compute_scheduled_lr(tok_opt, 51, 999, 4000, 4000), 1.0e-3f, 1e-7,
       "wsd tok decay start");
  near(compute_scheduled_lr(tok_opt, 60, 999, 7000, 4000),
       0.5f * (1.0e-3f + 1.0e-4f), 1e-6, "wsd tok decay mid");
  near(compute_scheduled_lr(tok_opt, 70, 999, 10000, 4000), 1.0e-4f, 1e-7,
       "wsd tok decay exact end");
  near(compute_scheduled_lr(tok_opt, 70, 999, 9000, 10000), 1.0e-4f, 1e-7,
       "wsd tok decay_start >= target clamps to lr_final");

  // 4. WSD 1-sqrt schedule (warmup -> stable -> 1 - sqrt(progress)) + --lr-steps
  Options sqrt_opt = wsd_opt;
  sqrt_opt.lr_schedule = "wsd_1sqrt";
  sqrt_opt.lr_steps = 90; // decay spans steps 50..90 (40 steps)
  near(compute_scheduled_lr(sqrt_opt, 5, 9999), 5.0e-4f, 1e-7,
       "wsd_1sqrt warmup");
  near(compute_scheduled_lr(sqrt_opt, 50, 9999), 1.0e-3f, 1e-7,
       "wsd_1sqrt stable end");
  // progress = (60 - 50) / (90 - 50) = 0.25 -> 1 - sqrt(0.25) = 0.5
  near(compute_scheduled_lr(sqrt_opt, 60, 9999), 0.5f * (1.0e-3f + 1.0e-4f),
       1e-6, "wsd_1sqrt quarter-step midpoint with lr_steps");
  near(compute_scheduled_lr(sqrt_opt, 90, 9999), 1.0e-4f, 1e-7,
       "wsd_1sqrt lr_steps exact end");
  Options sqrt_tok = sqrt_opt;
  sqrt_tok.lr_steps = 0;
  sqrt_tok.target_tokens = 12000;
  // progress = (6000 - 4000) / (12000 - 4000) = 0.25 -> 1 - sqrt(0.25) = 0.5
  near(compute_scheduled_lr(sqrt_tok, 55, 9999, 6000, 4000),
       0.5f * (1.0e-3f + 1.0e-4f), 1e-6, "wsd_1sqrt token midpoint");
  near(compute_scheduled_lr(sqrt_tok, 70, 9999, 12000, 4000), 1.0e-4f, 1e-7,
       "wsd_1sqrt token exact end");

  // 5. Spike Guard threshold protects warmup / pre-history steps when abs_max > 0
  near(compute_spike_threshold(0.0f, 0.0f, 0, 10, 0.0), 0.0, 1e-9,
       "spike guard disabled");
  near(compute_spike_threshold(0.0f, 60.0f, 0, 10, 0.0), 60.0, 1e-9,
       "spike abs-only active from step 1");
  near(compute_spike_threshold(5.0f, 0.0f, 3, 10, 0.0), 0.0, 1e-9,
       "spike factor-only waits for min_hist");
  near(compute_spike_threshold(5.0f, 0.0f, 10, 10, 8.0), 40.0, 1e-9,
       "spike factor-only active once min_hist reached");
  near(compute_spike_threshold(5.0f, 60.0f, 0, 10, 0.0), 60.0, 1e-9,
       "spike abs_max must still guard warmup/pre-min-hist when factor > 0");
  near(compute_spike_threshold(5.0f, 60.0f, 9, 10, 4.0), 60.0, 1e-9,
       "spike abs_max active at hist_size = min_hist - 1");
  near(compute_spike_threshold(5.0f, 60.0f, 10, 10, 4.0), 60.0, 1e-9,
       "spike max(abs_max, factor*med) uses floor when factor*med < abs_max");
  near(compute_spike_threshold(5.0f, 60.0f, 10, 10, 20.0), 100.0, 1e-9,
       "spike max(abs_max, factor*med) uses relative when factor*med > abs_max");
}

void test_eval_buckets(const char *vocab) {
  namespace fs = std::filesystem;
  rwkv7_server::TrieTokenizer tokenizer;
  require(tokenizer.load(vocab) == rwkv7_server::kTokenizerSuccess, "vocab");
  const fs::path dir = fs::temp_directory_path() / "rwkv_eval_buckets_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  try {
    {
      std::ofstream f(dir / "pretrain.jsonl");
      f << R"({"text":"Hello world from pretrain bucket."})" << '\n';
    }
    {
      std::ofstream f(dir / "agent_tool.jsonl");
      f << R"({"segments":[{"text":"User: check","train":false},{"text":"ok","train":true,"weight":1.0,"end_target":0},{"text":"\n","train":false}]})"
        << '\n';
    }
    const auto buckets = load_eval_buckets(dir.string(), tokenizer, 64);
    require(buckets.size() == 2, "expected 2 sorted buckets");
    require(buckets[0].name == "agent_tool" && buckets[1].name == "pretrain",
            "buckets must be sorted alphabetically by stem");
    require(buckets[0].samples.size() == 1 &&
                buckets[0].samples[0].labels.back() == 0,
            "EOS label preserved in eval bucket");
    require(buckets[1].samples.size() == 1 &&
                buckets[1].samples[0].tokens.size() >= 2,
            "pretrain bucket loaded");

    // Single-file multi-bucket eval JSONL with optional per-row `"bucket"` tag
    const fs::path multi = dir / "combined_eval.jsonl";
    {
      std::ofstream f(multi);
      f << R"({"bucket":"pretrain","text":"Natural text anchor."})" << '\n';
      f << R"({"segments":[{"text":"User: hi","train":false},{"text":"ok","train":true}],"bucket":"chat_nothink"})"
        << '\n';
      f << R"({"text":"Untagged fallback sample."})" << '\n';
    }
    const auto single_buckets = load_eval_buckets(multi.string(), tokenizer, 64);
    require(single_buckets.size() == 3,
            "single-file multi-bucket eval must yield 3 sorted buckets");
    require(single_buckets[0].name == "chat_nothink" &&
                single_buckets[1].name == "eval" &&
                single_buckets[2].name == "pretrain",
            "single-file eval buckets must be sorted with 'eval' default");

    // Strict training reader (out_bucket == nullptr) must still reject extra fields.
    bool strict_rejected = false;
    try {
      rwkv7_state_tuning::JsonlTextReader strict_reader(multi.string());
      std::vector<rwkv7_state_tuning::TextSegment> segs;
      (void)strict_reader.next(segs);
    } catch (const std::runtime_error &) {
      strict_rejected = true;
    }
    require(strict_rejected,
            "training JsonlTextReader must still reject unknown 'bucket' key");
  } catch (...) {
    fs::remove_all(dir);
    throw;
  }
  fs::remove_all(dir);
}

void test_gpu_score_and_spike_guard() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cout << "[SKIP] no GPU available for score/spike-guard GPU check\n";
    return;
  }
  Bf16ModelFixture fix(/*layers=*/2);
  cudaStream_t stream = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "stream");
  auto view = fix.view;
  rwkv_bf16_training::DeviceBuffer<float> state;
  state.resize(static_cast<std::size_t>(view.layers) * view.heads * 64 * 64,
               "zero state");
  require(cudaMemsetAsync(state.p, 0, state.n * sizeof(float), stream) ==
              cudaSuccess,
          "zero state");

  // 1. Executor::score with lanes=2 and custom label_ids matches lanes=1 bit-for-bit
  const std::vector<int> tokens = {1, 2, 3, 4, 5, 6, 7};
  std::vector<int> labels = tokens;
  labels.back() = 0; // EOS override at final target
  rwkv_bf16_training::Executor exec1(view, 4, stream, /*lanes=*/1);
  rwkv_bf16_training::Executor exec2(view, 4, stream, /*lanes=*/2);
  const auto lp1 = exec1.score(view, tokens, state.p, 1.0f, &labels);
  const auto lp2 = exec2.score(view, tokens, state.p, 1.0f, &labels);
  const auto lp_no_eos = exec1.score(view, tokens, state.p, 1.0f, nullptr);
  require(lp1.size() == tokens.size() - 1 && lp2.size() == lp1.size(),
          "score output length");
  for (std::size_t i = 0; i < lp1.size(); ++i)
    near(lp1[i], lp2[i], 1e-4, "score lanes=1 vs lanes=2 parity");
  require(std::abs(lp1.back() - lp_no_eos.back()) > 1e-6,
          "custom label_ids EOS target must affect final logp");

  // Out-of-range label_ids must be rejected before GPU indexing.
  {
    std::vector<int> bad_labels = tokens;
    bad_labels.back() = view.vocab;
    bool threw = false;
    try {
      (void)exec1.score(view, tokens, state.p, 1.0f, &bad_labels);
    } catch (const std::out_of_range &) {
      threw = true;
    }
    require(threw, "score must reject out-of-range label_ids");
  }

  // allow_nonfinite_loss returns NaN cleanly instead of throwing (Spike Guard).
  {
    rwkv_bf16_training::DeviceBuffer<float> nan_state;
    nan_state.resize(state.n, "nan state");
    std::vector<float> h_nan(state.n, std::numeric_limits<float>::quiet_NaN());
    require(cudaMemcpyAsync(nan_state.p, h_nan.data(),
                            h_nan.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess,
            "upload nan state");
    const std::vector<float> wts(tokens.size(), 1.0f);
    rwkv_bf16_training::BackwardOptions strict_opts;
    bool threw = false;
    try {
      (void)exec1.backward(view, tokens, wts, nan_state.p, tokens.size() - 1,
                           1.0f, nullptr, nullptr, strict_opts);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    require(threw, "default backward must throw on non-finite loss");
    rwkv_bf16_training::BackwardOptions guard_opts;
    guard_opts.allow_nonfinite_loss = true;
    const float guarded_loss =
        exec1.backward(view, tokens, wts, nan_state.p, tokens.size() - 1, 1.0f,
                       nullptr, nullptr, guard_opts);
    require(std::isnan(guarded_loss),
            "allow_nonfinite_loss must return NaN instead of throwing");
  }

  // 2. Trainer::check_gradient catches injected NaN cleanly without crashing
  Json::Value cfg(Json::objectValue);
  cfg["method"] = "nora";
  cfg["initialization"] = "nora_init";
  cfg["training_dtype"] = "bfloat16";
  cfg["base_fingerprint"] = "unit-test-base";
  cfg["data_fingerprint"] = "unit-test-data";
  cfg["vocab_fingerprint"] = "unit-test-vocab";
  cfg["state_fingerprint"] = "zero";
  cfg["rank"] = 4;
  cfg["alpha"] = 4.0f;
  cfg["targets"] = "all";
  cfg["ctx"] = 16;
  cfg["chunk"] = 8;
  cfg["batch_size"] = 1;
  cfg["epochs"] = 1;
  cfg["lr"] = 1e-3f;
  cfg["lr_final"] = 1e-4f;
  cfg["warmup_steps"] = Json::UInt64(1);
  cfg["planned_steps"] = Json::UInt64(10);
  cfg["seed"] = Json::UInt64(1234);
  cfg["max_grad_norm"] = 1.0f;
  rwkv_bf16_miss::Trainer trainer(view, /*rank=*/4, /*alpha=*/4.0f, "all",
                                  /*time=*/8, cfg, stream);
  trainer.zero_gradient();
  double gnorm = -1.0;
  require(trainer.check_gradient(gnorm) && gnorm == 0.0,
          "zero gradient check must pass with norm 0");
  // Inject NaN into gradient buffer and verify check_gradient returns false cleanly
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  require(cudaMemcpyAsync(trainer.gradient_data(), &nan_val, sizeof(float),
                          cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "inject nan");
  require(!trainer.check_gradient(gnorm),
          "check_gradient must return false on NaN without throwing");
  {
    bool rejected = false;
    try {
      trainer.apply_update(1e-3f, 1, 1.0f,
                           std::numeric_limits<double>::quiet_NaN(), 1.0f);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "apply_update must reject non-finite grad_norm");
  }
  // Clear and apply damped update cleanly
  trainer.zero_gradient();
  const float one = 1.0f;
  require(cudaMemcpyAsync(trainer.gradient_data(), &one, sizeof(float),
                          cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "inject finite grad");
  require(trainer.check_gradient(gnorm) && std::abs(gnorm - 1.0) < 1e-5,
          "finite grad check");
  trainer.apply_update(1e-3f, 1, 1.0f, gnorm, 0.25f);
  require(cudaStreamSynchronize(stream) == cudaSuccess, "sync");

  // 3. Checkpoint extra_meta round-trip (optimizer_step, WSD token budget, Spike Guard)
  {
    namespace fs = std::filesystem;
    const fs::path ckpt_dir =
        fs::temp_directory_path() / "rwkv_tune_hardening_ckpt_test";
    fs::remove_all(ckpt_dir);
    try {
      Json::Value extra(Json::objectValue);
      extra["optimizer_step"] = Json::UInt64(72);
      extra["total_trained_tokens"] = Json::UInt64(750000);
      extra["decay_start_tokens"] = Json::UInt64(500000);
      extra["decay_start_recorded"] = true;
      extra["spikes_total"] = Json::UInt64(3);
      trainer.checkpoint(ckpt_dir.string(), 75, 2, 150, state.p, state.n,
                         &extra);
      std::uint64_t r_step = 0, r_row = 0;
      int r_epoch = 0;
      Json::Value loaded_extra;
      trainer.resume(ckpt_dir.string(), r_step, r_epoch, r_row, state.p,
                     state.n, &loaded_extra);
      require(r_step == 75 && r_epoch == 2 && r_row == 150,
              "resume core progress mismatch");
      require(loaded_extra["optimizer_step"].asUInt64() == 72 &&
                  loaded_extra["total_trained_tokens"].asUInt64() == 750000 &&
                  loaded_extra["decay_start_tokens"].asUInt64() == 500000 &&
                  loaded_extra["decay_start_recorded"].asBool() &&
                  loaded_extra["spikes_total"].asUInt64() == 3,
              "resume session extra_meta mismatch");
    } catch (...) {
      fs::remove_all(ckpt_dir);
      throw;
    }
    fs::remove_all(ckpt_dir);
  }

  // 4. Decoupled AdamW weight_decay decays adapter factors under zero gradient,
  //    while keeping pretrained native gates strictly un-decayed (wd = 0).
  {
    auto view_wd = fix.view;
    Json::Value wd_cfg = cfg;
    wd_cfg["native_gates"] = "w";
    wd_cfg["lr_gate_mult"] = 1.0f;
    wd_cfg["weight_decay"] = 0.5f;
    rwkv_bf16_miss::Trainer wd_trainer(view_wd, /*rank=*/4, /*alpha=*/4.0f,
                                       "all", /*time=*/8, wd_cfg, stream);
    std::vector<uint16_t> before(wd_trainer.forward_size());
    require(cudaMemcpyAsync(before.data(), wd_trainer.forward_data(),
                            before.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess,
            "download wd before");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync wd before");
    wd_trainer.zero_gradient();
    wd_trainer.apply_update(/*lr=*/0.1f, /*step=*/1, /*max_grad_norm=*/1.0f,
                            /*grad_norm=*/0.0, /*extra_scale=*/1.0f);
    std::vector<uint16_t> after(wd_trainer.forward_size());
    require(cudaMemcpyAsync(after.data(), wd_trainer.forward_data(),
                            after.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess,
            "download wd after");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync wd after");

    // Adapter A slice is non-zero at init and must shrink by ~(1 - 0.1 * 0.5) = 0.95.
    const auto &t0 = wd_trainer.targets().front();
    const std::size_t a_begin = t0.a_offset;
    const std::size_t a_end = a_begin + static_cast<std::size_t>(t0.rank) * t0.in;
    double norm_before = 0.0, norm_after = 0.0;
    for (std::size_t i = a_begin; i < a_end; ++i) {
      const float fb = to_float(*reinterpret_cast<const bf16 *>(&before[i]));
      const float fa = to_float(*reinterpret_cast<const bf16 *>(&after[i]));
      norm_before += double(fb) * fb;
      norm_after += double(fa) * fa;
    }
    require(norm_before > 0.0, "adapter A init norm must be positive");
    near(std::sqrt(norm_after / norm_before), 0.95, 1e-2,
         "decoupled AdamW weight_decay ratio on adapter A");

    // Pretrained native gate tail (after all adapter targets) must stay exact.
    const auto &tlast = wd_trainer.targets().back();
    const std::size_t native_begin =
        tlast.a_offset + static_cast<std::size_t>(tlast.rank) * tlast.in;
    require(native_begin < before.size(), "expected native gate weights");
    for (std::size_t i = native_begin; i < before.size(); ++i) {
      require(before[i] == after[i],
              "pretrained native gates must not be decayed by adapter weight_decay");
    }
  }
  (void)cudaStreamDestroy(stream);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected vocab path");
    test_lr_schedules();
    test_eval_buckets(argv[1]);
    test_gpu_score_and_spike_guard();
    std::cout << "[PASS] tune_hardening_test (WSD/Cosine LR, eval buckets, "
                 "multi-lane score+EOS, NaN-safe spike guard)\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
