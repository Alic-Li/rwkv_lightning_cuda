#define RWKV_STATE_TUNE_DEFAULT_VOCAB ""
#include "app/tune_modules/batch.hpp"
#include "app/tune_modules/options.hpp"
#include "bf16_model_fixture.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include <cmath>
#include <cstdlib>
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
  // Exp schedule with explicit --target-tokens uses exact token-space decay.
  Options exp_tok = exp_opt;
  exp_tok.target_tokens = 10000;
  near(compute_scheduled_lr(exp_tok, 11, 999, 4000, 4000), 1.0e-3f, 1e-7,
       "exp tok decay start");
  near(compute_scheduled_lr(exp_tok, 20, 999, 7000, 4000),
       std::sqrt(1.0e-3 * 1.0e-4), 1e-6, "exp tok decay mid");
  near(compute_scheduled_lr(exp_tok, 30, 999, 10000, 4000), 1.0e-4f, 1e-7,
       "exp tok decay exact end");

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

  // 6. SpikeGuardState: transient spike immunity + regime shift deadlock escape
  {
    Options sg_opt;
    sg_opt.warmup_steps = 0;
    sg_opt.grad_spike_factor = 5.0f;
    sg_opt.grad_spike_abs_max = 0.0f;
    sg_opt.grad_spike_mode = "skip";
    sg_opt.grad_spike_max_consecutive = 8;

    SpikeGuardState sg;
    double med = 0.0;
    for (std::uint64_t step = 1; step <= 50; ++step) {
      const auto dec = sg.decide(sg_opt, true, 1.0, med);
      require(dec == 0, "baseline steps must be normal");
      sg.record_outcome(sg_opt, dec, true, 1.0, step);
    }
    near(sg.rolling_median(), 1.0, 1e-9, "baseline median");
    // Transient 3-step burst followed by normal step must not pollute history.
    for (int k = 0; k < 3; ++k) {
      const auto dec = sg.decide(sg_opt, true, 100.0, med);
      require(dec == 1, "transient spike must skip");
      sg.record_outcome(sg_opt, dec, true, 100.0, 51);
    }
    require(sg.decide(sg_opt, true, 1.0, med) == 0, "recovery after burst");
    sg.record_outcome(sg_opt, 0, true, 1.0, 51);
    near(sg.rolling_median(), 1.0, 1e-9,
         "transient skipped burst must not pollute rolling median");
    // NaN skips must never enter history even before a forced escape.
    for (int k = 0; k < 4; ++k) {
      const auto dec = sg.decide(sg_opt, false,
                                 std::numeric_limits<double>::quiet_NaN(), med);
      require(dec == 1, "non-finite grad must skip");
      sg.record_outcome(sg_opt, dec, false,
                        std::numeric_limits<double>::quiet_NaN(), 52);
    }
    // Permanent regime shift from 1.0 -> 10.0 must adapt and exit skip/damp cycle.
    bool escaped = false;
    std::uint64_t opt_step = 52;
    for (int iter = 0; iter < 50; ++iter) {
      const auto dec = sg.decide(sg_opt, true, 10.0, med);
      sg.record_outcome(sg_opt, dec, true, 10.0, opt_step);
      if (dec != 1)
        ++opt_step;
      if (dec == 0) {
        escaped = true;
        break;
      }
    }
    require(escaped, "skip-mode Spike Guard must escape regime-shift deadlock");
    near(sg.rolling_median(), 10.0, 1e-9, "adapted skip-mode rolling median");

    // Damp mode must also adapt cleanly to permanent regime shifts.
    Options damp_opt = sg_opt;
    damp_opt.grad_spike_mode = "damp";
    SpikeGuardState sg_damp;
    for (std::uint64_t step = 1; step <= 50; ++step) {
      const auto dec = sg_damp.decide(damp_opt, true, 1.0, med);
      require(dec == 0, "damp baseline normal");
      sg_damp.record_outcome(damp_opt, dec, true, 1.0, step);
    }
    // Single transient spike in damp mode must not shift rolling median.
    require(sg_damp.decide(damp_opt, true, 100.0, med) == 2, "damp transient");
    sg_damp.record_outcome(damp_opt, 2, true, 100.0, 51);
    near(sg_damp.rolling_median(), 1.0, 1e-9,
         "single damped transient spike must not shift median");
    bool damp_escaped = false;
    for (int iter = 0; iter < 40; ++iter) {
      const auto dec = sg_damp.decide(damp_opt, true, 10.0, med);
      sg_damp.record_outcome(damp_opt, dec, true, 10.0, 52 + iter);
      if (dec == 0) {
        damp_escaped = true;
        break;
      }
    }
    require(damp_escaped, "damp-mode Spike Guard must escape regime shift");

    // Mid-skip-streak save/restore with pending_spike_norms must match
    // uninterrupted Spike Guard history and subsequent decisions identically.
    SpikeGuardState sg_unint;
    for (std::uint64_t step = 1; step <= 20; ++step) {
      const auto dec = sg_unint.decide(sg_opt, true, 1.0, med);
      sg_unint.record_outcome(sg_opt, dec, true, 1.0, step);
    }
    for (int k = 0; k < 4; ++k) {
      const auto dec = sg_unint.decide(sg_opt, true, 10.0, med);
      require(dec == 1, "mid-streak spike skips");
      sg_unint.record_outcome(sg_opt, dec, true, 10.0, 21);
    }
    SpikeGuardState sg_resumed;
    sg_resumed.gnorm_hist = sg_unint.gnorm_hist;
    sg_resumed.pending_spike_norms = sg_unint.pending_spike_norms;
    sg_resumed.consecutive_spikes = sg_unint.consecutive_spikes;
    sg_resumed.spikes_total = sg_unint.spikes_total;
    for (int iter = 0; iter < 15; ++iter) {
      double m1 = 0.0, m2 = 0.0;
      const auto d1 = sg_unint.decide(sg_opt, true, 10.0, m1);
      const auto d2 = sg_resumed.decide(sg_opt, true, 10.0, m2);
      require(d1 == d2, "resumed pending_spike_norms decision mismatch");
      near(m1, m2, 1e-12, "resumed pending_spike_norms median mismatch");
      sg_unint.record_outcome(sg_opt, d1, true, 10.0, 21 + iter);
      sg_resumed.record_outcome(sg_opt, d2, true, 10.0, 21 + iter);
      require(sg_unint.gnorm_hist == sg_resumed.gnorm_hist &&
                  sg_unint.pending_spike_norms ==
                      sg_resumed.pending_spike_norms,
              "resumed pending_spike_norms history mismatch");
    }
  }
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
      f << R"({"segments":[{"text":"User: no","train":false},{"text":"bad","train":true,"weight":-0.5}],"bucket":"ul_only"})"
        << '\n';
      f << R"({"text":"Untagged fallback sample."})" << '\n';
    }
    const auto single_buckets = load_eval_buckets(multi.string(), tokenizer, 64);
    require(single_buckets.size() == 3,
            "single-file multi-bucket eval must exclude negative-only UL buckets");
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
      Json::Value extra_clean(Json::objectValue);
      extra_clean["optimizer_step"] = Json::UInt64(75);
      const fs::path ckpt_dir_v1 =
          fs::temp_directory_path() / "rwkv_tune_hardening_ckpt_v1";
      fs::remove_all(ckpt_dir_v1);
      trainer.checkpoint(ckpt_dir_v1.string(), 75, 2, 150, state.p, state.n,
                         &extra_clean);
      Json::Value meta_v1;
      {
        std::ifstream mf(ckpt_dir_v1 / "checkpoint.json");
        mf >> meta_v1;
      }
      require(meta_v1["format_version"].asInt() == 1 &&
                  meta_v1["config"]["planned_steps"].asUInt64() == 10 &&
                  meta_v1["scheduler"].asUInt64() == 10,
              "unskipped/unreshaped checkpoint must keep format_version 1");
      fs::remove_all(ckpt_dir_v1);

      Json::Value extra(Json::objectValue);
      extra["optimizer_step"] = Json::UInt64(72);
      extra["total_trained_tokens"] = Json::UInt64(750000);
      extra["decay_start_tokens"] = Json::UInt64(500000);
      extra["decay_start_recorded"] = true;
      extra["spikes_total"] = Json::UInt64(3);
      Json::Value pending_arr(Json::arrayValue);
      pending_arr.append(12.5);
      pending_arr.append(14.0);
      extra["pending_spike_norms"] = pending_arr;
      trainer.checkpoint(ckpt_dir.string(), 75, 2, 150, state.p, state.n,
                         &extra);
      Json::Value meta_v2;
      {
        std::ifstream mf(ckpt_dir / "checkpoint.json");
        mf >> meta_v2;
      }
      require(meta_v2["format_version"].asInt() == 2,
              "diverged optimizer_step checkpoint must use format_version 2");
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
                  loaded_extra["spikes_total"].asUInt64() == 3 &&
                  loaded_extra["pending_spike_norms"].isArray() &&
                  loaded_extra["pending_spike_norms"].size() == 2 &&
                  loaded_extra["pending_spike_norms"][0].asDouble() == 12.5 &&
                  loaded_extra["pending_spike_norms"][1].asDouble() == 14.0,
              "resume session extra_meta mismatch");
      // Verify set_planned_steps keeps launch config identity unchanged while
      // storing the effective horizon in scheduler under format_version 2.
      const fs::path ckpt_dir2 =
          fs::temp_directory_path() / "rwkv_tune_hardening_ckpt_test2";
      const fs::path ckpt_dir3 =
          fs::temp_directory_path() / "rwkv_tune_hardening_ckpt_test3";
      fs::remove_all(ckpt_dir2);
      fs::remove_all(ckpt_dir3);
      trainer.set_planned_steps(321);
      trainer.checkpoint(ckpt_dir2.string(), 76, 2, 152, state.p, state.n,
                         &extra);
      Json::Value meta2;
      {
        std::ifstream mf(ckpt_dir2 / "checkpoint.json");
        mf >> meta2;
      }
      require(meta2["format_version"].asInt() == 2 &&
                  meta2["config"]["planned_steps"].asUInt64() == 10 &&
                  meta2["scheduler"].asUInt64() == 321,
              "set_planned_steps must preserve config identity and record scheduler=321 in v2");

      // Resume with unchanged launch config and NO RWKV_ALLOW_BATCH_RESHAPE=1:
      // must succeed, restore planned_steps()==321, and preserve scheduler=321.
#ifdef _WIN32
      _putenv_s("RWKV_ALLOW_BATCH_RESHAPE", "");
#else
      unsetenv("RWKV_ALLOW_BATCH_RESHAPE");
#endif
      auto view_res = fix.view;
      rwkv_bf16_miss::Trainer tr_res(view_res, 4, 4.0f, "all", 8, cfg, stream);
      std::uint64_t r2_step = 0, r2_row = 0;
      int r2_epoch = 0;
      tr_res.resume(ckpt_dir2.string(), r2_step, r2_epoch, r2_row, state.p,
                    state.n, &loaded_extra);
      require(tr_res.planned_steps() == 321,
              "resume without reshape waiver must restore saved scheduler horizon");
      tr_res.checkpoint(ckpt_dir3.string(), 77, 2, 154, state.p, state.n,
                        &extra);
      Json::Value meta3;
      {
        std::ifstream mf(ckpt_dir3 / "checkpoint.json");
        mf >> meta3;
      }
      require(meta3["format_version"].asInt() == 2 &&
                  meta3["config"]["planned_steps"].asUInt64() == 10 &&
                  meta3["scheduler"].asUInt64() == 321,
              "subsequent checkpoint must keep config identity and scheduler=321");

      // Unsupported format_version == 3 must be rejected.
      meta3["format_version"] = 3;
      {
        std::ofstream mf(ckpt_dir3 / "checkpoint.json", std::ios::trunc);
        mf << meta3;
      }
      bool rejected_v3 = false;
      try {
        tr_res.resume(ckpt_dir3.string(), r2_step, r2_epoch, r2_row, state.p,
                      state.n, &loaded_extra);
      } catch (const std::runtime_error &) {
        rejected_v3 = true;
      }
      require(rejected_v3, "resume must reject unsupported format_version 3");
      fs::remove_all(ckpt_dir2);
      fs::remove_all(ckpt_dir3);
    } catch (...) {
      fs::remove_all(ckpt_dir);
      throw;
    }
    fs::remove_all(ckpt_dir);
  }

  // 3b. Spike Guard extra_scale=0.25 must genuinely damp step magnitude on
  //     AdamW (cold start t=1 AND steady-state aligned/opposing spikes) and Muon,
  //     and Adam/Muon kernels must reject lr * weight_decay >= 1.0.
  {
    auto download_f32 = [&](const float *p, std::size_t n) {
      std::vector<float> h(n);
      require(cudaMemcpyAsync(h.data(), p, n * sizeof(float),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess,
              "download f32");
      require(cudaStreamSynchronize(stream) == cudaSuccess, "sync f32");
      return h;
    };
    auto download_bf16_f32 = [&](const bf16 *p, std::size_t n) {
      std::vector<uint16_t> raw(n);
      require(cudaMemcpyAsync(raw.data(), p, n * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess,
              "download bf16");
      require(cudaStreamSynchronize(stream) == cudaSuccess, "sync bf16");
      std::vector<float> out(n);
      for (std::size_t i = 0; i < n; ++i)
        out[i] = to_float(*reinterpret_cast<const bf16 *>(&raw[i]));
      return out;
    };

    // Cold-start t=1 AdamW damping via Trainer::apply_update
    auto view_u = fix.view, view_d = fix.view;
    rwkv_bf16_miss::Trainer tr_u(view_u, 4, 4.0f, "all", 8, cfg, stream);
    rwkv_bf16_miss::Trainer tr_d(view_d, 4, 4.0f, "all", 8, cfg, stream);
    const auto w0 = download_bf16_f32(tr_u.forward_data(), tr_u.forward_size());
    std::vector<float> g1(tr_u.gradient_size(), 0.0f);
    for (std::size_t i = 0; i < 64 && i < g1.size(); ++i)
      g1[i] = 0.5f;
    require(cudaMemcpyAsync(tr_u.gradient_data(), g1.data(),
                            g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                            stream) == cudaSuccess,
            "upload g1 u");
    require(cudaMemcpyAsync(tr_d.gradient_data(), g1.data(),
                            g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                            stream) == cudaSuccess,
            "upload g1 d");
    double gn_u = 0.0, gn_d = 0.0;
    require(tr_u.check_gradient(gn_u) && tr_d.check_gradient(gn_d), "check g1");
    tr_u.apply_update(0.08f, 1, 100.0f, gn_u, 1.0f);
    tr_d.apply_update(0.08f, 1, 100.0f, gn_d, 0.25f);
    const auto wu1 = download_bf16_f32(tr_u.forward_data(), tr_u.forward_size());
    const auto wd1 = download_bf16_f32(tr_d.forward_data(), tr_d.forward_size());
    double du1 = 0.0, dd1 = 0.0;
    for (std::size_t i = 0; i < 64 && i < w0.size(); ++i) {
      du1 += std::pow(double(wu1[i] - w0[i]), 2);
      dd1 += std::pow(double(wd1[i] - w0[i]), 2);
    }
    near(std::sqrt(dd1) / std::sqrt(du1), 0.25, 0.03,
         "t=1 AdamW Spike Guard damp ratio");

    // Steady-state AdamW (t=6) under opposing spike must also be damped ~0.25x.
    for (std::uint64_t s = 2; s <= 5; ++s) {
      require(cudaMemcpyAsync(tr_u.gradient_data(), g1.data(),
                              g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                              stream) == cudaSuccess,
              "upload steady u");
      require(cudaMemcpyAsync(tr_d.gradient_data(), g1.data(),
                              g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                              stream) == cudaSuccess,
              "upload steady d");
      tr_u.apply_update(0.08f, s, 100.0f, gn_u, 1.0f);
      tr_d.apply_update(0.08f, s, 100.0f, gn_d, 1.0f);
    }
    // Reset tr_d to identical state as tr_u via separate pair for clean A/B.
    auto view_s1 = fix.view, view_s2 = fix.view;
    rwkv_bf16_miss::Trainer ts_u(view_s1, 4, 4.0f, "all", 8, cfg, stream);
    rwkv_bf16_miss::Trainer ts_d(view_s2, 4, 4.0f, "all", 8, cfg, stream);
    for (std::uint64_t s = 1; s <= 5; ++s) {
      require(cudaMemcpyAsync(ts_u.gradient_data(), g1.data(),
                              g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                              stream) == cudaSuccess,
              "upload ts_u");
      require(cudaMemcpyAsync(ts_d.gradient_data(), g1.data(),
                              g1.size() * sizeof(float), cudaMemcpyHostToDevice,
                              stream) == cudaSuccess,
              "upload ts_d");
      ts_u.apply_update(0.08f, s, 100.0f, gn_u, 1.0f);
      ts_d.apply_update(0.08f, s, 100.0f, gn_d, 1.0f);
    }
    const auto w_pre = download_bf16_f32(ts_u.forward_data(), ts_u.forward_size());
    std::vector<float> g_opp(ts_u.gradient_size(), 0.0f);
    for (std::size_t i = 0; i < 64 && i < g_opp.size(); ++i)
      g_opp[i] = -0.5f;
    require(cudaMemcpyAsync(ts_u.gradient_data(), g_opp.data(),
                            g_opp.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess,
            "upload opp u");
    require(cudaMemcpyAsync(ts_d.gradient_data(), g_opp.data(),
                            g_opp.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess,
            "upload opp d");
    ts_u.apply_update(0.08f, 6, 100.0f, gn_u, 1.0f);
    ts_d.apply_update(0.08f, 6, 100.0f, gn_d, 0.25f);
    const auto w_post_u = download_bf16_f32(ts_u.forward_data(), ts_u.forward_size());
    const auto w_post_d = download_bf16_f32(ts_d.forward_data(), ts_d.forward_size());
    double du6 = 0.0, dd6 = 0.0;
    for (std::size_t i = 0; i < 64 && i < w_pre.size(); ++i) {
      du6 += std::pow(double(w_post_u[i] - w_pre[i]), 2);
      dd6 += std::pow(double(w_post_d[i] - w_pre[i]), 2);
    }
    const double ratio6 = std::sqrt(dd6) / std::sqrt(du6);
    require(ratio6 > 0.15 && ratio6 < 0.35,
            "steady-state opposing AdamW Spike Guard damp must shrink step ~4x");

    // Muon damping check + lr * weight_decay >= 1.0 rejection on Adam & Muon.
    rwkv_bf16_training::DeviceBuffer<float> mp1, mg1, mm1, mp2, mg2, mm2, mv2;
    mp1.resize(4096, "mp1");
    mg1.resize(4096, "mg1");
    mm1.resize(4096, "mm1");
    mp2.resize(4096, "mp2");
    mg2.resize(4096, "mg2");
    mm2.resize(4096, "mm2");
    mv2.resize(4096, "mv2");
    std::vector<float> h_zero(4096, 0.0f), h_g(4096);
    for (int i = 0; i < 4096; ++i)
      h_g[i] = std::sin(0.13f * i) + 0.25f;
    for (auto *buf : {mp1.p, mm1.p, mp2.p, mm2.p, mv2.p})
      require(cudaMemcpyAsync(buf, h_zero.data(), 4096 * sizeof(float),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "zero muon buf");
    require(cudaMemcpyAsync(mg1.p, h_g.data(), 4096 * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess,
            "upload mg1");
    require(cudaMemcpyAsync(mg2.p, h_g.data(), 4096 * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess,
            "upload mg2");
    rwkv_bf16_training::MuonConfig mc_u;
    mc_u.learning_rate = 0.04f;
    mc_u.grad_scale = 1.0f;
    rwkv_bf16_training::MuonConfig mc_d = mc_u;
    mc_d.learning_rate = 0.04f * 0.25f;
    mc_d.grad_scale = 0.25f;
    rwkv_bf16_training::muon_update_state_f32(stream, mp1.p, mg1.p, mm1.p, 4096,
                                              mc_u, true);
    rwkv_bf16_training::muon_update_state_f32(stream, mp2.p, mg2.p, mm2.p, 4096,
                                              mc_d, true);
    const auto p_mu_u = download_f32(mp1.p, 4096);
    const auto p_mu_d = download_f32(mp2.p, 4096);
    double mu_nu = 0.0, mu_nd = 0.0;
    for (int i = 0; i < 4096; ++i) {
      mu_nu += double(p_mu_u[i]) * p_mu_u[i];
      mu_nd += double(p_mu_d[i]) * p_mu_d[i];
    }
    near(std::sqrt(mu_nd) / std::sqrt(mu_nu), 0.25, 1e-4,
         "Muon damped step norm must be exact 0.25x");

    bool adam_rejected = false;
    try {
      rwkv_bf16_training::AdamConfig bad_adam;
      bad_adam.learning_rate = 1.0f;
      bad_adam.weight_decay = 1.0f;
      rwkv_bf16_training::adam_update_state_f32(stream, mp2.p, mg2.p, mm2.p,
                                                mv2.p, 4096, 1, bad_adam, true);
    } catch (const std::invalid_argument &) {
      adam_rejected = true;
    }
    require(adam_rejected, "adam_update_state_f32 must reject lr * wd >= 1.0");
    bool muon_rejected = false;
    try {
      rwkv_bf16_training::MuonConfig bad_muon;
      bad_muon.learning_rate = 1.0f;
      bad_muon.weight_decay = 1.5f;
      rwkv_bf16_training::muon_update_state_f32(stream, mp2.p, mg2.p, mm2.p,
                                                4096, bad_muon, true);
    } catch (const std::invalid_argument &) {
      muon_rejected = true;
    }
    require(muon_rejected, "muon_update_state_f32 must reject lr * wd >= 1.0");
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
    // layer_grad_range(L - 1) must stop at adapter_end (not leak native gates).
    const auto last_range = wd_trainer.layer_grad_range(view_wd.layers - 1);
    require(last_range.first + last_range.second == native_begin,
            "layer_grad_range(L-1) must not overlap native gate gradients");
    for (std::size_t i = native_begin; i < before.size(); ++i) {
      require(before[i] == after[i],
              "pretrained native gates must not be decayed by adapter weight_decay");
    }

    // Ortho-LoRA with lr_a_mult=2.0 must apply identical (1 - lr * wd) decay
    // to A (NOT 2x decay), and Spike Guard damp (extra_scale=0.25) must damp
    // weight decay to (1 - 0.25 * lr * wd).
    auto view_ortho = fix.view;
    Json::Value ortho_wd = cfg;
    ortho_wd["lora_init"] = "ortho";
    ortho_wd["lr_a_mult"] = 2.0f;
    ortho_wd["weight_decay"] = 0.5f;
    rwkv_bf16_miss::Trainer ortho_tr(view_ortho, 4, 4.0f, "all", 8, ortho_wd,
                                     stream);
    std::vector<uint16_t> ob0(ortho_tr.forward_size()),
        ob1(ortho_tr.forward_size()), ob2(ortho_tr.forward_size());
    require(cudaMemcpyAsync(ob0.data(), ortho_tr.forward_data(),
                            ob0.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess,
            "download ortho before");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync ob0");
    ortho_tr.zero_gradient();
    ortho_tr.apply_update(/*lr=*/0.1f, /*step=*/1, /*max_grad_norm=*/1.0f,
                          /*grad_norm=*/0.0, /*extra_scale=*/1.0f);
    require(cudaMemcpyAsync(ob1.data(), ortho_tr.forward_data(),
                            ob1.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess,
            "download ortho after 1");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync ob1");
    ortho_tr.apply_update(/*lr=*/0.1f, /*step=*/2, /*max_grad_norm=*/1.0f,
                          /*grad_norm=*/0.0, /*extra_scale=*/0.25f);
    require(cudaMemcpyAsync(ob2.data(), ortho_tr.forward_data(),
                            ob2.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream) == cudaSuccess,
            "download ortho after 2");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync ob2");
    const auto &ot0 = ortho_tr.targets().front();
    const std::size_t oa_begin = ot0.a_offset;
    const std::size_t oa_end =
        oa_begin + static_cast<std::size_t>(ot0.rank) * ot0.in;
    double n0 = 0.0, n1 = 0.0, n2 = 0.0;
    for (std::size_t i = oa_begin; i < oa_end; ++i) {
      const float f0 = to_float(*reinterpret_cast<const bf16 *>(&ob0[i]));
      const float f1 = to_float(*reinterpret_cast<const bf16 *>(&ob1[i]));
      const float f2 = to_float(*reinterpret_cast<const bf16 *>(&ob2[i]));
      n0 += double(f0) * f0;
      n1 += double(f1) * f1;
      n2 += double(f2) * f2;
    }
    near(std::sqrt(n1 / n0), 0.95, 1e-2,
         "Ortho-LoRA A must decay by (1 - lr*wd)=0.95, not 2x");
    near(std::sqrt(n2 / n1), 0.9875, 1e-2,
         "Spike Guard damp must also damp weight_decay to (1 - 0.25*lr*wd)");
  }

  // 5. End-to-end GPU packed RKL anti-splicing: Lane 0 ends chunk 0 with
  //    (len=2, off=0), Lane 1 starts chunk 0 with (len=2, off=1) — even with
  //    span_id=0 and distinct teacher_logp, backward_packed MUST match the sum
  //    of running the two samples individually via single-lane backward.
  {
    rwkv_bf16_training::set_consistent_forward(true, true);
    auto view_rkl = fix.view;
    rwkv_bf16_training::Executor ex_single(view_rkl, /*chunk=*/2, stream, /*lanes=*/1);
    rwkv_bf16_training::Executor ex_packed(view_rkl, /*chunk=*/2, stream, /*lanes=*/2);
    const std::vector<int> t0 = {1, 2, 3, 4}; // 3 targets: chunk0=[2,3], chunk1=[4]
    const std::vector<int> t1 = {5, 6, 7};    // 2 targets: chunk0=[6,7]
    const std::vector<float> w0 = {0.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> w1 = {0.0f, 1.0f, 1.0f};
    const rwkv_bf16_training::TokenRklMeta no_rkl{};
    // Sample 0 has a 2-token RKL span crossing chunk boundary (target idx 2=off0, 3=off1).
    const std::vector<rwkv_bf16_training::TokenRklMeta> r0 = {
        no_rkl, no_rkl, {-0.6f, 2, 0, 0}, {-0.6f, 2, 1, 0}};
    // Sample 1 starts at target idx 1 with off=1 (e.g. token-0 dropped span) and
    // a wildly different teacher_logp (-8.0f). Old buggy code spliced r0[2] and r1[1]!
    const std::vector<rwkv_bf16_training::TokenRklMeta> r1 = {
        {-8.0f, 2, 0, 0}, {-8.0f, 2, 1, 0}, no_rkl};
    rwkv_bf16_training::BackwardOptions rkl_bwd;
    rkl_bwd.soft_unlikelihood = true;
    rkl_bwd.rkl_clip = 2.0f;
    const std::size_t norm_toks = 5;
    const float l0 = ex_single.backward(view_rkl, t0, w0, state.p, norm_toks,
                                        1.0f, nullptr, &r0, rkl_bwd);
    std::vector<float> sg0(state.n), sg1(state.n), sg_packed(state.n);
    require(cudaMemcpyAsync(sg0.data(), ex_single.state_gradient(),
                            state.n * sizeof(float), cudaMemcpyDeviceToHost,
                            stream) == cudaSuccess,
            "copy sg0");
    const float l1 = ex_single.backward(view_rkl, t1, w1, state.p, norm_toks,
                                        1.0f, nullptr, &r1, rkl_bwd);
    require(cudaMemcpyAsync(sg1.data(), ex_single.state_gradient(),
                            state.n * sizeof(float), cudaMemcpyDeviceToHost,
                            stream) == cudaSuccess,
            "copy sg1");
    const std::vector<std::vector<int>> pt = {t0, t1};
    const std::vector<std::vector<float>> pw = {w0, w1};
    const std::vector<std::vector<rwkv_bf16_training::TokenRklMeta>> pr = {r0, r1};
    const float lp = ex_packed.backward_packed(view_rkl, pt, pw, state.p,
                                               norm_toks, 1.0f, nullptr, &pr,
                                               rkl_bwd);
    require(cudaMemcpyAsync(sg_packed.data(), ex_packed.state_gradient(),
                            state.n * sizeof(float), cudaMemcpyDeviceToHost,
                            stream) == cudaSuccess,
            "copy sg_packed");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "sync rkl packed");
    near(lp, l0 + l1, 1e-4, "packed cross-lane RKL loss parity");
    double max_err = 0.0;
    for (std::size_t i = 0; i < state.n; ++i) {
      const double err = std::abs(double(sg_packed[i]) -
                                  (double(sg0[i]) + double(sg1[i])));
      require(std::isfinite(err),
              "packed cross-lane RKL state gradient diff must be finite");
      max_err = std::max(max_err, err);
    }
    require(max_err < 1e-4,
            "packed cross-lane RKL state gradient must match single-sample sum");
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
