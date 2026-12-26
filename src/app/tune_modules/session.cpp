#include "session.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <array>
#include <future>
#include <iostream>
#include <filesystem>
#include <stdexcept>
#ifdef RWKV_NORA_TUNE
#include "rwkv/bf16_training/nora.hpp"
#endif

namespace rwkv_tune {

namespace {
rwkv_bf16_training::FrozenModelView
checked_view(const rwkv_bf16_training::Model &model) {
  auto frozen = model.state_tuning_model_view();
  const int L = frozen.layers;
  const int C = frozen.channels;
  const int H = frozen.heads;
  const int V = frozen.vocab;
  const bool has_emb =
      (frozen.cpu_emb_ln0_elements == static_cast<std::size_t>(V) * C) ||
      (frozen.gpu_emb_weight != nullptr && frozen.gpu_ln0_weight != nullptr &&
       frozen.gpu_ln0_bias != nullptr);
  if (L <= 0 || C <= 0 || H <= 0 || V <= 0 || C % H != 0 ||
      frozen.blocks.size() != static_cast<std::size_t>(L) || !has_emb) {
    throw std::runtime_error("invalid model dimensions for state tuning");
  }
  const int N = C / H;
  if (N != 64)
    throw std::runtime_error("state tuning currently requires head size 64");
  return frozen;
}
} // namespace

StateBuffers::StateBuffers(const Options &options,
                           const rwkv_bf16_training::Model &model,
                           std::size_t state_count) {
  time_state.resize(state_count, "tune time_state");
  state_gradient.resize(state_count, "tune dState");
  time_state.zero("zero tune time_state");
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE) && !defined(RWKV_FULL_TUNE)
  adam_m.resize(state_count, "tune Adam m");
  adam_m.zero("zero tune Adam m");
  if (options.optimizer == "adam") {
    adam_v.resize(state_count, "tune Adam v");
    adam_v.zero("zero tune Adam v");
  }
#else
  if (!options.state.empty())
    time_state = model.load_state(options.state);
#endif
}

#ifdef RWKV_FULL_TUNE
rwkv_bf16_training::FullTrainerConfig
TrainingSession::make_full_trainer_config() const {
  rwkv_bf16_training::FullTrainerConfig cfg;
  cfg.weight_decay = options.weight_decay;
  cfg.w0_lr_scale = options.w0_lr_scale;
  cfg.ln0_lr_scale = options.ln0_lr_scale;
  cfg.adam_beta1 = options.adam_beta1;
  cfg.adam_beta2 = options.adam_beta2;
  cfg.adam_eps = options.adam_eps;
  cfg.l2wrap_factor = options.l2wrap;
#ifdef RWKV_NCCL_DP
  cfg.dp_rank = rwkv_dp::rank();
  cfg.dp_world_size = rwkv_dp::size();
#else
  cfg.dp_rank = 0;
  cfg.dp_world_size = 1;
#endif
  return cfg;
}
#endif

TrainingSession::TrainingSession(const Options &options,
                                 rwkv_bf16_training::Model &model,
                                 int micro_bsz,
#ifdef RWKV_NCCL_DP
                                 rwkv_dp::Group &dp,
#endif
                                 std::uint64_t planned)
    : options(options), micro_bsz(micro_bsz), planned(planned),
#ifdef RWKV_NCCL_DP
      dp(dp),
#endif
      frozen(checked_view(model)), L(frozen.layers), H(frozen.heads),
      N(frozen.channels / H), state_lane(static_cast<std::size_t>(H) * N * N),
      state_count(static_cast<std::size_t>(L) * state_lane),
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      // Adapter latent tapes hold one packed micro-batch chunk.
      miss(frozen, options.rank, options.alpha, options.targets,
           std::min(options.ctx, options.chunk) * micro_bsz,
           adapter_config(model), stream.value),
#elif defined(RWKV_FULL_TUNE)
      full(model, frozen, make_full_trainer_config(), full_config(model),
           stream.value),
#else
      host_gradient(state_count), accumulated(state_count),
#endif
      buffers(options, model, state_count),
      executor(frozen, std::min(options.ctx, options.chunk), stream.value,
               micro_bsz) {
  executor.reserve_sequence(options.ctx);
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  miss.bind_tapes(executor.tapes());
#endif
  if (primary)
    std::cout << "Optimizer: " << options.optimizer << '\n'
              << "GEMM mode: " << options.gemm_mode << '\n'
#ifdef RWKV_NORA_TUNE
              << "NoRA fast BF16: "
              << (rwkv_bf16_nora::fast_bf16_enabled() ? "on" : "off") << '\n'
#elif defined(RWKV_FULL_TUNE)
              << "Full-param ZeRO-1: params=" << full.total_params()
              << " shard_elems=" << full.total_shard_elems()
              << " w0_lr=" << options.w0_lr_scale << "x"
              << " ln0_lr=" << options.ln0_lr_scale << "x"
              << " wd=" << options.weight_decay
              << " l2wrap=" << options.l2wrap << '\n'
#endif
#ifdef RWKV_NCCL_DP
              << "DP partition: " << options.dp_partition << '\n'
#endif
              << "Micro-bsz: " << micro_bsz << " packed lanes (no padding)\n"
              << "WKV tape: shared across layers (recompute)\n";
  if (primary) {
    std::filesystem::create_directories(options.output);
#ifdef RWKV_NORA_TUNE
    if (!options.native_gates.empty()) {
      const auto final_path =
          std::filesystem::path(options.output) / "adapter-final.pth";
      const auto patch_path = final_path.string() + ".patch.pth";
      if (std::filesystem::exists(final_path) ||
          std::filesystem::exists(patch_path)) {
        throw std::runtime_error(
            "weight patch export destination already exists: " +
            final_path.string());
      }
    }
#endif
  }
}

void TrainingSession::run_eval(
    double &out_macro_nll,
    std::vector<std::pair<std::string, double>> &out_buckets) {
  out_buckets.clear();
  out_macro_nll = 0.0;
  if (eval_buckets_.empty())
    return;
#ifdef RWKV_NCCL_DP
  const std::size_t dp_rank = static_cast<std::size_t>(rwkv_dp::rank());
  const std::size_t dp_world = static_cast<std::size_t>(rwkv_dp::size());
#else
  constexpr std::size_t dp_rank = 0;
  constexpr std::size_t dp_world = 1;
#endif
  std::vector<double> bucket_sums(2 * eval_buckets_.size(), 0.0);
  for (std::size_t b_idx = 0; b_idx < eval_buckets_.size(); ++b_idx) {
    const auto &bucket = eval_buckets_[b_idx];
    double nll_sum = 0.0;
    double w_sum = 0.0;
    for (std::size_t s_idx = dp_rank; s_idx < bucket.samples.size();
         s_idx += dp_world) {
      const auto &sample = bucket.samples[s_idx];
      const auto logp = executor.score(frozen, sample.tokens,
                                       buffers.time_state.p, 1.0f,
                                       &sample.labels);
      for (std::size_t i = 0; i < logp.size(); ++i) {
        const float w = sample.weights[i + 1];
        if (w > 0.0f) {
          nll_sum += static_cast<double>(-logp[i]) * static_cast<double>(w);
          w_sum += static_cast<double>(w);
        }
      }
    }
    bucket_sums[2 * b_idx] = nll_sum;
    bucket_sums[2 * b_idx + 1] = w_sum;
  }
#ifdef RWKV_NCCL_DP
  dp.sum_doubles(bucket_sums.data(), bucket_sums.size(), stream.value);
#endif
  if (!primary)
    return;
  double macro_sum = 0.0;
  std::size_t macro_count = 0;
  for (std::size_t b_idx = 0; b_idx < eval_buckets_.size(); ++b_idx) {
    const double nll_sum = bucket_sums[2 * b_idx];
    const double w_sum = bucket_sums[2 * b_idx + 1];
    const double b_nll = w_sum > 0.0 ? (nll_sum / w_sum) : 0.0;
    out_buckets.push_back({eval_buckets_[b_idx].name, b_nll});
    if (w_sum > 0.0) {
      macro_sum += b_nll;
      ++macro_count;
    }
  }
  out_macro_nll =
      macro_count > 0 ? macro_sum / static_cast<double>(macro_count) : 0.0;
}

void TrainingSession::run_epoch(const rwkv7_server::TrieTokenizer &tokenizer,
                                int epoch) {
  const Json::Value *mix_resume_ptr =
      (epoch == resume_epoch && !resume_mix_state_.isNull())
          ? &resume_mix_state_
          : nullptr;
  BatchReader reader(options.data, tokenizer, options.batch_size, options.ctx,
                     epoch == resume_epoch ? resume_row : 0, options.shuffle,
                     options.seed, epoch, options.opd, mix_resume_ptr);
  if (mix_resume_ptr)
    resume_mix_state_ = Json::Value(Json::nullValue);
  // Destroy the future before the reader, even on an exception.
  auto prefetch = [&] {
    return std::async(std::launch::async, &BatchReader::next, &reader);
  };
  auto pending = prefetch();
  while (pending.valid()) {
    auto cur = pending.get();
    skipped += cur.skipped_rows;
    if (cur.batch.empty())
      break;
    const bool will_hit_tok =
        options.target_tokens > 0 &&
        (total_trained_tokens_ + cur.batch_tokens) >= options.target_tokens;
    if (!cur.exhausted && !will_hit_tok &&
        (!options.max_steps || optimizer_step_ + 1 < options.max_steps))
      pending = prefetch();
    auto step = train_step(cur);
    ++global_step;
    if (!step.spike_skipped)
      total_trained_tokens_ += cur.batch_tokens;
    step.total_trained_tokens = total_trained_tokens_;
    const bool stop_steps =
        options.max_steps && optimizer_step_ >= options.max_steps;
    const bool stop_tokens = reached_target_tokens();
    if (!pending.valid() && !cur.exhausted && !stop_steps && !stop_tokens)
      pending = prefetch();
    const bool is_final =
        stop_steps || stop_tokens || (cur.exhausted && epoch == options.epochs);
    if (!options.eval_data.empty() && options.eval_every &&
        (global_step % options.eval_every == 0 || is_final)) {
      run_eval(step.eval_nll, step.eval_buckets);
      step.has_eval = primary && !eval_buckets_.empty();
      last_eval_step_ = global_step;
    }
    metrics.record(options, primary, step, epoch, global_step, planned);
    if (options.save_every && global_step % options.save_every == 0)
      save_checkpoint(epoch, cur.end_row,
                      cur.mix_state.isNull() ? nullptr : &cur.mix_state);
    if (stop_steps || stop_tokens)
      break;
  }
}

void TrainingSession::run(const rwkv7_server::TrieTokenizer &tokenizer,
                          std::size_t dataset_rows) {
  resume(dataset_rows);
#ifdef RWKV_NCCL_DP
  prepare_dp();
#endif
  if (!options.eval_data.empty()) {
    eval_buckets_ = load_eval_buckets(options.eval_data, tokenizer, options.ctx);
#ifdef RWKV_NCCL_DP
    std::array<std::uint64_t, 2> eval_sig{
        static_cast<std::uint64_t>(eval_buckets_.size()),
        eval_buckets_fingerprint(eval_buckets_)};
    std::array<std::uint64_t, 2> ref_sig = eval_sig;
    dp.broadcast_u64(ref_sig.data(), ref_sig.size(), stream.value);
    const std::uint64_t mismatch =
        (eval_sig[0] != ref_sig[0] || eval_sig[1] != ref_sig[1]) ? 1ULL : 0ULL;
    if (dp.allreduce_max_u64(mismatch, stream.value) != 0ULL)
      throw std::runtime_error(
          "DP ranks loaded mismatched --eval-data snapshots");
#endif
  }
  std::array<std::uint64_t, 2> session_parts{0, 0};
  if (primary)
    session_parts = make_session_parts();
#ifdef RWKV_NCCL_DP
  dp.broadcast_u64(session_parts.data(), session_parts.size(), stream.value);
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE) || defined(RWKV_FULL_TUNE)
  const bool resumed = !options.resume.empty();
#else
  const bool resumed = false;
#endif
  metrics.open(options, primary, session_parts, resumed, global_step);
  if (options.eval_at_start && !options.eval_data.empty()) {
    double eval_nll = 0.0;
    std::vector<std::pair<std::string, double>> buckets;
    run_eval(eval_nll, buckets);
    metrics.record_eval_only(primary, global_step, eval_nll, buckets);
    last_eval_step_ = global_step;
  }
  for (int epoch = resume_epoch;
       epoch <= options.epochs &&
       (!options.max_steps || optimizer_step_ < options.max_steps) &&
       !reached_target_tokens();
       ++epoch)
    run_epoch(tokenizer, epoch);
  if (!options.eval_data.empty() && options.eval_every && global_step > 0 &&
      last_eval_step_ != global_step) {
    double eval_nll = 0.0;
    std::vector<std::pair<std::string, double>> buckets;
    run_eval(eval_nll, buckets);
    metrics.record_eval_only(primary, global_step, eval_nll, buckets);
    last_eval_step_ = global_step;
  }
  export_final();
}

void train(const Options &options) {
#ifdef RWKV_NCCL_DP
  rwkv_dp::Group dp;
  // Allow unequal sample counts across thermally/architecturally unequal DP
  // ranks up to --micro-bsz without spilling to a second micro-batch.
  const int micro_bsz = std::min(options.micro_bsz, options.batch_size);
#else
  const int micro_bsz = options.micro_bsz;
#endif
  // Thread-local policy: all training GEMMs run on this thread. Kernels are
  // chosen for wide prefill-like GEMMs (no decode to keep fast) at a fixed
  // row count, so --chunk and --micro-bsz never change which kernel runs.
  rwkv_bf16_training::set_consistent_forward(options.gemm_mode != "auto",
                                             options.gemm_mode == "bf16", 2048);
  const std::size_t dataset_rows = count_dataset_rows(options.data);
  if (!dataset_rows)
    throw std::runtime_error("dataset has no JSONL rows");
  std::uint64_t planned =
      static_cast<std::uint64_t>(options.epochs) *
      ((dataset_rows + options.batch_size - 1) / options.batch_size);
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE) && !defined(RWKV_FULL_TUNE)
  if (options.max_steps)
    planned = std::min(planned, options.max_steps);
#endif

  rwkv7_server::TrieTokenizer tokenizer;
  if (tokenizer.load(options.vocab) != rwkv7_server::kTokenizerSuccess)
    throw std::runtime_error("failed to load tokenizer: " + options.vocab);
#ifdef RWKV_FULL_TUNE
  rwkv_bf16_training::Model model(options.model, /*keep_gpu_emb=*/true);
#else
  rwkv_bf16_training::Model model(options.model);
#endif
  TrainingSession session(options, model, micro_bsz,
#ifdef RWKV_NCCL_DP
                          dp,
#endif
                          planned);
  session.run(tokenizer, dataset_rows);
}

} // namespace rwkv_tune
