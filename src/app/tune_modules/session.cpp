#include "session.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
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
  if (L <= 0 || C <= 0 || H <= 0 || V <= 0 || C % H != 0 ||
      frozen.blocks.size() != static_cast<std::size_t>(L) ||
      frozen.cpu_emb_ln0_elements != static_cast<std::size_t>(V) * C) {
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
#if !defined(RWKV_MISS_TUNE) && !defined(RWKV_NORA_TUNE)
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

TrainingSession::TrainingSession(const Options &options,
                                 const rwkv_bf16_training::Model &model,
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
#else
      host_gradient(state_count), accumulated(state_count),
#endif
      buffers(options, model, state_count),
      executor(frozen, std::min(options.ctx, options.chunk), stream.value,
               micro_bsz) {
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
}

void TrainingSession::run_epoch(const rwkv7_server::TrieTokenizer &tokenizer,
                                int epoch) {
  BatchReader reader(options.data, tokenizer, options.batch_size, options.ctx,
                     epoch == resume_epoch ? resume_row : 0);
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
    if (!cur.exhausted &&
        (!options.max_steps || global_step + 1 < options.max_steps))
      pending = prefetch();
    const auto step = train_step(cur);
    ++global_step;
    metrics.record(options, primary, step, epoch, global_step, planned);
    if (options.save_every && global_step % options.save_every == 0)
      save_checkpoint(epoch, cur.end_row);
    if (options.max_steps && global_step >= options.max_steps)
      break;
  }
}

void TrainingSession::run(const rwkv7_server::TrieTokenizer &tokenizer,
                          std::size_t dataset_rows) {
  resume(dataset_rows);
#ifdef RWKV_NCCL_DP
  prepare_dp();
#endif
  std::array<std::uint64_t, 2> session_parts{0, 0};
  if (primary)
    session_parts = make_session_parts();
#ifdef RWKV_NCCL_DP
  dp.broadcast_u64(session_parts.data(), session_parts.size(), stream.value);
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  const bool resumed = !options.resume.empty();
#else
  const bool resumed = false;
#endif
  metrics.open(options, primary, session_parts, resumed, global_step);
  for (int epoch = resume_epoch;
       epoch <= options.epochs &&
       (!options.max_steps || global_step < options.max_steps);
       ++epoch)
    run_epoch(tokenizer, epoch);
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
  TrainingSession session(options, model, micro_bsz,
#ifdef RWKV_NCCL_DP
                          dp,
#endif
                          planned);
  session.run(tokenizer, dataset_rows);
}

} // namespace rwkv_tune
