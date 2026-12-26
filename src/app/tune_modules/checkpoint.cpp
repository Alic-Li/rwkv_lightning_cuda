#include "session.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#ifdef RWKV_NORA_TUNE
#include "rwkv/bf16_training/nora.hpp"
#endif
#ifdef RWKV_FULL_TUNE
#include "rwkv/io/fingerprint.hpp"
#endif

namespace rwkv_tune {

#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
Json::Value
TrainingSession::adapter_config(const rwkv_bf16_training::Model &model) {
  Json::Value config;
  config["base_fingerprint"] = model.base_fingerprint();
  config["data_fingerprint"] = rwkv7_miss::fingerprint_file(options.data);
  config["vocab_fingerprint"] = rwkv7_miss::fingerprint_file(options.vocab);
  config["state_fingerprint"] =
      options.state.empty() ? std::string("zero")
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
  if (options.lr_schedule != "exp")
    config["lr_schedule"] = options.lr_schedule;
  if (options.stable_steps > 0)
    config["stable_steps"] = Json::UInt64(options.stable_steps);
  if (options.lr_steps > 0)
    config["lr_steps"] = Json::UInt64(options.lr_steps);
  if (options.target_tokens > 0)
    config["target_tokens"] = Json::UInt64(options.target_tokens);
  if (options.weight_decay > 0.0f)
    config["weight_decay"] = options.weight_decay;
  if (options.shuffle)
    config["shuffle"] = true;
  config["planned_steps"] = Json::UInt64(planned);
  config["seed"] = Json::UInt64(options.seed);
  config["training_dtype"] = "bfloat16";
  config["max_grad_norm"] = options.max_grad_norm;
  if (options.rkl_clip != 2.0f)
    config["rkl_clip"] = options.rkl_clip;
  if (options.opd.lambda > 0.0f) {
    Json::Value ao;
    ao["lambda"] = options.opd.lambda;
    ao["z_clip"] = options.opd.z_clip;
    ao["min_std"] = options.opd.min_std;
    ao["min_factor"] = options.opd.min_factor;
    ao["max_factor"] = options.opd.max_factor;
    ao["pmi_clip"] = options.opd.pmi_clip;
    ao["min_class_tokens"] = options.opd.min_class_tokens;
    ao["class_wise"] = options.opd.class_wise;
    config["anchor_opd"] = ao;
  }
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
  if (options.lora_init != "paper")
    config["lora_init"] = options.lora_init;
  if (!options.native_gates.empty()) {
#ifdef RWKV_NCCL_DP
    if (dp.async_allreduce())
      throw std::invalid_argument("native gates require synchronous DP reduction");
#endif
    config["native_gates"] = options.native_gates;
    config["lr_gate_mult"] = options.lr_gate_mult;
  }
  if (options.lr_a_mult != 1.0f)
    config["lr_a_mult"] = options.lr_a_mult;
  if (options.lr_b_mult != 1.0f)
    config["lr_b_mult"] = options.lr_b_mult;
  if (options.adam_eps != 1.0e-8f)
    config["adam_eps"] = options.adam_eps;
  const bool fast_nora = options.nora_fast_bf16;
  if (fast_nora && options.gemm_mode != "auto")
    throw std::invalid_argument(
        "--nora-fast-bf16 / RWKV_NORA_FAST_BF16 requires --gemm-mode auto");
  rwkv_bf16_nora::set_fast_bf16(fast_nora);
  if (fast_nora)
    config["nora_fast_bf16"] = true;
#endif
  return config;
}
#elif defined(RWKV_FULL_TUNE)
Json::Value
TrainingSession::full_config(const rwkv_bf16_training::Model &model) {
  Json::Value config;
  config["method"] = "full";
  config["base_fingerprint"] = model.base_fingerprint();
  config["data_fingerprint"] = rwkv7_miss::fingerprint_file(options.data);
  config["vocab_fingerprint"] = rwkv7_miss::fingerprint_file(options.vocab);
  config["state_fingerprint"] =
      options.state.empty() ? std::string("zero")
                            : rwkv7_miss::fingerprint_file(options.state);
  config["ctx"] = options.ctx;
  config["chunk"] = options.chunk;
  config["batch_size"] = options.batch_size;
  config["epochs"] = options.epochs;
  config["lr"] = options.lr;
  config["lr_final"] = options.lr_final;
  config["warmup_steps"] = Json::UInt64(options.warmup_steps);
  if (options.lr_schedule != "exp")
    config["lr_schedule"] = options.lr_schedule;
  if (options.stable_steps > 0)
    config["stable_steps"] = Json::UInt64(options.stable_steps);
  if (options.lr_steps > 0)
    config["lr_steps"] = Json::UInt64(options.lr_steps);
  if (options.target_tokens > 0)
    config["target_tokens"] = Json::UInt64(options.target_tokens);
  if (options.weight_decay > 0.0f)
    config["weight_decay"] = options.weight_decay;
  config["w0_lr_scale"] = options.w0_lr_scale;
  config["ln0_lr_scale"] = options.ln0_lr_scale;
  config["l2wrap"] = options.l2wrap;
  config["adam_beta1"] = options.adam_beta1;
  config["adam_beta2"] = options.adam_beta2;
  config["adam_eps"] = options.adam_eps;
  if (options.shuffle)
    config["shuffle"] = true;
  config["planned_steps"] = Json::UInt64(planned);
  config["seed"] = Json::UInt64(options.seed);
  config["training_dtype"] = "bfloat16";
  config["max_grad_norm"] = options.max_grad_norm;
  if (options.rkl_clip != 2.0f)
    config["rkl_clip"] = options.rkl_clip;
    if (options.opd.lambda > 0.0f) {
      Json::Value ao;
      ao["lambda"] = options.opd.lambda;
      ao["z_clip"] = options.opd.z_clip;
      ao["min_std"] = options.opd.min_std;
      ao["min_factor"] = options.opd.min_factor;
      ao["max_factor"] = options.opd.max_factor;
      ao["pmi_clip"] = options.opd.pmi_clip;
      ao["min_class_tokens"] = options.opd.min_class_tokens;
      ao["class_wise"] = options.opd.class_wise;
      config["anchor_opd"] = ao;
    }
#ifdef RWKV_NCCL_DP
  config["dp_world_size"] = rwkv_dp::size();
  config["dp_micro_bsz"] = micro_bsz;
  config["dp_partition"] = options.dp_partition;
  config["gemm_mode"] = options.gemm_mode;
  if (dp.bf16_allreduce())
    config["dp_bf16_allreduce"] = true;
#endif
  return config;
}
#else
namespace {
std::string checkpoint_name(const std::filesystem::path &directory,
                            std::uint64_t step) {
  std::ostringstream name;
  name << "state-step-" << std::setw(8) << std::setfill('0') << step << ".pth";
  return (directory / name.str()).string();
}

void write_state_anchor_opd_sidecar(const std::string &pth_path,
                                    const Options &options) {
  if (options.opd.lambda <= 0.0f)
    return;
  Json::Value meta;
  meta["lambda"] = options.opd.lambda;
  meta["z_clip"] = options.opd.z_clip;
  meta["min_std"] = options.opd.min_std;
  meta["min_factor"] = options.opd.min_factor;
  meta["max_factor"] = options.opd.max_factor;
  meta["pmi_clip"] = options.opd.pmi_clip;
  meta["min_class_tokens"] = options.opd.min_class_tokens;
  meta["class_wise"] = options.opd.class_wise;
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "  ";
  std::ofstream out(pth_path + ".anchor_opd.json");
  if (!out)
    throw std::runtime_error("failed to write AnchorOPD sidecar metadata");
  out << Json::writeString(writer, meta) << '\n';
  out.close();
  if (!out)
    throw std::runtime_error("failed to flush AnchorOPD sidecar metadata");
}
} // namespace
#endif

void TrainingSession::resume(std::size_t dataset_rows) {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE) || defined(RWKV_FULL_TUNE)
  if (!options.resume.empty()) {
    Json::Value extra;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    miss.resume(options.resume, global_step, resume_epoch, resume_row,
                buffers.time_state.p, state_count, &extra);
#else
    full.resume(options.resume, global_step, resume_epoch, resume_row, &extra);
#ifdef RWKV_NCCL_DP
    all_gather_full_weights();
    check(cudaStreamSynchronize(stream.value), "full resume all_gather");
#endif
#endif
    optimizer_step_ = global_step;
    if (extra.isObject()) {
      if (extra.isMember("optimizer_step"))
        optimizer_step_ = extra["optimizer_step"].asUInt64();
      if (extra.isMember("total_trained_tokens"))
        total_trained_tokens_ = extra["total_trained_tokens"].asUInt64();
      if (extra.isMember("decay_start_tokens"))
        decay_start_tokens_ = extra["decay_start_tokens"].asUInt64();
      if (extra.isMember("decay_start_recorded"))
        decay_start_recorded_ = extra["decay_start_recorded"].asBool();
      if (extra.isMember("consecutive_spikes"))
        spike_guard_.consecutive_spikes =
            extra["consecutive_spikes"].asUInt64();
      if (extra.isMember("spikes_total"))
        spike_guard_.spikes_total = extra["spikes_total"].asUInt64();
      if (extra.isMember("gnorm_hist") && extra["gnorm_hist"].isArray()) {
        spike_guard_.gnorm_hist.clear();
        for (const auto &v : extra["gnorm_hist"]) {
          const double d = v.asDouble();
          if (std::isfinite(d) && d >= 0.0)
            spike_guard_.gnorm_hist.push_back(d);
        }
      }
      if (extra.isMember("mix_state") && extra["mix_state"].isObject())
        resume_mix_state_ = extra["mix_state"];
      spike_guard_.pending_spike_norms.clear();
      if (extra.isMember("pending_spike_norms") &&
          extra["pending_spike_norms"].isArray()) {
        for (const auto &v : extra["pending_spike_norms"]) {
          const double d = v.asDouble();
          if (std::isfinite(d) && d >= 0.0)
            spike_guard_.pending_spike_norms.push_back(d);
        }
        if (spike_guard_.pending_spike_norms.size() >
            SpikeGuardState::kMaxHist) {
          spike_guard_.pending_spike_norms.erase(
              spike_guard_.pending_spike_norms.begin(),
              spike_guard_.pending_spike_norms.end() -
                  SpikeGuardState::kMaxHist);
        }
      }
    }
    const char *reshape_env = std::getenv("RWKV_ALLOW_BATCH_RESHAPE");
    const bool allow_batch_reshape =
        reshape_env && std::strcmp(reshape_env, "1") == 0;
    if (allow_batch_reshape && dataset_rows >= resume_row) {
      const std::uint64_t rem_cur =
          (dataset_rows - resume_row + options.batch_size - 1) /
          options.batch_size;
      const std::uint64_t rem_eps =
          static_cast<std::uint64_t>(
              std::max(0, options.epochs - resume_epoch)) *
          ((dataset_rows + options.batch_size - 1) / options.batch_size);
      planned = optimizer_step_ + rem_cur + rem_eps;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      miss.set_planned_steps(planned);
#else
      full.set_planned_steps(planned);
#endif
    } else {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
      if (miss.planned_steps() > 0)
        planned = miss.planned_steps();
#else
      if (full.planned_steps() > 0)
        planned = full.planned_steps();
#endif
    }
  }
#endif
}

void TrainingSession::save_checkpoint(int epoch, std::uint64_t data_row,
                                      const Json::Value *mix_state) {
#ifdef RWKV_FULL_TUNE
  const auto dir = (std::filesystem::path(options.output) /
                    ("checkpoint-" + std::to_string(global_step)))
                       .string();
  const auto tmp_dir = dir + ".tmp";
  if (primary) {
    if (std::filesystem::exists(dir) || std::filesystem::exists(tmp_dir))
      throw std::runtime_error("checkpoint destination exists: " + dir);
    std::filesystem::create_directories(tmp_dir);
  }
#ifdef RWKV_NCCL_DP
  dp.barrier(stream.value);
#endif
  full.save_rank_optim(tmp_dir);
  if (primary) {
    Json::Value extra(Json::objectValue);
    extra["optimizer_step"] = Json::UInt64(optimizer_step_);
    extra["total_trained_tokens"] = Json::UInt64(total_trained_tokens_);
    extra["decay_start_tokens"] = Json::UInt64(decay_start_tokens_);
    extra["decay_start_recorded"] = decay_start_recorded_;
    extra["consecutive_spikes"] =
        Json::UInt64(spike_guard_.consecutive_spikes);
    extra["spikes_total"] = Json::UInt64(spike_guard_.spikes_total);
    Json::Value hist(Json::arrayValue);
    for (double d : spike_guard_.gnorm_hist)
      hist.append(d);
    extra["gnorm_hist"] = hist;
    Json::Value pending(Json::arrayValue);
    for (double d : spike_guard_.pending_spike_norms)
      pending.append(d);
    extra["pending_spike_norms"] = pending;
    if (mix_state && !mix_state->isNull())
      extra["mix_state"] = *mix_state;
    full.save_primary_meta(tmp_dir, global_step, epoch, data_row, &extra);
  }
#ifdef RWKV_NCCL_DP
  dp.barrier(stream.value);
#endif
  if (primary) {
    std::filesystem::rename(tmp_dir, dir);
    std::cout << "\nsaved: " << dir << '\n';
  }
#ifdef RWKV_NCCL_DP
  dp.barrier(stream.value);
#endif
  return;
#else
  if (primary) {
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    const auto path = (std::filesystem::path(options.output) /
                       ("checkpoint-" + std::to_string(global_step)))
                          .string();
    Json::Value extra(Json::objectValue);
    extra["optimizer_step"] = Json::UInt64(optimizer_step_);
    extra["total_trained_tokens"] = Json::UInt64(total_trained_tokens_);
    extra["decay_start_tokens"] = Json::UInt64(decay_start_tokens_);
    extra["decay_start_recorded"] = decay_start_recorded_;
    extra["consecutive_spikes"] =
        Json::UInt64(spike_guard_.consecutive_spikes);
    extra["spikes_total"] = Json::UInt64(spike_guard_.spikes_total);
    Json::Value hist(Json::arrayValue);
    for (double d : spike_guard_.gnorm_hist)
      hist.append(d);
    extra["gnorm_hist"] = hist;
    Json::Value pending(Json::arrayValue);
    for (double d : spike_guard_.pending_spike_norms)
      pending.append(d);
    extra["pending_spike_norms"] = pending;
    if (mix_state && !mix_state->isNull())
      extra["mix_state"] = *mix_state;
    miss.checkpoint(path, global_step, epoch, data_row, buffers.time_state.p,
                    state_count, &extra);
#else
    (void)mix_state;
    const auto path = checkpoint_name(options.output, global_step);
    rwkv_bf16_training::save_state_checkpoint_pth(path, stream.value, L, H, N,
                                                  buffers.time_state.p);
    write_state_anchor_opd_sidecar(path, options);
#endif
    std::cout << "\nsaved: " << path << '\n';
  }
#ifdef RWKV_NCCL_DP
  dp.barrier(stream.value);
#endif
#endif
}

void TrainingSession::export_final() {
  if (primary) {
    std::cout << '\n';
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
    const std::string final_path =
        (std::filesystem::path(options.output) / "adapter-final.pth").string();
    miss.export_adapter(final_path);
    miss.print_adapter_health("final");
#elif defined(RWKV_FULL_TUNE)
    const std::string final_path =
        (std::filesystem::path(options.output) / "model-final.pth").string();
    full.export_model(final_path);
#else
    const std::string final_path =
        (std::filesystem::path(options.output) / "state-final.pth").string();
    rwkv_bf16_training::save_state_checkpoint_pth(final_path, stream.value, L,
                                                  H, N, buffers.time_state.p);
    write_state_anchor_opd_sidecar(final_path, options);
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
}

} // namespace rwkv_tune
