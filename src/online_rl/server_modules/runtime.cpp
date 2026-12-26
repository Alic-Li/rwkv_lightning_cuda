#include "runtime.hpp"

namespace rwkv_online_rl::detail {
Runtime::Runtime(Options o, bool miss, bool nora
#ifdef RWKV_NCCL_DP
                 ,
                 rwkv_dp::Group *dp
#endif
                 )
    : o_(std::move(o)), miss_(miss), nora_(nora),
#ifdef RWKV_NCCL_DP
      dp_(dp),
#endif
      model_(o_.model), learner_(model_.state_tuning_model_view()) {
  if (tokenizer_.load(o_.vocab) != rwkv7_server::kTokenizerSuccess)
    throw std::runtime_error("failed to load vocabulary");
  const size_t states = size_t(learner_.layers) * learner_.heads * 4096;
  const size_t shifts = size_t(learner_.layers) * 2 * learner_.channels;
  const size_t vocab = learner_.vocab;
  const size_t entry_bytes =
      (states + vocab) * sizeof(float) + shifts * sizeof(bf16);
  cache_ = std::make_unique<rwkv7_server::PrefixCachePool>(o_.cache_capacity,
                                                           entry_bytes);
  if (!o_.resume.empty()) {
    const auto dir = std::filesystem::path(o_.resume);
    if (!std::filesystem::is_directory(dir / "training"))
      throw std::invalid_argument(
          "--resume needs a publish directory saved with checkpoint:true");
    if (o_.adapter.empty() && std::filesystem::exists(dir / "adapter.pth"))
      o_.adapter = (dir / "adapter.pth").string();
    if (o_.state.empty() && std::filesystem::exists(dir / "state.pth"))
      o_.state = (dir / "state.pth").string();
  }
  initial_.resize(size_t(learner_.layers) * learner_.heads * 4096,
                  "learner initial state");
  initial_.zero("zero initial state");
  if (!o_.state.empty())
    initial_ = model_.load_state(o_.state);
  std::shared_ptr<const rwkv7_miss::Package> package;
  if (!o_.adapter.empty()) {
    package = rwkv7_miss::load_package(o_.adapter);
    if (package->base != model_.base_fingerprint())
      throw std::invalid_argument("adapter backbone fingerprint mismatch");
    if (!o_.rank_set)
      o_.rank = package->manifest["rank"].asInt();
    if (!o_.alpha_set)
      o_.alpha = package->manifest["alpha"].asFloat();
    if (!o_.targets_set) {
      std::set<int> selected;
      for (const auto &t : package->tensors)
        selected.insert(t.target);
      o_.targets.clear();
      for (int t : selected) {
        if (!o_.targets.empty())
          o_.targets += ",";
        o_.targets += rwkv_bf16_miss::target_names[t];
      }
    }
  }
  if (miss_ && !o_.resume.empty()) {
    // A fresh run may save "all" (or a user-ordered list), whereas an
    // exported package enumerates targets in canonical order. Restore the
    // original spelling before the trainer's exact config comparison.
    // For NoRA, also infer lora_init/lr_a_mult/adam_eps from checkpoint.json
    // when not explicitly set on the CLI (legacy checkpoints default to
    // paper / 1.0 / 1e-8).
    std::ifstream file(std::filesystem::path(o_.resume) / "training" /
                       "checkpoint.json");
    Json::Value checkpoint;
    if (!file || !(file >> checkpoint) ||
        !checkpoint["config"].isObject())
      throw std::invalid_argument(
          "invalid adapter resume checkpoint metadata");
    const auto &cfg = checkpoint["config"];
    if (!o_.targets_set) {
      if (!cfg["targets"].isString())
        throw std::invalid_argument("invalid adapter resume target metadata");
      o_.targets = cfg["targets"].asString();
    }
    if (nora_) {
      if (!o_.lora_init_set) {
        o_.lora_init =
            (cfg.isMember("lora_init") && cfg["lora_init"].isString())
                ? cfg["lora_init"].asString()
                : "paper";
      }
      if (!o_.lr_a_mult_set) {
        o_.lr_a_mult =
            (cfg.isMember("lr_a_mult") && cfg["lr_a_mult"].isNumeric())
                ? cfg["lr_a_mult"].asFloat()
                : 1.0f;
      }
      if (!o_.adam_eps_set) {
        o_.adam_eps =
            (cfg.isMember("adam_eps") && cfg["adam_eps"].isNumeric())
                ? cfg["adam_eps"].asFloat()
                : 1.0e-8f;
      }
      if (o_.lora_init != "ortho" && o_.lora_init != "scaled" &&
          o_.lora_init != "paper")
        throw std::invalid_argument("invalid NoRA lora_init in checkpoint");
      if (!std::isfinite(o_.lr_a_mult) || o_.lr_a_mult < 0.0f)
        throw std::invalid_argument("invalid NoRA lr_a_mult in checkpoint");
      if (!std::isfinite(o_.adam_eps) || o_.adam_eps <= 0.0f)
        throw std::invalid_argument("invalid NoRA adam_eps in checkpoint");
    }
  }
  if (is_actor_only()) {
    // Dedicated Actor role skips Trainer/Optimizer/Learner allocations,
    // saving ~3-5 GiB VRAM per GPU and enabling higher rollout concurrency.
    active_initial_.resize(initial_.n, "actor active initial state");
    copy(active_initial_.p, initial_.p, initial_.n * sizeof(float));
    active_view_ = learner_;
    std::vector<bf16> actor_adapter_values;
    if (miss_) {
      adapter_elems_ = rwkv_bf16_miss::Trainer::build_layout(
          learner_, o_.rank, o_.targets, nora_, actor_adapter_targets_);
      active_adapter_.resize(adapter_elems_, "actor active BF16 adapter");
      active_adapter_.zero("zero actor active adapter");
      if (package) {
        if ((package->manifest["method"] == "nora") != nora_ ||
            package->base != model_.base_fingerprint() ||
            package->manifest["rank"].asInt() != o_.rank ||
            package->scale != o_.alpha / o_.rank ||
            package->tensors.size() != actor_adapter_targets_.size())
          throw std::invalid_argument(
              "actor adapter base/rank/scale/targets mismatch");
        const bool is_bf16 = package->manifest["dtype"] == "bfloat16";
        actor_adapter_values.assign(adapter_elems_, to_bf16(0.0f));
        for (const auto &t : actor_adapter_targets_) {
          auto it = std::find_if(
              package->tensors.begin(), package->tensors.end(),
              [&](const auto &pt) {
                return t.layer == pt.layer && t.target == pt.target;
              });
          if (it == package->tensors.end() || it->in != t.in ||
              it->out != t.out || it->rank != t.rank)
            throw std::invalid_argument("actor adapter tensor mismatch");
          const size_t nB = size_t(t.out) * t.rank;
          for (size_t j = 0; j < nB; ++j) {
            const auto bits = package->data.at(it->offset + j);
            actor_adapter_values[t.offset + j] =
                to_bf16(is_bf16 ? llm_infer::bf16_bits_to_float(bits)
                                : llm_infer::f16_bits_to_float(bits));
          }
          if (nora_) {
            const size_t nA = size_t(t.rank) * t.in;
            for (size_t j = 0; j < nA; ++j) {
              const auto bits = package->data.at(it->a_offset + j);
              actor_adapter_values[t.a_offset + j] =
                  to_bf16(is_bf16 ? llm_infer::bf16_bits_to_float(bits)
                                  : llm_infer::f16_bits_to_float(bits));
            }
          }
        }
        upload(active_adapter_, actor_adapter_values, stream_.value);
      }
      rwkv_bf16_miss::Trainer::bind_layout_to_view(
          active_view_, actor_adapter_targets_, o_.rank, o_.alpha, nora_,
          active_adapter_.p);
    } else if (package) {
      fixed_package_ = package;
      std::vector<bf16> values(package->data.size());
      for (size_t i = 0; i < values.size(); ++i)
        values[i] =
            to_bf16(package->manifest["dtype"] == "bfloat16"
                        ? llm_infer::bf16_bits_to_float(package->data[i])
                        : llm_infer::f16_bits_to_float(package->data[i]));
      upload(fixed_adapter_, values, stream_.value);
      for (const auto &t : package->tensors) {
        auto &b = active_view_.blocks[t.layer];
        b.miss[t.target] = {t.in,
                            t.out,
                            t.rank,
                            package->scale,
                            fixed_adapter_.p + t.offset,
                            nullptr,
                            package->manifest["method"] == "nora"
                                ? fixed_adapter_.p + t.a_offset
                                : nullptr,
                            nullptr};
      }
    }
    refresh_repeated_b(active_view_);
    actor_view_ = active_view_;
    actor_exec_ =
        std::make_unique<Executor>(actor_view_, o_.chunk, stream_.value);
    if (!o_.decode_model.empty()) {
      if (o_.alpha != o_.rank)
        throw std::invalid_argument("actor decode requires unit NoRA scale");
      fast_ = std::make_unique<ActorDecode>(o_.decode_model, o_.batch,
                                            learner_.layers, learner_.channels,
                                            learner_.vocab);
      if (!actor_adapter_values.empty())
        fast_->install(model_.base_fingerprint(), actor_adapter_targets_,
                       actor_adapter_values.data(),
                       actor_adapter_values.size());
    } else
      decoder_ =
          std::make_unique<BatchDecoder>(active_view_, o_.batch, stream_.value);
    auto p = std::make_shared<Policy>();
    p->version = run_id_ + ":0";
    p->step = 0;
    p->view = active_view_;
    p->initial.resize(active_initial_.n, "actor policy state");
    copy(p->initial.p, active_initial_.p, active_initial_.n * sizeof(float));
    sync();
    policies_.push_back(p);
    // Actor-only nodes overwrite active_view_/active_initial_ in place on
    // /v1/weights/sync, so they do not hold an immutable reference snapshot.
    // Reference /v1/logprobs must be routed to a learner or colocated node.
    reference_.reset();
    identify_layout();
    if (!o_.weights_shm.empty() && std::filesystem::exists(o_.weights_shm)) {
      read_weights_shm_file(o_.weights_shm);
    }
    return;
  }
  if (miss_) {
    Json::Value config;
    config["base_fingerprint"] = model_.base_fingerprint();
    // Trainer::resume() compares this whole object with the checkpoint's.
    config["training_dtype"] = "bfloat16";
    config["kind"] = "online_rl";
    if (nora_) {
      config["method"] = "nora";
      config["initialization"] = "nora_init";
      if (o_.lora_init != "paper")
        config["lora_init"] = o_.lora_init;
      if (std::abs(o_.lr_a_mult - 1.0f) > 1.0e-6f)
        config["lr_a_mult"] = o_.lr_a_mult;
      if (std::abs(o_.adam_eps - 1.0e-8f) > 1.0e-12f)
        config["adam_eps"] = o_.adam_eps;
    }
    config["rank"] = o_.rank;
    config["alpha"] = o_.alpha;
    config["targets"] = o_.targets;
    trainer_ = std::make_unique<rwkv_bf16_miss::Trainer>(
        learner_, o_.rank, o_.alpha, o_.targets, o_.chunk * o_.micro_bsz,
        config, stream_.value);
    if (package)
      trainer_->load_adapter(*package);
    adapter_elems_ = trainer_->forward_size();
  } else {
    for (auto *d : {&gradient_, &adam_m_, &adam_v_}) {
      d->resize(initial_.n, "state Adam");
      d->zero("zero state Adam");
    }
    if (package) {
      fixed_package_ = package;
      std::vector<bf16> values(package->data.size());
      for (size_t i = 0; i < values.size(); ++i)
        values[i] =
            to_bf16(package->manifest["dtype"] == "bfloat16"
                        ? llm_infer::bf16_bits_to_float(package->data[i])
                        : llm_infer::f16_bits_to_float(package->data[i]));
      upload(fixed_adapter_, values, stream_.value);
      for (const auto &t : package->tensors) {
        if (t.layer >= learner_.layers)
          throw std::invalid_argument("adapter layer mismatch");
        auto &b = learner_.blocks[t.layer];
        if (t.in !=
                (t.target == rwkv_bf16_miss::FfnValue ? b.ffn : b.channels) ||
            t.out != (t.target == rwkv_bf16_miss::FfnKey ? b.ffn : b.channels))
          throw std::invalid_argument("adapter dimensions mismatch");
        b.miss[t.target] = {t.in,
                            t.out,
                            t.rank,
                            package->scale,
                            fixed_adapter_.p + t.offset,
                            nullptr,
                            package->manifest["method"] == "nora"
                                ? fixed_adapter_.p + t.a_offset
                                : nullptr,
                            nullptr};
      }
    }
  }
  learner_exec_ = std::make_unique<Executor>(learner_, o_.chunk, stream_.value,
                                             o_.micro_bsz);
  auto actor_view = learner_;
  for (auto &b : actor_view.blocks)
    for (auto &linear : b.miss) {
      linear.gradient = nullptr;
      linear.gradient_a = nullptr;
    }
  actor_exec_ = std::make_unique<Executor>(actor_view, o_.chunk, stream_.value);
  actor_view_ = actor_view;
  if (!is_learner_only()) {
    active_initial_.resize(initial_.n, "active rollout initial state");
    active_view_ = actor_view_;
    if (trainer_ && adapter_elems_ > 0) {
      active_adapter_.resize(adapter_elems_, "active rollout BF16 adapter");
      trainer_->bind_buffer_to_view(active_view_, active_adapter_.p);
    }
  }
  if (trainer_)
    trainer_->bind_tapes(learner_exec_->tapes());
  if (!o_.resume.empty()) {
    const auto dir = (std::filesystem::path(o_.resume) / "training").string();
    if (trainer_) {
      int epoch = 0;
      uint64_t row = 0;
      trainer_->resume(dir, step_, epoch, row, initial_.p, initial_.n);
    } else
      step_ = load_state_training(dir);
    std::cout << "Resumed optimizer state at step " << step_ << std::endl;
  }
#ifdef RWKV_NCCL_DP
  if (dp_) {
    // The actor consumes rank zero's snapshot. All learners must resolve it.
    std::uint64_t id[8]{};
    std::snprintf(reinterpret_cast<char *>(id), sizeof(id), "%s",
                  run_id_.c_str());
    dp_->broadcast_u64(id, 8, stream_.value);
    run_id_ = reinterpret_cast<const char *>(id);
  }
#endif
  identify_layout();
  policies_.push_back(snapshot());
  reference_ = policies_.back();
  if (is_learner_only())
    refresh_repeated_b(reference_->view);
#ifdef RWKV_NCCL_DP
  if (dp_) {
    // Version strings alone cannot establish that independent ranks
    // actually loaded the same starting policy.
    auto fingerprint = [&](const auto &buffer) {
      if (!buffer.n)
        return std::string();
      auto values = download(buffer, stream_.value);
      return digest(values.data(), values.size() * sizeof(values[0]));
    };
    const auto spec = layout_hash_ + ":" + std::to_string(step_) + ":" +
                      fingerprint(reference_->initial) + ":" +
                      fingerprint(reference_->adapter);
    const auto local = digest(spec.data(), spec.size());
    uint64_t primary[8];
    std::memcpy(primary, local.data(), sizeof(primary));
    dp_->broadcast_u64(primary, 8, stream_.value);
    const bool mismatch =
        std::memcmp(primary, local.data(), sizeof(primary)) != 0;
    if (dp_->sum_loss(mismatch ? 1.f : 0.f, stream_.value))
      throw std::runtime_error("DP starting policy mismatch");
  }
#endif
  sync_active_policy_inplace();
  if (!o_.weights_shm.empty()) {
#ifdef RWKV_NCCL_DP
    const bool primary = !dp_ || rwkv_dp::rank() == 0;
#else
    const bool primary = true;
#endif
    if (primary)
      write_weights_shm_file(o_.weights_shm);
  }
}

Runtime::~Runtime() {
  if (pinned_weights_) {
    rwkv_gpu::check_cleanup(cudaFreeHost(pinned_weights_), "cudaFreeHost");
  }
}

void Runtime::copy(void *to, const void *from, size_t n) {
  gpu_check(
      cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, stream_.value),
      "copy policy");
}

void Runtime::sync() {
  gpu_check(cudaStreamSynchronize(stream_.value), "RL synchronize");
}

std::vector<int> Runtime::tokens(const Json::Value &v, size_t max) const {
  require(v.isArray() && !v.empty() && v.size() <= max,
          "tokens must be a nonempty bounded array");
  std::vector<int> result;
  result.reserve(v.size());
  for (const auto &t : v) {
    require(t.isInt() && t.asInt() >= 0 && t.asInt() < learner_.vocab,
            "token out of vocabulary");
    result.push_back(t.asInt());
  }
  return result;
}

Json::Value Runtime::health() const {
  Json::Value r;
  r["status"] = "ok";
  r["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
  r["role"] = o_.role;
  r["continuous_batching"] = o_.continuous_batching;
  r["max_policy_lag"] = o_.max_policy_lag;
  r["dtype"] = "bfloat16";
  r["wkv_kernel"] = "rwkv7_statepassing_clampw";
  r["wkv_io_dtype"] = "bfloat16";
  r["wkv_state_dtype"] = "float32";
  r["gemm_mode"] = o_.gemm_mode;
  r["decode_model"] = o_.decode_model;
  r["decode_ready"] = !weights_inconsistent_ && (!fast_ || fast_->ready());
  r["weights_consistent"] = !weights_inconsistent_;
  r["max_grad_norm"] = o_.max_grad_norm;
  r["ppo_dual_clip"] = o_.ppo_dual_clip;
  {
    auto &opd = r["anchor_opd"];
    opd["supported"] = true;
    opd["lambda"] = o_.opd.lambda;
    opd["z_clip"] = o_.opd.z_clip;
    opd["min_std"] = o_.opd.min_std;
    opd["min_factor"] = o_.opd.min_factor;
    opd["max_factor"] = o_.opd.max_factor;
    opd["pmi_clip"] = o_.opd.pmi_clip;
    opd["min_class_tokens"] = o_.opd.min_class_tokens;
    opd["class_wise"] = o_.opd.class_wise;
  }
  {
    auto &eq = r["advantage_equilibrium"];
    eq["supported"] = true;
    eq["length_norm"] = o_.adv_eq.length_norm;
    eq["length_min_scale"] = o_.adv_eq.length_min_scale;
    eq["length_max_scale"] = o_.adv_eq.length_max_scale;
    eq["neg_scale"] = o_.adv_eq.neg_scale;
    eq["max_neg_pos_ratio"] = o_.adv_eq.max_neg_pos_ratio;
    eq["neg_damp_floor"] = o_.adv_eq.neg_damp_floor;
    eq["preserve_l1_cap"] = o_.adv_eq.preserve_l1_cap;
  }
  if (nora_) {
    r["lora_init"] = o_.lora_init;
    r["lr_a_mult"] = o_.lr_a_mult;
    r["adam_eps"] = o_.adam_eps;
  }
#ifdef RWKV_USE_HIP
  r["gemm_tile_rows"] = (o_.gemm_mode != "auto") ? kOnlineRlHipTileRows : 0;
#else
  r["gemm_pinned_rows"] = (o_.gemm_mode != "auto") ? kOnlineRlPinnedRows : 0;
#endif
  r["backbone_loads"] = fast_ ? 2 : 1;
  r["step"] = Json::UInt64(step_);
  r["policy_version"] = policies_.back()->version;
  r["published_step"] = Json::UInt64(policies_.back()->step);
  r["reference_frozen"] = static_cast<bool>(reference_);
  r["reference_version"] = reference_ ? reference_->version : std::string();
  r["reference_step"] = Json::UInt64(reference_ ? reference_->step : 0);
  r["reference_cache_enabled"] =
      reference_ &&
      (reference_->cache_enabled ||
       (is_learner_only() && o_.aligned_prefixes)) &&
      cache_->capacity() > 0;
  const auto ref_slots =
      reference_ ? (cache_->size("ref/" + reference_->version) +
                    cache_->size(reference_->version))
                 : size_t{0};
  r["reference_cached_prefixes"] = Json::UInt64(ref_slots);
  r["reference_cache_bytes"] = Json::UInt64(ref_slots * cache_->entry_bytes());
  auto &cache = r["cache"];
  cache["aligned_prefixes"] = o_.aligned_prefixes;
  cache["restored_tokens"] = Json::UInt64(restored_tokens_);
  cache["reference_blocks"] = Json::UInt64(
      reference_ ? cache_->size("ref/" + reference_->version) : size_t{0});
  cache["scope"] = "global";
  cache["eviction_policy"] = "lru";
  cache["capacity"] = Json::UInt64(cache_->capacity());
  cache["effective_capacity"] = Json::UInt64(cache_->capacity());
  cache["ram_bytes"] = Json::UInt64(o_.cache_capacity.ram);
  cache["vram_bytes"] = Json::UInt64(o_.cache_capacity.vram);
  cache["memory_limit_bytes"] =
      Json::UInt64(o_.cache_capacity.ram + o_.cache_capacity.vram);
  cache["entry_bytes"] = Json::UInt64(cache_->entry_bytes());
  cache["cached_prefixes"] = Json::UInt64(cache_->size());
  cache["used_bytes"] = Json::UInt64(cache_->size() * cache_->entry_bytes());
  cache["allocated_slots"] = Json::UInt64(cache_->capacity());
  cache["allocated_bytes"] =
      Json::UInt64(o_.cache_capacity.ram + o_.cache_capacity.vram);
  cache["free_slots"] = Json::UInt64(cache_->capacity() - cache_->size());
  cache["hits"] = Json::UInt64(cache_->hits());
  cache["misses"] = Json::UInt64(cache_->misses());
  cache["evictions"] = Json::UInt64(cache_->evictions());
  cache["retired_prefixes"] = Json::UInt64(cache_->retired());
  cache["skipped_inserts"] = Json::UInt64(0);
  r["chunk"] = o_.chunk;
  r["ctx"] = o_.ctx;
  r["vocab_size"] = learner_.vocab;
#ifdef RWKV_NCCL_DP
  r["dp_rank"] = dp_ ? rwkv_dp::rank() : 0;
  r["dp_world_size"] = dp_ ? rwkv_dp::size() : 1;
#else
  r["dp_rank"] = 0;
  r["dp_world_size"] = 1;
#endif
  r["max_batch"] = o_.batch;
  r["policy_layout_sha256"] = layout_hash_;
  r["pre_update_gate"] = true;
  r["nora_b_cache_bytes"] = Json::UInt64(repeated_b_.n * sizeof(bf16));
  r["pinned_continuous"] = o_.continuous_batching && is_actor_only();
#ifdef RWKV_NCCL_DP
  const bool dp_active = dp_ != nullptr;
#else
  const bool dp_active = false;
#endif
  r["gradient_accumulation"] = dp_active && is_learner_only() && bool(trainer_);
  r["prefix_tree"] = trainer_ && o_.micro_bsz == 1;
  r["micro_bsz"] = o_.micro_bsz;
  r["default_max_tokens"] = o_.max_tokens;
  r["default_stop"] = Json::Value(Json::arrayValue);
  for (const auto &stop : o_.stop)
    r["default_stop"].append(stop);
  r["policies"] = Json::Value(Json::arrayValue);
  for (const auto &p : policies_) {
    Json::Value v;
    v["version"] = p->version;
    v["step"] = Json::UInt64(p->step);
    v["cache_enabled"] = p->cache_enabled && cache_->capacity() > 0;
    v["cached_prefixes"] = Json::UInt64(cache_->size(p->version));
    v["cache_bytes"] =
        Json::UInt64(cache_->size(p->version) * cache_->entry_bytes());
    r["policies"].append(v);
  }
  return r;
}

Json::Value Runtime::tokenize(const Json::Value &r) {
  require(r["text"].isString(), "text must be a string");
  Json::Value out;
  out["tokens"] = Json::Value(Json::arrayValue);
  for (int t : tokenizer_.encode(r["text"].asString()))
    out["tokens"].append(t);
  return out;
}

Json::Value Runtime::detokenize(const Json::Value &r) {
  Json::Value out;
  auto text = tokenizer_.decode(tokens(r["tokens"], o_.ctx));
  out["text"] = rwkv7_server::take_complete_utf8(text, true);
  return out;
}
} // namespace rwkv_online_rl::detail
