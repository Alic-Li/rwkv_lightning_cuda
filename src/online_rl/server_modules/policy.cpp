#include "runtime.hpp"

namespace rwkv_online_rl::detail {
std::shared_ptr<Policy> Runtime::policy(const Json::Value &r) const {
  if (!r.isMember("policy_version"))
    return policies_.back();
  require(r["policy_version"].isString(), "policy_version must be a string");
  for (const auto &p : policies_)
    if (p->version == r["policy_version"].asString())
      return p;
  if (reference_ && reference_->version == r["policy_version"].asString())
    return reference_;
  if (is_actor_only())
    throw HttpError(409,
                    "policy version is unknown on actor (frozen reference "
                    "logprobs must be routed to learner or colocated)");
  throw HttpError(409, "policy version is unknown or retired");
}

std::shared_ptr<Policy> Runtime::snapshot() {
  auto p = std::make_shared<Policy>();
  p->version = run_id_ + ":" + std::to_string(version_);
  p->step = step_;
  p->view = learner_;
  p->initial.resize(initial_.n, "actor initial state");
  copy(p->initial.p, initial_.p, initial_.n * 4);
  if (trainer_)
    p->adapter = trainer_->snapshot(p->view);
  sync();
  return p;
}

void Runtime::sync_active_policy_inplace() {
  if (is_learner_only())
    return;
  weights_inconsistent_ = true;
  if (active_initial_.n == initial_.n)
    copy(active_initial_.p, initial_.p, initial_.n * sizeof(float));
  if (trainer_ && adapter_elems_ > 0 && active_adapter_.n == adapter_elems_)
    copy(active_adapter_.p, trainer_->forward_data(),
         adapter_elems_ * sizeof(bf16));
  sync();
  weights_inconsistent_ = false;
  ++active_weight_epoch_;
}

std::vector<std::pair<const char *, DeviceBuffer<float> *>>
Runtime::state_training_tensors() {
  return {
      {"initial_state", &initial_}, {"adam_m", &adam_m_}, {"adam_v", &adam_v_}};
}

void Runtime::save_state_training(const std::string &dir) {
  const auto temp = dir + ".tmp";
  if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
    throw HttpError(409, "checkpoint destination exists");
  std::filesystem::create_directories(temp);
  try {
    std::vector<llm_infer::WriteTensor> ts;
    for (auto [name, buffer] : state_training_tensors()) {
      llm_infer::WriteTensor t{name, {int(buffer->n)}, false, {}};
      t.data.resize(buffer->n * 4);
      gpu_check(cudaMemcpyAsync(t.data.data(), buffer->p, buffer->n * 4,
                                cudaMemcpyDeviceToHost, stream_.value),
                "download checkpoint");
      sync();
      ts.push_back(std::move(t));
    }
    llm_infer::write_pth(temp + "/training.pth", ts);
    Json::Value m;
    m["kind"] = "online_rl_state_checkpoint";
    m["format_version"] = 1;
    m["step"] = Json::UInt64(step_);
    m["base_fingerprint"] = model_.base_fingerprint();
    m["tensor_digest"] =
        rwkv_bf16_miss::fingerprint_file(temp + "/training.pth");
    std::ofstream f(temp + "/checkpoint.json");
    f << m;
    f.close();
    if (!f)
      throw std::runtime_error("failed to write checkpoint metadata");
    std::filesystem::rename(temp, dir);
  } catch (...) {
    std::filesystem::remove_all(temp);
    throw;
  }
}

uint64_t Runtime::load_state_training(const std::string &dir) {
  Json::Value m;
  std::ifstream f(dir + "/checkpoint.json");
  if (!f || !(f >> m) || m["kind"] != "online_rl_state_checkpoint" ||
      m["format_version"] != 1 || !m["step"].isUInt64())
    throw std::runtime_error(
        "--resume needs a state-mode online RL checkpoint");
  if (m["base_fingerprint"].asString() != model_.base_fingerprint())
    throw std::runtime_error("checkpoint backbone fingerprint mismatch");
  if (m["tensor_digest"].asString() !=
      rwkv_bf16_miss::fingerprint_file(dir + "/training.pth"))
    throw std::runtime_error("checkpoint digest mismatch");
  auto a = llm_infer::PthArchive::open(dir + "/training.pth", true);
  if (!a.ok())
    throw std::runtime_error(a.status().message());
  auto records = llm_infer::parse_pth_tensor_records(a.value());
  if (!records.ok())
    throw std::runtime_error(records.status().message());
  for (auto [name, buffer] : state_training_tensors()) {
    const llm_infer::TensorRecord *record = nullptr;
    for (const auto &t : records.value())
      if (t.name == name)
        record = &t;
    if (!record || record->shape != std::vector<int64_t>{int64_t(buffer->n)} ||
        record->dtype != llm_infer::TensorDType::kFloat32)
      throw std::runtime_error(std::string("checkpoint tensor mismatch: ") +
                               name);
    auto d =
        llm_infer::load_tensor_select(a.value(), *record, false, false, true);
    if (!d.ok())
      throw std::runtime_error(d.status().message());
    for (float x : d.value().values)
      if (!std::isfinite(x))
        throw std::runtime_error("nonfinite checkpoint");
    upload(*buffer, d.value().values, stream_.value);
  }
  return m["step"].asUInt64();
}

Json::Value Runtime::publish(const Json::Value &r) {
  if (is_actor_only())
    throw HttpError(400, "publish is disabled in actor role");
  require(r["expected_step"].isUInt64(), "publish requires expected_step");
  if (r["expected_step"].asUInt64() != step_)
    throw HttpError(409, "learner step changed");
  // checkpoint:true implies save and adds the optimizer state.
  bool checkpoint = flag(r, "checkpoint", false);
  bool save = flag(r, "save", false) || checkpoint;
  const bool changed = policies_.back()->step != step_;
  std::shared_ptr<Policy> next;
  if (changed) {
    ++version_;
    next = snapshot();
  } else
    next = policies_.back();
  Json::Value out;
  if (!next->directory.empty())
    out["directory"] = next->directory;
#ifdef RWKV_NCCL_DP
  const bool primary = !dp_ || rwkv_dp::rank() == 0;
#else
  const bool primary = true;
#endif
  if (save && next->directory.empty() && primary) {
    auto file_id = run_id_;
    std::replace(file_id.begin(), file_id.end(), ':', '_');
    const auto dir = std::filesystem::path(o_.output) /
                     (file_id + "-step-" + std::to_string(step_));
    const auto temp = dir.string() + ".tmp";
    if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
      throw HttpError(409, "policy export destination exists");
    std::filesystem::create_directories(temp);
    try {
      save_state_checkpoint_pth(temp + "/state.pth", stream_.value,
                                learner_.layers, learner_.heads, 64,
                                initial_.p);
      if (trainer_)
        trainer_->export_adapter(temp + "/adapter.pth");
      else if (fixed_package_) {
        rwkv7_miss::save_adapter_pth(
            temp + "/adapter.pth", fixed_package_->manifest,
            fixed_package_->tensors, fixed_package_->data);
      }
      Json::Value meta;
      meta["policy_version"] = next->version;
      meta["step"] = Json::UInt64(step_);
      meta["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
      meta["gemm_mode"] = o_.gemm_mode;
      meta["base_fingerprint"] = model_.base_fingerprint();
      std::ofstream f(temp + "/policy.json");
      f << meta;
      f.close();
      if (!f)
        throw std::runtime_error("failed to write policy metadata");
      std::filesystem::rename(temp, dir);
      next->directory = dir.string();
      out["directory"] = next->directory;
    } catch (...) {
      std::filesystem::remove_all(temp);
      throw;
    }
  }
  if (checkpoint && primary) {
    const auto dir = std::filesystem::path(next->directory) / "training";
    if (!std::filesystem::exists(dir)) {
      if (trainer_)
        trainer_->checkpoint(dir.string(), step_, 0, 0, initial_.p, initial_.n);
      else
        save_state_training(dir.string());
    }
    out["checkpoint"] = dir.string();
  }
  // The single worker finishes old requests before this atomic publication.
  // Retained versions share one bounded cache. Reference weights survive
  // retirement for KL scoring, but their rollout prefixes must not survive
  // or repopulate an otherwise retired namespace.
  if (changed) {
    // Update fixed-address rollout mirror in-place only after any save/
    // checkpoint succeeded so active weights stay atomic with policies_.
    sync_active_policy_inplace();
    if (decoder_ && policies_.size() >= size_t(o_.versions))
      decoder_->invalidate_graphs();
    policies_.push_back(std::move(next));
  }
  while (policies_.size() > size_t(o_.versions)) {
    auto &retired = policies_.front();
    retired->cache_enabled = false;
    cache_->erase_identity(retired->version);
    policies_.pop_front();
  }
  if (!o_.weights_shm.empty() && primary) {
    auto w_start = Clock::now();
    const size_t bytes = write_weights_shm_file(o_.weights_shm);
    out["weights_shm_path"] = o_.weights_shm;
    out["weights_shm_bytes"] = Json::UInt64(bytes);
    out["weight_export_seconds"] =
        std::chrono::duration<double>(Clock::now() - w_start).count();
  }
  out["policy_version"] = policies_.back()->version;
  out["step"] = Json::UInt64(step_);
  return out;
}
} // namespace rwkv_online_rl::detail
