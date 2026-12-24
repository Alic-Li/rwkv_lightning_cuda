#include "runtime.hpp"

namespace rwkv_online_rl::detail {
void Runtime::refresh_repeated_b(FrozenModelView &view) {
  if (!o_.cache_nora_b || !nora_ || rwkv_bf16_nora::fast_bf16_enabled())
    return;
  const auto &targets = trainer_ ? trainer_->targets() : actor_adapter_targets_;
  size_t count = 0;
  for (const auto &t : targets)
    count += 2 * size_t(t.out) * t.rank;
  if (!count)
    return;
  if (!repeated_b_.p)
    repeated_b_.resize(count, "RL frozen NoRA B expansion");
  if (repeated_b_.n != count)
    throw std::logic_error("NoRA snapshot layout changed");
  size_t offset = 0;
  for (const auto &t : targets) {
    auto &w = view.blocks[t.layer].miss[t.target];
    auto *dst = repeated_b_.p + offset;
    rwkv_bf16_nora::refresh_weight_twice(stream_.value, t.out, t.rank, true,
                                         w.d, dst);
    w.d_twice = dst;
    offset += 2 * size_t(t.out) * t.rank;
  }
}

std::string Runtime::digest(const void *data, size_t size) {
  unsigned char bytes[SHA256_DIGEST_LENGTH];
  if (!SHA256(static_cast<const unsigned char *>(data), size, bytes))
    throw std::runtime_error("SHA256 failed");
  std::ostringstream out;
  for (auto byte : bytes)
    out << std::hex << std::setw(2) << std::setfill('0') << int(byte);
  return out.str();
}

void Runtime::identify_layout() {
  std::ostringstream spec;
  spec << model_.base_fingerprint() << ':'
       << rwkv_bf16_miss::fingerprint_file(o_.vocab) << ':' << nora_ << ':'
       << miss_;
  if (miss_) {
    spec << ':' << o_.rank << ':' << std::hexfloat << o_.alpha;
    for (const auto &t :
         trainer_ ? trainer_->targets() : actor_adapter_targets_)
      spec << ':' << t.layer << ',' << t.target << ',' << t.in << ',' << t.out
           << ',' << t.rank << ',' << t.offset << ',' << t.a_offset;
  } else if (!o_.adapter.empty()) {
    const auto package_file =
        std::filesystem::is_regular_file(o_.adapter)
            ? o_.adapter
            : (std::filesystem::path(o_.adapter) / "adapter.pth").string();
    spec << ':' << rwkv_bf16_miss::fingerprint_file(package_file);
  }
  const auto text = spec.str();
  layout_hash_ = digest(text.data(), text.size());
  layout_tag_ = std::stoull(layout_hash_.substr(0, 16), nullptr, 16);
}

void Runtime::ensure_pinned_weights(size_t bytes) {
  if (pinned_weights_bytes_ >= bytes)
    return;
  if (pinned_weights_) {
    rwkv_gpu::check_cleanup(cudaFreeHost(pinned_weights_), "cudaFreeHost");
    pinned_weights_ = nullptr;
    pinned_weights_bytes_ = 0;
  }
  gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_weights_), bytes,
                          cudaHostAllocDefault),
            "alloc pinned weight sync staging");
  pinned_weights_bytes_ = bytes;
}

size_t Runtime::write_weights_shm_file(const std::string &path) {
  const auto &cur = *policies_.back();
  const size_t init_bytes = initial_.n * sizeof(float);
  const size_t adap_bytes = adapter_elems_ * sizeof(bf16);
  const size_t total_bytes = sizeof(WeightBlobHeader) + init_bytes + adap_bytes;
  ensure_pinned_weights(total_bytes);
  WeightBlobHeader hdr{};
  hdr.magic = WeightBlobHeader::kMagic;
  hdr.version_seq = version_;
  hdr.step = step_;
  hdr.initial_elems = initial_.n;
  hdr.adapter_elems = adapter_elems_;
  hdr.layout_tag = layout_tag_;
  std::snprintf(hdr.version_str, sizeof(hdr.version_str), "%s",
                cur.version.c_str());
  std::memcpy(pinned_weights_, &hdr, sizeof(hdr));
  gpu_check(cudaMemcpyAsync(pinned_weights_ + sizeof(hdr), initial_.p,
                            init_bytes, cudaMemcpyDeviceToHost, stream_.value),
            "D2H initial state for shm sync");
  if (adap_bytes > 0) {
    const bf16 *src = trainer_ ? trainer_->forward_data() : active_adapter_.p;
    gpu_check(cudaMemcpyAsync(pinned_weights_ + sizeof(hdr) + init_bytes, src,
                              adap_bytes, cudaMemcpyDeviceToHost,
                              stream_.value),
              "D2H adapter weights for shm sync");
  }
  sync();
  const std::string tmp =
      path + ".tmp." +
      std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
  if (!f)
    throw std::runtime_error("failed to open weight shm temp file: " + tmp);
  f.write(reinterpret_cast<const char *>(pinned_weights_),
          static_cast<std::streamsize>(total_bytes));
  f.close();
  if (!f)
    throw std::runtime_error("failed to write weight shm file: " + tmp);
  std::filesystem::rename(tmp, path);
  return total_bytes;
}

size_t Runtime::read_weights_shm_file(const std::string &path) {
  if (is_learner_only())
    throw HttpError(400, "weights/sync import is disabled in learner role");
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw HttpError(400, "failed to open weight shm file: " + path);
  const auto sz = f.tellg();
  if (sz < static_cast<std::streamoff>(sizeof(WeightBlobHeader)))
    throw HttpError(400, "weight shm file too small");
  const size_t total_bytes = static_cast<size_t>(sz);
  ensure_pinned_weights(total_bytes);
  f.seekg(0, std::ios::beg);
  f.read(reinterpret_cast<char *>(pinned_weights_),
         static_cast<std::streamsize>(total_bytes));
  if (!f)
    throw std::runtime_error("failed to read weight shm file: " + path);
  WeightBlobHeader hdr{};
  std::memcpy(&hdr, pinned_weights_, sizeof(hdr));
  if (hdr.magic != WeightBlobHeader::kMagic)
    throw HttpError(400, "invalid or incompatible weight shm header "
                         "(expected RWKVRLW2; re-export from a matching "
                         "learner)");
  if (hdr.layout_tag != layout_tag_)
    throw HttpError(
        400, "weight snapshot model, vocabulary or adapter layout mismatch");
  if (hdr.initial_elems != active_initial_.n ||
      hdr.adapter_elems != adapter_elems_)
    throw HttpError(400, "weight shm tensor shape mismatch");
  const size_t init_bytes = active_initial_.n * sizeof(float);
  const size_t adap_bytes = adapter_elems_ * sizeof(bf16);
  if (total_bytes != sizeof(hdr) + init_bytes + adap_bytes)
    throw HttpError(400, "weight shm payload length mismatch");
  if (fast_)
    fast_->install(model_.base_fingerprint(), actor_adapter_targets_,
                   pinned_weights_ + sizeof(hdr) + init_bytes, adapter_elems_);
  weights_inconsistent_ = true;
  try {
    // In-place H2D copy into fixed GPU addresses: CUDA Graphs stay 100% valid!
    gpu_check(cudaMemcpyAsync(active_initial_.p, pinned_weights_ + sizeof(hdr),
                              init_bytes, cudaMemcpyHostToDevice,
                              stream_.value),
              "H2D initial state from shm sync");
    if (adap_bytes > 0) {
      gpu_check(cudaMemcpyAsync(active_adapter_.p,
                                pinned_weights_ + sizeof(hdr) + init_bytes,
                                adap_bytes, cudaMemcpyHostToDevice,
                                stream_.value),
                "H2D adapter weights from shm sync");
      refresh_repeated_b(active_view_);
    }
    sync();
  } catch (...) {
    if (fast_)
      fast_->invalidate();
    if (!policies_.empty() && !policies_.back()->version.empty())
      cache_->erase_identity(policies_.back()->version);
    throw;
  }
  ++active_weight_epoch_;
  std::string new_ver(hdr.version_str,
                      strnlen(hdr.version_str, sizeof(hdr.version_str)));
  if (new_ver.empty())
    new_ver = run_id_ + ":" + std::to_string(hdr.version_seq);
  const std::string prev_ver =
      policies_.empty() ? std::string{} : policies_.back()->version;
  if (!prev_ver.empty()) {
    cache_->erase_identity(prev_ver);
  }
  step_ = hdr.step;
  version_ = hdr.version_seq;
  if (!policies_.empty()) {
    policies_.back()->version = new_ver;
    policies_.back()->step = hdr.step;
    policies_.back()->view = active_view_;
    if (reference_ && reference_->step == 0 && hdr.step == 0 &&
        policies_.size() == 1) {
      reference_->version = new_ver;
    }
  }
  weights_inconsistent_ = false;
  return total_bytes;
}

Json::Value Runtime::weights_export(const Json::Value &r) {
  if (step_ != policies_.back()->step)
    throw HttpError(409, "publish before exporting learner weights");
  if (is_actor_only())
    throw HttpError(400, "weights/export is disabled in actor role");
  std::string path = o_.weights_shm;
  if (r.isMember("shm_path")) {
    require(r["shm_path"].isString() && !r["shm_path"].asString().empty(),
            "shm_path must be a nonempty string");
    path = r["shm_path"].asString();
  }
  require(!path.empty(), "weights/export requires shm_path or --weights-shm");
  auto started = Clock::now();
  const size_t bytes = write_weights_shm_file(path);
  Json::Value out;
  out["shm_path"] = path;
  out["policy_version"] = policies_.back()->version;
  out["step"] = Json::UInt64(step_);
  out["bytes"] = Json::UInt64(bytes);
  out["seconds"] =
      std::chrono::duration<double>(Clock::now() - started).count();
  return out;
}

Json::Value Runtime::weights_sync(const Json::Value &r) {
  if (is_learner_only())
    throw HttpError(400, "weights/sync is disabled in learner role");
  std::string path = o_.weights_shm;
  if (r.isMember("shm_path")) {
    require(r["shm_path"].isString() && !r["shm_path"].asString().empty(),
            "shm_path must be a nonempty string");
    path = r["shm_path"].asString();
  }
  require(!path.empty(), "weights/sync requires shm_path or --weights-shm");
  auto started = Clock::now();
  const size_t bytes = read_weights_shm_file(path);
  Json::Value out;
  out["shm_path"] = path;
  out["policy_version"] = policies_.back()->version;
  out["step"] = Json::UInt64(step_);
  out["bytes"] = Json::UInt64(bytes);
  out["seconds"] =
      std::chrono::duration<double>(Clock::now() - started).count();
  return out;
}
} // namespace rwkv_online_rl::detail
