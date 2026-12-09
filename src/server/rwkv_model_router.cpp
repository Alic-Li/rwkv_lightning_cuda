#include "rwkv/server/rwkv_model_router.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "rwkv/inference/rwkv_inference_engine.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv/server/router/request_registry.hpp"
#include "rwkv/server/rwkv_prefill_admission.hpp"
#include "rwkv/server/rwkv_state_cache.hpp"

namespace rwkv7_server {

ModelRouter::Lease::Lease(ModelRouter* router, std::shared_ptr<LoadedRuntime> runtime)
    : router_(router), runtime_(std::move(runtime)) {}
ModelRouter::Lease::Lease(Lease&& other) noexcept
    : router_(other.router_), runtime_(std::move(other.runtime_)) {
  other.router_ = nullptr;
}
ModelRouter::Lease& ModelRouter::Lease::operator=(Lease&& other) noexcept {
  if (this != &other) {
    release();
    router_ = other.router_;
    runtime_ = std::move(other.runtime_);
    other.router_ = nullptr;
  }
  return *this;
}
ModelRouter::Lease::~Lease() { release(); }
InferenceEngine& ModelRouter::Lease::engine() const { return *runtime_->engine; }
std::shared_ptr<PrefillAdmissionController> ModelRouter::Lease::admission() const {
  return runtime_->admission;
}
void ModelRouter::Lease::release() {
  runtime_.reset();
  if (router_) router_->release_lease();
  router_ = nullptr;
}

std::shared_ptr<ModelRouter::LoadedRuntime> ModelRouter::make_loaded_runtime(
    std::shared_ptr<InferenceEngine> engine) {
  // Run one single-row warmup over a full prefill chunk before sizing the
  // admission controller so lazy cuBLASLt/hipBLASLt workspaces are accounted for.
  try {
    std::string prompt;
    for (int i = 0; i < engine->prefill_chunk_size(); ++i) {
      prompt += " hello";
    }
    GenerateOptions warmup;
    warmup.max_tokens = 2;
    warmup.stop_tokens.clear();
    engine->batch_generate({prompt}, warmup);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[PrefillQueue] warmup generation failed: %s\n", error.what());
  }
  const std::size_t baseline_device_bytes =
      rwkv7_fast_v4::live_device_buffer_bytes().load(std::memory_order_relaxed);
  auto admission = std::make_shared<PrefillAdmissionController>(
      PrefillAdmissionController::ReservedCapacityProvider(
          [engine, baseline_device_bytes](int reserved_batch_size) {
            auto cap = engine->model()->query_prefill_capacity(engine->prefill_chunk_size());
            if (reserved_batch_size > 0 && cap.bytes_per_batch > 0) {
              const std::size_t live_bytes =
                  rwkv7_fast_v4::live_device_buffer_bytes().load(std::memory_order_relaxed);
              const std::size_t extra_own_bytes =
                  live_bytes > baseline_device_bytes ? (live_bytes - baseline_device_bytes) : 0;
              // Re-credit VRAM already allocated by our own in-flight requests
              // (capped at their reserved budget + shared prefill workspace) so
              // PrefillAdmissionController does not double-subtract reserved slots,
              // while external GPU memory pressure still shrinks capacity immediately.
              const std::size_t max_credit =
                  static_cast<std::size_t>(reserved_batch_size) * cap.bytes_per_batch +
                  cap.shared_workspace_bytes;
              const std::size_t credit = std::min(extra_own_bytes, max_credit);
              if (credit > 0) {
                const std::size_t effective_free = cap.free_vram_bytes + credit;
                constexpr std::size_t kMinimumReserveBytes = static_cast<std::size_t>(512) << 20;
                const std::size_t reserve = std::max(kMinimumReserveBytes, effective_free / 10);
                const std::size_t unavailable = reserve + cap.shared_workspace_bytes;
                const std::size_t usable =
                    effective_free > unavailable ? (effective_free - unavailable) : 0;
                const std::size_t max_batch = usable / cap.bytes_per_batch;
                cap.max_batch_size = static_cast<int>(std::min<std::size_t>(
                    max_batch, static_cast<std::size_t>(std::numeric_limits<int>::max())));
              }
            }
            return cap;
          }));
  auto runtime = std::make_shared<LoadedRuntime>();
  runtime->engine = std::move(engine);
  runtime->admission = std::move(admission);
  return runtime;
}

std::unordered_map<std::string, std::filesystem::path> ModelRouter::scan_directory(
    const std::filesystem::path& directory) {
  if (!std::filesystem::is_directory(directory)) {
    throw std::runtime_error("--model-path must be a directory when --enable-dynamic-loading is set: " +
                             directory.string());
  }
  std::unordered_map<std::string, std::filesystem::path> found;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    std::error_code ec;
    if (!entry.is_regular_file(ec) || ec) continue;
    const auto ext = entry.path().extension();
    if (ext != ".pth" && ext != ".rwkvq") continue;
    const std::string id = entry.path().stem().string();
    if (!found.emplace(id, entry.path()).second) {
      throw std::runtime_error("duplicate dynamic model id: " + id);
    }
  }
  return found;
}

ModelRouter::ModelRouter(std::shared_ptr<InferenceEngine> engine)
    : current_runtime_(make_loaded_runtime(std::move(engine))),
      current_id_(current_runtime_->engine->model_name()) {}

ModelRouter::ModelRouter(std::filesystem::path model_directory,
                         std::shared_ptr<TrieTokenizer> tokenizer,
                         int prefill_chunk_size, bool use_wkv32, bool chunk_load,
                         std::string cmix_sparse, std::string tune_cache, bool retune,
                         std::string tune_cache_directory, int max_decode_batch_size, PrefixCacheCapacity cache_capacity)
    : dynamic_(true),
      model_directory_(std::move(model_directory)),
      tokenizer_(std::move(tokenizer)),
      cache_capacity_(cache_capacity),
      prefill_chunk_size_(prefill_chunk_size),
      max_decode_batch_size_(max_decode_batch_size),
      use_wkv32_(use_wkv32),
      chunk_load_(chunk_load),
      cmix_sparse_(std::move(cmix_sparse)),
      tune_cache_(std::move(tune_cache)),
      retune_(retune),
      tune_cache_directory_(std::move(tune_cache_directory)) {
  const auto initial = scan_directory(model_directory_);
  if (initial.empty()) {
    throw std::runtime_error("no .pth or .rwkvq model files found in: " + model_directory_.string());
  }
}

std::pair<std::string, std::filesystem::path> ModelRouter::resolve_model_or_throw(
    const std::string& requested_model) const {
  if (!dynamic_) {
    return {current_model_id(), {}};
  }
  if (requested_model.empty()) {
    throw std::runtime_error("'model' is required");
  }
  const auto paths = scan_directory(model_directory_);
  const auto it = paths.find(requested_model);
  if (it == paths.end()) {
    throw std::runtime_error("unknown model: " + requested_model);
  }
  return {it->first, it->second};
}

ModelRouter::Lease ModelRouter::acquire() {
  std::lock_guard<std::mutex> lock(mutex_);
  // Fail fast while a dynamic switch is queued or active so incoming requests
  // never block generation_workers threads needed by in-flight SSE tasks to drain.
  if (loading_ || !load_queue_.empty()) {
    throw std::runtime_error("model switch in progress; retry shortly");
  }
  if (!current_runtime_ || !current_runtime_->engine) {
    throw std::runtime_error("no model is loaded; call POST /v1/model/load first");
  }
  ++active_leases_;
  return Lease(this, current_runtime_);
}

std::optional<ModelRouter::Lease> ModelRouter::try_acquire() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (loading_ || !load_queue_.empty() || !current_runtime_ || !current_runtime_->engine) {
    return std::nullopt;
  }
  ++active_leases_;
  return Lease(this, current_runtime_);
}

std::string ModelRouter::load(const std::string& requested_model) {
  if (!dynamic_) {
    const std::string active = current_model_id();
    if (requested_model != active) {
      throw std::runtime_error("dynamic model loading is disabled");
    }
    return active;
  }
  const auto [id, model_path] = resolve_model_or_throw(requested_model);

  std::unique_lock<std::mutex> lock(mutex_);
  const std::uint64_t ticket = next_load_ticket_++;
  load_queue_.push_back(ticket);
  changed_.wait(lock, [this, ticket] {
    return load_queue_.front() == ticket && !loading_ && active_leases_ == 0;
  });
  if (current_runtime_ && current_id_ == id) {
    load_queue_.pop_front();
    changed_.notify_all();
    return id;
  }
  loading_ = true;
  auto old_runtime = std::move(current_runtime_);
  current_id_.clear();
  lock.unlock();

  // Release all GPU resources strictly outside mutex_ so Drogon I/O threads
  // calling try_acquire() on /v1/server/status never stall during teardown.
  router::RequestRegistry::instance().clear_paused();
  StateCacheManager::instance().clear_l1();
  old_runtime.reset();
  rwkv7_miss::adapter_cache().trim();
  rwkv_gpu::check_cleanup(cudaDeviceSynchronize(), "synchronize GPU before dynamic model load");

  std::shared_ptr<LoadedRuntime> loaded;
  try {
    auto backend = std::make_shared<ModelBackend>(
        model_path.string(), use_wkv32_, chunk_load_, cmix_sparse_, tune_cache_, retune_,
        tune_cache_directory_);
    auto engine = std::make_shared<InferenceEngine>(
        backend, tokenizer_, backend->model_name(), prefill_chunk_size_, cache_capacity_,
        max_decode_batch_size_);
    loaded = make_loaded_runtime(std::move(engine));
  } catch (...) {
    lock.lock();
    loading_ = false;
    load_queue_.pop_front();
    changed_.notify_all();
    throw;
  }
  lock.lock();
  current_runtime_ = std::move(loaded);
  current_id_ = id;
  loading_ = false;
  load_queue_.pop_front();
  changed_.notify_all();
  return id;
}

void ModelRouter::release_lease() {
  std::lock_guard<std::mutex> lock(mutex_);
  --active_leases_;
  changed_.notify_all();
}

std::vector<std::string> ModelRouter::model_ids() const {
  if (!dynamic_) {
    const auto id = current_model_id();
    if (id.empty()) return {};
    return {id};
  }
  std::vector<std::string> ids;
  const auto paths = scan_directory(model_directory_);
  ids.reserve(paths.size());
  for (const auto& item : paths) ids.push_back(item.first);
  std::sort(ids.begin(), ids.end());
  return ids;
}

bool ModelRouter::is_loading() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return loading_ || !load_queue_.empty();
}

std::string ModelRouter::current_model_id() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return current_id_;
}

}  // namespace rwkv7_server
