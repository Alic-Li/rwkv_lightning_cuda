#pragma once
#include "rwkv/runtime/mtp_options.hpp"
#include "rwkv/inference/prefix_cache_capacity.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rwkv7_server {

class InferenceEngine;
class PrefillAdmissionController;

// Owns the currently resident GPU model and its matching prefill admission
// controller. A Lease pins both for a request, so a dynamic model switch can
// never destroy weights, prefix cache, or admission state still in use.
class ModelRouter {
 public:
  struct LoadedRuntime {
    std::shared_ptr<InferenceEngine> engine;
    std::shared_ptr<PrefillAdmissionController> admission;
  };

  class Lease {
   public:
    Lease() = default;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;
    ~Lease();

    InferenceEngine& engine() const;
    std::shared_ptr<PrefillAdmissionController> admission() const;
    explicit operator bool() const { return static_cast<bool>(runtime_) && static_cast<bool>(runtime_->engine); }

   private:
    friend class ModelRouter;
    Lease(ModelRouter* router, std::shared_ptr<LoadedRuntime> runtime);
    void release();
    ModelRouter* router_ = nullptr;
    std::shared_ptr<LoadedRuntime> runtime_;
  };

  // The static constructor preserves the single-model startup path while
  // constructing a warmed PrefillAdmissionController for unified routing.
  explicit ModelRouter(std::shared_ptr<InferenceEngine> engine);
  // In dynamic mode model_directory contains selectable .pth or .rwkvq files
  // and is rescanned live on model listing and load().
  ModelRouter(std::filesystem::path model_directory, std::shared_ptr<class TrieTokenizer> tokenizer,
              int prefill_chunk_size, bool use_wkv32, bool chunk_load = false,
              std::string cmix_sparse = "no-fc", std::string tune_cache = {},
              bool retune = false, std::string tune_cache_directory = {},
              int max_decode_batch_size = 64, PrefixCacheCapacity cache_capacity = {},
              MtpOptions mtp = {}, bool strict_batch_parity = false);

  // Pins the currently loaded model for a request. Request model IDs are not
  // routing directives: switching is exclusively done by load().
  Lease acquire();
  // Non-blocking snapshot lease for status probes (returns nullopt while
  // switching or before any model is loaded, so I/O threads never stall).
  std::optional<Lease> try_acquire();
  std::string load(const std::string& model_id);
  std::vector<std::string> model_ids() const;
  bool dynamic_loading_enabled() const { return dynamic_; }
  bool is_loading() const;
  std::string current_model_id() const;

 private:
  static std::shared_ptr<LoadedRuntime> make_loaded_runtime(
      std::shared_ptr<InferenceEngine> engine);
  static std::unordered_map<std::string, std::filesystem::path> scan_directory(
      const std::filesystem::path& directory);
  void release_lease();
  std::pair<std::string, std::filesystem::path> resolve_model_or_throw(
      const std::string& requested_model) const;

  bool dynamic_ = false;
  std::filesystem::path model_directory_;
  std::shared_ptr<class TrieTokenizer> tokenizer_;
  PrefixCacheCapacity cache_capacity_;
  int prefill_chunk_size_ = 128;
  int max_decode_batch_size_ = 64;
  bool use_wkv32_ = false;
  bool chunk_load_ = false;
  std::string cmix_sparse_ = "no-fc";
  std::string tune_cache_;
  bool retune_ = false;
  std::string tune_cache_directory_;
  MtpOptions mtp_;
  bool strict_batch_parity_ = false;

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::shared_ptr<LoadedRuntime> current_runtime_;
  std::string current_id_;
  std::size_t active_leases_ = 0;
  bool loading_ = false;
  std::deque<std::uint64_t> load_queue_;
  std::uint64_t next_load_ticket_ = 0;
};

}  // namespace rwkv7_server
