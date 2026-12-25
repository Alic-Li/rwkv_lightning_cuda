#pragma once

#include "forward.hpp"
#include "pinned_host_buffer.hpp"
#include <future>
#include <mutex>

namespace rwkv7_server {

struct ModelBackend::Impl {
  explicit Impl(std::string path, bool use_wkv32_, bool chunk_load_, std::string cmix_sparse_,
                std::string tune_cache_, bool retune_, std::string tune_cache_directory_,
                const MtpOptions& options);

  ~Impl();

  // Base digest is only needed to bind adapters; hashing a multi-GiB model at
  // startup would delay every server, so compute it on first adapter use.
  const std::string& fingerprint() const;
  // Lazy GPU raw embedding table: zero VRAM/startup cost for text-only callers.
  const half* ensure_raw_emb_gpu() const;
  mutable std::once_flag fingerprint_once;
  mutable std::once_flag raw_emb_once;
  mutable rwkv7_fast_v4::DeviceBuffer<half> raw_emb_f16;
  int device = 0;
  mutable std::string fingerprint_value;
  const std::string runtime_identity = rwkv7_miss::new_runtime_identity();
  std::string model_path;
  std::string model_name;
  bool use_wkv32 = false;
  bool chunk_load = false;
  std::string cmix_sparse = "no-fc";
  std::string tune_cache;
  bool retune = false;
  std::string tune_cache_directory;
  modeling::CudaWeights weights;
  int mtp_max_batch_size;
  int mtp_copy_match;
  std::shared_ptr<modeling::MtpWeights> mtp;
  std::mutex copy_mutex;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t copy_ready = nullptr;
  rwkv7_fast_v4::DeviceBuffer<unsigned char> copy_descriptors;
  modeling::PinnedHostBuffer copy_descriptors_host;
  // Last member: destroyed first, joining the hash before its inputs go.
  std::future<void> fingerprint_job;
};

}  // namespace rwkv7_server
