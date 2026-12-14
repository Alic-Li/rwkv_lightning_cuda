#pragma once

#include "forward.hpp"
#include <future>
#include <mutex>

namespace rwkv7_server {

struct ModelBackend::Impl {
  explicit Impl(std::string path, bool use_wkv32_, bool chunk_load_,
                std::string cmix_sparse_, const MtpOptions& options, bool strict_batch_parity);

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
  modeling::HipWeights weights;
  int mtp_max_batch_size;
  std::shared_ptr<modeling::MtpWeights> mtp;
  modeling::DecodeWorkspaceCache decode_workspace;
  std::mutex copy_mutex;
  hipStream_t copy_stream = nullptr;
  hipEvent_t copy_ready = nullptr;
  rwkv7_fast_v4::DeviceBuffer<unsigned char> copy_descriptors;
  std::mutex state_stream_mutex;
  hipStream_t state_stream = nullptr;
  // Last member: destroyed first, joining the hash before its inputs go.
  std::future<void> fingerprint_job;

  ~Impl();
};

}  // namespace rwkv7_server
