#pragma once

#include "forward.hpp"
#include <future>
#include <mutex>

namespace rwkv7_server {

struct ModelBackend::Impl {
  explicit Impl(std::string path, bool use_wkv32_, bool chunk_load_,
                std::string cmix_sparse_, const MtpOptions& options);

  const std::string& fingerprint() const;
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
  modeling::VulkanWeights weights;
  int mtp_max_batch_size = 0;
  int mtp_copy_match = 0;
  std::shared_ptr<modeling::MtpWeights> mtp;
  modeling::DecodeWorkspaceCache decode_workspace;
  std::mutex copy_mutex;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t copy_ready = nullptr;
  rwkv7_fast_v4::DeviceBuffer<unsigned char> copy_descriptors;
  std::mutex state_stream_mutex;
  cudaStream_t state_stream = nullptr;
  std::future<void> fingerprint_job;

  ~Impl();
};

}  // namespace rwkv7_server
