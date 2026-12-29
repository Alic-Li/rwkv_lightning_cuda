#include "backend_impl.hpp"
#include "mtp_config.hpp"
#include "rwkv/io/fingerprint.hpp"
#include "rwkv_quantized.hpp"
#include <filesystem>

namespace rwkv7_server {

using namespace modeling;

ModelBackend::Impl::Impl(std::string path, bool use_wkv32_, bool chunk_load_,
                         std::string cmix_sparse_, const MtpOptions& options)
    : model_path(std::move(path)),
      model_name(std::filesystem::path(model_path).stem().string()),
      use_wkv32(use_wkv32_), chunk_load(chunk_load_),
      cmix_sparse(std::move(cmix_sparse_)),
      weights(load_backend_weights(model_path, chunk_load, cmix_sparse != "off")),
      mtp_max_batch_size(options.max_batch_size),
      mtp_copy_match(options.copy_match) {
  rwkv7_fast_v4::check_cuda(cudaGetDevice(&device), "query backend device");
  options.validate(use_wkv32);
  if (!options.path.empty()) mtp = load_mtp(options, weights);
  fingerprint_job = std::async(std::launch::async, [this] {
    try {
      fingerprint();
    } catch (...) {
    }
  });
}

bool ModelBackend::wants_history() const { return impl_->mtp && impl_->mtp_copy_match > 0; }

std::unique_ptr<SpeculativeDecoder> ModelBackend::speculative_decoder(int batch_size) const {
  if (batch_size < 1 || batch_size > impl_->mtp_max_batch_size) return {};
  if (impl_->mtp) return make_decoder(*this, impl_->weights, *impl_->mtp, impl_->cmix_sparse, batch_size);
  return {};
}

ModelBackend::Impl::~Impl() {
  if (state_stream != nullptr) rwkv_gpu::check_cleanup(cudaStreamDestroy(state_stream), "cudaStreamDestroy");
  if (copy_stream != nullptr) rwkv_gpu::check_cleanup(cudaStreamDestroy(copy_stream), "cudaStreamDestroy");
  if (copy_ready != nullptr) rwkv_gpu::check_cleanup(cudaEventDestroy(copy_ready), "cudaEventDestroy");
}

const std::string& ModelBackend::Impl::fingerprint() const {
  std::call_once(fingerprint_once, [this] {
    fingerprint_value = llm_infer::is_quantized_archive(model_path)
                            ? rwkv7_miss::source_fingerprint(model_path)
                            : rwkv7_miss::fingerprint_file(model_path);
  });
  return fingerprint_value;
}

const half* ModelBackend::Impl::ensure_raw_emb_gpu() const {
  std::call_once(raw_emb_once, [this] {
    rwkv7_fast_v4::check_cuda(cudaSetDevice(device), "select raw emb device");
    load_raw_emb_f16_gpu(model_path, weights.dims, raw_emb_f16);
  });
  return raw_emb_f16.p;
}

}  // namespace rwkv7_server
