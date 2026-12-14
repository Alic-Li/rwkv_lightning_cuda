#include "backend_impl.hpp"
#include "mtp_config.hpp"
#include "tuning.hpp"
#include "rwkv/io/fingerprint.hpp"
#include "rwkv_quantized.hpp"
#include <filesystem>
#include <limits>

namespace rwkv7_server {

using namespace modeling;

ModelBackend::Impl::Impl(std::string path, bool use_wkv32_, bool chunk_load_, std::string cmix_sparse_,
                         std::string tune_cache_, bool retune_, std::string tune_cache_directory_,
                         const MtpOptions& options, bool strict_batch_parity)
    : model_path(std::move(path)),
      model_name(std::filesystem::path(model_path).stem().string()),
      use_wkv32(use_wkv32_),
      chunk_load(chunk_load_),
      cmix_sparse(std::move(cmix_sparse_)),
      tune_cache(std::move(tune_cache_)),
      retune(retune_),
      tune_cache_directory(std::move(tune_cache_directory_)),
      weights(load_backend_weights(model_path, chunk_load)),
      mtp_max_batch_size(options.max_batch_size) {
  configure_w8a16_tuning(weights, model_path, tune_cache, tune_cache_directory, retune);
  check_cuda(cudaGetDevice(&device), "query backend device");
  if (strict_batch_parity && (cmix_sparse != "off" || llm_infer::is_quantized_archive(model_path)))
    throw std::invalid_argument("--strict-batch-parity requires unquantized weights and --cmix-sparse off");
  weights.strict_batch_parity = strict_batch_parity;
  options.validate(use_wkv32);
  if (!options.path.empty()) mtp = load_mtp(options, weights);
  // Hash the base model off the request path so the first adapter request
  // does not wait for it; failures surface again on first adapter use.
  fingerprint_job = std::async(std::launch::async, [this] {
    try {
      fingerprint();
    } catch (...) {
    }
  });
}

std::unique_ptr<SpeculativeDecoder> ModelBackend::speculative_decoder(int batch_size) const {
  if (batch_size < 1 || batch_size > impl_->mtp_max_batch_size) return {};
  if (impl_->mtp) return make_decoder(*this, impl_->weights, *impl_->mtp, impl_->cmix_sparse, batch_size);
  return {};
}

ModelBackend::Impl::~Impl() {
  if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
  if (copy_ready != nullptr) cudaEventDestroy(copy_ready);
  if (!weights.cmix_stats.enabled) return;
  std::vector<unsigned long long> nonzero(weights.dims.layers);
  std::vector<unsigned long long> total(weights.dims.layers);
  std::vector<unsigned int> max_bits(weights.dims.layers);
  check_cuda(cudaMemcpy(nonzero.data(), weights.cmix_stats.nonzero.p,
                        nonzero.size() * sizeof(nonzero.front()), cudaMemcpyDeviceToHost),
             "copy cmix stats nonzero");
  check_cuda(cudaMemcpy(total.data(), weights.cmix_stats.total.p,
                        total.size() * sizeof(total.front()), cudaMemcpyDeviceToHost),
             "copy cmix stats total");
  check_cuda(cudaMemcpy(max_bits.data(), weights.cmix_stats.max_bits.p,
                        max_bits.size() * sizeof(max_bits.front()), cudaMemcpyDeviceToHost),
             "copy cmix stats max");
  std::cout << "cmix_stats_begin\n";
  for (int layer = 0; layer < weights.dims.layers; ++layer) {
    const double ratio = total[layer] == 0
                             ? 0.0
                             : static_cast<double>(nonzero[layer]) / static_cast<double>(total[layer]);
    float max_relu2 = 0.0f;
    std::memcpy(&max_relu2, &max_bits[layer], sizeof(max_relu2));
    std::cout << "cmix_stats layer=" << layer
              << " decode_steps=" << (weights.dims.ffn == 0 ? 0 : total[layer] / weights.dims.ffn)
              << " nonzero=" << nonzero[layer]
              << " total=" << total[layer]
              << " ratio=" << ratio
              << " max_relu2=" << max_relu2;
    const GpuTensor* value = weights.layers[static_cast<std::size_t>(layer)].ffn_value_w;
    if (value != nullptr && value->is_int8() && value->scale.n > 0) {
      std::vector<std::uint16_t> scales(value->scale.n);
      check_cuda(cudaMemcpy(scales.data(), value->scale.p,
                            scales.size() * sizeof(scales.front()), cudaMemcpyDeviceToHost),
                 "copy cmix stats scales");
      float min_scale = std::numeric_limits<float>::infinity();
      for (std::uint16_t bits : scales) {
        min_scale = std::min(min_scale, __half2float(*reinterpret_cast<const half*>(&bits)));
      }
      const double average_nnz = ratio * weights.dims.ffn;
      const double overflow_est = min_scale > 0.0f
                                      ? static_cast<double>(max_relu2) * average_nnz * 127.0 / min_scale
                                      : std::numeric_limits<double>::infinity();
      std::cout << " scale_min=" << min_scale << " overflow_est=" << overflow_est;
    }
    std::cout << "\n";
  }
  std::cout << "cmix_stats_end\n";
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
    check_cuda(cudaSetDevice(device), "select raw emb device");
    load_raw_emb_f16_gpu(model_path, weights.dims, raw_emb_f16);
  });
  return raw_emb_f16.p;
}

}  // namespace rwkv7_server
