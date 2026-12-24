#pragma once
#include "options.hpp"

namespace rwkv_online_rl::detail {
struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    gpu_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
              "RL stream");
  }
  ~Stream() {
    rwkv_gpu::check_cleanup(cudaStreamDestroy(value), "cudaStreamDestroy");
  }
};
template <class T>
std::vector<T> download(const DeviceBuffer<T> &d, cudaStream_t s) {
  std::vector<T> h(d.n);
  gpu_check(cudaMemcpyAsync(h.data(), d.p, d.n * sizeof(T),
                            cudaMemcpyDeviceToHost, s),
            "download snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot ready");
  return h;
}
template <class T>
void upload(DeviceBuffer<T> &d, const std::vector<T> &h, cudaStream_t s) {
  d.resize(h.size(), "upload snapshot");
  gpu_check(cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(T),
                            cudaMemcpyHostToDevice, s),
            "upload snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot uploaded");
}
struct Policy {
  std::string version, directory;
  uint64_t step = 0;
  FrozenModelView view;
  DeviceBuffer<float> initial;
  DeviceBuffer<bf16> adapter;
  bool cache_enabled = true;
};
struct WeightBlobHeader {
  static constexpr uint64_t kMagic = 0x52574B56524C5731ULL; // "RWKVRLW1"
  uint64_t magic = kMagic;
  uint64_t version_seq = 0;
  uint64_t step = 0;
  uint64_t initial_elems = 0;
  uint64_t adapter_elems = 0;
  uint64_t layout_tag = 0;
  char version_str[64]{};
};
using Sample = RlSample;
// Stop conditions of one completions request. A row stops on the token that
// completes a match; that token stays in tokens/logprobs and the cache.
struct StopRules {
  std::set<int> ids;
  std::vector<std::vector<int>> sequences;
  std::vector<std::string> strings;
};
// One prompt of a completions request, decoded in its own BatchDecoder row.
struct Rollout {
  Clock::time_point prefill_start{}, decode_start{};
  std::vector<int> prompt, generated;
  std::vector<int64_t> prefix;
  std::vector<float> logprobs;
  std::string stop_tail; // same bounded byte suffix as the inference engine
  std::mt19937_64 rng;
  size_t cached = 0;
  int limit = 0;
  bool active = true;
  std::string finish = "length";
  Json::Value matched;
  int next = 0;
  float next_logprob = 0;
  uint64_t weight_epoch = 0;
  std::string policy_version;
};
inline std::pair<int, float> sample(const float *logits, int vocab,
                                    float temperature, std::mt19937_64 &rng) {
  float maximum = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite rollout logits");
    if (v > maximum)
      maximum = v;
  }
  thread_local std::vector<double> cdf;
  if (static_cast<int>(cdf.size()) != vocab)
    cdf.resize(vocab);
  const float inv_t = 1.0f / temperature;
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) {
    sum += std::exp(double(logits[i] - maximum) * inv_t);
    cdf[i] = sum;
  }
  const double target = std::generate_canonical<double, 53>(rng) * sum;
  auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
  int id = it == cdf.end() ? (vocab - 1) : int(it - cdf.begin());
  float logprob = float(double(logits[id] - maximum) * inv_t - std::log(sum));
  return {id, logprob};
}
[[maybe_unused]] inline std::pair<int, float>
sample_bf16(const bf16 *logits, int vocab, float temperature,
            std::mt19937_64 &rng) {
  float maximum = -std::numeric_limits<float>::infinity();
  thread_local std::vector<float> f32;
  if (static_cast<int>(f32.size()) != vocab)
    f32.resize(vocab);
  for (int i = 0; i < vocab; ++i) {
    const float v = to_float(logits[i]);
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite rollout logits");
    f32[i] = v;
    if (v > maximum)
      maximum = v;
  }
  return sample(f32.data(), vocab, temperature, rng);
}
// Runs f(0..n-1) on up to hardware_concurrency threads; rethrows the first
// exception after all threads finish. f must only touch its own index.
template <class F> void parallel_for(size_t n, const F &f) {
  const size_t workers =
      std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  auto work = [&] {
    for (size_t i; (i = next++) < n;) {
      try {
        f(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
          error = std::current_exception();
      }
    }
  };
  std::vector<std::thread> pool;
  for (size_t w = 1; w < workers; ++w)
    pool.emplace_back(work);
  work();
  for (auto &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

} // namespace rwkv_online_rl::detail
