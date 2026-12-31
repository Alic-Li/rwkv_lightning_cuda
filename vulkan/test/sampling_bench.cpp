// Compile against either backend's sampling.h and rwkv7_fast_backend_core.
#include "sampling.h"
#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template <class T>
struct Buffer {
  T* p = nullptr;
  explicit Buffer(std::size_t n) { check(cudaMalloc(&p, sizeof(T) * n)); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

double median(std::array<double, 60> samples) {
  std::sort(samples.begin(), samples.end());
  return (samples[29] + samples[30]) / 2;
}

// Use the same prompts and fixed decode IDs as rwkv_model_bench. Synchronize
// each phase separately so samples include the cost of submitting the draw.
void benchmark_decode(const char* path) {
  using namespace rwkv_sampling;
  rwkv7_server::ModelBackend model(path, false, true, "off");
  const int vocab = model.vocab_size();
  std::cout << "batch,decode_us,sample_us,sample_percent\n";
  for (int b : {1, 8, 32, 128}) {
    std::mt19937 rng(1380668983);
    std::uniform_int_distribution<int> token(0, vocab - 1);
    std::vector<std::vector<std::int64_t>> prompt(b, std::vector<std::int64_t>(32));
    for (auto& row : prompt) {
      for (auto& id : row) id = token(rng);
    }
    std::unordered_set<int> used;
    std::vector<std::int64_t> ids(b);
    for (auto& id : ids) {
      do {
        id = token(rng);
      } while (!used.insert(id).second && used.size() < std::size_t(vocab));
    }
    auto state = model.create_state(b);
    rwkv7_server::DeviceLogits logits;
    model.forward_prefill(prompt, state, logits);
    Buffer<TokenHistory> history(b * vocab);
    Buffer<float> scratch(b * vocab);
    Buffer<int> output(b);
    Buffer<unsigned char> states(rand_state_bytes(b));
    check(cudaMemset(history.p, 0, sizeof(TokenHistory) * b * vocab));
    check(setup_rand_raw(states.p, 1380668983, b, nullptr));
    std::array<double, 60> decode, draw, share;
    using Clock = std::chrono::steady_clock;
    using Microseconds = std::chrono::duration<double, std::micro>;
    for (int i = -10; i < 60; ++i) {
      const auto start = Clock::now();
      model.forward_decode(ids, state, logits);
      check(cudaDeviceSynchronize());
      const auto middle = Clock::now();
      check(batch_sampling_repetition_temperature_topk_topp_raw(
          logits.values.p, history.p, output.p, states.p, scratch.p, b, 1, vocab,
          1, 0.1, 0.99, 1, 500, 0.5, nullptr));
      check(cudaDeviceSynchronize());
      const auto end = Clock::now();
      if (i < 0) continue;
      decode[i] = Microseconds(middle - start).count();
      draw[i] = Microseconds(end - middle).count();
      share[i] = 100 * draw[i] / (decode[i] + draw[i]);
    }
    std::cout << b << ',' << median(decode) << ',' << median(draw) << ',' << median(share) << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) {
    benchmark_decode(argv[1]);
    return 0;
  }
  if (argc != 1) {
    std::cerr << "usage: rwkv_vulkan_sampling_bench [MODEL]\n";
    return 2;
  }
  using namespace rwkv_sampling;
  constexpr int vocab = 65536, max_batch = 128, n = max_batch * vocab;
  std::mt19937 rng(1380668983);
  std::normal_distribution<float> normal(0.f, 2.f);
  std::vector<float> scores(n);
  for (auto& v : scores) v = float(half(normal(rng)));
  Buffer<float> logits(n), scratch(n);
  Buffer<TokenHistory> history(n);
  Buffer<int> output(max_batch);
  Buffer<unsigned char> states(rand_state_bytes(max_batch));
  check(cudaMemcpy(logits.p, scores.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
  std::cout << "batch,top_k,median_us\n";
  for (int b : {1, 8, 32, 128}) {
    for (int k : {1, 500, 0}) {
      check(cudaMemset(history.p, 0, sizeof(TokenHistory) * b * vocab));
      check(setup_rand_raw(states.p, 1380668983, b, nullptr));
      auto run = [&] {
        check(batch_sampling_repetition_temperature_topk_topp_raw(
            logits.p, history.p, output.p, states.p, scratch.p, b, 1, vocab,
            1, 0.1, 0.99, k == 1 ? 0 : 1, k, 0.5, nullptr));
      };
      for (int i = 0; i < 8; ++i) run();
      check(cudaDeviceSynchronize());
      std::array<double, 9> samples;
      for (double& us : samples) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; ++i) run();
        check(cudaDeviceSynchronize());
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 32;
      }
      std::sort(samples.begin(), samples.end());
      std::cout << b << ',' << k << ',' << samples[4] << std::endl;
    }
  }
}
