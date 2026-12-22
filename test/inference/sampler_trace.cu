// Optional real-model trace for check_albatross.py. No Python or libtorch linkage.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "rwkv/inference/rwkv_sampler.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "sampling.h"

#ifdef RWKV_USE_HIP
#include <hiprand/hiprand_kernel.h>
using RandomState = hiprandStatePhilox4_32_10_t;
#else
#include <curand_kernel.h>
using RandomState = curandStatePhilox4_32_10_t;
#endif

namespace {
using namespace rwkv7_server;

// Preview the sampler's draw without advancing its state.
__global__ void peek_draw(const RandomState* state, float* draw) {
  auto copy = *state;
#ifdef RWKV_USE_HIP
  float u = hiprand_uniform(&copy);
#else
  float u = curand_uniform(&copy);
#endif
  *draw = u == 1.f ? 0.f : u;
}

template <typename T>
void write_device(std::ofstream& out, const T* device, size_t n) {
  static std::vector<T> host;
  host.resize(n);
  rwkv7_fast_v4::check_cuda(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost),
                            "read sampler trace");
  out.write(reinterpret_cast<const char*>(host.data()), n * sizeof(T));
}

void trace(const char* model_path, const std::string& profile, const char* output) {
  constexpr int prefill = 24576, steps = 8192, chunk_size = 1024;
  GenerateOptions opts;
  if (profile == "strong") {
    opts.top_p = 0.75;
    opts.alpha_presence = 0.5;
    opts.alpha_frequency = 0.8;
    opts.alpha_decay = 0.996;
  } else if (profile != "default") {
    throw std::invalid_argument("expected default or strong");
  }
  TrieTokenizer tokenizer;
  if (tokenizer.load("assets/rwkv_vocab_v20230424.txt") != kTokenizerSuccess)
    throw std::runtime_error("cannot load vocabulary");
  std::ifstream input("README_zh.md", std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(input)), {});
  if (text.empty()) throw std::runtime_error("run from the repository root");
  const auto content = tokenizer.encode(text);
  const auto suffix = tokenizer.encode(
      "\n\nUser: 请写一篇完整的长篇技术报告，结合上文介绍 RWKV 的特色和典型应用，逐条详细说明。\n\nAssistant:");
  std::vector<int64_t> prompt;
  for (int i = 0; i < prefill - static_cast<int>(suffix.size()); ++i)
    prompt.push_back(content[i % content.size()]);
  prompt.insert(prompt.end(), suffix.begin(), suffix.end());

  ModelBackend model(model_path, false, true, "off");
  const int vocab = model.vocab_size();
  auto state = model.create_state(1);
  DeviceLogits logits;
  auto sampler = make_sampler_penalties(vocab);
  if (rwkv_sampling::rand_state_bytes(1) != sizeof(RandomState))
    throw std::runtime_error("update RNG preview for the current sampler");
  rwkv7_fast_v4::check_cuda(rwkv_sampling::setup_rand_raw(sampler.rand_states.p, 123456, 1, nullptr),
                            "seed sampler");
  rwkv7_fast_v4::DeviceBuffer<float> draw;
  draw.resize(1, "preview draw");

  std::ofstream out(output, std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << profile << ' ' << vocab << ' ' << prefill << ' ' << steps << ' ' << opts.temperature
      << ' ' << opts.top_k << ' ' << opts.top_p << ' ' << opts.alpha_presence << ' '
      << opts.alpha_frequency << ' ' << opts.alpha_decay << '\n';
  for (int i = 0; i < prefill; i += chunk_size) {
    std::vector<int64_t> chunk(prompt.begin() + i, prompt.begin() + i + chunk_size);
    model.forward_prefill({chunk}, state, logits);
  }
  std::cerr << profile << " prefill=" << prefill << " cmix_sparse=off mtp=off\n";
  // Deliberately continue past stop tokens for a fixed comparison length.
  for (int i = 0; i < steps; ++i) {
    peek_draw<<<1, 1>>>(reinterpret_cast<const RandomState*>(sampler.rand_states.p), draw.p);
    rwkv7_fast_v4::check_cuda(cudaGetLastError(), "preview draw");
    const int id = sample_rows(logits, sampler, {opts}, {i})[0];
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    write_device(out, draw.p, 1);
    write_device(out, logits.values.p, vocab);
    write_device(out, sampler.penalties.p, vocab);
    write_device(out, sampler.probs.p, vocab);
    if ((i + 1) % 1024 == 0) std::cerr << "decode=" << i + 1 << " token=" << id << '\n';
    if (i + 1 < steps) model.forward_decode({id}, state, logits);
  }
  out.close();
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: rwkv_sampler_trace MODEL default|strong OUTPUT");
    trace(argv[1], argv[2], argv[3]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
