#include "rwkv/runtime/rwkv_server_backend.hpp"

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
template <class T>
void compare(const rwkv7_fast_v4::DeviceBuffer<T>& a, const rwkv7_fast_v4::DeviceBuffer<T>& b,
             const char* name, int step) {
  if (a.n != b.n || a.n == 0) throw std::runtime_error("invalid size for " + std::string(name));
  std::vector<unsigned char> x(a.n * sizeof(T)), y(x.size());
  if (cudaMemcpy(x.data(), a.p, x.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(y.data(), b.p, y.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("device read failed");
  if (x != y) throw std::runtime_error(std::string(name) + " mismatch at step " + std::to_string(step));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: rwkv_vulkan_prefill_replay_test MODEL\n";
    return 2;
  }
  rwkv7_server::ModelBackend model(argv[1], false, true, "off");
  auto a = model.create_state(1);
  auto b = model.create_state(1);
  rwkv7_server::DeviceLogits reused;
  std::mt19937 rng(1380668983u);
  int step = 0;
  // Distinct token IDs on each replay. Exercise a short tail, recapture and decode.
  for (int length : {128, 128, 128, 128, 128, 128, 128, 128, 17, 128, 128, 128, 1}) {
    std::vector<std::int64_t> tokens(length);
    for (auto& t : tokens) t = rng() % model.vocab_size();
    rwkv7_server::DeviceLogits fresh;
    if (length == 1) {
      model.forward_decode(tokens, a, reused);
      model.forward_decode(tokens, b, fresh);
    } else {
      model.forward_prefill({tokens}, a, reused);
      model.forward_prefill({tokens}, b, fresh);
    }
    ++step;
    compare(reused.values, fresh.values, "logits", step);
    compare(a.shift, b.shift, "shift", step);
    compare(a.wkv_state, b.wkv_state, "WKV", step);
    compare(a.elapsed, b.elapsed, "elapsed", step);
  }
  std::cout << step << " bitwise matches for logits and recurrent state\n";
}
