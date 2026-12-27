#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "rwkv/vulkan/w8a16.hpp"

namespace {
void ok(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
struct Buffer {
  T* p;
  std::vector<T> v;
  explicit Buffer(int n) : v(n) { ok(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(p); }
  void send() { ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  void receive() { ok(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};
}  // namespace

int main() {
  // Small dyadic inputs keep every integer dot product exactly representable
  // in FP32, including after scaling. Check the final FP16 rounding as well.

  std::mt19937 rng(487);
  int cases = 0;
  for (int m : {16, 32})
    for (int k : {32, 96, 160, 320, 736})
      for (int n : {64, 192}) {
        Buffer<half> x(m * k * 3), scale(n * 3), out(m * n * 3);
        Buffer<std::int8_t> w(n * k * 3);
        Buffer<float> ws(m * n * 6);
        for (auto& a : x.v) a = half((int(rng() % 15) - 7) / 8.f);
        for (auto& a : w.v) a = static_cast<std::int8_t>(int(rng() % 256) - 128);
        for (auto& a : scale.v) a = half((rng() % 7 + 1) / 512.f);
        x.send();
        w.send();
        scale.send();
        std::vector<float> ref(m * n * 3);
        for (int z = 0; z < 3; z++)
          for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++) {
              float sum = 0;
              for (int j = 0; j < k; j++)
                sum += float(x.v[(z * m + r) * k + j]) * w.v[(z * n + c) * k + j];
              ref[(z * m + r) * n + c] = sum * float(scale.v[z * n + c]);
            }
        auto verify = [&](int count, bool relu, int split) {
          out.receive();
          cases++;
          for (int i = 0; i < count; i++) {
            float v = relu ? std::max(0.f, ref[i]) : ref[i];
            if (relu) v *= v;
            if (float(half(v)) != float(out.v[i])) {
              std::cerr << "M=" << m << " K=" << k << " N=" << n << " index=" << i << " split=" << split
                        << " relu_sq=" << relu << " expected=" << float(half(v))
                        << " actual=" << float(out.v[i]) << "\n";
              throw std::runtime_error("W8A16 projection mismatch");
            }
          }
        };
        // Include empty trailing splits and spans shorter than the prefetch depth.
        for (int split : {1, 2, 3, 4, 6})
          if (split <= k / 32)
            for (bool relu : {false, true}) {
              rwkv7_w8a16_linear_ex_launch(nullptr, m, k, n, x.p, w.p, scale.p, W8BLayout::NK, out.p,
                                           ws.p, ws.v.size() * sizeof(float), split, relu, true);
              verify(m * n, relu, split);
            }
        rwkv7_w8a16_linear_3way_launch(nullptr, m, k, n, x.p, x.p + m * k, x.p + 2 * m * k, w.p,
                                       w.p + k * n, w.p + 2 * k * n, scale.p, scale.p + n,
                                       scale.p + 2 * n, out.p, out.p + m * n, out.p + 2 * m * n, ws.p,
                                       ws.v.size() * sizeof(float));
        verify(m * n * 3, false, 1);
      }
  std::cout << cases << " exact W8A16 projections\n";
}
