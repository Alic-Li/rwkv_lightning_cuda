// One-hot activation rows expose the actual binary16 weights consumed by
// each projection, without tolerances for different accumulation orders.
#include "projection_buffer.hpp"
#include "rwkv_asym_a16.vk.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
void run(int bits) {
  constexpr int K = 512, N = 256, groups = K / 32, rows = 256, guard = 128;
  constexpr int stride = rows * N + guard;
  const int bytes = bits * 4;
  Buffer<half> x(3 * rows * K), y(3 * stride);
  Buffer<half2> sm(3 * N * groups);
  Buffer<std::uint8_t> q(3 * N * groups * bytes);
  Buffer<float> workspace(3 * rows * N * 4);
  auto column = [K](int p, int m) { return (m * 29 + p * 113 + K - 1) % K; };
  auto code = [bits, groups](int g, int j) { return (g * 13 + j * 7 + g / groups) % (1 << bits); };
  for (int p = 0; p < 3; ++p)
    for (int i = 0; i < rows; ++i) x.v[(p * rows + i) * K + column(p, i)] = half(1);
  for (int g = 0; g < int(sm.v.size()); ++g) {
    // Halfway ties on both sides of an even mantissa, subnormal results,
    // cancellation, and cases distinguishing a fused multiply-add.
    switch ((g + g / groups) % 5) {
      case 0: sm.v[g] = half2(half(0x1p-11f), half(1)); break;
      case 1: sm.v[g] = half2(half(0x1p-24f), half(-0x1p-19f)); break;
      default: sm.v[g] = half2(half(0.003f * (g % 11 + 1)), half(-0.017f * (g % 17))); break;
    }
    auto* data = q.v.data() + g * bytes;
    for (int j = 0; j < 32; ++j) {
      const int v = code(g, j);
      data[j / 2] |= (v & 15) << (4 * (j % 2));
      for (int b = 4; b < bits; ++b)
        data[16 + (b - 4) * 4 + j / 8] |= ((v >> b) & 1) << (j % 8);
    }
  }
  x.send();
  sm.send();
  q.send();
  rwkv::vk::AsymProjection rkv[3];
  for (int p = 0; p < 3; ++p)
    rkv[p] = {x.p + p * rows * K, q.p + p * N * groups * bytes,
              sm.p + p * N * groups, y.p + p * stride};
  for (int m : {1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 64, 65, 128, 129, 256}) {
    auto verify = [&](int count, bool relu, int split) {
      y.receive();
      for (int p = 0; p < count; ++p) {
        for (int i = 0; i < m * N; ++i) {
          const int k = column(p, i / N), g = (p * N + i % N) * groups + k / 32;
          const auto params = sm.v[g];
          half expected(std::fma(float(code(g, k % 32)), float(params.x), float(params.y)));
          if (relu) {
            float h = std::max(0.f, float(expected));
            expected = half(h * h);
          }
          const half got = y.v[p * stride + i];
          if (got.x != expected.x) {
            std::cerr << "W" << bits << " m=" << m << " split=" << split << " relu=" << relu
                      << " p=" << p << " i=" << i << " got=" << got.x << " expected=" << expected.x << '\n';
            throw std::runtime_error("SB6 binary16 mismatch");
          }
        }
        for (int i = m * N; i < stride; ++i)
          if (float(y.v[p * stride + i]) != -1024.f) throw std::runtime_error("SB6 output overrun");
      }
    };
    const auto size = workspace.v.size() * sizeof(float);
    std::fill(y.v.begin(), y.v.end(), half(-1024));
    y.send();
    rwkv::vk::rwkv7_asym_rkv_launch(nullptr, m, K, N, rkv, bits, workspace.p, size, false);
    verify(3, false, 0);
    for (int split : {1, 2, 3}) {
      for (bool relu : {true, false}) {
        rwkv::vk::rwkv7_asym_linear_launch(nullptr, m, K, N, x.p, q.p, sm.p, y.p,
                                            bits, workspace.p, size, split, relu);
        verify(1, relu, split);
      }
    }
  }

  // 1 + 2^-11 rounds to 1 in binary16. Squaring in FP32 before the
  // projection store would incorrectly produce the next half above 1.
  std::fill(sm.v.begin(), sm.v.end(), half2(half(0), half(1)));
  std::fill(x.v.begin(), x.v.end(), half(0));
  for (int i = 0; i < rows; ++i) {
    x.v[i * K] = half(1);
    x.v[i * K + K - 1] = half(0x1p-11f);
  }
  sm.send();
  x.send();
  for (int m : {1, 4, 8, 32, 64, 128}) {
    for (int split : {1, 2}) {
      rwkv::vk::rwkv7_asym_linear_launch(nullptr, m, K, N, x.p, q.p, sm.p, y.p, bits,
                                          workspace.p, workspace.v.size() * sizeof(float), split, true);
      y.receive();
      for (int i = 0; i < m * N; ++i)
        if (float(y.v[i]) != 1) throw std::runtime_error("SB6 ReLU square rounding mismatch");
    }
  }

  // 1 + 3 * 2^-11 is halfway above an odd mantissa, so RTE rounds up.
  // Exercise both aligned vector stores and the odd-count scalar fallback.
  x.v[K - 1] = half(0x1.8p-10f);
  x.send();
  for (int n : {N, N - 1}) {
    for (bool relu : {false, true}) {
      rwkv::vk::rwkv7_asym_linear_launch(nullptr, 1, K, n, x.p, q.p, sm.p, y.p, bits,
                                          workspace.p, workspace.v.size() * sizeof(float), 2, relu);
      y.receive();
      const half expected(relu ? 0x1.01p0f : 0x1.008p0f);
      for (int i = 0; i < n; ++i)
        if (y.v[i].x != expected.x) throw std::runtime_error("SB6 split-K ties-to-even mismatch");
    }
  }
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
  try {
    for (int bits : {4, 6}) run(bits);
    std::cout << "SB6 bitwise projection, grouped RKV, split-K, ReLU square and row guards passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
