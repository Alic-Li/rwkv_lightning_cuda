#include "test_common.hpp"
#ifdef RWKV_USE_HIP
#include "projection.hip.hpp"
#else
#include "projection.cuh"
#endif

#include <cstring>
#include <random>

using namespace rwkv7_fast_v4;

namespace {
// Non-identical neighbors catch transposition and addressing mistakes. The
// duplicate crosses a warp boundary, a CTA boundary and a workspace chunk.
void check_projection(bool weight_kn, int K, int N) {
  constexpr int M = 67;
  std::mt19937 gen(77);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<half> x(M * K), w(K * N), y(M * N), single(N);
  for (auto& h : x) h = __float2half(dist(gen));
  for (auto& h : w) h = __float2half(dist(gen));
  for (int i : {8, 31, 32, 66}) std::copy_n(x.data(), K, x.data() + i * K);
  DeviceBuffer<half> dx, dw, dy;
  DeviceBuffer<float> workspace;
  dx.resize(x.size(), "inputs");
  dw.resize(w.size(), "weights");
  dy.resize(y.size(), "outputs");
  workspace.resize(std::max(16 * 35 * N, 16 * (K + N)), "partials");
  check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice), "input");
  check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice), "weight");
  auto run = [&](int rows, half* dst) {
    rwkv7_dense_linear_launch(nullptr, rows, K, N, dx.p, dw.p, weight_kn, workspace.p,
                             workspace.n * sizeof(float), dy.p);
    check_cuda(cudaMemcpy(dst, dy.p, rows * N * sizeof(half), cudaMemcpyDeviceToHost), "projection");
  };
  run(1, single.data());
  run(M, y.data());
  for (int i : {0, 8, 31, 32, 66})
    TEST_CHECK(std::memcmp(single.data(), y.data() + i * N, N * sizeof(half)) == 0);
  for (int i : {0, 3, 34, 35, 65, 66}) {
    for (int j = 0; j < N; j += 3) {
      double expected = 0;
      for (int k = 0; k < K; ++k)
        expected += double(__half2float(x[i * K + k])) * __half2float(w[weight_kn ? k * N + j : j * K + k]);
      const double actual = __half2float(y[i * N + j]);
      TEST_CHECK(std::abs(actual - expected) < 0.001 * (1 + std::abs(expected)));
    }
  }
}
}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
  check_projection(false, 4096, 96);
  check_projection(true, 16384, 64);
  check_projection(false, 512, 8192);
  check_projection(false, 512, 32768);
}
