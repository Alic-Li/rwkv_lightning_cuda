#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "projection_buffer.hpp"
#include "projection.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

std::uint32_t rwkv7_vk_linear_f16_plan_splits(
    int M, int K, int N, bool transpose_b, std::size_t workspace_bytes);
void rwkv7_vk_linear_f16_ws_launch(
    cudaStream_t stream, int M, int K, int N, const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, std::uint64_t* split4);

void rwkv7_vk_linear_f16_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const half* wr, const half* wk, const half* wv,
    half* r, half* k, half* v, void* workspace, std::size_t workspace_bytes, bool defer_rkv_barrier);

// Two four-row groups share a weight tile. Check both halves of the
// column grid, the last partial subgroup and the unused row after each output.
static void check_nk(std::mt19937& rng, int m, int k, int n) {
  const int stride = (m + 1) * n;
  Buffer<half> x(3 * m * k), w(3 * n * k), y(4 * stride);
  Buffer<float> ws(m * n * 8 + 64);
  for (auto& a : x.v) a = half((int(rng() % 15) - 7) / 16.f);
  for (auto& a : w.v) a = half((int(rng() % 15) - 7) / 16.f);
  for (auto& a : y.v) a = half(-123.f);
  x.send();
  w.send();
  y.send();
  rwkv7_vk_linear_f16_3way_launch(
      nullptr, m, k, n, x.p, x.p + m * k, x.p + 2 * m * k, w.p, w.p + n * k, w.p + 2 * n * k,
      y.p, y.p + stride, y.p + 2 * stride, nullptr, 0, false);
  rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, w.p, true, ws.p,
                               ws.v.size() * sizeof(float), y.p + 3 * stride, nullptr);
  y.receive();
  for (int g = 0; g < 4; ++g) {
    const int input = g == 3 ? 0 : g;
    for (int row = 0; row <= m; ++row) {
      for (int col = 0; col < n; ++col) {
        float sum = row == m ? -123.f : 0.f;
        if (row < m)
          for (int j = 0; j < k; ++j)
            sum += float(x.v[(input * m + row) * k + j]) * float(w.v[(input * n + col) * k + j]);
        if (float(y.v[g * stride + row * n + col]) != float(half(sum)))
          throw std::runtime_error("FP16 NK output or guard mismatch");
      }
    }
  }
}

// The same inputs must survive routing to FP16 outputs or FP32 Split-K
// planes. Offset the second output by one half when using scratch so
// the scalar reducer runs alongside the vectorized groups.
static void check_rank_in(std::mt19937& rng, int m, int k, bool gaps = false) {
  constexpr int width = 96;
  const int rank[] = {gaps ? 0 : 32, 36, gaps ? 0 : width, 64};
  Buffer<half> x(4 * m * k), w(4 * width * k), y(4 * m * width);
  Buffer<float> ws(4 * 4 * m * width + 256);
  for (auto& a : x.v) a = half((int(rng() % 15) - 7) / 16.f);
  for (auto& a : w.v) a = half((int(rng() % 15) - 7) / 16.f);
  x.send();
  w.send();
  auto input = [&](int g) { return x.p + g * m * k; };
  auto weight = [&](int g) { return w.p + g * width * k; };
  struct Case { int planes; bool defer; };
  const Case cases[] = {{0, false}, {2, false}, {4, false}, {4, true}};
  for (const auto [planes, defer] : cases) {
    DeferredRankIn reduction{};
    const bool shifted = planes != 0;
    auto offset = [&](int g) { return g * m * width + (g == 1 && shifted ? 1 : 0); };
    auto output = [&](int g) { return y.p + offset(g); };
    const int bytes = (planes * m * (rank[0] + rank[1] + rank[2] + rank[3]) + 256) * sizeof(float);
    for (auto& a : y.v) a = half(-123.f);
    y.send();
    rwkv7_v3a_linear_wagv_rank_in_f16_launch(
        nullptr, m, k, rank[0], rank[1], rank[2], rank[3],
        input(0), input(1), input(2), input(3), weight(0), weight(1), weight(2), weight(3),
        output(0), output(1), output(2), output(3), nullptr, false, false, false,
        planes ? ws.p : nullptr, planes ? bytes : 0, defer ? &reduction : nullptr);
    const char* flag = std::getenv("RWKV_VULKAN_LR_CM2");
    if (defer && m == 16 && rwkv::vk::caps().coop_mat2 && (!flag || *flag != '0') && !reduction.pending())
      throw std::runtime_error("missing deferred rank-in reduction");
    if (reduction.pending()) {
      rwkv::vk::memory_barrier(nullptr);
      reduction.finish(nullptr);
      if (reduction.pending()) throw std::runtime_error("unconsumed rank-in reduction");
    }
    y.receive();
    for (int g = 0; g < 4; ++g) {
      if (rank[g] == 0) {
        for (int i = 0; i < m * width; ++i)
          if (float(y.v[offset(g) + i]) != -123.f)
            throw std::runtime_error("rank-in wrote an empty group");
      }
      for (int row = 0; row < m; ++row) {
        for (int col = 0; col < rank[g]; ++col) {
          float sum = 0;
          for (int j = 0; j < k; ++j)
            sum += float(x.v[(g * m + row) * k + j]) * float(w.v[(g * width + col) * k + j]);
          if (float(y.v[offset(g) + row * rank[g] + col]) != float(half(sum)))
            throw std::runtime_error("rank-in output mismatch");
        }
      }
    }
  }
}

// GEMV applies its own activations. Only cooperative rank-in can
// supply already activated W and G to the next projection.
static bool rank_in_preact(int m) {
  const auto& caps = rwkv::vk::caps();
  const char* flag = std::getenv("RWKV_VULKAN_LR_CM2");
  return (caps.coop_mat2 && (!flag || *flag != '0') && m >= 16) || (caps.coop_f16 && m >= 48);
}

// Saturated tanh and sigmoid make each activation exact on all three
// tiers. Cover odd numbers of 32-wide tiles as well as a final partial M/N tile.
static void check_rank_out(std::mt19937& rng, int m, int n, bool preact = false, bool gap = false) {
  const int rank[] = {96, gap ? 0 : 32, 320};
  const int width = rank[2];
  Buffer<half> x(3 * m * width), w(3 * n * width), y(3 * m * n);
  for (auto& a : x.v) a = half((rng() & 1) ? 128.f : -128.f);
  for (auto& a : w.v) a = half((int(rng() % 15) - 7) / 128.f);
  for (auto& a : y.v) a = half(-123.f);
  y.send();
  x.send();
  w.send();
  rwkv7_v3a_linear_wag_rank_out_f16_launch(
      nullptr, m, n, rank[0], rank[1], rank[2],
      x.p, x.p + m * width, x.p + 2 * m * width,
      w.p, w.p + n * width, w.p + 2 * n * width,
      y.p, y.p + m * n, y.p + 2 * m * n, false, preact);
  y.receive();
  for (int g = 0; g < 3; ++g)
    for (int row = 0; row < m; ++row)
      for (int col = 0; col < n; ++col) {
        float sum = 0;
        for (int j = 0; j < rank[g]; ++j) {
          float v = float(x.v[g * m * width + row * rank[g] + j]);
          if (!preact && g == 0) v = v > 0 ? 1.f : -1.f;
          if (!preact && g == 2) v = v > 0 ? 1.f : 0.f;
          sum += v * float(w.v[g * n * width + col * rank[g] + j]);
        }
        const float expected = rank[g] ? float(half(sum)) : -123.f;
        if (float(y.v[(g * m + row) * n + col]) != expected)
          throw std::runtime_error("rank-out output mismatch");
      }
}

// The extra column forces the generic rank-out path. Keep non-saturated
// activations and random weights so changes in rounding or K order surface.
static void compare_rank_out_columns(std::mt19937& rng, int m, int gate) {
  constexpr int n = 64, stride = 512;
  Buffer<half> x(3 * m * stride), w(3 * (n + 1) * stride);
  Buffer<half> actual(3 * m * n + 32), reference(3 * m * (n + 1));
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  for (auto& a : x.v) a = half(sample(rng));
  for (auto& a : w.v) a = half(sample(rng));
  for (auto& a : actual.v) a = half(-123.f);
  x.send();
  w.send();
  actual.send();
  auto project = [&](Buffer<half>& dst, int c) {
    rwkv7_v3a_linear_wag_rank_out_f16_launch(
        nullptr, m, c, 96, 64, gate, x.p, x.p + m * stride, x.p + 2 * m * stride,
        w.p, w.p + (n + 1) * stride, w.p + 2 * (n + 1) * stride,
        dst.p, dst.p + m * c, dst.p + 2 * m * c, false, false);
    dst.receive();
  };
  project(actual, n);
  project(reference, n + 1);
  for (int r = 0; r < 3 * m; ++r) {
    if (std::memcmp(actual.v.data() + r * n, reference.v.data() + r * (n + 1), n * sizeof(half)))
      throw std::runtime_error("wide rank-out column mismatch");
  }
  for (int i = 3 * m * n; i < 3 * m * n + 32; ++i)
    if (float(actual.v[i]) != -123.f) throw std::runtime_error("rank-out guard overwritten");
}

// Set the fourth bias to cancel the dot product exactly. The residual
// must then be the midpoint of v and v_first, including at partial tiles.
static void check_rank_out_residual(std::mt19937& rng, int m, int n, int k = 96,
                                    int bias_offset = 0, bool in_place = false) {
  Buffer<half> x(m * k), w(n * k), v(m * n), first(m * n), bias(n + bias_offset), y(4 * m * n);
  for (auto& a : x.v) a = half(0.5f);
  for (auto& a : w.v) a = half((int(rng() % 15) - 7) / 64.f);
  for (auto& a : v.v) a = half((int(rng() % 31) - 15) / 16.f);
  for (auto& a : first.v) a = half((int(rng() % 31) - 15) / 16.f);
  for (int col = 0; col < n; ++col) {
    float sum = 0;
    for (int j = 0; j < k; ++j) sum += float(w.v[col * k + j]) * 0.5f;
    bias.v[col + bias_offset] = half(-sum);
  }
  x.send();
  w.send();
  v.send();
  first.send();
  bias.send();
  const bool preact = rank_in_preact(m);
  rwkv7_v3a_linear_wagv_rank_out_f16_launch(
      nullptr, m, n, k, k, k, k, x.p, x.p, x.p, x.p, w.p, w.p, w.p, w.p,
      v.p, first.p, bias.p + bias_offset, y.p, y.p + m * n, y.p + 2 * m * n, in_place ? v.p : y.p + 3 * m * n,
      false, true, preact);
  y.receive();
  if (in_place)
    ok(cudaMemcpy(y.v.data() + 3 * m * n, v.p, m * n * sizeof(half), cudaMemcpyDeviceToHost));
  for (int i = 0; i < m * n; ++i) {
    for (int g = 0; g < 3; ++g)
      if ((preact || g == 1) && float(y.v[g * m * n + i]) != -float(bias.v[i % n + bias_offset]))
        throw std::runtime_error("rank-out projection mismatch");
    const float expected = (float(v.v[i]) + float(first.v[i])) * 0.5f;
    if (float(y.v[3 * m * n + i]) != expected)
      throw std::runtime_error("rank-out residual mismatch");
  }
}

int main() {
  std::mt19937 rng(816);
  struct Shape { int m, k, n; bool scratch = true; };
  // With 32 splits, K=1056 has empty trailing splits. K=16384 fills
  // 512 values per split and the next tile requires a second shared load.
  const Shape shapes[] = {
      {4, 1024, 512}, {4, 1056, 512}, {4, 10240, 512}, {4, 16384, 512},
      {4, 16416, 512}, {4, 1025, 512}, {4, 1056, 516}, {4, 1056, 1024},
      {1, 1056, 512}, {1, 10240, 512}, {1, 16384, 512}, {1, 16416, 512},
      {1, 1025, 512}, {1, 1056, 516}, {1, 1056, 1024}, {3, 1056, 512}, {4, 992, 512},
      {5, 4096, 512}, {6, 4128, 512}, {7, 10240, 512}, {5, 10240, 512},
      // Revisit the same CM2 tiles with different shapes and Split-K plans.
      {64, 640, 128}, {64, 640, 128, false}, {64, 704, 192}, {63, 640, 128},
      {256, 640, 128, false}, {256, 640, 128}, {256, 704, 192}, {64, 640, 128}};
  int cases = 0;
  for (const auto [m, k, n, scratch] : shapes) {
    Buffer<half> x(m * k), weight(k * n), y(m * n);
    Buffer<float> ws(m * n * 32);
    const auto bytes = scratch ? ws.v.size() * sizeof(float) : 0u;
    const auto splits = rwkv7_vk_linear_f16_plan_splits(m, k, n, false, bytes);
    if (k >= 1024 && splits != (m <= 4 ? 32u : 8u)) throw std::runtime_error("unexpected KN split count");

    // Exact dyadic products and partial sums isolate staging and indexing errors.
    for (auto& a : x.v) a = half((int(rng() % 31) - 15) / 16.f);
    for (auto& a : weight.v) a = half((int(rng() % 31) - 15) / 16.f);
    for (auto& a : ws.v) a = 1.f;
    ws.send();
    x.send();
    weight.send();
    rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, weight.p, false, scratch ? ws.p : nullptr, bytes, y.p, nullptr);
    y.receive();
    for (int r = 0; r < m; ++r) {
      std::vector<float> ref(n);
      for (int j = 0; j < k; ++j)
        for (int c = 0; c < n; ++c)
          ref[c] += float(x.v[r * k + j]) * float(weight.v[j * n + c]);
      for (int c = 0; c < n; ++c) {
        if (float(y.v[r * n + c]) != float(half(ref[c]))) {
          std::cerr << "KN mismatch for M=" << m << " K=" << k << " N=" << n
                    << " at row " << r << ", column " << c << '\n';
          return 1;
        }
      }
    }
    ++cases;
  }
  std::cout << cases << " exact FP16 KN projections\n";
  for (int m : {16, 64, 128}) check_rank_in(rng, m, 640);
  for (int m : {4, 8, 12}) check_rank_in(rng, m, 2560);
  for (int m : {32, 256}) check_rank_in(rng, m, 640, true);
  std::cout << "32 exact FP16 rank-in comparisons\n";
  for (int m : {1, 4, 8, 12, 65, 128}) check_rank_out(rng, m, 72);
  for (int m : {16, 32, 33, 64, 128, 256}) check_rank_out_residual(rng, m, 72);
  // Alternate complete tiles with tails so a cached pipeline cannot
  // silently skip bounds checks after seeing an aligned projection.
  for (int n : {64, 72, 128}) {
    check_rank_out(rng, 64, n);
    check_rank_out_residual(rng, 128, n);
  }
  // Full M and N still require the checked path for a partial rank
  // or a fourth-group bias that is only half-aligned.
  check_rank_out_residual(rng, 128, 64, 40);
  check_rank_out_residual(rng, 128, 64, 96, 1);
  for (int m : {16, 32}) {
    check_rank_out_residual(rng, m, 64, 320);
    check_rank_out_residual(rng, m, 96, 64);
    check_rank_out_residual(rng, m, 64, 40);
    check_rank_out_residual(rng, m, 64, 96, 1);
  }
  for (int m : {16, 17, 24, 31, 32, 33, 47, 48}) {
    check_rank_out(rng, m, 96, rank_in_preact(m));
    check_rank_out_residual(rng, m, 96);
    // A 128-wide rank takes the dynamic loop even on the small tile.
    check_rank_out_residual(rng, m, 96, 128);
  }
  const bool preact = rank_in_preact(17);
  check_rank_out(rng, 17, 64, preact, /*gap=*/preact);
  // A shifted tail tile must never reapply the residual to an earlier row.
  for (int m : {17, 33, 47}) check_rank_out_residual(rng, m, 96, 96, 0, true);
  std::cout << "56 exact FP16 rank-out comparisons\n";
  for (int m : {4, 5, 6, 7}) {
    check_nk(rng, m, 2560, 128);
    check_nk(rng, m, 256, 127);
    check_nk(rng, m, 97, 123);
  }
  std::cout << "12 exact FP16 NK and three-way comparisons\n";
  for (int m = 9; m <= 15; ++m) {
    for (int gate : {160, 256, 288, 320, 512}) compare_rank_out_columns(rng, m, gate);
    check_rank_out_residual(rng, m, 96, 320, 0, true);
  }
  std::cout << "35 bitwise wide rank-out comparisons and 7 in-place residuals\n";
}
