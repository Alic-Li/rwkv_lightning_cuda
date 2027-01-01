#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <vector>

#include "layer_norm.vk.hpp"
#include "projection_buffer.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"
#ifdef __APPLE__
#include "rwkv/vulkan/metal_matmul.hpp"
#endif

namespace {
// Exercise dense transposed weights on both sides of the small-row
// crossover. Keep cancellation cases and exact FP16 results (160*3*3 < 2048).
void check_kn(int n) {
  constexpr int rows = 256, k = 160;
  Buffer<half> x(rows * k), scale(n), y((rows + 1) * n);
  Buffer<std::int8_t> w(k * n);
  Buffer<float> ws(rows * n * 4);
  std::mt19937 rng(901);
  for (auto& a : x.v) a = half(int(rng() % 7) - 3);
  for (auto& a : w.v) a = int(rng() % 7) - 3;
  std::fill(scale.v.begin(), scale.v.end(), half(1.f / 1024));
  x.send();
  scale.send();
  w.send();
  for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                32, 33, 64, 65, 96, 97, 128, 129, 192, 193, 256}) {
    std::fill(y.v.begin(), y.v.end(), half(-1024.f));
    y.send();
    rwkv7_w8a16_linear_launch(nullptr, m, k, n, x.p, w.p, scale.p, W8BLayout::KN,
                              y.p, ws.p, ws.v.size() * sizeof(float));
    y.receive();
    for (int i = 0; i < m * n; ++i) {
      float sum = 0;
      for (int j = 0; j < k; ++j) sum += float(x.v[i / n * k + j]) * w.v[j * n + i % n];
      if (float(y.v[i]) != sum / 1024) throw std::runtime_error("W8A16 KN projection mismatch");
    }
    for (int i = m * n; i < (rows + 1) * n; ++i)
      if (float(y.v[i]) != -1024.f) throw std::runtime_error("W8A16 KN wrote beyond the last row");
  }
}

// Exercise full-sized grids (including a non-power-of-two width) without
// doing a multi-billion term reference GEMM. Each row selects one K index,
// including the last element and both sides of partition boundaries.
void check_aligned_widths() {
  constexpr int m = 193, k = 3072, n = 3200, splits = 8;
  constexpr int count = m * n, guard = 128 * n;
  Buffer<half> x(m * k), scale(n), y(count + guard);
  Buffer<std::int8_t> w(k * n);
  Buffer<float> ws(splits * count + guard);
  auto column = [splits, k](int r) { return (r % splits * (k / splits) + r / splits + k - 1) % k; };
  std::fill(x.v.begin(), x.v.end(), half(0.f));
  for (int r = 0; r < m; ++r) x.v[r * k + column(r)] = half(1.f);
  for (int i = 0; i < k * n; ++i) w.v[i] = (i * 23 + i / k + i / n) % 256 - 128;
  for (int c = 0; c < n; ++c) scale.v[c] = half((c % 7 + 1) / 512.f);
  x.send();
  scale.send();
  w.send();
  // Cross both 16-row and 32-row boundaries with distinct R/K/V inputs.
  // Automatic dispatch exercises paired GEMV on Tier 3 and KHR on RDNA3.
  for (int rows : {4, 5, 8, 9, 12, 13, 16, 17, 32, 33, 64}) {
    std::fill(y.v.begin(), y.v.end(), half(-1024.f));
    y.send();
    const int stride = (rows + 1) * n;
    rwkv7_w8a16_linear_3way_launch(nullptr, rows, k, n, x.p, x.p + rows * k, x.p + 2 * rows * k,
        w.p, w.p, w.p, scale.p, scale.p, scale.p, y.p, y.p + stride, y.p + 2 * stride,
        ws.p, ws.v.size() * sizeof(float));
    y.receive();
    for (int g = 0; g < 3; ++g) {
      for (int r = 0; r <= rows; ++r) {
        for (int c = 0; c < n; ++c) {
          const float ref = r == rows ? -1024.f : w.v[c * k + column(g * rows + r)] * float(scale.v[c]);
          if (float(y.v[g * stride + r * n + c]) != ref)
            throw std::runtime_error("wide W8 RKV projection or guard mismatch");
        }
      }
    }
  }
  for (bool kn : {false, true}) {
    for (int split : {1, 4, 5, splits}) {
      std::fill(y.v.begin(), y.v.end(), half(-1024.f));
      std::fill(ws.v.begin(), ws.v.end(), -1024.f);
      y.send();
      ws.send();
      rwkv7_w8a16_linear_launch(nullptr, m, k, n, x.p, w.p, scale.p, kn ? W8BLayout::KN : W8BLayout::NK,
                                y.p, ws.p, splits * count * sizeof(float), split);
      y.receive();
      ws.receive();
      for (int i = 0; i < count; ++i) {
        const int c = i % n, j = column(i / n);
        const float value = w.v[kn ? j * n + c : c * k + j] * float(scale.v[c]);
        if (float(y.v[i]) != value) throw std::runtime_error("wide W8 projection mismatch");
      }
      auto changed = [](auto v) { return float(v) != -1024.f; };
      if (std::any_of(y.v.begin() + count, y.v.end(), changed) ||
          std::any_of(ws.v.begin() + (split == 1 ? 0 : split * count), ws.v.end(), changed))
        throw std::runtime_error("wide W8 projection overrun");
    }
  }
}

// RADV can fuse the square and FP16 store (v_fma_mixlo_f16). Only a
// double-rounding midpoint can distinguish it from FP32 then FP16.
bool matches_fused_square(float x, float square, half expected, half actual) {
  if (x <= 0 || std::abs(int(expected.x) - int(actual.x)) != 1) return false;
  if (square != (float(expected) + float(actual)) * 0.5f) return false;
  const double exact = double(x) * x;
  return std::abs(exact - float(actual)) < std::abs(exact - float(expected));
}

#ifdef __APPLE__
// A successful Vulkan fallback could otherwise conceal a failed slab import.
// Exercise odd strides in both layouts and reuse the same output for replays.
void check_metal() {
  using namespace rwkv::vk;
  if (!caps().metal_min_rows) return;
  constexpr int m = 129, k = 37, n = 73;
  Buffer<half> x(m * k), scale(n), y(m * n + 1);
  Buffer<std::int8_t> w(k * n);
  for (int i = 0; i < m * k; ++i) x.v[i] = half(float(i % 15 - 7) / 8);
  for (int i = 0; i < k * n; ++i) w.v[i] = std::int8_t(i % 251 - 125);
  for (int i = 0; i < n; ++i) scale.v[i] = half(float(i % 7 + 1) / 512);
  x.send();
  w.send();
  scale.send();
  y.v.back() = half(-1024.f);
  y.send();
  for (bool kn : {false, true}) {
    for (bool relu : {false, true}) {
      MetalProjection job{m, k, n, x.p, w.p, scale.p, y.p, kn, relu};
      if (!metal_matmul(nullptr, &job, 1)) throw std::runtime_error("Metal slab lookup failed");
      y.receive();
      if (float(y.v.back()) != -1024.f) throw std::runtime_error("Metal output overrun");
      for (int i = 0; i < m * n; ++i) {
        float sum = 0;
        for (int j = 0; j < k; ++j)
          sum += float(x.v[i / n * k + j]) * w.v[kn ? j * n + i % n : (i % n) * k + j];
        float v = sum * float(scale.v[i % n]);
        if (relu) v = v > 0 ? v * v : 0;
        if (float(y.v[i]) != float(half(v))) throw std::runtime_error("Metal edge mismatch");
      }
    }
  }
  if (caps().metal_rank_in) {
    Buffer<half> wt(k * n);
    for (int i = 0; i < k * n; ++i) wt.v[i] = half(float(w.v[i]) / 256);
    wt.send();
    MetalProjection job{m, k, n, x.p, wt.p, nullptr, y.p};
    if (!metal_matmul(nullptr, &job, 1)) throw std::runtime_error("Metal rank-in skipped");
    y.receive();
    for (int i = 0; i < m * n; ++i) {
      float sum = 0;
      for (int j = 0; j < k; ++j)
        sum += float(x.v[i / n * k + j]) * float(wt.v[(i % n) * k + j]);
      if (float(y.v[i]) != float(half(sum))) throw std::runtime_error("Metal FP16 rank-in mismatch");
    }
  }
  if (!graphs_enabled()) return;
  std::uint64_t id = 0;
  if (!graph_begin_capture(nullptr, &id)) throw std::runtime_error("capture failed");
  rwkv7_w8a16_linear_launch(nullptr, m, k, n, x.p, w.p, scale.p, W8BLayout::NK, y.p);
  if (!graph_end_capture(nullptr, id)) throw std::runtime_error("capture invalidated");
  for (float value : {0.f, 1.f}) {
    std::fill(x.v.begin(), x.v.end(), half(value));
    x.send();
    if (!graph_replay(nullptr, id)) throw std::runtime_error("replay failed");
    y.receive();
    float expected = 0;
    for (int j = 0; j < k; ++j) expected += value * w.v[j];
    if (float(y.v[0]) != float(half(expected * float(scale.v[0]))))
      throw std::runtime_error("captured W8 projection skipped");
  }
  graph_destroy(id);
  std::cout << "Metal NK/KN edges and Vulkan capture passed\n";
}
#endif

// Use random half inputs to expose changes in the reduction tree.
// Compare the rounded residual as well as the normalized output.
void compare_split4(std::mt19937& rng, int m) {
  constexpr int k = 736, n = 192;
  Buffer<half> x(m * k), params(3 * n), input(m * n), y(m * n);
  Buffer<half> expected(2 * m * n), actual(2 * m * n);
  Buffer<std::int8_t> w(n * k);
  Buffer<float> ws(m * n * 4);
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  for (auto& a : x.v) a = half(sample(rng));
  for (auto& a : input.v) a = half(sample(rng));
  for (auto& a : params.v) a = half(sample(rng));
  for (int i = 0; i < n; ++i) params.v[i] = half((1.1f + sample(rng)) / 512.f);
  for (auto& a : w.v) a = static_cast<std::int8_t>(int(rng() % 256) - 128);
  x.send();
  input.send();
  params.send();
  w.send();
  for (bool fused : {false, true}) {
    std::uint64_t partial = 0;
    rwkv7_w8a16_linear_ex_launch(nullptr, m, k, n, x.p, w.p, params.p, W8BLayout::NK, y.p,
                                 ws.p, ws.v.size() * sizeof(float), 4, false, true, fused ? &partial : nullptr);
    if (fused && !partial) throw std::runtime_error("expected four partial planes");
    auto& dst = fused ? actual : expected;
    rwkv7_v3a_add_layer_norm_f16_launch(nullptr, m, n, input.p, fused ? nullptr : y.p,
                                        params.p + n, params.p + 2 * n, dst.p, dst.p + m * n, 1e-5f, partial);
    dst.receive();
  }
  if (std::memcmp(expected.v.data(), actual.v.data(), expected.v.size() * sizeof(half)))
    throw std::runtime_error("fused W8A16 residual mismatch");
}

// The decode-only plane count must match the reduction the producer
// actually chose. The four-plane prefill interface must still materialize y.
void compare_decode_residual(std::mt19937& rng, int m, int splits) {
  constexpr int k = 1024, n = 256;
  const int count = m * n;
  Buffer<half> x(m * k), scales(n), input(count), y(count), params(3 * n);
  Buffer<half> expected(3 * count), actual(3 * count);
  Buffer<std::int8_t> w(n * k);
  Buffer<float> ws(splits * count);
  for (auto* buf : {&x, &input, &params}) {
    for (auto& h : buf->v) h = half((int(rng() % 2048) - 1024) / 1024.f);
    buf->send();
  }
  for (auto& h : scales.v) h = half((1 + rng() % 32) / 32768.f);
  for (auto& q : w.v) q = std::int8_t(int(rng() % 256) - 128);
  scales.send();
  w.send();
  for (bool fused : {false, true}) {
    SplitKResidual parts{0, 0};
    rwkv7_w8a16_linear_ex_launch(nullptr, m, k, n, x.p, w.p, scales.p, W8BLayout::NK, y.p,
        ws.p, ws.v.size() * sizeof(float), splits, false, true, &parts.address, fused ? &parts.planes : nullptr);
    if (fused ? parts.address != rwkv::vk::bda(ws.p) || parts.planes != unsigned(splits) : parts.address != 0)
      throw std::runtime_error("wrong W8A16 residual plan");
    auto& dst = fused ? actual : expected;
    ok(cudaMemset(dst.p, 0, count * sizeof(half)));
    rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(nullptr, m, n, input.p, fused ? nullptr : y.p, dst.p,
        params.p, params.p + n, params.p + 2 * n, dst.p + count, dst.p + 2 * count, 1e-5f, parts);
    dst.receive();
  }
  if (std::memcmp(expected.v.data(), actual.v.data(), expected.v.size() * sizeof(half)))
    throw std::runtime_error("W8A16 decode residual mismatch");
}

// One extra output column forces the generic NK path without changing
// the row count or the accumulation order of a partial row group.
void compare_paired(std::mt19937& rng, int m, int k, int n) {
  Buffer<half> x(m * k), scales(n + 1), actual((m + 3) * n), expected(m * (n + 1));
  Buffer<std::int8_t> w(k * (n + 1));
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  for (auto& a : x.v) a = half(sample(rng));
  for (auto& a : scales.v) a = half((1.1f + sample(rng)) / 512.f);
  for (auto& a : w.v) a = static_cast<std::int8_t>(int(rng() % 256) - 128);
  x.send();
  scales.send();
  w.send();
  for (bool relu : {false, true}) {
    auto run = [&](int cols, Buffer<half>& dst) {
      rwkv7_w8a16_linear_ex_launch(nullptr, m, k, cols, x.p, w.p, scales.p, W8BLayout::NK,
                                   dst.p, nullptr, 0, 1, relu, true);
      dst.receive();
    };
    std::fill(actual.v.begin(), actual.v.end(), half(-1024.f));
    actual.send();
    run(n, actual);
    run(n + 1, expected);
    for (int r = 0; r < m; ++r) {
      if (std::memcmp(expected.v.data() + r * (n + 1), actual.v.data() + r * n, n * sizeof(half)))
        throw std::runtime_error("paired GEMV mismatch");
    }
    for (int i = m * n; i < (m + 3) * n; ++i)
      if (float(actual.v[i]) != -1024.f) throw std::runtime_error("paired GEMV wrote beyond the last row");
  }
}
}  // namespace

int main() {
  for (int n : {64, 65, 128}) check_kn(n);
  check_aligned_widths();
#ifdef __APPLE__
  check_metal();
#endif
  // Small dyadic inputs keep every integer dot product exactly representable
  // in FP32, including after scaling. Check the final FP16 rounding as well.

  std::mt19937 rng(487);
  const auto& caps = rwkv::vk::caps();
  int cases = 0;
  // Cross tile boundaries in both directions to exercise the pipeline
  // cache. Revisit the 96-row kernel on both sides of the 16-row
  // boundary in its last band, interleaved with 64-row kernels.
  for (int m : {4, 5, 6, 7, 8, 12, 13, 16, 15, 17, 24, 32, 31, 33, 34, 35, 40, 47, 48,
                49, 64, 65, 128, 50, 96, 51, 97, 52, 127, 56, 64, 60, 63,
                66, 79, 80, 81, 95, 112, 113, 65, 96, 64, 129, 160, 191, 192, 193, 224, 255, 256})
    for (int k : {32, 96, 160, 320, 736, 1024})
      for (int n : {64, 128, 192}) {
        const int guard = 64 * n;
        Buffer<half> x(m * k * 3), scale(n * 3), out(m * n * 3 + guard);
        Buffer<std::int8_t> w(n * k * 3);
        // Vary space for automatic RKV partitioning. Always leave room
        // for the largest explicit single-projection split.
        const int scratch = m * n * (m == 13 || m >= 49 ? 12 : 8);
        Buffer<float> ws(scratch + guard);
        std::fill(out.v.begin(), out.v.end(), half(-1024.f));
        std::fill(ws.v.begin(), ws.v.end(), -1024.f);
        out.send();
        ws.send();
        for (auto& a : x.v) a = half((int(rng() % 15) - 7) / 8.f);
        for (auto& a : w.v) a = static_cast<std::int8_t>(int(rng() % 256) - 128);
        for (auto& a : scale.v) a = half((rng() % 7 + 1) / 512.f);
        if (m > 12 && caps.coop_f16 && caps.vendor_id == 0x1002) {
          // RDNA WMMA cancellation can perturb even dyadic sums before
          // conversion. Keep each 16-term dot positive (16*127 > 15*112)
          // and alternate scale signs to retain both ReLU branches.
          for (int j = 0; j < m * k * 3; j += 16) x.v[j] = half(16.f);
          for (int j = 0; j < n * k * 3; j += 16) w.v[j] = 127;
          for (int j = 0; j < n * 3; ++j)
            scale.v[j] = half(float(scale.v[j]) * (j % 2 ? -1.f : 1.f) / 32.f);
        }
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
        auto overwritten = [](auto x) { return float(x) != -1024.f; };
        auto verify = [&](int count, bool relu, int split) {
          out.receive();
          // The three projections share one allocation. Catch writes into
          // the next projection before the three-way call overwrites them.
          if (std::any_of(out.v.begin() + count, out.v.end(), overwritten))
            throw std::runtime_error("W8A16 projection wrote beyond the last row");
          cases++;
          for (int i = 0; i < count; i++) {
            float v = relu ? std::max(0.f, ref[i]) : ref[i];
            if (relu) v *= v;
            if (float(half(v)) != float(out.v[i])) {
              // Only unsplit shaders may fuse the square with the FP16 store.
              if (split == 1 && relu && matches_fused_square(ref[i], v, half(v), out.v[i])) continue;
              std::cerr << "M=" << m << " K=" << k << " N=" << n << " index=" << i << " split=" << split
                        << " relu_sq=" << relu << " expected=" << float(half(v))
                        << " actual=" << float(out.v[i]) << "\n";
              throw std::runtime_error("W8A16 projection mismatch");
            }
          }
        };
        // Include empty trailing splits and spans shorter than the prefetch depth.
        for (int split : {1, 2, 3, 4, 5, 6, 8})
          if (split <= (m <= 12 ? (k + 127) / 128 : k / 32))
            for (bool relu : {false, true}) {
              rwkv7_w8a16_linear_ex_launch(nullptr, m, k, n, x.p, w.p, scale.p, W8BLayout::NK, out.p,
                                           ws.p, scratch * sizeof(float), split, relu, true);
              verify(m * n, relu, split);
            }
        rwkv7_w8a16_linear_3way_launch(nullptr, m, k, n, x.p, x.p + m * k, x.p + 2 * m * k, w.p,
                                       w.p + k * n, w.p + 2 * k * n, scale.p, scale.p + n,
                                       scale.p + 2 * n, out.p, out.p + m * n, out.p + 2 * m * n, ws.p,
                                       scratch * sizeof(float));
        verify(m * n * 3, false, 0);  // automatic split selection
        ws.receive();
        if (std::any_of(ws.v.end() - guard, ws.v.end(), overwritten))
          throw std::runtime_error("W8A16 projection wrote beyond the last row");
      }
  compare_decode_residual(rng, 64, 8);
  compare_decode_residual(rng, 128, 5);
  constexpr int residual_rows[] = {16, 32, 33, 34, 35, 48, 49, 56, 63, 64, 65, 80, 81, 95, 96, 97, 128};
  for (int m : residual_rows) compare_split4(rng, m);
  for (int m = 4; m <= 12; ++m)
    for (int k : {512, 1536, 2560, 4096, 5120, 10240, 16384})
      // 64 supports four columns per subgroup, 72 requires the two-column fallback.
      for (int n : {64, 72}) compare_paired(rng, m, k, n);
  std::cout << "252 bitwise aligned projection matches\n";
  std::cout << std::size(residual_rows) << " bitwise W8A16 residual matches\n";
  std::cout << cases << " exact W8A16 projections\n";
}
