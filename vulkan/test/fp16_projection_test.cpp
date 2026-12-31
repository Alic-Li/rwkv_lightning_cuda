#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "linear.hpp"
#include "packed_projection.vk.hpp"
#include "projection_buffer.hpp"
#include "projection.vk.hpp"
#include "sparse_ffn.vk.hpp"
#include "transform.vk.hpp"
#include "time_channel_mix.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "weights.hpp"

std::uint32_t rwkv7_vk_linear_f16_plan_splits(
    int M, int K, int N, bool transpose_b, std::size_t workspace_bytes);

void rwkv7_vk_linear_f16_ws_relu_sq_launch(
    cudaStream_t stream, int M, int K, int N, const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y);

static void check_finite_weights() {
  using rwkv7_server::modeling::bf16_fits_finite_f16;
  std::uint16_t bits[] = {0, 0x8000, 0x477f, 0xc77f, 0};
  if (!bf16_fits_finite_f16(bits, 5)) throw std::runtime_error("finite BF16 values rejected");
  for (auto bad : {0x4780, 0xc780, 0x7f80, 0xff80, 0x7fc1, 0xffff}) {
    bits[4] = static_cast<std::uint16_t>(bad);
    if (bf16_fits_finite_f16(bits, 5)) throw std::runtime_error("unsafe BF16 weight accepted");
  }
}

static void check_packed_projection(rwkv7_server::modeling::PackedLayout layout) {
  using namespace rwkv7_server::modeling;
  if (!packed_projection_supported(layout)) return;
  const bool gemm = layout == PackedLayout::Fragment;
  const int group = gemm ? 16 : 1;
  constexpr int k = 4096, n = 4096, stride = 17 * n;
  std::array<PackedProjection, 3> cache;
  Buffer<half> w(3 * k * n), x(3 * stride), y(3 * stride);
  Buffer<float> logits(stride);
  std::mt19937 rng(39057);
  for (auto& h : x.v) h = half((int(rng() % 16384) - 8192) / 4096.f);
  x.send();
  // Cover all retained bits, including tiny subnormals and signed zero.
  for (auto& h : w.v) {
    const auto r = rng();
    const std::uint16_t bits = (r & 0x8000) | ((r >> 16) % 13 << 10) | (r & 0x3f8);
    h = half(__half_raw{bits});
  }
  for (int g = 0; g < 3; ++g) {
    auto* row = w.v.data() + g * n * k;
    row[0] = half(1.f / 16777216);
    row[1] = half(-0.f);
    row[2] = half(-255.f / 1024);
    row[group * k] = half(0.25f);
    row[2 * group * k + 256] = half(-0.5f);
    row[3 * group * k + 512] = half(0.125f + 1.f / 8192);
    row[n * k - 1] = half(1.f);
  }
  w.send();
  for (int g = 0; g < 3; ++g) {
    pack_projection_f16(cache[g], w.p + g * n * k, n, layout);
    std::vector<std::uint32_t> flags(n / group);
    ok(cudaMemcpy(flags.data(), cache[g].data.p + n * PackedProjection::kPayloadWords,
                  flags.size() * sizeof(flags[0]), cudaMemcpyDeviceToHost));
    for (int j = 0; j < n / group; ++j)
      if (flags[j] != ((j >= 1 && j <= 3) || j == n / group - 1))
        throw std::runtime_error("incorrect packed projection fallback");
  }
  // Compare the complete outputs and their guards with the ordinary kernels.
  auto compare = [](auto& out, auto reference, auto packed) {
    using T = std::decay_t<decltype(out.v[0])>;
    auto run = [&](auto fn) {
      std::fill(out.v.begin(), out.v.end(), T(-123.f));
      out.send();
      fn();
      out.receive();
    };
    run(reference);
    const auto expected = out.v;
    run(packed);
    if (std::memcmp(expected.data(), out.v.data(), expected.size() * sizeof(expected[0])))
      throw std::runtime_error("packed projection output mismatch");
  };
  for (int m : {7, 1, 5, 2, 4, 3, 6, 16, 8, 11, 12, 10, 9, 15, 13, 14}) {
    if (gemm != (m >= 8)) continue;
    if (gemm) {
      Buffer<float> planes(4 * stride);
      compare(planes, [&] {
        SplitKResidual parts;
        rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, w.p, true,
            planes.p, planes.v.size() * sizeof(float), y.p, &parts);
        if (parts.address != rwkv::vk::bda(planes.p))
          throw std::runtime_error("missing reference FP32 partials");
      }, [&] { packed_projection_launch(nullptr, m, x.p, cache[0], planes.p, PackedOutput::Partial4); });
    }
    compare(logits, [&] {
      rwkv7_v3a_linear_f16_orig_f32out_launch(nullptr, m, k, n, x.p, w.p, nullptr, 0, logits.p);
    }, [&] { packed_projection_launch(nullptr, m, x.p, cache[0], logits.p, PackedOutput::Float); });
    compare(y, [&] {
      rwkv7_vk_linear_f16_ws_relu_sq_launch(nullptr, m, k, n, x.p, w.p, true, nullptr, 0, y.p);
    }, [&] { packed_projection_launch(nullptr, m, x.p, cache[0], y.p, PackedOutput::ReluSquare); });
    compare(y, [&] {
      rwkv7_vk_linear_f16_3way_launch(nullptr, m, k, n, x.p, x.p + stride, x.p + 2 * stride,
          w.p, w.p + n * k, w.p + 2 * n * k, y.p, y.p + stride, y.p + 2 * stride);
    }, [&] {
      packed_rkv_launch(nullptr, m, x.p, x.p + stride, x.p + 2 * stride, cache,
                        y.p, y.p + stride, y.p + 2 * stride, false);
    });
  }
  // A nonfinite row must stay on the raw path, regardless of NaN payload.
  w.v[0] = half(std::numeric_limits<float>::infinity());
  w.v[k * 4 * group] = half(std::numeric_limits<float>::quiet_NaN());
  w.send();
  pack_projection_f16(cache[0], w.p, n, layout);
  std::uint32_t flags[5];
  ok(cudaMemcpy(flags, cache[0].data.p + n * PackedProjection::kPayloadWords, sizeof(flags), cudaMemcpyDeviceToHost));
  if (!flags[0] || !flags[4]) throw std::runtime_error("nonfinite packed projection weight accepted");
  std::cout << (gemm ? "36 bitwise packed GEMM" : "21 bitwise packed GEMV") << " comparisons with fallback\n";
}

// Compare every partial and result with the original GEMV or CM2 kernel.
// Include empty and dense tiles, signed zeros and single active rows.
static void check_ffn_compaction(Buffer<half>& matrix) {
  const auto* weight = matrix.p;
  constexpr int k = 16384, n = 4096;
  Buffer<half> x(32 * k), y(33 * n);
  Buffer<float> ws(5 * 32 * n + 64);
  std::mt19937 rng(914);
  for (int r = 0; r < 32; ++r) {
    for (int j = 0; j < k; ++j) {
      // Exercise empty and full tiles, both sides of an unroll boundary,
      // then sparse tiles with a different pattern for each batch row.
      constexpr int counts[] = {0, 256, 1, 15, 16, 17, 255, 0};
      const bool active = j < 2048 ? j % 256 < counts[j / 256] : (j % 41 == r || (j > 4096 && j < 4608));
      const float value = (int(rng() % 8192) - 4095.5f) / 4096.f;
      x.v[r * k + j] = half(active ? value : (j & 1 ? -0.f : 0.f));
    }
    // The smallest nonzero half must still read the original weight row.
    x.v[r * k + k - 1 - r] = half(1.f / 16777216);
  }
  x.send();
  for (int m : {1, 4, 2, 3, 7, 5, 6, 8, 16, 17, 9, 32, 15, 10, 14, 11, 13, 12,
                18, 31, 19, 30, 20, 29, 21, 28, 22, 27, 23, 26, 24, 25}) {
    const auto bytes = ws.v.size() * sizeof(float);
    const auto splits = rwkv7_vk_linear_f16_plan_splits(m, k, n, false, bytes);
    auto run = [&](bool finite, SplitKResidual* parts = nullptr) {
      std::fill(y.v.begin(), y.v.end(), half(-123));
      std::fill(ws.v.begin(), ws.v.end(), -321.f);
      y.send();
      ws.send();
      rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, weight, false, ws.p, bytes, y.p, parts,
                                   finite ? FfnDecode::SkipZero : FfnDecode::Dense);
      y.receive();
      ws.receive();
      if (float(y.v[m * n]) != -123.f || ws.v[splits * m * n] != -321.f)
        throw std::runtime_error("FFN value guard overwritten");
    };
    run(false);
    const auto direct = y.v;
    const auto partials = ws.v;
    run(true);
    if (std::memcmp(direct.data(), y.v.data(), direct.size() * sizeof(half)) ||
        std::memcmp(partials.data(), ws.v.data(), bytes))
      throw std::runtime_error("FFN value projection mismatch");
    if (m >= 8 && splits == 5) {
      SplitKResidual parts{0, 5};
      run(true, &parts);
      if (parts.address != rwkv::vk::bda(ws.p) || std::memcmp(partials.data(), ws.v.data(), bytes))
        throw std::runtime_error("deferred FFN value partials mismatch");
    }
    if (m == 8) {
      // The final output can overlap the activation when the reduction
      // is separate. Staging offsets there would overwrite unread data.
      rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, weight, false, ws.p, bytes, x.p, nullptr, FfnDecode::SkipZero);
      ok(cudaMemcpy(y.v.data(), x.p, m * n * sizeof(half), cudaMemcpyDeviceToHost));
      if (std::memcmp(direct.data(), y.v.data(), m * n * sizeof(half)))
        throw std::runtime_error("in-place FFN value fallback mismatch");
      x.send();
    }
  }
  std::cout << "32 bitwise FFN value and Split-K workspace comparisons\n";

  // The sparse path rounds each of 64 partials to FP16. A two-row
  // launch uses the original kernel, so its first row is a reference.
  constexpr int plane = 64 * n;
  Buffer<half> tiles(2 * plane);
  // Padding refers to weight row zero. A padded FMA with infinity would
  // produce NaN even though the first activation tile is entirely zero.
  const half inf(std::numeric_limits<float>::infinity());
  ok(cudaMemcpy(matrix.p, &inf, sizeof(half), cudaMemcpyHostToDevice));
  rwkv7_cmix_sparse_multi_launch(nullptr, 2, n, k, x.p, weight, y.p, tiles.p);
  tiles.receive();
  y.receive();
  const auto reference = tiles.v;
  const auto output = y.v;
  std::fill(tiles.v.begin(), tiles.v.end(), half(-321));
  std::fill(y.v.begin(), y.v.end(), half(-123));
  tiles.send();
  y.send();
  rwkv7_cmix_sparse_down_relu_one_launch(nullptr, n, k, x.p, weight, y.p, true, nullptr, tiles.p);
  tiles.receive();
  y.receive();
  ok(cudaMemcpy(matrix.p, matrix.v.data(), sizeof(half), cudaMemcpyHostToDevice));
  if (std::memcmp(tiles.v.data(), reference.data(), plane * sizeof(half)) ||
      std::memcmp(y.v.data(), output.data(), n * sizeof(half)) ||
      float(tiles.v[plane]) != -321.f || float(y.v[n]) != -123.f)
    throw std::runtime_error("sparse FFN partial or reduction mismatch");
  std::cout << "64 bitwise sparse FFN partials and final reduction matched\n";
}

// Compare the optional NK weights against the original KN path, including
// the entire FP32 workspace and the guard rows. Use dense inputs so that a
// change in dot product order or partition boundaries is observable.
static void check_ffn_transpose(const Buffer<half>& kn) {
  constexpr int k = 16384, n = 4096;
  rwkv7_fast_v4::DeviceBuffer<std::uint16_t> nk;
  nk.resize(k * n, "test FFN transpose");
  rwkv7_v4_f16_transpose_launch(nullptr, reinterpret_cast<const std::uint16_t*>(kn.p), nk.p, k, n);
  Buffer<half> x(256 * k), y(257 * n);
  // Deliberately large enough for four partitions at 33..64 rows.
  // The cached path must still use the original KN partition count.
  constexpr std::size_t bytes = (2 * 256 * n + 64) * sizeof(float);
  rwkv7_fast_v4::DeviceBuffer<unsigned char> ws;
  ws.resize(bytes, "test FFN workspace");
  std::vector<unsigned char> partials(bytes);
  std::mt19937 rng(923);
  for (auto& v : x.v) v = half((int(rng() % 8192) - 4095.5f) / 4096.f);
  x.send();
  // The 256-row plan already splits at K=8192. Use its first m rows
  // as an independent reference for all shorter two-plane projections.
  const char* option = std::getenv("RWKV_VULKAN_FFN_SPLIT_K");
  const bool split_decode = !option || !*option || std::strcmp(option, "2") == 0;
  const auto pad = (0ull - rwkv::vk::bda(ws.p)) & 255ull;
  rwkv7_vk_linear_f16_ws_launch(nullptr, 256, k, n, x.p, kn.p, false, ws.p, bytes, y.p, nullptr);
  y.receive();
  const auto padded = y.v;
  std::vector<unsigned char> planes(bytes);
  ok(cudaMemcpy(planes.data(), ws.p, bytes, cudaMemcpyDeviceToHost));
  int checks = 0;
  for (int m : {33, 48, 63, 64, 65, 79, 80, 95, 96, 97, 112, 127, 128, 129, 144, 159, 160,
                161, 192, 193, 208, 223, 224, 225, 255, 256}) {
    for (bool direct : {false, true}) {
      auto run = [&](bool transpose) {
        std::fill(y.v.begin(), y.v.end(), half(-123));
        y.send();
        ok(cudaMemset(ws.p, 0x5a, bytes));
        const auto* cached = reinterpret_cast<const half*>(nk.p);
        if (direct) {
          rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, transpose ? cached : kn.p,
                                       transpose, nullptr, 0, y.p, nullptr);
        } else {
          rwkv7_server::modeling::linear_ffn_value_dense_launch(
              nullptr, true, m, k, n, x.p, kn.p, ws, y.p, nullptr, FfnDecode::Dense, transpose ? cached : nullptr);
        }
        y.receive();
        ok(cudaMemcpy(partials.data(), ws.p, bytes, cudaMemcpyDeviceToHost));
      };
      run(false);
      const auto ref = y.v;
      const auto ref_partials = partials;
      run(true);
      if (std::memcmp(y.v.data(), ref.data(), ref.size() * sizeof(half)) || partials != ref_partials)
        throw std::runtime_error("FFN transpose changed partials or output");
      if (!direct) {
        const bool generic_split = m <= 128 || m == 256;
        const bool split = generic_split || split_decode;
        const std::size_t plane = m * n * sizeof(float);
        const std::size_t two_planes = 2 * plane + 256;
        const auto need = rwkv7_vk_linear_f16_splitk_bytes(m, k, n, false, FfnDecode::Dense);
        if (need != (split ? two_planes : 0) ||
            rwkv7_vk_linear_f16_splitk_bytes(m, k, n, false) != (generic_split ? two_planes : 0))
          throw std::runtime_error("FFN decode workspace size mismatch");
        const auto guard = [](unsigned char b) { return b == 0x5a; };
        if (!std::all_of(partials.begin(), partials.begin() + pad, guard) ||
            !std::all_of(partials.begin() + pad + (split ? 2 * plane : 0), partials.end(), guard) ||
            !std::all_of(y.v.begin() + m * n, y.v.end(), [](half v) { return float(v) == -123.f; }))
          throw std::runtime_error("FFN decode guard overwritten");
        if (split && (std::memcmp(y.v.data(), padded.data(), m * n * sizeof(half)) ||
                      std::memcmp(partials.data() + pad, planes.data() + pad, plane) ||
                      std::memcmp(partials.data() + pad + plane,
                                  planes.data() + pad + 256 * n * sizeof(float), plane)))
          throw std::runtime_error("FFN decode changed the two-part reference");
      }
      if (direct && (m == 65 || m == 96 || m == 97 || m == 128 || m == 129 || m == 159 || m == 193)) {
        // A workspace one byte short after alignment must fall back to
        // direct output. Above 128 rows the generic path never splits.
        for (bool finite_decode : {false, true}) {
          const auto limit = (finite_decode || m <= 128) ? pad + 2 * m * n * sizeof(float) - 1 : bytes;
          std::fill(y.v.begin(), y.v.end(), half(-123));
          y.send();
          rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, n, x.p, kn.p, false, ws.p, limit, y.p,
                                       nullptr, finite_decode ? FfnDecode::Dense : FfnDecode::None);
          y.receive();
          ok(cudaMemcpy(partials.data(), ws.p, bytes, cudaMemcpyDeviceToHost));
          if (std::memcmp(y.v.data(), ref.data(), ref.size() * sizeof(half)) || partials != ref_partials)
            throw std::runtime_error("FFN decode workspace fallback mismatch");
        }
      }
      ++checks;
    }
  }
  std::cout << checks << " bitwise FFN transpose and workspace comparisons\n";
}

// A limited workspace can force three splits instead of four. The new
// BK=128 tile must still split K at 22 and 44 logical tiles of 64.
static void check_attention_three_splits(const Buffer<half>& weight) {
  constexpr int c = 4096, first = 22 * 64, second = 44 * 64;
  for (int m : {8, 33}) {
    const int plane = m * c;
    Buffer<half> x(plane), y(plane);
    Buffer<float> ws(3 * plane + 64);
    const auto bytes = ws.v.size() * sizeof(float);
    if (rwkv7_vk_linear_f16_plan_splits(m, c, c, true, bytes) != 3)
      throw std::runtime_error("expected three attention splits");
    std::fill(x.v.begin(), x.v.end(), half(0));
    for (int r = 0; r < m; ++r) {
      x.v[r * c + first - 1 - r] = x.v[r * c + second - 1 - r] = half(1);
      x.v[r * c + first + r] = x.v[r * c + second + r] = half(-1);
    }
    x.send();
    rwkv7_vk_linear_f16_ws_launch(nullptr, m, c, c, x.p, weight.p, true,
                                 ws.p, bytes, y.p, nullptr);
    ws.receive();
    y.receive();
    const auto pad = ((0ull - rwkv::vk::bda(ws.p)) & 255ull) / sizeof(float);
    const float* partial = ws.v.data() + pad;
    for (int i = 0; i < plane; ++i) {
      const int r = i / c;
      const half* w = weight.v.data() + (i % c) * c;
      const float a = float(w[first - 1 - r]);
      const float b = float(w[second - 1 - r]) - float(w[first + r]);
      const float d = -float(w[second + r]);
      if (partial[i] != a || partial[plane + i] != b || partial[2 * plane + i] != d ||
          float(y.v[i]) != float(half(a + b + d)))
        throw std::runtime_error("attention split boundary mismatch");
    }
  }
}

// Exercise both checkpoint widths with sparse, exactly representable
// inputs so every output element can be checked without a CPU GEMM.
static void check_wide_projections(int c) {
  const auto& caps = rwkv::vk::caps();
  const bool staged = caps.vendor_id == 0x1002 && caps.coop_f16;
  if (!staged && (!caps.coop_mat2 || caps.cm2_max_wg_size < 256u)) return;
  constexpr int rows = 256;
  const int f = 4 * c;
  Buffer<half> weight(c * f), x(rows * f), y((rows + 1) * f);
  Buffer<float> ws(9 * rows * c + 64);
  std::mt19937 rng(351);
  if (staged) {
    // RDNA WMMA can perturb cancelling sums and halfway squares. Keep
    // all four products of each dot the same sign, alternating columns
    // for ReLU. Key sums are multiples of 1/32 up to 44/32, so even
    // their squares are exactly representable in binary16.
    for (int col = 0; col < f; ++col)
      for (int j = 0; j < c; ++j) {
        const int sign = (col % 2) == (j >= c / 2) ? 1 : -1;
        weight.v[col * c + j] = half(sign * (1 + int(rng() % 4)) / 8.f);
      }
  } else {
    for (auto& w : weight.v) w = half((int(rng() % 31) - 15) / 16.f);
  }
  weight.send();
  if (!staged && c == 4096) {
    check_ffn_compaction(weight);
    check_ffn_transpose(weight);
    check_attention_three_splits(weight);
  }
  enum class Projection { Key, Value, ValueNoWorkspace, Rkv, Attention };
  for (auto op : {Projection::Key, Projection::Value, Projection::ValueNoWorkspace,
                  Projection::Rkv, Projection::Attention}) {
    const bool value = op == Projection::Value || op == Projection::ValueNoWorkspace;
    if (staged && value) continue;  // KN uses the original shader.
    const int k = value ? f : c;
    const int n = op == Projection::Key ? f : c;
    const int groups = op == Projection::Rkv ? 3 : 1;
    std::fill(x.v.begin(), x.v.end(), half(0));
    for (int r = 0; r < rows; ++r) {
      // Exercise both ends of the K loop as well as the split boundary.
      // Dyadic coefficients keep the reference dot products exact.
      for (int g = 0; g < groups; ++g) {
        const int base = (g * rows + r) * k;
        x.v[base] = half(0.5f * (g + 1));
        x.v[base + k / 2 - 1 - r] = half(1);
        x.v[base + k / 2 + r] = half(-1);
        x.v[base + k - 1] = half(-0.25f);
      }
    }
    x.send();
    for (int m : {8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 127, 128, 129, 144,
                  159, 160, 161, 176, 191, 192, 193, 208, 223, 224, 225, 240, 255, 256}) {
      // At M=256 test both the FP32 partial planes and direct FP16 store.
      const bool direct = op == Projection::ValueNoWorkspace;
      if (direct && m != 256) continue;
      const int stride = (m + 1) * n;
      std::fill(y.v.begin(), y.v.end(), half(-123));
      y.send();
      if (op == Projection::Rkv) {
        rwkv7_vk_linear_f16_3way_launch(nullptr, m, c, c, x.p, x.p + rows * c, x.p + 2 * rows * c,
            weight.p, weight.p + c * c, weight.p + 2 * c * c,
            y.p, y.p + stride, y.p + 2 * stride,
            c == 4096 ? nullptr : ws.p, c == 4096 ? 0 : ws.v.size() * sizeof(float));
      } else if (op == Projection::Key) {
        rwkv7_vk_linear_f16_ws_relu_sq_launch(
            nullptr, m, c, f, x.p, weight.p, true, nullptr, 0, y.p);
      } else {
        rwkv7_vk_linear_f16_ws_launch(nullptr, m, k, c, x.p, weight.p, op == Projection::Attention,
                                     direct ? nullptr : ws.p, direct ? 0 : ws.v.size() * sizeof(float), y.p, nullptr);
      }
      y.receive();
      for (int g = 0; g < groups; ++g) {
        auto w = [&](int j, int col) {
          return float(weight.v[value ? j * c + col : (g * c + col) * c + j]);
        };
        for (int r = 0; r <= m; ++r) {
          for (int col = 0; col < n; ++col) {
            float ref = -123.f;
            if (r < m) {
              ref = 0.5f * (g + 1) * w(0, col) + w(k / 2 - 1 - r, col)
                  - w(k / 2 + r, col) - 0.25f * w(k - 1, col);
              if (op == Projection::Key) ref = ref > 0.f ? ref * ref : 0.f;
            }
            if (float(y.v[g * stride + r * n + col]) != float(half(ref))) {
              std::cerr << "M=" << m << " K=" << k << " N=" << n << " group=" << g
                        << " row=" << r << " column=" << col << '\n';
              throw std::runtime_error("wide projection or guard mismatch");
            }
          }
        }
      }
    }
  }
  std::cout << "Wide FFN, RKV and attention projections matched all rows and guards\n";
}

// Exercise the actual vocabulary width, including a partial 96-column
// tile. A small term at K-1 distinguishes FP32 output from an FP16 round trip.
static void check_vocabulary_head() {
  const auto& caps = rwkv::vk::caps();
  if (!caps.coop_mat2 || caps.cm2_max_wg_size < 256u) return;
  constexpr int k = 4096, n = 65536, rows = 256, chunk = 1024;
  rwkv7_fast_v4::DeviceBuffer<half> w;
  w.resize(n * k, "test vocabulary head");
  Buffer<half> x(rows * k);
  Buffer<float> y((rows + 1) * n);
  std::vector<half> block(chunk * k, half(0));
  auto leading = [=](int r, int j) { return 1 + (73 * j + 17 * r) % chunk; };
  for (int j = 0; j < chunk; ++j)
    for (int r = 0; r < rows; ++r) block[j * k + r] = half(leading(r, j));
  for (int col = 0; col < n; col += chunk) {
    for (int j = 0; j < chunk; ++j) block[j * k + k - 1] = half(1 + col / chunk);
    ok(cudaMemcpy(w.p + col * k, block.data(), block.size() * sizeof(half), cudaMemcpyHostToDevice));
  }
  std::fill(x.v.begin(), x.v.end(), half(0));
  for (int r = 0; r < rows; ++r) {
    x.v[r * k + r] = half(1);
    x.v[r * k + k - 1] = half(1.f / 8192);
  }
  x.send();
  for (int m : {128, 129, 159, 160, 161, 192, 193, 255, 256}) {
    std::fill(y.v.begin(), y.v.end(), -123.f);
    y.send();
    rwkv7_v3a_linear_f16_orig_f32out_launch(nullptr, m, k, n, x.p, w.p, nullptr, 0, y.p);
    y.receive();
    for (int r = 0; r <= m; ++r) {
      for (int j = 0; j < n; ++j) {
        const float ref = r == m ? -123.f : leading(r, j) + (1 + j / chunk) / 8192.f;
        if (y.v[r * n + j] != ref) throw std::runtime_error("vocabulary head or guard mismatch");
      }
    }
  }
  std::cout << "9 exact FP32 vocabulary heads and guard rows\n";
}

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
      y.p, y.p + stride, y.p + 2 * stride);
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
static void check_rank_in(std::mt19937& rng, int m, int k, const std::array<int, 4>& rank,
                          int max_planes = 4) {
  const int width = *std::max_element(rank.begin(), rank.end());
  const int pitch = m * width + 64;  // Leave a full column tile after the largest output.
  Buffer<half> x(4 * m * k), w(4 * width * k), y(4 * pitch);
  Buffer<float> ws(max_planes * 4 * m * width + 256);
  for (auto& a : x.v) a = half((int(rng() % 15) - 7) / 16.f);
  for (auto& a : w.v) a = half((int(rng() % 15) - 7) / 16.f);
  x.send();
  w.send();
  auto input = [&](int g) { return x.p + g * m * k; };
  auto weight = [&](int g) { return w.p + g * width * k; };
  struct Case { int planes; bool defer; };
  const Case cases[] = {{0, false}, {2, false}, {4, false}, {max_planes, true}};
  for (const auto [planes, defer] : cases) {
    DeferredRankIn reduction{};
    const bool shifted = planes != 0;
    auto offset = [&](int g) { return g * pitch + (g == 1 && shifted ? 1 : 0); };
    auto output = [&](int g) { return y.p + offset(g); };
    const int bytes = (planes * m * (rank[0] + rank[1] + rank[2] + rank[3]) + 256) * sizeof(float);
    for (auto& a : y.v) a = half(-123.f);
    y.send();
    rwkv7_v3a_linear_wagv_rank_in_f16_launch(
        nullptr, m, k, rank[0], rank[1], rank[2], rank[3],
        input(0), input(1), input(2), input(3), weight(0), weight(1), weight(2), weight(3),
        output(0), output(1), output(2), output(3), false, false, false,
        planes ? ws.p : nullptr, planes ? bytes : 0, defer ? &reduction : nullptr,
        m == 8 && k == 4096 ? DecodeProjection::PackedGemm : DecodeProjection::Standard);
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
      for (int i = g * pitch; i < (g + 1) * pitch; ++i) {
        if (i >= offset(g) && i < offset(g) + m * rank[g]) continue;
        if (float(y.v[i]) != -123.f) throw std::runtime_error("rank-in guard overwritten");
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
static void compare_rank_out_columns(std::mt19937& rng, int m, int gate, int n = 64) {
  constexpr int stride = 512;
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
        dst.p, dst.p + m * c, dst.p + 2 * m * c, false, false,
        m == 8 && c == 4096 ? DecodeProjection::PackedGemm : DecodeProjection::Standard);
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

// Keep the reference on the generic rank-out shaders with 32 extra
// columns. The first 4096 columns have identical inputs in each row.
static void check_wide_gate() {
  if (!rwkv::vk::caps().coop_mat2 || !rank_in_preact(16)) return;
  constexpr int n = 4096, padded = n + 32, rows = 64;
  constexpr int v_offset = 128 + 128 + 480, ranks = v_offset + 96;
  Buffer<half> x(rows * ranks), w(padded * ranks), bias(padded);
  Buffer<half> actual(4 * rows * n + 32), reference(4 * rows * padded + 32);
  Buffer<half> first(rows * padded);
  std::mt19937 rng(54);
  std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
  for (auto* buf : {&x, &w, &bias}) {
    for (auto& v : buf->v) v = half(sample(rng));
    buf->send();
  }
  for (int m : {33, 47, 48, 63, 64}) {
    for (int groups : {3, 4}) {
      auto run = [&](Buffer<half>& y, int c) {
        const int plane = m * c;
        std::fill(y.v.begin(), y.v.end(), half(-123));
        if (groups == 4) {
          for (int i = 0; i < plane; ++i) {
            y.v[3 * plane + i] = half((i / c + (i % c) % 23) / 128.f);
            first.v[i] = half((i / c - (i % c) % 17) / 32.f);
          }
          first.send();
        }
        y.send();
        if (groups == 3) {
          rwkv7_v3a_linear_wag_rank_out_f16_launch(
              nullptr, m, c, 128, 128, 480, x.p, x.p + m * 128, x.p + m * 256,
              w.p, w.p + padded * 128, w.p + padded * 256,
              y.p, y.p + plane, y.p + 2 * plane, true, true);
        } else {
          auto* v = y.p + 3 * plane;
          rwkv7_v3a_linear_wagv_rank_out_f16_launch(
              nullptr, m, c, 128, 128, 480, 96, x.p, x.p + m * 128, x.p + m * 256, x.p + m * v_offset,
              w.p, w.p + padded * 128, w.p + padded * 256, w.p + padded * v_offset,
              v, first.p, bias.p, y.p, y.p + plane, y.p + 2 * plane, v, false, true, true);
        }
        y.receive();
        for (int i = groups * plane; i < groups * plane + 32; ++i)
          if (float(y.v[i]) != -123.f) throw std::runtime_error("wide gate guard overwritten");
      };
      run(actual, n);
      run(reference, padded);
      for (int r = 0; r < groups * m; ++r) {
        if (std::memcmp(actual.v.data() + r * n, reference.v.data() + r * padded, n * sizeof(half)))
          throw std::runtime_error("wide gate rank-out mismatch");
      }
    }
  }
  std::cout << "10 bitwise 480-wide gate comparisons including in-place residuals\n";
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
      false, true, preact, m == 8 && n == 4096 ? DecodeProjection::PackedGemm : DecodeProjection::Standard);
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

void rwkv7_vk_act_f16_launch(cudaStream_t, const half*, half*, std::uint64_t, int);

// Compare the fused path with separate half-rounded projections and activations.
// Include a partial row tile and four distinct inputs to the second projection.
static void check_tiled_wagv() {
  constexpr int m = 40, k = 1024, n = 128, d = m * n, h = m * k;
  Buffer<half> x(h), w(k * n), first(h), mid(4 * d), ref(4 * d), out(4 * h), expected(4 * h);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> sample(-0.25f, 0.25f);
  for (auto* buf : {&x, &w, &first}) {
    for (auto& v : buf->v) v = half(sample(rng));
    buf->send();
  }
  rwkv7_v3a_linear_wagv_rank_in_f16_launch(
      nullptr, m, k, n, n, n, n, x.p, x.p, x.p, first.p, w.p, w.p, w.p, w.p,
      mid.p, mid.p + d, mid.p + 2 * d, mid.p + 3 * d, false, false, true);
  rwkv7_v3a_linear_f16_orig_launch(nullptr, m, k, n, x.p, w.p, ref.p + d);
  rwkv7_v3a_linear_f16_orig_launch(nullptr, m, k, n, first.p, w.p, ref.p + 3 * d);
  rwkv7_vk_act_f16_launch(nullptr, ref.p + d, ref.p, d, 1);
  rwkv7_vk_act_f16_launch(nullptr, ref.p + d, ref.p + 2 * d, d, 2);
  mid.receive();
  ref.receive();
  if (std::memcmp(mid.v.data(), ref.v.data(), mid.v.size() * sizeof(half)))
    throw std::runtime_error("tiled rank-in activation mismatch");

  rwkv7_v3a_linear_wagv_rank_out_f16_launch(
      nullptr, m, k, n, n, n, n, mid.p, mid.p + d, mid.p + 2 * d, mid.p + 3 * d,
      w.p, w.p, w.p, w.p, x.p, first.p, w.p,
      out.p, out.p + h, out.p + 2 * h, out.p + 3 * h, false, false, true);
  for (int i = 0; i < 4; ++i)
    rwkv7_v3a_linear_f16_orig_launch(nullptr, m, n, k, ref.p + i * d, w.p, expected.p + i * h);
  rwkv7_tmix_vres_gate_launch(nullptr, m, 1, k, x.p, first.p, w.p, expected.p + 3 * h, expected.p + 3 * h);
  out.receive();
  expected.receive();
  if (std::memcmp(out.v.data(), expected.v.data(), out.v.size() * sizeof(half)))
    throw std::runtime_error("tiled rank-out gate mismatch");
  std::cout << "Bitwise tiled WAGV projections, activations and gate\n";
}

int main(int argc, char** argv) {
  // Wave64 must cover every stripe, including the second 32 lanes.
  // Use a separate seed to preserve the existing projection cases.
  std::mt19937 rank_rng(978);
  for (int m : {1, 3, 4, 8, 13, 32})
    for (int k : {2560, 4096}) check_rank_in(rank_rng, m, k, {32, 36, 96, 64});
  std::cout << "12 exact low-rank input shapes including output guards\n";
  if (argc == 2 && std::strcmp(argv[1], "--rank-in-only") == 0) return 0;
  if (rwkv::vk::caps().tiled_tier3()) check_tiled_wagv();
  check_finite_weights();
  check_packed_projection(rwkv7_server::modeling::PackedLayout::Row);
  check_packed_projection(rwkv7_server::modeling::PackedLayout::Fragment);
  check_wide_projections(4096);
  check_wide_projections(2560);
  check_vocabulary_head();
  check_wide_gate();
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
                    << " splits=" << splits << " ref=" << ref[c] << " actual=" << float(y.v[r * n + c])
                    << " at row " << r << ", column " << c << '\n';
          return 1;
        }
      }
    }
    ++cases;
  }
  std::cout << cases << " exact FP16 KN projections\n";
  for (int m : {16, 64, 128}) check_rank_in(rng, m, 640, {32, 36, 96, 64});
  for (int m : {4, 8, 12}) check_rank_in(rng, m, 2560, {32, 36, 96, 64});
  for (int m : {32, 256}) check_rank_in(rng, m, 640, {0, 36, 0, 64});
  std::cout << "32 exact FP16 rank-in comparisons\n";
  if (rwkv::vk::caps().coop_f16) {
    // Exercise the eight-plane path, including the short final row tile.
    for (int m : {17, 64}) check_rank_in(rng, m, 2560, {96, 96, 320, 64}, 8);
  }
  if (rwkv::vk::caps().coop_mat2 && rwkv::vk::caps().cm2_max_wg_size >= 256u) {
    // Check the real hidden width with both full and partial row tiles.
    for (int m : {16, 17, 32, 33, 127, 128, 129, 256, 257}) check_rank_in(rng, m, 4096, {32, 32, 96, 64});
    check_rank_in(rng, 65, 4096, {0, 32, 0, 64});
    // The 7.2B gate and value end on half tiles with 64-column groups.
    for (int m : {8, 16, 32, 33}) check_rank_in(rng, m, 4096, {128, 128, 480, 96});
    for (int m : {5, 7, 11, 13, 16, 32, 64, 128, 256})
      check_rank_in(rng, m, 2560, {96, 96, 320, 64});
    std::cout << "92 exact wide FP16 rank-in comparisons\n";
  }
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
  if (rwkv::vk::caps().coop_mat2) {
    for (int m : {2, 8, 3, 4, 5, 6, 7}) {
      compare_rank_out_columns(rng, m, 320, 4096);
      check_rank_out_residual(rng, m, 4096, 192, 0, true);
    }
    std::cout << "7 bitwise 4096-wide rank-out comparisons and 7 in-place residuals\n";
  }
  for (int m = 9; m <= 15; ++m) {
    for (int gate : {160, 256, 288, 320, 512}) compare_rank_out_columns(rng, m, gate);
    check_rank_out_residual(rng, m, 96, 320, 0, true);
  }
  std::cout << "35 bitwise wide rank-out comparisons and 7 in-place residuals\n";
  if (rwkv::vk::caps().tiled_tier3()) {
    for (int m : {16, 24, 32}) compare_rank_out_columns(rng, m, 256);
    std::cout << "3 bitwise Tier 3 rank-out comparisons with column guards\n";
  }
}
