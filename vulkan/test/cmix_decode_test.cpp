#include "projection_buffer.hpp"
#include "linear.hpp"
#include "sparse_ffn.vk.hpp"
#include "layer_norm.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

static void check_policy() {
  using namespace rwkv7_fast_v4;
  using DType = GpuTensor::DType;
  auto check = [](DType dtype, int channels, int w8_limit, int expected) {
    for (int rows = 1; rows <= 65; ++rows) {
      for (bool enabled : {false, true}) {
        const auto actual = select_layer_cmix(enabled, rows, channels, 4 * channels, dtype, w8_limit);
        const auto want = !enabled || rows > expected ? CmixMode::Dense
                        : rows == 1 ? CmixMode::NoFcOne : CmixMode::NoFcRows2;
        if (actual != want) throw std::runtime_error("CMix row threshold mismatch");
      }
    }
  };
  check(DType::Asym, 4096, 64, 0);
  check(DType::I8, 1024, 64, 4);
  check(DType::I8, 2048, 64, 8);
  check(DType::I8, 4096, 0, 12);
  check(DType::F16, 1024, 32, 4);
  check(DType::F16, 2048, 32, 8);
  check(DType::F16, 2560, 32, 32);
  check(DType::F16, 4096, 32, 12);
  for (int c : {2560, 4096}) {
    ModelDims dims{};
    dims.layers = 32;
    dims.channels = c;
    dims.ffn = 4 * c;
    const auto limits = measured_cmix_sparse_rows_by_layer(dims);
    if (limits.size() != 32 || limits[0] != 64 || limits[14] != (c == 2560 ? 12 : 32) ||
        limits[31] != 16) throw std::runtime_error("unexpected W8 CMix thresholds");
    for (int limit : limits)
      check(DType::I8, c, limit, c == 2560 && !allow_sparse_2560() ? 12 : limit);
  }
  // Simulate a finite, CM2-eligible 7.2B projection on any host.
  using rwkv7_server::modeling::select_ffn_route;
  GpuTensor value;
  for (int rows : {1, 7, 8, 12, 13, 16, 17, 32, 33, 129}) {
    for (bool enabled : {false, true}) {
      const bool sparse = enabled && rows <= 12;
      auto fast = select_ffn_route(enabled, rows, 4096, 16384, value, 32, true, true);
      auto portable = select_ffn_route(enabled, rows, 4096, 16384, value, 32, true, false);
      if (fast.sparse_preact || fast.projection != (sparse ? FfnDecode::SkipZero : FfnDecode::Dense) ||
          portable.sparse_preact != sparse || portable.projection == FfnDecode::SkipZero)
        throw std::runtime_error("Vulkan FFN compaction bypassed the sparse policy");
    }
  }
  value.dtype = DType::I8;
  if (select_ffn_route(true, 1, 4096, 16384, value, 64, true, false).sparse_preact)
    throw std::runtime_error("W8 sparse projection cannot read NK weights");
  value.i8_transposed = true;
  for (int limit : {12, 16, 32, 64}) {
    for (int rows : {limit, limit + 1}) {
      for (bool enabled : {false, true}) {
        auto w8 = select_ffn_route(enabled, rows, 4096, 16384, value, limit, true, false);
        if (w8.sparse_preact != (enabled && rows <= limit))
          throw std::runtime_error("W8 layer routing mismatch");
      }
    }
  }
  std::cout << "CMix off and no-fc thresholds matched through B65\n";
}

// Dyadic inputs make the FP32 sums exact. Include an empty row, dense
// tiles, both signed int8 extremes, and a partial smaller last batch.
static void check_sparse_w8(int C) {
  constexpr int F = 2304, max_rows = 64;
  Buffer<half> x(max_rows * F), act(max_rows * F), scale(C), y((max_rows + 1) * C);
  Buffer<std::int8_t> w(F * C);
  rwkv7_fast_v4::DeviceBuffer<unsigned char> ws;
  for (int i = 0; i < F * C; ++i)
    w.v[i] = static_cast<std::int8_t>((i * 73 + (i / C) * 17) % 256 - 128);
  for (int c = 0; c < C; ++c) scale.v[c] = half((c % 7 + 1) / 1024.f);
  for (int r = 0; r < max_rows; ++r) {
    for (int f = 0; f < F; ++f) {
      const bool positive = r == 1 || (r && (f + r) % 13 == 0);
      const float a = positive ? (f % 5 + 1) / 4.f : -1.f;
      x.v[r * F + f] = half(a);
      // A basis vector checks the dense fallback layout without rounding a long dot product.
      act.v[r * F + f] = half(f == (r * 37) % F ? 1.f : 0.f);
    }
  }
  x.send();
  act.send();
  w.send();
  scale.send();
  for (int rows : {1, 5, 8, 12, 31, 32, 64, 3}) {
    std::fill(y.v.begin(), y.v.end(), half(-123));
    y.send();
    rwkv7_cmix_sparse_w8_launch(nullptr, rows, C, F, x.p, w.p, scale.p, y.p, ws);
    y.receive();
    const auto sparse = y.v;
    // A layer above its limit must consume the same KN allocation.
    std::fill(y.v.begin(), y.v.end(), half(-123));
    y.send();
    rwkv7_w8a16_linear_launch(nullptr, rows, F, C, act.p, w.p, scale.p, W8BLayout::KN, y.p, ws.p, ws.n, 1);
    y.receive();
    for (int r = 0; r <= rows; ++r) {
      for (int c = 0; c < C; ++c) {
        float sum = 0;
        if (r < rows) {
          for (int f = 0; f < F; ++f) {
            const float a = std::max(float(x.v[r * F + f]), 0.f);
            sum += a * a * w.v[f * C + c];
          }
        }
        const float ref = r == rows ? -123.f : float(half(sum * float(scale.v[c])));
        const float dense_ref = r == rows ? -123.f : float(half(w.v[((r * 37) % F) * C + c] * float(scale.v[c])));
        if (float(y.v[r * C + c]) != dense_ref || float(sparse[r * C + c]) != ref) {
          std::cerr << "rows=" << rows << " row=" << r << " col=" << c << " ref=" << ref
                    << " dense_ref=" << dense_ref << " dense=" << float(y.v[r * C + c]) << " sparse=" << float(sparse[r * C + c]) << "\n";
          throw std::runtime_error("sparse W8 CMix value or guard mismatch");
        }
      }
    }
  }
  if (rwkv::vk::caps().tiled_tier3() && rwkv::vk::caps().subgroup_shuffle &&
      rwkv::vk::caps().subgroup_ballot) {
    // Already squared activations must follow the unsplit KN GEMM's K order.
    for (int i = 0; i < max_rows * F; ++i)
      act.v[i] = half(i % 5 == 0 ? (i % 113) / 113.f : 0.f);
    act.send();
    rwkv7_w8a16_linear_launch(nullptr, max_rows, F, C, act.p, w.p, scale.p, W8BLayout::KN, y.p, ws.p, ws.n, 1);
    y.receive();
    const auto dense = y.v;
    std::fill(y.v.begin(), y.v.end(), half(-123));
    y.send();
    if (!rwkv7_cmix_sparse_w8_rows(nullptr, max_rows, C, F, act.p, w.p, scale.p, y.p, true))
      throw std::runtime_error("missing ordered sparse W8 CMix pipeline");
    y.receive();
    if (std::memcmp(dense.data(), y.v.data(), dense.size() * sizeof(half)))
      throw std::runtime_error("ordered sparse W8 CMix mismatch");
  }
  std::cout << "8 exact sparse W8 CMix comparisons including guards\n";
}

// Compare the uniform path with the generic path using identity slots.
// The shift state is both an input and an output. Guard the last vector.
static void check_cmix(std::mt19937& rng, int rows, int channels, int offset, int splits) {
  const int count = rows * channels;
  const int stride = count + 8;
  Buffer<half> x(count + offset), residual(count), coeff(3 * channels);
  Buffer<float> planes(std::max(4, splits) * count);
  Buffer<half> plain(3 * stride), indexed(3 * stride);
  Buffer<std::int32_t> slots(rows);
  for (int i = 0; i < rows; ++i) slots.v[i] = i;
  slots.send();
  for (auto* buf : {&x, &residual, &coeff}) {
    for (auto& v : buf->v) v = half((int(rng() % 511) - 255) / 128.f);
    buf->send();
  }
  // Compare deferred FP32 addition with an explicitly rounded FP16 residual.
  if (splits) {
    for (auto& v : planes.v) v = (int(rng() % 65535) - 32767) / 16384.f;
    if (splits == 2) {
      // Include halfway cases at the subnormal boundary and in the normal range.
      for (int i = 0; i < 8; ++i) {
        x.v[i] = half(0);
        planes.v[i] = i < 4 ? (2045 + 2 * i) / 33554432.f : (2049 + 2 * i) / 2048.f;
        planes.v[count + i] = 0.f;
      }
      x.send();
    }
    planes.send();
    for (int i = 0; i < count; ++i) {
      float sum = planes.v[i] + planes.v[count + i];
      if (splits == 4) sum += planes.v[2 * count + i] + planes.v[3 * count + i];
      if (splits == 5 || splits == 8)
        for (int s = 2; s < splits; ++s) sum += planes.v[s * count + i];
      residual.v[i] = half(sum);
    }
    residual.send();
  }
  const half guard(-123.f);
  for (int i = 0; i < int(plain.v.size()); ++i)
    plain.v[i] = i % stride < count ? half((int(rng() % 511) - 255) / 128.f) : guard;
  plain.send();
  indexed.v = plain.v;
  indexed.send();
  auto run = [&](Buffer<half>& data, const std::int32_t* indices) {
    SplitKResidual parts{};
    if (splits && (!indices || splits == 4)) parts = {rwkv::vk::bda(planes.p), static_cast<std::uint32_t>(splits)};
    auto out = [&](int i) { return data.p + i * stride; };
    auto c = [&](int i) { return coeff.p + i * channels; };
    rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
        nullptr, rows, channels, x.p + offset, residual.p, out(0), indices,
        c(0), c(1), c(2), out(1), out(2), 1.e-5f, parts);
  };
  for (int step = 0; step < 2; ++step) {
    run(plain, nullptr);
    run(indexed, slots.p);
    plain.receive();
    indexed.receive();
    if (std::memcmp(plain.v.data(), indexed.v.data(), plain.v.size() * sizeof(half)) != 0) {
      std::cerr << "rows=" << rows << " C=" << channels << " offset=" << offset << " splits=" << splits << "\n";
      throw std::runtime_error("ChannelMix state or projection mismatch");
    }
    for (int i = 0; i < 3; ++i)
      for (int j = count; j < stride; ++j)
        if (std::memcmp(&plain.v[i * stride + j], &guard, sizeof(half)) != 0)
          throw std::runtime_error("ChannelMix buffer overrun");
  }
}

int main(int argc, char** argv) {
  check_policy();
  if (argc == 2 && std::strcmp(argv[1], "--policy-only") == 0) return 0;
  if (rwkv::vk::caps().subgroup_ballot) {
    check_sparse_w8(512);
    check_sparse_w8(2048);
  }
  std::mt19937 rng(37);
  int comparisons = 0;
  for (int split : {0, 4}) {
    for (int rows : {1, 8, 13, 16, 17, 32, 64, 128}) {
      for (int channels : {64, 2048, 2056, 2560, 4096, 4104}) {
        check_cmix(rng, rows, channels, 0, split);
        comparisons += 2;
      }
      check_cmix(rng, rows, 2560, 1, split);
      comparisons += 2;
    }
  }
  for (int rows : {97, 128, 256}) {
    check_cmix(rng, rows, 4096, 0, 2);
    comparisons += 2;
  }
  for (int rows : {49, 64, 97, 128}) {
    check_cmix(rng, rows, 4096, 0, rows <= 64 ? 8 : 5);
    comparisons += 2;
  }
  std::cout << comparisons << " bitwise ChannelMix state and output comparisons\n";
}
