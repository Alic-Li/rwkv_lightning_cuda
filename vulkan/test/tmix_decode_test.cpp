#include "projection_buffer.hpp"
#include "layer_norm.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>

// Compare the uniform path with the generic path using identity slots.
// The shift state is both an input and an output. Guard the last vector.
static void check_tmix(std::mt19937& rng, int rows, int channels, int offset, int splits = 0) {
  const int count = rows * channels;
  const int stride = count + 8;
  Buffer<half> x(count + offset), residual(count), coeff(8 * channels);
  Buffer<half> plain(8 * stride), indexed(8 * stride);
  Buffer<std::int32_t> slots(rows);
  for (int i = 0; i < rows; ++i) slots.v[i] = i;
  slots.send();
  for (auto* buf : {&x, &residual, &coeff}) {
    for (auto& v : buf->v) v = half((int(rng() % 511) - 255) / 128.f);
    buf->send();
  }
  Buffer<float> planes(std::max(1, splits * count));
  // Compare deferred FP32 addition with an explicitly rounded FP16 residual.
  if (splits) {
    for (auto& v : planes.v) v = (int(rng() % 65535) - 32767) / 16384.f;
    if (splits == 5 || splits == 8) {
      // Sequential cancellation gives 0.5, pairing planes 2 and 3 gives 1.
      for (int i = 0; i < count; i += 16) {
        planes.v[i] = planes.v[4 * count + i] = 0.5f;
        planes.v[count + i] = 0.f;
        planes.v[2 * count + i] = 0x1p24f;
        planes.v[3 * count + i] = -0x1p24f;
      }
    }
    planes.send();
    for (int i = 0; i < count; ++i) {
      float sum = planes.v[i] + planes.v[count + i];
      if (splits == 6 || splits == 4) sum += planes.v[2 * count + i] + planes.v[3 * count + i];
      if (splits == 6) sum += planes.v[4 * count + i] + planes.v[5 * count + i];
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
    if (splits && !indices) parts = {rwkv::vk::bda(planes.p), static_cast<std::uint32_t>(splits)};
    auto out = [&](int i) { return data.p + i * stride; };
    auto c = [&](int i) { return coeff.p + i * channels; };
    rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
        nullptr, rows, channels, x.p + offset, residual.p, out(0), indices,
        c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7),
        out(1), out(2), out(3), out(4), out(5), out(6), out(7), 1.e-5f, parts);
  };
  for (int step = 0; step < 2; ++step) {
    run(plain, nullptr);
    run(indexed, slots.p);
    plain.receive();
    indexed.receive();
    if (std::memcmp(plain.v.data(), indexed.v.data(), plain.v.size() * sizeof(half)) != 0)
      throw std::runtime_error("TimeMix state or projection mismatch");
    for (int i = 0; i < 8; ++i)
      for (int j = count; j < stride; ++j)
        if (std::memcmp(&plain.v[i * stride + j], &guard, sizeof(half)) != 0)
          throw std::runtime_error("TimeMix buffer overrun");
  }
}

int main() {
  std::mt19937 rng(35);
  for (int rows : {1, 16, 32, 64}) {
    for (int channels : {64, 2048, 2056, 2560, 4096, 4104}) check_tmix(rng, rows, channels, 0);
    check_tmix(rng, rows, 2560, 1);
  }
  for (int rows : {33, 48, 63, 64, 97, 128, 129, 193, 256}) check_tmix(rng, rows, 4096, 0, 2);
  for (int rows : {8, 9, 12, 16, 17, 24, 31, 32}) check_tmix(rng, rows, 4096, 0, 5);
  check_tmix(rng, 17, 4096, 1, 5);
  for (int rows : {8, 16, 32}) check_tmix(rng, rows, 2560, 0, 6);
  for (int rows : {49, 64, 128}) check_tmix(rng, rows, 4096, 0, 8);
  std::cout << "104 bitwise TimeMix state and output comparisons\n";
}
