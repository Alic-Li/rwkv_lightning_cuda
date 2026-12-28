#include "projection_buffer.hpp"
#include "layer_norm.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <cstring>
#include <iostream>
#include <random>

// Compare the uniform path with the generic path using identity slots.
// The shift state is both an input and an output. Guard the last vector.
static void check_cmix(std::mt19937& rng, int rows, int channels, int offset, int splits) {
  const int count = rows * channels;
  const int stride = count + 8;
  Buffer<half> x(count + offset), residual(count), coeff(3 * channels);
  Buffer<float> planes(4 * count);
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
    planes.send();
    for (int i = 0; i < count; ++i) {
      float sum = planes.v[i] + planes.v[count + i];
      if (splits == 4) sum += planes.v[2 * count + i] + planes.v[3 * count + i];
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
    if (std::memcmp(plain.v.data(), indexed.v.data(), plain.v.size() * sizeof(half)) != 0)
      throw std::runtime_error("ChannelMix state or projection mismatch");
    for (int i = 0; i < 3; ++i)
      for (int j = count; j < stride; ++j)
        if (std::memcmp(&plain.v[i * stride + j], &guard, sizeof(half)) != 0)
          throw std::runtime_error("ChannelMix buffer overrun");
  }
}

int main() {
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
  std::cout << comparisons << " bitwise ChannelMix state and output comparisons\n";
}
