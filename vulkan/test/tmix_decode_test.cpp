#include "projection_buffer.hpp"
#include "layer_norm.vk.hpp"

#include <cstring>
#include <iostream>
#include <random>

// Compare the uniform path with the generic path using identity slots.
// The shift state is both an input and an output. Guard the last vector.
static void check_tmix(std::mt19937& rng, int rows, int channels, int offset) {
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
  const half guard(-123.f);
  for (int i = 0; i < int(plain.v.size()); ++i)
    plain.v[i] = i % stride < count ? half((int(rng() % 511) - 255) / 128.f) : guard;
  plain.send();
  indexed.v = plain.v;
  indexed.send();
  auto run = [&](Buffer<half>& data, const std::int32_t* indices) {
    auto out = [&](int i) { return data.p + i * stride; };
    auto c = [&](int i) { return coeff.p + i * channels; };
    rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
        nullptr, rows, channels, x.p + offset, residual.p, out(0), indices,
        c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7),
        out(1), out(2), out(3), out(4), out(5), out(6), out(7), 1.e-5f);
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
  std::cout << "56 bitwise TimeMix state and output comparisons\n";
}
