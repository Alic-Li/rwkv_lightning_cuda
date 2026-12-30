#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

#include "projection_buffer.hpp"
#include "wkv.vk.hpp"

namespace {
// Compare the first B independent rows of the 65-row packed path with
// the smaller kernels, including indexed state and the dispatch boundaries.
void compare_decode(std::mt19937& rng, int batch, bool indexed, int offset, int v_offset,
                    DecodeProjection projection = DecodeProjection::Standard,
                    int rows = 65, int default_heads = 3) {
  const int heads = projection == DecodeProjection::PackedGemm ? 64 : default_heads;
  const int channels = heads * 64;
  const int state_size = channels * 64, stride = rows * channels;
  Buffer<half> inputs(13 * stride + 8), initial(rows * state_size + offset);
  Buffer<half> state(initial.v.size()), reference(initial.v.size());
  Buffer<half> y(batch * channels), expected(stride);
  Buffer<int> elapsed(rows), slots(rows);
  std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
  for (auto& a : inputs.v) a = half(sample(rng));
  for (auto& a : initial.v) a = half(sample(rng));
  for (int i = 0; i < rows; ++i) {
    elapsed.v[i] = 1000 + i * 31;
    slots.v[i] = i == 2 ? -1 : rows - i - 1;
  }
  inputs.send();
  elapsed.send();
  slots.send();
  auto run = [&](int b, Buffer<half>& s, Buffer<half>& output) {
    s.v = initial.v;
    s.send();
    // Shift only V by one half. Keep the following inputs 16-byte aligned.
    auto x = [&](int i) { return inputs.p + i * stride + (i > 8 ? 8 : 0); };
    rwkv7_wkv_fp16_one_fused_launch(
        nullptr, b, channels, heads, s.p + offset, x(0), x(1), indexed ? nullptr : x(2),
        x(3), x(4), x(5), x(6), x(7), x(8) + v_offset, x(9), x(10), x(11), x(12),
        output.p, elapsed.p, indexed ? slots.p : nullptr, projection);
    output.receive();
    s.receive();
  };
  run(rows, reference, expected);
  run(batch, state, y);
  if (std::memcmp(y.v.data(), expected.v.data(), y.v.size() * sizeof(half)))
    throw std::runtime_error("fused decode output mismatch");
  if (offset && std::memcmp(state.v.data(), initial.v.data(), offset * sizeof(half)))
    throw std::runtime_error("fused decode state prefix overwritten");
  for (int slot = 0; slot < rows; ++slot) {
    const int row = indexed ? rows - slot - 1 : slot;
    const bool updated = row < batch && (!indexed || slots.v[row] >= 0);
    const auto& target = updated ? reference.v : initial.v;
    const int start = slot * state_size + offset;
    if (std::memcmp(state.v.data() + start, target.data() + start, state_size * sizeof(half)))
      throw std::runtime_error("fused decode state mismatch");
  }
}
}  // namespace

int main() {
  std::mt19937 rng(831);
  // Exercise the paired state grid and each alignment fallback independently.
  for (int batch : {1, 4, 8, 12, 15, 16, 17, 20, 24, 28, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64})
    for (bool indexed : {false, true}) {
      compare_decode(rng, batch, indexed, 0, 0);
      compare_decode(rng, batch, indexed, 1, 0);
      compare_decode(rng, batch, indexed, 0, 1);
    }
  for (bool indexed : {false, true})
    for (int batch : {15, 16}) compare_decode(rng, batch, indexed, 0, 0, DecodeProjection::W8);
  for (int batch = 7; batch <= 16; ++batch)
    compare_decode(rng, batch, false, 0, 0, DecodeProjection::PackedGemm);
  compare_decode(rng, 8, false, 1, 0, DecodeProjection::PackedGemm);
  compare_decode(rng, 8, false, 0, 1, DecodeProjection::PackedGemm);
  // The M5 W8 paired route needs at least 512 heads across the batch.
  // Compare independent rows between two real 32-head paired workloads.
  for (bool indexed : {false, true}) {
    compare_decode(rng, 16, indexed, 0, 0, DecodeProjection::W8, 40, 32);
    compare_decode(rng, 32, indexed, 0, 0, DecodeProjection::W8, 40, 32);
  }
  std::cout << "140 bitwise WKV decode state and output matches\n";
}
