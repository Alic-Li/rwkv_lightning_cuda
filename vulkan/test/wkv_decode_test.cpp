#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

#include "projection_buffer.hpp"
#include "time_channel_mix.vk.hpp"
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

void compare_chunk_dplr(std::mt19937& rng, int B, int T, int H, bool nonzero_init, float scale = 0.5f) {
  if (!rwkv7_wkv_fp16_chunk_dplr_supported(1, 32, H)) return;
  const int C = H * 64;
  const int rows = B * T;
  const int row_elems = rows * C;
  const int state_elems = B * C * 64;
  Buffer<half> r(row_elems), w12(row_elems), w0(C), k(row_elems), k_k(C), a0(C), a12(row_elems),
      k_a(C), v(row_elems), r_k(C), ln_w(C), ln_b(C), g(row_elems);
  Buffer<half> k2(row_elems), neg_kk(row_elems), kka(row_elems), y_tmp(row_elems);
  Buffer<half> y_ref(row_elems), y_got(row_elems);
  Buffer<half> st_init(state_elems), st_ref(state_elems), st_got(state_elems);
  Buffer<int> elapsed(B);
  std::uniform_real_distribution<float> sample(-scale, scale);
  auto fill = [&](Buffer<half>& b) {
    for (auto& x : b.v) x = half(sample(rng));
    b.send();
  };
  fill(r); fill(w12); fill(w0); fill(k); fill(k_k); fill(a0); fill(a12);
  fill(k_a); fill(v); fill(r_k); fill(ln_w); fill(ln_b); fill(g);
  for (auto& x : st_init.v) x = nonzero_init ? half(sample(rng)) : half(0.0f);
  for (auto& x : elapsed.v) x = 0;
  elapsed.send();

  st_ref.v = st_init.v; st_ref.send();
  rwkv7_tmix_kk_a_gate_launch(nullptr, B, T, C, H, k.p, k_k.p, a0.p, a12.p, k_a.p, k2.p, neg_kk.p, kka.p);
  rwkv7_wkv_fp16_seq_w0_launch(nullptr, B, T, C, H, st_ref.p, r.p, w12.p, w0.p, k2.p, v.p, neg_kk.p, kka.p,
                               y_tmp.p, elapsed.p, nullptr, T > 16);
  rwkv7_tmix_lnx_rkvres_xg_launch(nullptr, B, T, C, H, y_tmp.p, r.p, k2.p, v.p, r_k.p, ln_w.p, ln_b.p, g.p, y_ref.p);
  y_ref.receive(); st_ref.receive();

  st_got.v = st_init.v; st_got.send();
  rwkv7_wkv_fp16_chunk_dplr_fused_launch(nullptr, B, T, C, H, st_got.p, r.p, w12.p, w0.p, k.p, k_k.p,
                                         a0.p, a12.p, k_a.p, v.p, r_k.p, ln_w.p, ln_b.p, g.p, y_got.p, T > 16);
  y_got.receive(); st_got.receive();

  float max_y = 0.0f, max_st = 0.0f;
  int worst_t = -1;
  double dot = 0.0, ng = 0.0, nr = 0.0;
  for (int i = 0; i < row_elems; ++i) {
    float a = float(y_got.v[i]), b = float(y_ref.v[i]);
    float d = std::fabs(a - b);
    if (d > max_y) { max_y = d; worst_t = (i / C) % T; }
    dot += double(a) * b; ng += double(a) * a; nr += double(b) * b;
  }
  double cos_y = (ng > 0 && nr > 0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : 1.0;
  for (int i = 0; i < state_elems; ++i) {
    float d = std::fabs(float(st_got.v[i]) - float(st_ref.v[i]));
    if (d > max_st) max_st = d;
  }
  if (max_y > 0.05f || max_st > 0.05f) {
    if (scale <= 1.0f || cos_y < 0.9999) {
      std::cerr << "DPLR MISMATCH B=" << B << " T=" << T << " init=" << nonzero_init << " scale=" << scale
                << " max_y=" << max_y << " (t=" << worst_t << ") cos_y=" << cos_y << " max_st=" << max_st << "\n";
      throw std::runtime_error("chunk DPLR mismatch");
    }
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
  for (int T : {16, 17, 19, 32, 33, 50}) {
    compare_chunk_dplr(rng, 1, T, 4, false);
    compare_chunk_dplr(rng, 1, T, 4, true);
  }
  compare_chunk_dplr(rng, 2, 19, 4, true);
  compare_chunk_dplr(rng, 1, 19, 4, false, 4.0f);
  compare_chunk_dplr(rng, 1, 50, 4, false, 4.0f);
  std::cout << "15 chunkwise DPLR WKV parity checks passed\n";
}
