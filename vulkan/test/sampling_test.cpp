#include "sampling.h"
#include "projection_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

// Read the initialized PCG state so this reference also checks the number
// of RNG draws. CUDA uses a different stream (Philox).
static float draw(std::uint64_t* rng) {
  const auto old = rng[0];
  rng[0] = old * 6364136223846793005ULL + rng[1];
  const std::uint32_t x = ((old >> 18) ^ old) >> 27, r = old >> 59;
  return float(((x >> r) | (x << ((-r) & 31))) >> 8) / 16777216.f;
}

static void check(int vocab, bool ties, int k, float p, float temperature) {
  using namespace rwkv_sampling;
  Buffer<float> logits(vocab), scratch(vocab);
  Buffer<TokenHistory> history(vocab);
  Buffer<int> output(1);
  Buffer<std::uint64_t> states(2);
  std::mt19937 gen(1907);
  for (auto& v : logits.v) v = ties ? 0.f : float(half((int(gen() % 4096) - 2048) / 341.f));
  logits.send();
  std::memset(history.v.data(), 0, vocab * sizeof(TokenHistory));
  history.send();
  ok(setup_rand_raw(states.p, 93, 1, nullptr));
  states.receive();
  auto rng = states.v;
  auto expected = history.v;
  const auto opt = sampling_options(vocab, temperature, k, p, 1, 0.1, 0.99);
  std::vector<int> ids(vocab);
  std::vector<float> values(vocab);
  std::vector<double> sums(opt.top_k);
  for (int step = 0; step < 6; ++step) {
    ok(batch_sampling_repetition_temperature_topk_topp_raw(
        logits.p, history.p, output.p, states.p, scratch.p, 1, 1, vocab,
        1, 0.1, 0.99, temperature, k, p, nullptr));
    std::iota(ids.begin(), ids.end(), 0);
    for (int i : ids) {
      auto& h = expected[i];
      half x = half(std::fma(-opt.frequency, float(h.count), logits.v[i]));
      values[i] = float(half(float(x) - float(h.presence)));
      h.count = half(float(h.count) * opt.decay);
    }
    std::stable_sort(ids.begin(), ids.end(), [&](int i, int j) { return values[i] > values[j]; });
    int pick = 0;
    if (opt.top_k > 1) {
      double sum = 0;
      for (int i = 0; i < opt.top_k; ++i) {
        sum += std::exp(values[ids[i]] / opt.temperature - values[ids[0]] / opt.temperature);
        sums[i] = sum;
      }
      int end = 0;
      while (end + 1 < opt.top_k && float(sums[end] / sum) < p) ++end;
      float target = draw(rng.data()) * float(sums[end] / sum);
      while (pick < end && float(sums[pick] / sum) < target) ++pick;
    }
    int winner = ids[pick];
    expected[winner].count = half(float(expected[winner].count) + 1.f);
    expected[winner].presence = half(1.f);
    output.receive();
    history.receive();
    states.receive();
    if (winner != output.v[0] || states.v != rng ||
        std::memcmp(history.v.data(), expected.data(), vocab * sizeof(TokenHistory))) {
      std::cerr << "vocab=" << vocab << " ties=" << ties << " k=" << k << " p=" << p
                << " step=" << step << " expected=" << winner << " actual=" << output.v[0] << '\n';
      throw std::runtime_error("Albatross output, history or RNG mismatch");
    }
  }
}

static void check_scores(int vocab) {
  using namespace rwkv_sampling;
  constexpr int rows = 4;
  Buffer<RowSamplingOptions> opts(rows);
  Buffer<float> logits(rows * vocab), result(rows);
  Buffer<int> tokens(rows);
  for (int b = 0; b < rows; ++b) {
    opts.v[b] = sampling_options(vocab, 0, 1, 1);
    opts.v[b].slot_index = rows - b - 1;
    for (int i = 0; i < vocab; ++i) logits.v[b * vocab + i] = float((i + b) % 97) / 16.f;
  }
  opts.v[0].score_target = -1;
  opts.v[1].score_target = vocab - 1;
  opts.v[2].score_target = vocab;
  result.v.assign(rows, -123.f);
  tokens.v = {42, 43, 44, 45};
  logits.send();
  result.send();
  opts.send();
  tokens.send();
  ok(score_rows_raw(logits.p, tokens.p, result.p, rows, vocab, opts.p, nullptr));
  result.receive();
  tokens.receive();
  if (tokens.v != std::vector<int>{42, vocab - 1, vocab, 45} ||
      !std::isnan(result.v[2]) || result.v[3] != -123.f)
    throw std::runtime_error("score target handling mismatch");
  for (int b : {0, 1}) {
    const float* row = logits.v.data() + opts.v[b].slot_index * vocab;
    double total = 0;
    for (int i = 0; i < vocab; ++i) total += std::exp(double(row[i]));
    const double score = row[tokens.v[b]] - std::log(total);
    if (!(std::abs(score - result.v[b]) < 1e-5))
      throw std::runtime_error("log probability mismatch");
  }
}

int main() {
  for (int n : {1031, 65536}) {
    check_scores(n);
    for (bool ties : {true, false}) {
      for (int k : {0, 1, 500, 1024, 1025})
        for (float p : {0.5f, 1.f}) check(n, ties, k, p, 1);
      check(n, ties, 0, 0.5f, 0);
    }
  }
}
