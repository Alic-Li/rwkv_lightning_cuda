#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/training.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using rwkv_bf16_training::DeviceBuffer;
using namespace rwkv_bf16_training;

void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> void upload(DeviceBuffer<T> &d, const std::vector<T> &h) {
  d.resize(h.size(), "test buffer");
  check(
      cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> download(const DeviceBuffer<T> &d) {
  std::vector<T> h(d.n);
  check(
      cudaMemcpy(h.data(), d.p, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
void near(double a, double b, double tolerance, const char *label) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tolerance)
    throw std::runtime_error(std::string(label) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}

// FP64 reference loss for one lane: sum(y * dy) + sum(final * dsT).
double wkv_reference(int T, const std::array<std::vector<double>, 6> &x,
                     const std::vector<float> &initial,
                     const std::vector<bf16> &upstream,
                     const std::vector<float> &terminal) {
  constexpr int N = 64;
  std::vector<double> state(initial.begin(), initial.end());
  double loss = 0;
  for (int t = 0; t < T; ++t)
    for (int v = 0; v < N; ++v) {
      double sa = 0, out = 0;
      for (int k = 0; k < N; ++k)
        sa += state[k * N + v] * x[4][t * N + k];
      for (int k = 0; k < N; ++k) {
        int i = t * N + k;
        state[k * N + v] =
            state[k * N + v] *
                std::exp(-std::exp(-0.5) / (1 + std::exp(-x[1][i]))) +
            sa * x[5][i] + x[2][i] * x[3][t * N + v];
        out += state[k * N + v] * x[0][i];
      }
      loss += out * to_float(upstream[t * N + v]);
    }
  for (int i = 0; i < N * N; ++i)
    loss += state[i] * terminal[i];
  return loss;
}

template <class T> bool same_bits(const std::vector<T> &a, const std::vector<T> &b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

#ifndef RWKV_USE_HIP
// Splitting packed rows must not move an input to a different rounding path.
// In particular, a fixed cuBLASLt algorithm can still vary within one tile.
void check_pinned_bf16_rows() {
  constexpr int K = 128, N = 64, lane = 255, M = 8 * lane;
  DeviceBuffer<bf16> x, w, y;
  upload(x, std::vector<bf16>(M * K, to_bf16(1.f)));
  for (bool orig : {false, true}) {
    // Whether the small term survives cancellation depends on K order.
    std::vector<bf16> weights(K * N, to_bf16(0.f));
    for (int n = 0; n < N; ++n) {
      auto at = [&](int k) -> bf16 & {
        return weights[orig ? n * K + k : k * N + n];
      };
      at(0) = to_bf16(1.f);
      at(16) = to_bf16(-1.f);
      at(96) = to_bf16(0x1p-26f);
    }
    upload(w, weights);
    for (bool accum : {false, true}) {
      const auto linear =
          orig ? (accum ? rwkv7_v3a_linear_bf16_orig_accumulate_launch
                        : rwkv7_v3a_linear_bf16_orig_launch)
               : (accum ? rwkv7_v3a_linear_bf16_accumulate_launch
                        : rwkv7_v3a_linear_bf16_launch);
      auto run = [&](int rows) {
        upload(y, std::vector<bf16>(M * N, to_bf16(0x1p-26f)));
        for (int offset = 0; offset < M; offset += rows)
          linear(nullptr, rows, K, N, x.p + offset * K, w.p, y.p + offset * N);
        return download(y);
      };
      for (int pin : {64, 512, 2048}) {
        set_consistent_forward(true, true, pin);
        const auto packed = run(M);
        for (int r = 1; r < M; ++r)
          if (std::memcmp(packed.data(), packed.data() + r * N,
                          N * sizeof(bf16)))
            throw std::runtime_error(
                "pinned BF16 GEMM depends on row position");
        if (!same_bits(packed, run(lane)))
          throw std::runtime_error("pinned BF16 GEMM depends on packing");
      }
    }
  }
  set_consistent_forward(false);
}
#endif

void test_actor_decode() {
  // Import a nonzero slot in a padded batch. The other slots must not change.
  constexpr int L = 2, C = 320, B = 5;
  std::vector<bf16> x(2 * L * C);
  for (int i = 0; i < int(x.size()); ++i)
    x[i] = to_bf16(i % 2 ? 1.5f : -2.f);
  DeviceBuffer<bf16> src;
  DeviceBuffer<uint16_t> dst;
  DeviceBuffer<int> time;
  upload(src, x);
  upload(dst, std::vector<uint16_t>(x.size() * B, 0));
  upload(time, std::vector<int>(B, 0));
  import_decode_shift(nullptr, L, C, B, 2, src.p, dst.p, 1791, time.p);
  const auto shifted = download(dst);
  const auto elapsed = download(time);
  for (int i = 0; i < B; ++i) {
    near(elapsed[i], i == 2 ? 1791 : 0, 0, "elapsed");
    for (int l = 0; l < 2 * L; ++l)
      for (int j = 0; j < C; ++j)
        near(shifted[(l * B + i) * C + j],
             i == 2 ? (j % 2 ? 0x3e00 : 0xc000) : 0, 0, "shift");
  }

  // Verify the sampled IDs and logprob against a double precision CDF.
  constexpr int V = 65536;
  std::vector<float> logits(B * V);
  for (int i = 0; i < B * V; ++i)
    logits[i] = 3.f * std::sin(i * .0043);
  for (int i = 0; i < B; ++i)
    logits[i * V + 9973 * (i + 1)] = 10.05f;
  DeviceBuffer<float> values, draws, lp;
  DeviceBuffer<int> ids, bad;
  const std::vector<float> u{1.f / .6f, .22f, .35f, .48f, .61f, .74f};
  upload(draws, u);
  lp.resize(B, "test lp");
  ids.resize(B, "test ids");
  bad.resize(1, "test flag");
  auto run = [&] {
    upload(values, logits);
    sample_logits_f32(nullptr, B, V, values.p, draws.p, draws.p + 1,
                      ids.p, lp.p, bad.p);
    return download(bad)[0];
  };
  near(run(), 0, 0, "finite logits");
  auto tokens = download(ids);
  auto probs = download(lp);
  for (int b = 0; b < B; ++b) {
    double sum = 0;
    std::vector<double> cdf;
    for (int j = 0; j < V; ++j) {
      sum += std::exp(double(logits[b * V + j]) * u[0]);
      cdf.push_back(sum);
    }
    int token = std::lower_bound(cdf.begin(), cdf.end(), sum * u[b + 1]) - cdf.begin();
    near(tokens[b], token, 0, "actor token");
    near(probs[b], double(logits[b * V + token]) * u[0] - std::log(sum),
         1.e-5, "actor logprob");
  }
  logits.back() = std::numeric_limits<float>::quiet_NaN();
  near(run(), 1, 0, "nonfinite logits");
}

int main() {
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
      return 77;
    test_actor_decode();
    constexpr int N = 64, T = 5, E = T * N, S = N * N;
    std::array<std::vector<double>, 6> x;
    std::array<DeviceBuffer<bf16>, 6> gpu, grad;
    for (int p = 0; p < 6; ++p) {
      x[p].resize(E);
      std::vector<bf16> h(E);
      for (int i = 0; i < E; ++i) {
        h[i] = to_bf16(0.08f * std::sin(i * 0.17f + p));
        x[p][i] = to_float(h[i]);
      }
      upload(gpu[p], h);
      grad[p].resize(E, "sequence gradient");
    }
    std::vector<float> initial(S), terminal(S);
    std::vector<bf16> upstream(E);
    for (int i = 0; i < S; ++i) {
      initial[i] = 0.03f * std::sin(i * 0.11f);
      terminal[i] = 0.01f * std::cos(i * 0.07f);
    }
    for (int i = 0; i < E; ++i)
      upstream[i] = to_bf16(0.1f * std::cos(i * 0.13f));
    DeviceBuffer<float> s0, st, ds0, dst, tape;
    DeviceBuffer<bf16> y, dy;
    upload(s0, initial);
    upload(dst, terminal);
    upload(dy, upstream);
    st.resize(S, "final state");
    ds0.resize(S, "initial gradient");
    tape.resize(wkv_tape_elements({1, T, 1, N}), "tape");
    y.resize(E, "output");
    auto objective = [&]() {
      std::vector<double> state(initial.begin(), initial.end());
      double loss = 0;
      for (int t = 0; t < T; ++t)
        for (int v = 0; v < N; ++v) {
          double sa = 0, out = 0;
          for (int k = 0; k < N; ++k)
            sa += state[k * N + v] * x[4][t * N + k];
          for (int k = 0; k < N; ++k) {
            int i = t * N + k;
            state[k * N + v] =
                state[k * N + v] *
                    std::exp(-std::exp(-0.5) / (1 + std::exp(-x[1][i]))) +
                sa * x[5][i] + x[2][i] * x[3][t * N + v];
            out += state[k * N + v] * x[0][i];
          }
          loss += out * to_float(upstream[t * N + v]);
        }
      for (int i = 0; i < S; ++i)
        loss += state[i] * terminal[i];
      return loss;
    };
    wkv_forward(nullptr, IoType::BF16, {1, T, 1, N}, s0.p, gpu[0].p, gpu[1].p,
                gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, st.p,
                {tape.p, tape.n});
    wkv_backward_input(nullptr, IoType::BF16, {1, T, 1, N}, gpu[0].p, gpu[1].p,
                       gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, dy.p, dst.p,
                       {tape.p, tape.n}, ds0.p, grad[0].p, grad[1].p, grad[2].p,
                       grad[3].p, grad[4].p, grad[5].p);
    for (int p = 0; p < 6; ++p) {
      auto actual = download(grad[p]);
      for (int i : {0, 31, 32, 63, 95, 159, 287, 319}) {
        double old = x[p][i], eps = 1e-5;
        x[p][i] = old + eps;
        double plus = objective();
        x[p][i] = old - eps;
        double minus = objective();
        x[p][i] = old;
        const double expected = (plus - minus) / (2 * eps);
        near(to_float(actual[i]), expected, 2e-6 + std::abs(expected) * 4e-3,
             "WKV input finite difference");
      }
    }
    const auto whole_ds = download(ds0);
    for (int i : {0, 31, 32, 63, 1024, 2048, 4095}) {
      float old = initial[i];
      initial[i] = old + 1e-3f;
      double plus = objective();
      initial[i] = old - 1e-3f;
      double minus = objective();
      initial[i] = old;
      near(whole_ds[i], (plus - minus) / 0.002, 2e-6,
           "WKV state finite difference");
    }
    // Simulate sequential layers reusing a tape: discard its old contents,
    // forward without recording, then replay before consuming gradients.
    const auto saved_y = download(y);
    const auto saved_final = download(st);
    std::array<std::vector<bf16>, 6> saved_grad;
    for (int p = 0; p < 6; ++p)
      saved_grad[p] = download(grad[p]);
    upload(tape, std::vector<float>(tape.n, 123.0f));
    wkv_forward(nullptr, IoType::BF16, {1, T, 1, N}, s0.p, gpu[0].p, gpu[1].p,
                gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, st.p, {});
    auto no_tape_y = download(y);
    auto no_tape_final = download(st);
    for (int i = 0; i < E; ++i)
      near(to_float(no_tape_y[i]), to_float(saved_y[i]), 0,
           "no-tape forward output");
    for (int i = 0; i < S; ++i)
      near(no_tape_final[i], saved_final[i], 0, "no-tape final state");
    for (float v : download(tape))
      near(v, 123, 0, "no-tape recording disabled");
    wkv_forward(nullptr, IoType::BF16, {1, T, 1, N}, s0.p, gpu[0].p, gpu[1].p,
                gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, st.p,
                {tape.p, tape.n});
    wkv_backward_input(nullptr, IoType::BF16, {1, T, 1, N}, gpu[0].p, gpu[1].p,
                       gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, dy.p, dst.p,
                       {tape.p, tape.n}, ds0.p, grad[0].p, grad[1].p, grad[2].p,
                       grad[3].p, grad[4].p, grad[5].p);
    auto replay_ds = download(ds0);
    for (int i = 0; i < S; ++i)
      near(replay_ds[i], whole_ds[i], 0, "replay state gradient");
    for (int p = 0; p < 6; ++p) {
      auto actual = download(grad[p]);
      for (int i = 0; i < E; ++i)
        near(to_float(actual[i]), to_float(saved_grad[p][i]), 0,
             "replay input gradient");
    }
    // A nonzero terminal state adjoint must flow from chunk 1 into chunk 0.
    DeviceBuffer<float> boundary, short_tape, short_ds;
    boundary.resize(S, "boundary");
    short_tape.resize(wkv_tape_elements({1, 3, 1, N}), "short tape");
    short_ds.resize(S, "short ds");
    wkv_forward(nullptr, IoType::BF16, {1, 2, 1, N}, s0.p, gpu[0].p, gpu[1].p,
                gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, boundary.p,
                {short_tape.p, short_tape.n});
    wkv_forward(nullptr, IoType::BF16, {1, 3, 1, N}, boundary.p, gpu[0].p + 128,
                gpu[1].p + 128, gpu[2].p + 128, gpu[3].p + 128, gpu[4].p + 128,
                gpu[5].p + 128, y.p + 128, st.p, {short_tape.p, short_tape.n});
    wkv_backward_input(nullptr, IoType::BF16, {1, 3, 1, N}, gpu[0].p + 128,
                       gpu[1].p + 128, gpu[2].p + 128, gpu[3].p + 128,
                       gpu[4].p + 128, gpu[5].p + 128, dy.p + 128, dst.p,
                       {short_tape.p, short_tape.n}, short_ds.p,
                       grad[0].p + 128, grad[1].p + 128, grad[2].p + 128,
                       grad[3].p + 128, grad[4].p + 128, grad[5].p + 128);
    wkv_forward(nullptr, IoType::BF16, {1, 2, 1, N}, s0.p, gpu[0].p, gpu[1].p,
                gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, boundary.p,
                {short_tape.p, short_tape.n});
    wkv_backward_input(nullptr, IoType::BF16, {1, 2, 1, N}, gpu[0].p, gpu[1].p,
                       gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, dy.p, short_ds.p,
                       {short_tape.p, short_tape.n}, ds0.p, grad[0].p,
                       grad[1].p, grad[2].p, grad[3].p, grad[4].p, grad[5].p);
    auto chunk_ds = download(ds0);
    for (int i = 0; i < S; ++i)
      near(chunk_ds[i], whole_ds[i], 1e-7, "chunk state adjoint");
    // Rows past one checkpoint interval are replayed from a checkpoint.
    // 37 rows cross two interval boundaries and end mid-interval.
    {
      constexpr int LT = 37, LE = LT * N;
      std::array<std::vector<double>, 6> lx;
      std::array<DeviceBuffer<bf16>, 6> lgpu, lgrad;
      for (int p = 0; p < 6; ++p) {
        lx[p].resize(LE);
        std::vector<bf16> h(LE);
        for (int i = 0; i < LE; ++i) {
          h[i] = to_bf16(0.08f * std::sin(i * 0.23f + 2 * p + 1));
          lx[p][i] = to_float(h[i]);
        }
        upload(lgpu[p], h);
        lgrad[p].resize(LE, "long sequence gradient");
      }
      std::vector<bf16> lup(LE);
      for (int i = 0; i < LE; ++i)
        lup[i] = to_bf16(0.1f * std::cos(i * 0.19f));
      DeviceBuffer<bf16> ly, ldy;
      DeviceBuffer<float> lst, lds, ltape;
      upload(ldy, lup);
      ly.resize(LE, "long output");
      lst.resize(S, "long final");
      lds.resize(S, "long ds0");
      ltape.resize(wkv_tape_elements({1, LT, 1, N}), "long tape");
      auto run_dense = [&](int rows, int at, const float *init,
                           const float *ds_final, float *final_state,
                           float *ds_initial) {
        const WkvTapeView view{ltape.p, ltape.n};
        wkv_forward(nullptr, IoType::BF16, {1, rows, 1, N}, init,
                    lgpu[0].p + at, lgpu[1].p + at, lgpu[2].p + at,
                    lgpu[3].p + at, lgpu[4].p + at, lgpu[5].p + at,
                    ly.p + at, final_state, view);
        wkv_backward_input(nullptr, IoType::BF16, {1, rows, 1, N},
                           lgpu[0].p + at, lgpu[1].p + at, lgpu[2].p + at,
                           lgpu[3].p + at, lgpu[4].p + at, lgpu[5].p + at,
                           ldy.p + at, ds_final, view, ds_initial,
                           lgrad[0].p + at, lgrad[1].p + at, lgrad[2].p + at,
                           lgrad[3].p + at, lgrad[4].p + at, lgrad[5].p + at);
      };
      run_dense(LT, 0, s0.p, dst.p, lst.p, lds.p);
      std::array<std::vector<bf16>, 6> dense_grad;
      for (int p = 0; p < 6; ++p) {
        dense_grad[p] = download(lgrad[p]);
        for (int t : {0, 14, 15, 16, 17, 31, 32, 36})
          for (int c : {3, 40}) {
            const int i = t * N + c;
            double old = lx[p][i], eps = 1e-5;
            lx[p][i] = old + eps;
            double plus = wkv_reference(LT, lx, initial, lup, terminal);
            lx[p][i] = old - eps;
            double minus = wkv_reference(LT, lx, initial, lup, terminal);
            lx[p][i] = old;
            const double expected = (plus - minus) / (2 * eps);
            near(to_float(dense_grad[p][i]), expected,
                 2e-6 + std::abs(expected) * 4e-3,
                 "multi-interval WKV finite difference");
          }
      }
      const auto dense_ds = download(lds);
      const auto dense_y = download(ly);
      for (int i : {0, 63, 1024, 4095}) {
        std::vector<float> init(initial);
        init[i] += 1e-3f;
        double plus = wkv_reference(LT, lx, init, lup, terminal);
        init[i] -= 2e-3f;
        double minus = wkv_reference(LT, lx, init, lup, terminal);
        near(dense_ds[i], (plus - minus) / 0.002, 2e-6,
             "multi-interval WKV state finite difference");
      }

      // Resets within a four-token replay block and exactly at a checkpoint.
      // Compare against independent documents, including a one-token tail.
      {
        const std::vector<int> starts{0, 3, 4, 10, 36};
        std::vector<std::uint8_t> mask(LT, 0);
        std::vector<float> expected_ds = terminal;
        std::vector<float> last_state;
        for (int j = int(starts.size()) - 1; j >= 0; --j) {
          const int start = starts[j];
          const int end = j + 1 == int(starts.size()) ? LT : starts[j + 1];
          mask[start] = 1;
          run_dense(end - start, start * N, s0.p, end == LT ? dst.p : nullptr,
                    lst.p, lds.p);
          if (end == LT)
            last_state = download(lst);
          const auto ds = download(lds);
          for (int i = 0; i < S; ++i)
            expected_ds[i] += ds[i];
        }
        const auto expected_y = download(ly);
        std::array<std::vector<bf16>, 6> expected_grad;
        for (int p = 0; p < 6; ++p)
          expected_grad[p] = download(lgrad[p]);
        DeviceBuffer<std::uint8_t> starts_gpu;
        DeviceBuffer<float> accum;
        upload(starts_gpu, mask);
        upload(accum, terminal);
        const WkvShape docs{1, LT, 1, N, nullptr, starts_gpu.p, s0.p};
        const WkvTapeView view{ltape.p, ltape.n};
        wkv_forward(nullptr, IoType::BF16, docs, dst.p, lgpu[0].p, lgpu[1].p,
                    lgpu[2].p, lgpu[3].p, lgpu[4].p, lgpu[5].p, ly.p, lst.p, view);
        if (!same_bits(download(ly), expected_y) || !same_bits(download(lst), last_state))
          throw std::runtime_error("WKV document reset changed output or state");
        for (bool collect : {false, true}) {
          wkv_backward_input(nullptr, IoType::BF16, docs, lgpu[0].p, lgpu[1].p,
                             lgpu[2].p, lgpu[3].p, lgpu[4].p, lgpu[5].p, ldy.p,
                             dst.p, view, lds.p, lgrad[0].p, lgrad[1].p, lgrad[2].p,
                             lgrad[3].p, lgrad[4].p, lgrad[5].p, collect ? accum.p : nullptr);
          for (int p = 0; p < 6; ++p)
            if (!same_bits(download(lgrad[p]), expected_grad[p]))
              throw std::runtime_error("WKV document gradient mismatch " + std::to_string(p));
          for (float v : download(lds))
            near(v, 0, 0, "WKV gradient crossed document boundary");
        }
        if (!same_bits(download(accum), expected_ds))
          throw std::runtime_error("WKV document gradient accumulation mismatch");
      }

      // Packed lanes [0,5), [5,5) and [5,37) keep per-lane checkpoints:
      // each lane matches its own dense run bit for bit, and repeating the
      // packed pass is deterministic.
      const std::vector<int> lane_offsets{0, 5, 5, LT};
      DeviceBuffer<int> offsets;
      upload(offsets, lane_offsets);
      std::vector<float> lanes3(3 * S), dlanes3(3 * S);
      for (int l = 0; l < 3; ++l)
        for (int i = 0; i < S; ++i) {
          lanes3[l * S + i] = initial[i] * (1 + 0.25f * l);
          dlanes3[l * S + i] = terminal[i] * (1 - 0.25f * l);
        }
      DeviceBuffer<float> ps0, pdst, pst, pds, ptape;
      upload(ps0, lanes3);
      upload(pdst, dlanes3);
      pst.resize(3 * S, "packed final");
      pds.resize(3 * S, "packed ds0");
      const WkvShape packed{3, LT, 1, N, offsets.p};
      ptape.resize(wkv_tape_elements(packed), "packed tape");
      std::vector<std::vector<bf16>> first_run;
      std::vector<float> first_ds, first_final;
      for (int repeat = 0; repeat < 4; ++repeat) {
        upload(ptape, std::vector<float>(ptape.n, repeat ? NAN : 0.0f));
        const WkvTapeView view{ptape.p, ptape.n};
        wkv_forward(nullptr, IoType::BF16, packed, ps0.p, lgpu[0].p, lgpu[1].p,
                    lgpu[2].p, lgpu[3].p, lgpu[4].p, lgpu[5].p, ly.p, pst.p,
                    view);
        wkv_backward_input(nullptr, IoType::BF16, packed, lgpu[0].p, lgpu[1].p,
                           lgpu[2].p, lgpu[3].p, lgpu[4].p, lgpu[5].p, ldy.p,
                           pdst.p, view, pds.p, lgrad[0].p, lgrad[1].p,
                           lgrad[2].p, lgrad[3].p, lgrad[4].p, lgrad[5].p);
        std::vector<std::vector<bf16>> run;
        for (int p = 0; p < 6; ++p)
          run.push_back(download(lgrad[p]));
        run.push_back(download(ly));
        if (!repeat) {
          first_run = run;
          first_ds = download(pds);
          first_final = download(pst);
        } else {
          bool same = same_bits(download(pds), first_ds) &&
                      same_bits(download(pst), first_final);
          for (int p = 0; p < 7; ++p)
            same = same && same_bits(run[p], first_run[p]);
          if (!same)
            throw std::runtime_error("packed WKV backward is not deterministic");
        }
      }
      // Empty lane: state and adjoint pass through unchanged.
      for (int i = 0; i < S; ++i) {
        near(first_final[S + i], lanes3[S + i], 0, "empty lane final state");
        near(first_ds[S + i], dlanes3[S + i], 0, "empty lane state gradient");
      }
      for (int lane : {0, 2}) {
        const int at = lane_offsets[lane], rows = lane_offsets[lane + 1] - at;
        run_dense(rows, at * N, ps0.p + lane * S, pdst.p + lane * S, lst.p,
                  lds.p);
        if (!same_bits(std::vector<float>(first_final.begin() + lane * S,
                                          first_final.begin() + (lane + 1) * S),
                       download(lst)) ||
            !same_bits(std::vector<float>(first_ds.begin() + lane * S,
                                          first_ds.begin() + (lane + 1) * S),
                       download(lds)))
          throw std::runtime_error("packed lane state differs from dense run");
        const auto lane_y = download(ly);
        for (int p = 0; p < 7; ++p) {
          const auto dense = p < 6 ? download(lgrad[p]) : lane_y;
          if (std::memcmp(dense.data() + at * N, first_run[p].data() + at * N,
                          rows * N * sizeof(bf16)))
            throw std::runtime_error("packed lane gradient differs from dense");
        }
      }
      // The packed first lane starts from the dense initial state times 1.
      if (!same_bits(std::vector<bf16>(first_run[6].begin(),
                                       first_run[6].begin() + 5 * N),
                     std::vector<bf16>(dense_y.begin(),
                                       dense_y.begin() + 5 * N)))
        throw std::runtime_error("packed lane output differs from dense");
    }
    // Each 64-lane slice reduces a contiguous group of 16 values in the WKV
    // backward kernel. With sa=1, db[0] sums the first row of ds_final.
    // Grouping value 32 with 0 instead of 8 loses the unit term in FP32.
    {
      std::vector<float> state(S, 0), adjoint(S, 0);
      std::fill_n(state.begin(), N, 1.0f);
      adjoint[0] = 1e8f;
      adjoint[8] = -1e8f;
      adjoint[32] = 1.0f;
      upload(s0, state);
      upload(dst, adjoint);
      std::vector<bf16> token(N, to_bf16(0));
      for (auto &input : gpu)
        upload(input, token);
      upload(dy, token);
      token[0] = to_bf16(1);
      upload(gpu[4], token);
      const WkvShape one{1, 1, 1, N};
      const WkvTapeView view{tape.p, tape.n};
      wkv_forward(nullptr, IoType::BF16, one, s0.p, gpu[0].p, gpu[1].p,
                  gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, y.p, st.p, view);
      wkv_backward_input(nullptr, IoType::BF16, one, gpu[0].p, gpu[1].p,
                         gpu[2].p, gpu[3].p, gpu[4].p, gpu[5].p, dy.p, dst.p,
                         view, ds0.p, grad[0].p, grad[1].p, grad[2].p,
                         grad[3].p, grad[4].p, grad[5].p);
      near(to_float(download(grad[5])[0]), 1, 0, "WKV reduction order");
    }
    // Determinism at a training-sized shape: 32 heads over four packed lanes
    // keeps both warps of many blocks racing, so a missing barrier shows up.
    {
      constexpr int H = 32;
      const std::vector<int> lane_offsets{0, 256, 257, 274, 474};
      const int rows = lane_offsets.back();
      const size_t DE = size_t(rows) * H * N, DS = size_t(4) * H * S;
      std::mt19937 rng(7);
      std::normal_distribution<float> normal(0, 1);
      std::uniform_real_distribution<float> uniform(0, 1);
      std::array<std::vector<bf16>, 7> host_in;
      for (auto &h : host_in)
        h.resize(DE);
      for (size_t i = 0; i < DE; i += N) {
        float kk[N], norm = 0;
        for (float &x : kk) {
          x = normal(rng);
          norm += x * x;
        }
        norm = std::sqrt(norm);
        for (int j = 0; j < N; ++j) {
          // r w k v a b dy, with a = -kk and b = kk * alpha as in the model.
          host_in[0][i + j] = to_bf16(0.5f * normal(rng));
          host_in[1][i + j] = to_bf16(normal(rng) - 0.5f);
          host_in[2][i + j] = to_bf16(0.5f * normal(rng));
          host_in[3][i + j] = to_bf16(normal(rng));
          host_in[4][i + j] = to_bf16(-kk[j] / norm);
          host_in[5][i + j] = to_bf16(kk[j] / norm * uniform(rng));
          host_in[6][i + j] = to_bf16(0.1f * normal(rng));
        }
      }
      std::vector<float> hs0(DS), hdst(DS);
      for (float &x : hs0)
        x = 0.1f * normal(rng);
      for (float &x : hdst)
        x = 0.01f * normal(rng);
      std::array<DeviceBuffer<bf16>, 7> in;
      std::array<DeviceBuffer<bf16>, 6> out;
      for (int p = 0; p < 7; ++p)
        upload(in[p], host_in[p]);
      for (auto &g : out)
        g.resize(DE, "determinism gradient");
      DeviceBuffer<int> offsets;
      DeviceBuffer<float> ps0, pdst, pst, pds, ptape;
      DeviceBuffer<bf16> py;
      upload(offsets, lane_offsets);
      upload(ps0, hs0);
      upload(pdst, hdst);
      pst.resize(DS, "determinism final");
      pds.resize(DS, "determinism ds0");
      py.resize(DE, "determinism y");
      const WkvShape shape{4, rows, H, N, offsets.p};
      ptape.resize(wkv_tape_elements(shape), "determinism tape");
      std::vector<std::vector<bf16>> reference;
      std::vector<float> reference_ds;
      for (int repeat = 0; repeat < 4; ++repeat) {
        upload(ptape, std::vector<float>(ptape.n, repeat ? NAN : 0.0f));
        const WkvTapeView view{ptape.p, ptape.n};
        wkv_forward(nullptr, IoType::BF16, shape, ps0.p, in[0].p, in[1].p,
                    in[2].p, in[3].p, in[4].p, in[5].p, py.p, pst.p, view);
        wkv_backward_input(nullptr, IoType::BF16, shape, in[0].p, in[1].p,
                           in[2].p, in[3].p, in[4].p, in[5].p, in[6].p,
                           pdst.p, view, pds.p, out[0].p, out[1].p, out[2].p,
                           out[3].p, out[4].p, out[5].p);
        std::vector<std::vector<bf16>> run;
        for (auto &g : out)
          run.push_back(download(g));
        if (!repeat) {
          reference = run;
          reference_ds = download(pds);
          continue;
        }
        bool same = same_bits(download(pds), reference_ds);
        for (int p = 0; p < 6; ++p)
          same = same && same_bits(run[p], reference[p]);
        if (!same)
          throw std::runtime_error("WKV backward is not deterministic");
      }
    }
    // Exercise shared reduction reuse across eight warps with nonzero mean.
    for (int width : {64, 4096}) {
      std::vector<bf16> hx(width), hw(width), hg(width);
      double mean = 0, variance = 0, sumg = 0, sumgx = 0;
      for (int i = 0; i < width; ++i) {
        hx[i] = to_bf16(4.0f + 0.1f * std::sin(i * 0.3f));
        hw[i] = to_bf16(0.8f + 0.1f * std::cos(i * 0.2f));
        hg[i] = to_bf16(0.03f * std::sin(i * 0.1f));
        mean += to_float(hx[i]);
      }
      mean /= width;
      for (auto value : hx)
        variance += std::pow(to_float(value) - mean, 2);
      double inv = 1 / std::sqrt(variance / width + 1e-5);
      for (int i = 0; i < width; ++i) {
        double g = to_float(hw[i]) * to_float(hg[i]);
        sumg += g;
        sumgx += g * (to_float(hx[i]) - mean) * inv;
      }
      DeviceBuffer<bf16> nx, nw, ng, nd;
      upload(nx, hx);
      upload(nw, hw);
      upload(ng, hg);
      nd.resize(width, "norm dx");
      for (int repeat = 0; repeat < 8; ++repeat) {
        layer_norm_backward_input_bf16(nullptr, 1, width, nx.p, nw.p, ng.p,
                                       nd.p, 1e-5f);
        auto actual = download(nd);
        for (int i = 0; i < width; ++i) {
          double g = to_float(hw[i]) * to_float(hg[i]);
          double expected =
              inv * (g - sumg / width -
                     (to_float(hx[i]) - mean) * inv * sumgx / width);
          near(to_float(actual[i]), expected,
               5e-5 + std::abs(expected) * 4.5e-3, "LN backward");
        }
      }
    }
    // BF16 preserves a real-vocabulary derivative at a long-batch scale
    // without loss scaling or a cast through FP16.
    DeviceBuffer<bf16> logits, dlogits;
    DeviceBuffer<int> labels;
    DeviceBuffer<float> loss;
    upload(logits, std::vector<bf16>(65536, to_bf16(0)));
    upload(labels, std::vector<int>{7});
    dlogits.resize(65536, "dlogits");
    loss.resize(1, "loss");
    cross_entropy_forward_backward_bf16(nullptr, 1, 65536, logits.p, labels.p,
                                        -1, loss.p, dlogits.p, 1.0f / 262144);
    auto g = download(dlogits);
    const double expected = 1.0 / 65536 / 262144;
    near(to_float(g[0]), expected, expected * .004, "BF16 non-target gradient");
    near(download(loss)[0], std::log(65536.0) / 262144, 1e-10,
         "BF16 mean loss");
    // Ignored rows are masked out of both loss and gradient; the per-row
    // weight is still gradient_scale / rows.
    DeviceBuffer<bf16> masked_logits, masked_dlogits;
    DeviceBuffer<int> masked_labels;
    upload(masked_logits, std::vector<bf16>(2 * 64, to_bf16(0)));
    upload(masked_labels, std::vector<int>{3, -1});
    masked_dlogits.resize(2 * 64, "masked dlogits");
    cross_entropy_forward_backward_bf16(nullptr, 2, 64, masked_logits.p,
                                        masked_labels.p, -1, loss.p,
                                        masked_dlogits.p, 2.0f);
    auto masked = download(masked_dlogits);
    near(to_float(masked[3]), 1.0 / 64 - 1, 4e-3, "masked kept target");
    for (int i = 64; i < 128; ++i)
      near(to_float(masked[i]), 0.0, 0.0, "masked row gradient");
    near(download(loss)[0], std::log(64.0), 1e-5, "masked mean loss");
    // Signed advantages and temperature: compare the existing CE kernel to
    // an independent FP64 softmax, including a zero-weight masked row.
    std::vector<bf16> signed_logits(3*64);
    for(int i=0;i<3*64;++i) signed_logits[i]=to_bf16(.03f*(i%64)-.5f);
    upload(masked_logits,signed_logits);upload(masked_labels,std::vector<int>{3,7,11});
    masked_dlogits.resize(3*64,"signed dlogits");
    DeviceBuffer<float> row_weights;upload(row_weights,std::vector<float>{1.5f,-2.f,0.f});
    cross_entropy_forward_backward_bf16(nullptr,3,64,masked_logits.p,masked_labels.p,
        -1,loss.p,masked_dlogits.p,1.0f,row_weights.p,.7f);
    auto signed_grad=download(masked_dlogits);double expected_loss=0;
    for(int row=0;row<3;++row) {
      double sum=0;for(int i=0;i<64;++i) sum+=std::exp(to_float(signed_logits[row*64+i])/.7);
      const int target=std::array<int,3>{3,7,11}[row];
      double weight=std::array<double,3>{1.5,-2,0}[row]/3;
      expected_loss+=weight*(std::log(sum)-to_float(signed_logits[row*64+target])/.7);
      for(int i=0;i<64;++i) {
        double p=std::exp(to_float(signed_logits[row*64+i])/.7)/sum;
        double g=weight*(p-(i==target))/.7;
        near(to_float(signed_grad[row*64+i]),g,1e-6+std::abs(g)*.004,"signed temperature CE gradient");
      }
    }
    near(download(loss)[0],expected_loss,2e-6,"signed CE loss");

    // Soft-damped Unlikelihood (soft_unlikelihood=true): negative rows minimize
    // |w| * p_target with exact gradient w * p_target * (p - onehot) / T.
    {
      CrossEntropyOptions ul_opts;
      ul_opts.soft_unlikelihood = true;
      cross_entropy_forward_backward_bf16(
          nullptr, 3, 64, masked_logits.p, masked_labels.p, -1, loss.p,
          masked_dlogits.p, 1.0f, row_weights.p, 0.7f, false, ul_opts);
      auto ul_grad = download(masked_dlogits);
      double ul_expected_loss = 0.0;
      for (int row = 0; row < 3; ++row) {
        double sum = 0.0;
        for (int i = 0; i < 64; ++i)
          sum += std::exp(to_float(signed_logits[row * 64 + i]) / 0.7);
        const int target = std::array<int, 3>{3, 7, 11}[row];
        const double rw = std::array<double, 3>{1.5, -2.0, 0.0}[row];
        const double base_scale = 1.0 / 3.0;
        const double p_target =
            std::exp(to_float(signed_logits[row * 64 + target]) / 0.7) / sum;
        const double eff_scale =
            rw < 0.0 ? (base_scale * rw * p_target) : (base_scale * rw);
        if (rw > 0.0) {
          ul_expected_loss +=
              (std::log(sum) - to_float(signed_logits[row * 64 + target]) / 0.7) *
              eff_scale;
        } else if (rw < 0.0) {
          ul_expected_loss += (-rw) * p_target * base_scale;
        }
        for (int i = 0; i < 64; ++i) {
          const double p =
              std::exp(to_float(signed_logits[row * 64 + i]) / 0.7) / sum;
          const double expected_g = eff_scale * (p - (i == target)) / 0.7;
          near(to_float(ul_grad[row * 64 + i]), expected_g,
               1e-6 + std::abs(expected_g) * 4e-3,
               "soft unlikelihood CE gradient");
        }
      }
      near(download(loss)[0], ul_expected_loss, 2e-5,
           "soft unlikelihood CE loss");
    }

    // Online Reverse-KL (single-token m==1 and exact multi-token span m==3):
    // verifies zero-variance equilibrium on heterogeneous multi-token spans
    // plus exact positive/negative/clipped advantages in a mixed tile.
    {
      constexpr int V = 64;
      constexpr int R = 6;
      // Row 0: SFT (non-RKL)
      // Row 1: single-token RKL (positive unclipped adv)
      // Rows 2..4: 3-token RKL span at exact equilibrium (row 2 hard, rows 3..4
      //            easy, teacher_logp == sum student_lp -> zero gradient!)
      // Row 5: single-token RKL (negative adv -> target_prob damped, clipped)
      std::vector<bf16> rkl_logits(R * V, to_bf16(0.0f));
      std::vector<int> rkl_targets = {5, 6, 7, 8, 9, 10};
      // Make row 2 hard (low target logit), rows 3 & 4 easy (high target logit),
      // and row 5 confident so teacher_lp << student_lp triggers negative adv.
      for (int i = 0; i < V; ++i) {
        rkl_logits[0 * V + i] = to_bf16(0.02f * i - 0.5f);
        rkl_logits[1 * V + i] = to_bf16(0.01f * i - 0.3f);
        rkl_logits[2 * V + i] = to_bf16(0.0f);
        rkl_logits[3 * V + i] = to_bf16(-3.0f);
        rkl_logits[4 * V + i] = to_bf16(-3.0f);
        rkl_logits[5 * V + i] = to_bf16(-2.0f);
      }
      rkl_logits[2 * V + 7] = to_bf16(-1.5f);
      rkl_logits[3 * V + 8] = to_bf16(4.0f);
      rkl_logits[4 * V + 9] = to_bf16(4.0f);
      rkl_logits[5 * V + 10] = to_bf16(3.0f);

      auto row_student_lp = [&](int row) {
        double m = -1e30;
        for (int i = 0; i < V; ++i)
          m = std::max(m, double(to_float(rkl_logits[row * V + i])));
        double s = 0.0;
        for (int i = 0; i < V; ++i)
          s += std::exp(double(to_float(rkl_logits[row * V + i])) - m);
        return double(to_float(rkl_logits[row * V + rkl_targets[row]])) - m -
               std::log(s);
      };
      const double s2 = row_student_lp(2);
      const double s3 = row_student_lp(3);
      const double s4 = row_student_lp(4);
      const float eq_span_teacher = static_cast<float>(s2 + s3 + s4);

      const float nan_f = std::numeric_limits<float>::quiet_NaN();
      std::vector<float> h_weights = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
      std::vector<float> h_teacher = {
          nan_f, -1.0f, eq_span_teacher, eq_span_teacher, eq_span_teacher,
          -5.0f};
      std::vector<int> h_span_start = {0, 1, 2, 2, 2, 5};
      std::vector<int> h_span_len = {0, 1, 3, 3, 3, 1};

      DeviceBuffer<bf16> d_rkl_logits, d_rkl_grad;
      DeviceBuffer<int> d_rkl_targets, d_span_start, d_span_len;
      DeviceBuffer<float> d_rkl_weights, d_teacher, d_scratch;
      upload(d_rkl_logits, rkl_logits);
      upload(d_rkl_targets, rkl_targets);
      upload(d_rkl_weights, h_weights);
      upload(d_teacher, h_teacher);
      upload(d_span_start, h_span_start);
      upload(d_span_len, h_span_len);
      d_rkl_grad.resize(R * V, "rkl dlogits");
      d_scratch.resize(R, "rkl student lp scratch");

      CrossEntropyOptions rkl_opts;
      rkl_opts.soft_unlikelihood = true;
      rkl_opts.teacher_logprobs = d_teacher.p;
      rkl_opts.span_start = d_span_start.p;
      rkl_opts.span_len = d_span_len.p;
      rkl_opts.rkl_clip = 1.5f;
      rkl_opts.student_logprobs_scratch = d_scratch.p;
      rkl_opts.has_multi_token_rkl_spans = true;

      cross_entropy_forward_backward_bf16(
          nullptr, R, V, d_rkl_logits.p, d_rkl_targets.p, -1, loss.p,
          d_rkl_grad.p, float(R), d_rkl_weights.p, 1.0f, false, rkl_opts);
      const auto rkl_grad = download(d_rkl_grad);
      // Equilibrium 3-token span (rows 2..4) must have ~0 gradient on ALL rows!
      for (int row : {2, 3, 4}) {
        for (int i = 0; i < V; ++i)
          near(to_float(rkl_grad[row * V + i]), 0.0, 1e-4,
               "multi-token RKL equilibrium zero gradient");
      }
      // Verify single-token positive (row 1) and negative clipped+damped (row 5).
      for (int row : {1, 5}) {
        const double slp = row_student_lp(row);
        const double diff = double(h_teacher[row]) - slp;
        const double adv = std::max(-1.5, std::min(1.5, diff));
        const double eff = adv < 0.0 ? adv * std::exp(slp) : adv;
        double m = -1e30, s = 0.0;
        for (int i = 0; i < V; ++i)
          m = std::max(m, double(to_float(rkl_logits[row * V + i])));
        for (int i = 0; i < V; ++i)
          s += std::exp(double(to_float(rkl_logits[row * V + i])) - m);
        for (int i = 0; i < V; ++i) {
          const double p =
              std::exp(double(to_float(rkl_logits[row * V + i])) - m) / s;
          const double exp_g = eff * (p - (i == rkl_targets[row]));
          near(to_float(rkl_grad[row * V + i]), exp_g,
               1e-5 + std::abs(exp_g) * 5e-3, "single-token RKL gradient");
        }
      }
    }

    // Regression test for Defect #7 (decoupled AdamW) and Defect #4 (grad_scale).
    {
      DeviceBuffer<float> param, grad, m1, m2;
      upload(param, std::vector<float>{2.0f, -4.0f});
      upload(grad, std::vector<float>{0.0f, 3.0f});
      upload(m1, std::vector<float>{0.0f, 0.0f});
      upload(m2, std::vector<float>{0.0f, 0.0f});
      AdamConfig cfg;
      cfg.learning_rate = 0.1f;
      cfg.weight_decay = 0.5f;
      cfg.grad_scale = 0.5f;
      adam_update_state_f32(nullptr, param.p, grad.p, m1.p, m2.p, 2, 1, cfg,
                            true);
      const auto p_out = download(param);
      const auto m_out = download(m1);
      const auto v_out = download(m2);
      const auto g_out = download(grad);
      // Element 0 (grad=0): decoupled AdamW decays param without polluting m/v.
      near(m_out[0], 0.0, 0.0, "decoupled AdamW zero-grad m1");
      near(v_out[0], 0.0, 0.0, "decoupled AdamW zero-grad m2");
      near(p_out[0], 2.0 * (1.0 - 0.1 * 0.5), 1e-6,
           "decoupled AdamW zero-grad param decay");
      // Element 1 (grad=3, grad_scale=0.5 -> g_eff=1.5): exact decoupled AdamW.
      const double g_eff = 1.5;
      const double exp_m = (1.0 - cfg.beta1) * g_eff;
      const double exp_v = (1.0 - cfg.beta2) * g_eff * g_eff;
      const double m_hat = exp_m / (1.0 - cfg.beta1);
      const double v_hat = exp_v / (1.0 - cfg.beta2);
      const double exp_p = -4.0 * (1.0 - 0.1 * 0.5) -
                           0.1 * m_hat / (std::sqrt(v_hat) + cfg.epsilon);
      near(m_out[1], exp_m, 1e-6, "decoupled AdamW scaled m1");
      near(v_out[1], exp_v, 1e-6, "decoupled AdamW scaled m2");
      near(p_out[1], exp_p, 1e-5, "decoupled AdamW scaled param");
      near(g_out[0], 0.0, 0.0, "AdamW zero_gradient[0]");
      near(g_out[1], 0.0, 0.0, "AdamW zero_gradient[1]");
    }

    // Regression test for Defect #8: empty packed lane passes final_d_shift
    // straight through into d_shift instead of zeroing it.
    {
      constexpr int B = 3, C = 8, rows = 5;
      const std::vector<int> h_offsets = {0, 2, 2, 5}; // lane 1 is empty!
      const std::vector<std::uint8_t> h_doc = {0, 0, 1, 0, 0}; // lane 2 resets!
      std::vector<bf16> h_grad(rows * C), h_mix(C), h_final_ds(B * C);
      for (int i = 0; i < rows * C; ++i)
        h_grad[i] = to_bf16(0.25f * ((i % 7) - 3));
      for (int c = 0; c < C; ++c)
        h_mix[c] = to_bf16(0.5f);
      for (int i = 0; i < B * C; ++i)
        h_final_ds[i] = to_bf16(0.125f * (i + 1));
      DeviceBuffer<int> d_offsets;
      DeviceBuffer<std::uint8_t> d_doc;
      DeviceBuffer<bf16> d_grad, d_mix, d_dx, d_final_ds, d_ds;
      upload(d_offsets, h_offsets);
      upload(d_doc, h_doc);
      upload(d_grad, h_grad);
      upload(d_mix, h_mix);
      upload(d_final_ds, h_final_ds);
      d_dx.resize(rows * C, "shift test dx");
      d_ds.resize(B * C, "shift test d_shift");
      const bf16 *grads_arr[] = {d_grad.p};
      const bf16 *mixes_arr[] = {d_mix.p};
      time_mix_backward_input_bf16(nullptr, B, rows, C, 1, grads_arr, mixes_arr,
                                   d_dx.p, d_ds.p, d_offsets.p, d_doc.p,
                                   d_final_ds.p);
      const auto got_ds = download(d_ds);
      for (int c = 0; c < C; ++c) {
        // Lane 0 (non-empty, no doc_start): grad[0,c] * mix[c].
        near(to_float(got_ds[0 * C + c]),
             to_float(h_grad[0 * C + c]) * to_float(h_mix[c]), 1e-3,
             "non-empty lane shift grad");
        // Lane 1 (empty): exact passthrough of final_d_shift[1, c].
        near(to_float(got_ds[1 * C + c]), to_float(h_final_ds[1 * C + c]), 0.0,
             "empty packed lane shift grad passthrough");
        // Lane 2 (non-empty, doc_start[first_row]=1): zero.
        near(to_float(got_ds[2 * C + c]), 0.0, 0.0,
             "doc_start lane shift grad reset");
      }
    }

    // Regression test for fused PPO/GRPO ratio clipping, SkyRL TIS cap, and
    // Schulman k3 KL analytic gradient.
    for (int vocab : {16, 13}) {
      constexpr int rows = 5;
      std::vector<bf16> h_logits(rows * vocab);
      std::vector<int> h_targets = {2, 5, 1, 7, 3};
      for (int r = 0; r < rows; ++r)
        for (int v = 0; v < vocab; ++v)
          h_logits[r * vocab + v] = to_bf16(0.2f * ((r * 3 + v) % 7 - 3));
      DeviceBuffer<bf16> d_logits, d_grad;
      DeviceBuffer<int> d_targets;
      DeviceBuffer<float> d_lp, d_weights, d_beh, d_ref, d_loss, d_metrics;
      upload(d_logits, h_logits);
      upload(d_targets, h_targets);
      d_lp.resize(rows, "rl ce ref student lp");
      target_logprobs_bf16(nullptr, rows, vocab, d_logits.p, d_targets.p,
                           d_lp.p, 1.0f);
      const auto s_lp = download(d_lp);
      const float nan_f = std::numeric_limits<float>::quiet_NaN();
      std::vector<float> h_weights = {1.0f, -1.0f, 1.0f, 0.0f, 0.0f};
      std::vector<float> h_beh = {
          s_lp[0] - std::log(1.5f),
          s_lp[1] - std::log(0.5f),
          s_lp[2] - std::log(1.1f),
          nan_f, nan_f};
      std::vector<float> h_ref = {nan_f, nan_f, nan_f, s_lp[3] - 0.5f, s_lp[4]};
      upload(d_weights, h_weights);
      upload(d_beh, h_beh);
      upload(d_ref, h_ref);
      d_grad.resize(rows * vocab, "rl ce d_logits");
      d_loss.resize(1, "rl ce loss");
      d_metrics.resize(6, "rl ce metrics");
      d_metrics.zero("zero rl ce metrics");
      CrossEntropyOptions opts;
      opts.behavior_logprobs = d_beh.p;
      opts.ref_logprobs = d_ref.p;
      opts.ppo_clip_low = 0.2f;
      opts.ppo_clip_high = 0.28f;
      opts.tis_cap = 2.0f;
      opts.kl_beta = 0.5f;
      opts.kl_exp_cap = 10.0f;
      opts.rl_metrics_out = d_metrics.p;
      cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                          d_targets.p, -1, d_loss.p, d_grad.p,
                                          float(rows), d_weights.p, 1.0f, false,
                                          opts);
      const auto g = download(d_grad);
      const auto met = download(d_metrics);
      for (int r : {0, 1, 4}) {
        for (int v = 0; v < vocab; ++v)
          near(to_float(g[r * vocab + v]), 0.0, 1e-6,
               "clipped or zero-KL row must have zero d_logits");
      }
      const double p2 = std::exp(double(s_lp[2]));
      near(to_float(g[2 * vocab + h_targets[2]]), (p2 - 1.0) * 1.1, 2e-2,
           "unclipped PPO IS target gradient");
      const double p3 = std::exp(double(s_lp[3]));
      const double exp_kl_g = (p3 - 1.0) * 0.5 * (std::exp(-0.5) - 1.0);
      near(to_float(g[3 * vocab + h_targets[3]]), exp_kl_g, 2e-2,
           "Schulman k3 KL target gradient");
      if (to_float(g[3 * vocab + h_targets[3]]) <= 0.0f)
        throw std::runtime_error("Schulman k3 KL sign error when pi > ref");
      near(met[2], 3.0, 1e-4, "RL metrics is_tokens");
      near(met[4], 2.0, 1e-4, "RL metrics clipped_tokens");
      near(met[3], 2.0, 1e-4, "RL metrics kl_tokens");
      const double expected_k3 = std::exp(-0.5) - (-0.5) - 1.0;
      near(met[0], expected_k3, 2e-3, "RL metrics kl_k3_sum");

      // Regression: soft_unlikelihood=true must not preempt PPO/TIS/k3-KL on
      // negative-advantage RL rows, and ppo_clip_low=0 with ppo_clip_high>0
      // must mirror ppo_clip_high for the lower clip bound.
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      std::vector<float> rw2 = {-1.0f, -1.0f, -1.0f, -1.0f, 0.0f};
      // Row 0: ratio = exp(-0.35) ~= 0.705 < 0.8 (must be clipped -> 0 grad)
      // Row 1: ratio = exp(-0.10) ~= 0.905 in [0.8, 1.2] (unclipped PPO grad)
      // Row 2: no behavior_logp, ref_logp active -> RL + k3 KL path
      // Row 3: no behavior_logp, no ref_logp -> soft_unlikelihood fallback
      std::vector<float> beh2 = {s_lp[0] + 0.35f, s_lp[1] + 0.10f, qnan, qnan,
                                 qnan};
      std::vector<float> ref2 = {qnan, qnan, s_lp[2] - 0.5f, qnan, qnan};
      upload(d_weights, rw2);
      upload(d_beh, beh2);
      upload(d_ref, ref2);
      d_metrics.zero("zero rl ce metrics 2");
      CrossEntropyOptions opts2;
      opts2.soft_unlikelihood = true;
      opts2.behavior_logprobs = d_beh.p;
      opts2.ref_logprobs = d_ref.p;
      opts2.ppo_clip_low = 0.0f;
      opts2.ppo_clip_high = 0.2f;
      opts2.kl_beta = 0.5f;
      opts2.kl_exp_cap = 10.0f;
      opts2.rl_metrics_out = d_metrics.p;
      cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                          d_targets.p, -1, d_loss.p, d_grad.p,
                                          float(rows), d_weights.p, 1.0f, false,
                                          opts2);
      const auto g2 = download(d_grad);
      const auto met2 = download(d_metrics);
      for (int v = 0; v < vocab; ++v)
        near(to_float(g2[0 * vocab + v]), 0.0, 1e-6,
             "ppo_clip_high-only negative-adv clipped row must be zero");
      const double p1 = std::exp(double(s_lp[1]));
      near(to_float(g2[1 * vocab + h_targets[1]]),
           (p1 - 1.0) * (-1.0) * std::exp(-0.10), 2e-2,
           "ppo_clip_high-only negative-adv unclipped row must keep PPO grad");
      const double p2b = std::exp(double(s_lp[2]));
      near(to_float(g2[2 * vocab + h_targets[2]]),
           (p2b - 1.0) * (-1.0 + 0.5 * (std::exp(-0.5) - 1.0)), 2e-2,
           "negative-adv row with ref KL must not drop k3 KL under soft_ul");
      const double p3b = std::exp(double(s_lp[3]));
      near(to_float(g2[3 * vocab + h_targets[3]]),
           (p3b - 1.0) * (-1.0 * p3b), 2e-2,
           "negative-adv non-RL row keeps soft_unlikelihood fallback");
      near(met2[2], 2.0, 1e-4, "RL precedence is_tokens");
      near(met2[4], 1.0, 1e-4, "RL precedence clipped_tokens");
      near(met2[3], 1.0, 1e-4, "RL precedence kl_tokens");

      // Regression: Dual-Clip PPO upper ratio bound for negative advantages
      // (rw < 0, ratio > ppo_dual_clip) prevents exp(20)-scale updates when
      // tis_cap == 0. Setting ppo_dual_clip = 0 disables the safeguard.
      std::vector<float> rw_dual = {-1.0f, -1.0f, 0.0f, 0.0f, 0.0f};
      const float high_ratio_log = 1.5f; // exp(1.5) ~= 4.48 > 3.0
      std::vector<float> beh_dual = {
          s_lp[0] - high_ratio_log, s_lp[1] - 0.1f, qnan, qnan, qnan};
      std::vector<float> ref_dual = {qnan, qnan, qnan, qnan, qnan};
      upload(d_weights, rw_dual);
      upload(d_beh, beh_dual);
      upload(d_ref, ref_dual);
      d_metrics.zero("zero rl ce metrics dual");
      CrossEntropyOptions opts_dual;
      opts_dual.behavior_logprobs = d_beh.p;
      opts_dual.ppo_clip_low = 0.2f;
      opts_dual.ppo_clip_high = 0.2f;
      opts_dual.ppo_dual_clip = 3.0f;
      opts_dual.tis_cap = 0.0f;
      opts_dual.rl_metrics_out = d_metrics.p;
      cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                          d_targets.p, -1, d_loss.p, d_grad.p,
                                          float(rows), d_weights.p, 1.0f, false,
                                          opts_dual);
      const auto g_dual = download(d_grad);
      const auto met_dual = download(d_metrics);
      for (int v = 0; v < vocab; ++v)
        near(to_float(g_dual[0 * vocab + v]), 0.0, 1e-6,
             "dual-clip PPO negative-adv high-ratio row must be zero");
      const double p1d = std::exp(double(s_lp[1]));
      near(to_float(g_dual[1 * vocab + h_targets[1]]),
           (p1d - 1.0) * (-1.0) * std::exp(0.1), 2e-2,
           "dual-clip PPO in-range negative-adv row keeps gradient");
      near(met_dual[2], 2.0, 1e-4, "dual-clip PPO is_tokens");
      near(met_dual[4], 1.0, 1e-4, "dual-clip PPO clipped_tokens");

      opts_dual.ppo_dual_clip = 0.0f;
      d_metrics.zero("zero rl ce metrics dual off");
      cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                          d_targets.p, -1, d_loss.p, d_grad.p,
                                          float(rows), d_weights.p, 1.0f, false,
                                          opts_dual);
      const auto g_dual_off = download(d_grad);
      const double p0d = std::exp(double(s_lp[0]));
      near(to_float(g_dual_off[0 * vocab + h_targets[0]]),
           (p0d - 1.0) * (-1.0) * std::exp(high_ratio_log), 0.1,
           "dual-clip disabled preserves unclipped negative-adv gradient");

      // Regression: PPO + TIS consistency when rw < 0 and tis_cap < ratio < dual_clip.
      // Both reported pg_loss and gradient pg_scale must use eff_ratio = tis_cap.
      {
        std::vector<float> rw_tis = {-1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float mid_ratio_log = std::log(2.5f); // 2.0 (tis_cap) < 2.5 < 3.0 (dual_clip)
        std::vector<float> beh_tis = {s_lp[0] - mid_ratio_log, qnan, qnan, qnan,
                                      qnan};
        upload(d_weights, rw_tis);
        upload(d_beh, beh_tis);
        upload(d_ref, ref_dual);
        d_metrics.zero("zero rl ce metrics ppo tis");
        CrossEntropyOptions opts_tis;
        opts_tis.behavior_logprobs = d_beh.p;
        opts_tis.ppo_clip_low = 0.2f;
        opts_tis.ppo_clip_high = 0.2f;
        opts_tis.ppo_dual_clip = 3.0f;
        opts_tis.tis_cap = 2.0f;
        opts_tis.rl_metrics_out = d_metrics.p;
        cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                            d_targets.p, -1, d_loss.p, d_grad.p,
                                            float(rows), d_weights.p, 1.0f,
                                            false, opts_tis);
        const auto g_tis = download(d_grad);
        const auto l_tis = download(d_loss);
        const auto met_tis = download(d_metrics);
        const double p0t = std::exp(double(s_lp[0]));
        near(to_float(g_tis[0 * vocab + h_targets[0]]),
             (p0t - 1.0) * (-1.0) * 2.0, 2e-2,
             "PPO+TIS negative-adv grad uses eff_ratio=tis_cap");
        near(l_tis[0], 2.0, 2e-2,
             "PPO+TIS negative-adv loss must match eff_ratio=tis_cap (not raw ratio)");
        near(met_tis[5], 1.0, 1e-4, "PPO+TIS tis_capped_tokens");
        near(met_tis[4], 0.0, 1e-4, "PPO+TIS row within dual_clip not clipped");
      }

      // Regression: grouped FP64 gradient norm check (used for NoRA A/B split).
      std::vector<float> h_seg_grad = {3.0f, 4.0f, 5.0f, 12.0f, 8.0f, 15.0f};
      DeviceBuffer<float> d_seg_grad;
      upload(d_seg_grad, h_seg_grad);
      std::vector<GradNormSegment> h_segs = {
          {0, 2, 0}, {4, 2, 0}, {2, 2, 1}};
      DeviceBuffer<GradNormSegment> d_segs;
      upload(d_segs, h_segs);
      DeviceBuffer<double> d_norm_sq_groups;
      d_norm_sq_groups.resize(2, "grouped norm sq");
      DeviceBuffer<int> d_bad;
      d_bad.resize(1, "grouped norm bad");
      gradient_norm_and_check_grouped_f32(nullptr, d_seg_grad.p, d_segs.p,
                                          int(h_segs.size()),
                                          d_norm_sq_groups.p, 2, d_bad.p);
      const auto h_nsq = download(d_norm_sq_groups);
      const auto h_bad = download(d_bad);
      near(h_nsq[0], 3.0 * 3.0 + 4.0 * 4.0 + 8.0 * 8.0 + 15.0 * 15.0, 1e-6,
           "grouped grad norm group 0");
      near(h_nsq[1], 5.0 * 5.0 + 12.0 * 12.0, 1e-6,
           "grouped grad norm group 1");
      if (h_bad[0] != 0)
        throw std::runtime_error("grouped grad norm unexpectedly flagged bad");
      h_seg_grad[3] = std::numeric_limits<float>::quiet_NaN();
      upload(d_seg_grad, h_seg_grad);
      gradient_norm_and_check_grouped_f32(nullptr, d_seg_grad.p, d_segs.p,
                                          int(h_segs.size()),
                                          d_norm_sq_groups.p, 2, d_bad.p);
      if (download(d_bad)[0] == 0)
        throw std::runtime_error("grouped grad norm missed NaN");

      // Check both CE paths at rollout temperature with no reference pass.
      // Ratio 1.24 must survive Clip-Higher. TIS caps the negative 2.5 row.
      constexpr float temp = 0.6f;
      const float ratios[rows] = {1.24f, 1.30f, 0.79f, 0.81f, 2.5f};
      const double expected[rows] = {1.24, 0.0, 0.0, -0.81, -2.0};
      h_weights = {1.0f, 1.0f, -1.0f, -1.0f, -1.0f};
      double prob[rows];
      for (int r = 0; r < rows; ++r) {
        double denom = 0.0;
        for (int v = 0; v < vocab; ++v)
          denom += std::exp(double(to_float(h_logits[r * vocab + v])) / temp);
        prob[r] = std::exp(double(to_float(h_logits[r * vocab + h_targets[r]])) /
                           temp) / denom;
        h_beh[r] = float(std::log(prob[r] / ratios[r]));
      }
      upload(d_weights, h_weights);
      upload(d_beh, h_beh);
      opts.behavior_logprobs = d_beh.p;
      opts.ref_logprobs = nullptr;
      opts.kl_beta = 0.0f;
      d_metrics.zero("zero no-KL metrics");
      cross_entropy_forward_backward_bf16(nullptr, rows, vocab, d_logits.p,
                                          d_targets.p, -1, d_loss.p, d_grad.p,
                                          float(rows), d_weights.p, temp, false,
                                          opts);
      const auto grad = download(d_grad);
      const auto stats = download(d_metrics);
      for (int r = 0; r < rows; ++r)
        near(to_float(grad[r * vocab + h_targets[r]]),
             (prob[r] - 1.0) * expected[r] / temp, 2e-2,
             "temperature-scaled PPO and TIS gradient without KL");
      near(stats[1], 6.64, 1e-4, "raw IS ratio sum");
      near(stats[2], 5.0, 1e-4, "IS tokens without KL");
      near(stats[3], 0.0, 1e-4, "no reference tokens");
      near(stats[4], 2.0, 1e-4, "asymmetric clipped tokens");
      near(stats[5], 1.0, 1e-4, "TIS capped tokens");
    }

    // Regression test for BF16 sparse CMix FFN value down-projection parity
    // against dense relu(x)^2 + BF16 GEMM (including non-multiple-of-512 F).
    {
      constexpr int rows = 5, C = 512, F = 1408;
      std::mt19937 rng(20261209);
      std::uniform_real_distribution<float> dist(-2.0f, 0.35f); // ~85% zeros
      std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
      std::vector<bf16> h_pre(rows * F), h_w(F * C);
      for (auto &x : h_pre)
        x = to_bf16(dist(rng));
      for (auto &w : h_w)
        w = to_bf16(wdist(rng));
      DeviceBuffer<bf16> d_pre, d_act, d_w, d_dense, d_sparse;
      DeviceBuffer<float> d_scratch;
      upload(d_pre, h_pre);
      upload(d_w, h_w);
      d_act.resize(rows * F, "sparse test act");
      d_dense.resize(rows * C, "sparse test dense out");
      d_sparse.resize(rows * C, "sparse test sparse out");
      d_scratch.resize(rows * C, "sparse test f32 scratch");
      rwkv7_relu_square_launch(nullptr, d_pre.p, d_act.p, rows * F);
      rwkv7_v3a_linear_bf16_launch(nullptr, rows, F, C, d_act.p, d_w.p,
                                   d_dense.p);
      rwkv7_cmix_sparse_down_relu_bf16_launch(nullptr, rows, C, F, d_pre.p,
                                              d_w.p, d_sparse.p, d_scratch.p);
      const auto got_dense = download(d_dense);
      const auto got_sparse = download(d_sparse);
      double max_diff = 0.0;
      for (int i = 0; i < rows * C; ++i) {
        max_diff =
            std::max(max_diff, std::abs(double(to_float(got_dense[i])) -
                                        double(to_float(got_sparse[i]))));
      }
      if (max_diff > 2e-2)
        throw std::runtime_error("sparse BF16 CMix mismatch vs dense: max_diff=" +
                                 std::to_string(max_diff));
    }

#ifndef RWKV_USE_HIP
    check_pinned_bf16_rows();
#endif
    // Regression test for BF16 linear GEMMs with unaligned row counts (M > 64,
    // M % 8 != 0) across orig/transposed weights and overwrite/accumulate modes.
    {
      constexpr int K = 256, N = 2048;
      std::mt19937 rng(20261211);
      std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
      std::vector<bf16> h_w(K * N);
      for (auto &v : h_w)
        v = to_bf16(dist(rng));
      DeviceBuffer<bf16> d_w;
      upload(d_w, h_w);
      for (int M : {63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 133, 517}) {
        std::vector<bf16> h_x(size_t(M) * K), h_init(size_t(M) * N);
        for (auto &v : h_x)
          v = to_bf16(dist(rng));
        for (auto &v : h_init)
          v = to_bf16(dist(rng));
        DeviceBuffer<bf16> d_x, d_ref, d_got;
        upload(d_x, h_x);
        d_ref.resize(h_init.size(), "gemm split ref");
        d_got.resize(h_init.size(), "gemm split got");
        for (bool orig : {false, true}) {
          for (bool accum : {false, true}) {
            auto run_variant = [&](DeviceBuffer<bf16> &dst) {
              check(cudaMemcpy(dst.p, h_init.data(),
                               h_init.size() * sizeof(bf16),
                               cudaMemcpyHostToDevice));
              if (!orig && !accum)
                rwkv7_v3a_linear_bf16_launch(nullptr, M, K, N, d_x.p, d_w.p,
                                             dst.p);
              else if (!orig && accum)
                rwkv7_v3a_linear_bf16_accumulate_launch(nullptr, M, K, N, d_x.p,
                                                        d_w.p, dst.p);
              else if (orig && !accum)
                rwkv7_v3a_linear_bf16_orig_launch(nullptr, M, K, N, d_x.p,
                                                  d_w.p, dst.p);
              else
                rwkv7_v3a_linear_bf16_orig_accumulate_launch(
                    nullptr, M, K, N, d_x.p, d_w.p, dst.p);
            };
            set_consistent_forward(true, false);
            run_variant(d_ref);
            set_consistent_forward(false, false);
            run_variant(d_got);
            const auto ref = download(d_ref);
            const auto got = download(d_got);
            double err = 0.0, norm = 0.0, max_diff = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
              const double a = to_float(ref[i]), b = to_float(got[i]);
              const double d = std::abs(a - b);
              max_diff = std::max(max_diff, d);
              err += d * d;
              norm += a * a;
            }
            const double rel = std::sqrt(err / std::max(norm, 1e-30));
            if (!std::isfinite(rel) || rel > 5e-3 || max_diff > 2e-2)
              throw std::runtime_error(
                  "unaligned BF16 GEMM mismatch M=" + std::to_string(M) +
                  " orig=" + std::to_string(orig) +
                  " accum=" + std::to_string(accum) +
                  " rel=" + std::to_string(rel) +
                  " max_diff=" + std::to_string(max_diff));
          }
        }
      }
    }

    // Regression test for vectorized / single-warp BF16 forward & backward ops
    // across aligned, tail-length, unaligned-pointer, and packed+doc_start inputs.
    {
      std::mt19937 rng(20261220);
      std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
      auto rand_bf16 = [&](size_t n) {
        std::vector<bf16> v(n);
        for (auto &x : v)
          x = to_bf16(dist(rng));
        return v;
      };
      auto check_bf16_vec = [&](const std::vector<bf16> &got,
                                const std::vector<bf16> &ref, double tol,
                                const char *label) {
        if (got.size() != ref.size())
          throw std::runtime_error(std::string(label) + ": size mismatch");
        for (size_t i = 0; i < got.size(); ++i)
          near(to_float(got[i]), to_float(ref[i]), tol, label);
      };
      auto bf16_tol = [](double ref, double floor_tol = 2e-2) {
        return std::max(floor_tol, 2e-2 * std::abs(ref));
      };

      // Elementwise forward & backward + casts across aligned/tail/unaligned offsets.
      for (size_t n : {size_t(1), size_t(5), size_t(7), size_t(8), size_t(13),
                       size_t(256), size_t(261)}) {
        for (size_t off : {size_t(0), size_t(1)}) {
          const auto ha = rand_bf16(n + off);
          const auto hb = rand_bf16(n + off);
          DeviceBuffer<bf16> da, db, dz;
          upload(da, ha);
          upload(db, hb);
          dz.resize(n + off, "vec elem out");
          dz.zero("vec elem out");

          rwkv7_v3a_add_bf16_launch(nullptr, da.p + off, db.p + off, dz.p + off,
                                    static_cast<long long>(n));
          auto got = download(dz);
          for (size_t i = 0; i < n; ++i)
            near(to_float(got[off + i]),
                 to_float(to_bf16(to_float(ha[off + i]) + to_float(hb[off + i]))),
                 0.0, "vec add_bf16");

          rwkv7_act_tanh_launch(nullptr, da.p + off, dz.p + off,
                                static_cast<long long>(n));
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const double r = std::tanh(to_float(ha[off + i]));
            near(to_float(got[off + i]), r, bf16_tol(r), "vec tanh");
          }

          rwkv7_act_sigmoid_launch(nullptr, da.p + off, dz.p + off,
                                   static_cast<long long>(n));
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const double r = 1.0 / (1.0 + std::exp(-double(to_float(ha[off + i]))));
            near(to_float(got[off + i]), r, bf16_tol(r), "vec sigmoid");
          }

          rwkv7_relu_square_launch(nullptr, da.p + off, dz.p + off,
                                   static_cast<long long>(n));
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const float x = std::max(to_float(ha[off + i]), 0.0f);
            near(to_float(got[off + i]), to_float(to_bf16(x * x)), 0.0,
                 "vec relu_square");
          }

          relu_square_backward_input_bf16(nullptr, da.p + off, db.p + off,
                                          dz.p + off, n);
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const float x = to_float(ha[off + i]), dyv = to_float(hb[off + i]);
            near(to_float(got[off + i]),
                 to_float(to_bf16(x > 0.0f ? 2.0f * x * dyv : 0.0f)), 0.0,
                 "vec relu_square_bwd");
          }

          sigmoid_backward_input_bf16(nullptr, da.p + off, db.p + off,
                                      dz.p + off, n);
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const float x = to_float(ha[off + i]), dyv = to_float(hb[off + i]);
            const float r = x * (1.0f - x) * dyv;
            near(to_float(got[off + i]), to_float(to_bf16(r)), bf16_tol(r, 1e-3),
                 "vec sigmoid_bwd");
          }

          tanh_backward_input_bf16(nullptr, da.p + off, db.p + off, dz.p + off,
                                   n);
          got = download(dz);
          for (size_t i = 0; i < n; ++i) {
            const float x = to_float(ha[off + i]), dyv = to_float(hb[off + i]);
            const float r = (1.0f - x * x) * dyv;
            near(to_float(got[off + i]), to_float(to_bf16(r)), bf16_tol(r, 1e-3),
                 "vec tanh_bwd");
          }

          upload(dz, ha);
          add_inplace_bf16(nullptr, dz.p + off, db.p + off, n);
          got = download(dz);
          for (size_t i = 0; i < n; ++i)
            near(to_float(got[off + i]),
                 to_float(to_bf16(to_float(ha[off + i]) + to_float(hb[off + i]))),
                 0.0, "vec add_inplace");

          std::vector<float> hf(n + off);
          for (auto &x : hf)
            x = dist(rng);
          DeviceBuffer<float> df, df_out;
          upload(df, hf);
          df_out.resize(n + off, "cast f32 out");
          df_out.zero("cast f32 out");
          cast_f32_to_bf16(nullptr, df.p + off, dz.p + off, n);
          cast_bf16_to_f32(nullptr, dz.p + off, df_out.p + off, n);
          const auto got_b = download(dz);
          const auto got_f = download(df_out);
          for (size_t i = 0; i < n; ++i) {
            const bf16 ref_b = to_bf16(hf[off + i]);
            near(to_float(got_b[off + i]), to_float(ref_b), 0.0,
                 "vec cast_f32_to_bf16");
            near(got_f[off + i], to_float(ref_b), 0.0, "vec cast_bf16_to_f32");
          }
        }
      }

      // add_vec (in-place and out-of-place), gather/scatter, mix/mix6 & time_mix_backward
      // across aligned C=128 and odd C=13 with packed lanes + empty lane + doc_start.
      for (int C : {13, 128}) {
        constexpr int B = 3, rows = 9;
        const std::vector<int> h_offs{0, 4, 4, rows};
        const std::vector<std::uint8_t> h_ds{1, 0, 1, 0, 1, 0, 0, 1, 0};
        const auto hx = rand_bf16(rows * C);
        const auto hsh = rand_bf16(B * C);
        const auto hv = rand_bf16(C);
        DeviceBuffer<int> d_offs;
        DeviceBuffer<std::uint8_t> d_ds;
        DeviceBuffer<bf16> d_x, d_v, d_y;
        upload(d_offs, h_offs);
        upload(d_ds, h_ds);
        upload(d_x, hx);
        upload(d_v, hv);
        d_y.resize(rows * C, "add_vec out");
        rwkv7_add_vec_launch(nullptr, C, d_x.p, d_v.p, d_y.p, rows * C);
        auto hy = download(d_y);
        for (int r = 0; r < rows; ++r)
          for (int c = 0; c < C; ++c)
            near(to_float(hy[r * C + c]),
                 to_float(to_bf16(to_float(hx[r * C + c]) + to_float(hv[c]))),
                 0.0, "vec add_vec");
        // In-place add_vec (used by MTP drafter)
        rwkv7_add_vec_launch(nullptr, C, d_x.p, d_v.p, d_x.p, rows * C);
        check_bf16_vec(download(d_x), hy, 0.0, "vec add_vec inplace");
        upload(d_x, hx);

        // Gather & scatter rows
        const std::vector<int> h_idx{7, 1, 4, 0};
        DeviceBuffer<int> d_idx;
        upload(d_idx, h_idx);
        DeviceBuffer<bf16> d_g, d_sc;
        d_g.resize(h_idx.size() * C, "gather out");
        d_sc.resize(rows * C, "scatter out");
        rwkv7_gather_rows_bf16_launch(nullptr, int(h_idx.size()), C, d_x.p,
                                      d_idx.p, d_g.p);
        rwkv7_scatter_rows_bf16_launch(nullptr, rows, int(h_idx.size()), C,
                                       d_g.p, d_idx.p, d_sc.p);
        const auto hg = download(d_g), hsc = download(d_sc);
        for (size_t a = 0; a < h_idx.size(); ++a)
          for (int c = 0; c < C; ++c) {
            near(to_float(hg[a * C + c]), to_float(hx[h_idx[a] * C + c]), 0.0,
                 "vec gather_rows");
            near(to_float(hsc[h_idx[a] * C + c]),
                 to_float(hx[h_idx[a] * C + c]), 0.0, "vec scatter_rows");
          }

        // mix6 + shift_last + time_mix_backward (branches=1, 3, 6)
        std::array<std::vector<bf16>, 6> hw;
        std::array<DeviceBuffer<bf16>, 6> dw, dy6;
        for (int b = 0; b < 6; ++b) {
          hw[b] = rand_bf16(C);
          upload(dw[b], hw[b]);
          dy6[b].resize(rows * C, "mix6 out");
        }
        DeviceBuffer<bf16> d_sh;
        upload(d_sh, hsh);
        rwkv7_tmix_mix6_launch(nullptr, B, rows, C, d_x.p, d_sh.p, dw[0].p,
                               dw[1].p, dw[2].p, dw[3].p, dw[4].p, dw[5].p,
                               dy6[0].p, dy6[1].p, dy6[2].p, dy6[3].p,
                               dy6[4].p, dy6[5].p, d_offs.p, d_ds.p);
        for (int br = 0; br < 6; ++br) {
          const auto got_y = download(dy6[br]);
          for (int r = 0; r < rows; ++r) {
            const LaneRow at = lane_row(h_offs.data(), B, rows, r);
            for (int c = 0; c < C; ++c) {
              const float xv = to_float(hx[r * C + c]);
              const float pv =
                  h_ds[r] ? 0.0f
                          : to_float(!at.first ? hx[(r - 1) * C + c]
                                               : hsh[at.lane * C + c]);
              const float ref = xv + (pv - xv) * to_float(hw[br][c]);
              near(to_float(got_y[r * C + c]), to_float(to_bf16(ref)),
                   bf16_tol(ref, 1e-3), "vec mix6");
            }
          }
        }
        const auto got_sh = download(d_sh);
        for (int b = 0; b < B; ++b)
          for (int c = 0; c < C; ++c) {
            const bf16 exp_s = h_offs[b + 1] > h_offs[b]
                                   ? hx[(h_offs[b + 1] - 1) * C + c]
                                   : hsh[b * C + c];
            near(to_float(got_sh[b * C + c]), to_float(exp_s), 0.0,
                 "vec shift_last");
          }

        std::array<std::vector<bf16>, 6> hgr;
        std::array<DeviceBuffer<bf16>, 6> dgr;
        for (int br = 0; br < 6; ++br) {
          hgr[br] = rand_bf16(rows * C);
          upload(dgr[br], hgr[br]);
        }
        DeviceBuffer<bf16> d_dx, d_dsh;
        d_dx.resize(rows * C, "tmix bwd dx");
        d_dsh.resize(B * C, "tmix bwd dsh");
        for (int n_br : {1, 3, 6}) {
          const bf16 *g_ptrs[6], *m_ptrs[6];
          for (int br = 0; br < n_br; ++br) {
            g_ptrs[br] = dgr[br].p;
            m_ptrs[br] = dw[br].p;
          }
          time_mix_backward_input_bf16(nullptr, B, rows, C, n_br, g_ptrs,
                                       m_ptrs, d_dx.p, d_dsh.p, d_offs.p,
                                       d_ds.p);
          const auto got_dx = download(d_dx);
          for (int r = 0; r < rows; ++r) {
            const bool last = lane_row(h_offs.data(), B, rows, r).last;
            const bool has_next = !last && !h_ds[r + 1];
            for (int c = 0; c < C; ++c) {
              float acc = 0.0f;
              for (int br = 0; br < n_br; ++br) {
                const float m = to_float(hw[br][c]);
                acc += to_float(hgr[br][r * C + c]) * (1.0f - m);
                if (has_next)
                  acc += to_float(hgr[br][(r + 1) * C + c]) * m;
              }
              near(to_float(got_dx[r * C + c]), to_float(to_bf16(acc)),
                   bf16_tol(acc, 1e-3), "vec time_mix_backward");
            }
          }
        }
      }

      // Single-warp multi-head kk & post kernels vs FP64 reference.
      {
        constexpr int rows = 11, H = 4, C = H * 64, E = rows * C;
        const auto hk = rand_bf16(E), ha12 = rand_bf16(E), hx = rand_bf16(E),
                   hr = rand_bf16(E), hv = rand_bf16(E), hg = rand_bf16(E);
        const auto hkw = rand_bf16(C), ha0 = rand_bf16(C), hka = rand_bf16(C),
                   hrk = rand_bf16(C), hgw = rand_bf16(C), hgb = rand_bf16(C);
        DeviceBuffer<bf16> dk, da12, dx, dr, dv, dg, dkw, da0, dka, drk, dgw,
            dgb, dnk, dneg, dkka, dalpha, dy, dgn;
        upload(dk, hk); upload(da12, ha12); upload(dx, hx); upload(dr, hr);
        upload(dv, hv); upload(dg, hg); upload(dkw, hkw); upload(da0, ha0);
        upload(dka, hka); upload(drk, hrk); upload(dgw, hgw); upload(dgb, hgb);
        for (auto *b : {&dnk, &dneg, &dkka, &dalpha, &dy, &dgn})
          b->resize(E, "kk/post test out");
        rwkv7_tmix_kk_a_gate_launch(nullptr, 1, rows, C, H, dk.p, dkw.p, da0.p,
                                    da12.p, dka.p, dnk.p, dneg.p, dkka.p,
                                    dalpha.p);
        rwkv7_tmix_lnx_rkvres_xg_launch(nullptr, 1, rows, C, H, dx.p, dr.p,
                                        dnk.p, dv.p, drk.p, dgw.p, dgb.p, dg.p,
                                        dy.p, dgn.p);
        const auto gnk = download(dnk), gneg = download(dneg),
                   gkka = download(dkka), galpha = download(dalpha),
                   gy = download(dy), ggn = download(dgn);
        for (int r = 0; r < rows; ++r) {
          for (int h = 0; h < H; ++h) {
            const int base = (r * H + h) * 64, cb = h * 64;
            double ss = 0.0;
            for (int j = 0; j < 64; ++j) {
              const double u = double(to_float(hk[base + j])) * to_float(hkw[cb + j]);
              ss += u * u;
            }
            const double inv_n = 1.0 / std::max(std::sqrt(ss), 1e-12);
            double mean = 0.0, q = 0.0;
            for (int j = 0; j < 64; ++j) {
              const double v = to_float(hk[base + j]);
              const double u = v * to_float(hkw[cb + j]);
              const double a_pre = double(to_float(ha0[cb + j])) + to_float(ha12[base + j]);
              const double a = 1.0 / (1.0 + std::exp(-a_pre));
#ifdef RWKV_USE_HIP
              const double alpha_ref = a;
#else
              const double alpha_ref = a_pre;
#endif
              const double b = to_float(hka[cb + j]);
              const double nk_ref = v * (1.0 - b + a * b);
              const double neg_ref = -u * inv_n;
              const double kka_ref = u * inv_n * a;
              near(to_float(galpha[base + j]), alpha_ref, bf16_tol(alpha_ref), "warp kk alpha");
              near(to_float(gnk[base + j]), nk_ref, bf16_tol(nk_ref), "warp kk nk");
              near(to_float(gneg[base + j]), neg_ref, bf16_tol(neg_ref), "warp kk neg");
              near(to_float(gkka[base + j]), kka_ref, bf16_tol(kka_ref), "warp kk kka");
              mean += to_float(hx[base + j]);
              q += double(to_float(hr[base + j])) * to_float(gnk[base + j]) * to_float(hrk[cb + j]);
            }
            mean /= 64.0;
            double var = 0.0;
            for (int j = 0; j < 64; ++j) {
              const double d = to_float(hx[base + j]) - mean;
              var += d * d;
            }
            const double inv_g = 1.0 / std::sqrt(var / 64.0 + 64e-5);
            for (int j = 0; j < 64; ++j) {
              const double gn = (to_float(hx[base + j]) - mean) * inv_g * to_float(hgw[cb + j]) + to_float(hgb[cb + j]);
              const double y_ref = (gn + q * to_float(hv[base + j])) * to_float(hg[base + j]);
              near(to_float(ggn[base + j]), gn, bf16_tol(gn), "warp post gn");
              near(to_float(gy[base + j]), y_ref, bf16_tol(y_ref), "warp post y");
            }
          }
        }
      }
#if !defined(RWKV_USE_HIP) || defined(RWKV_HIP_TRAINING_KERNELS_HARDENED)
      // 1. sample_logits_bf16 (v8 & scalar) edge-case regression:
      //    u01=0 with underflowed leading chunk and u01~1 with trailing zeros must never pick p==0.
      for (auto cfg : {std::pair<int, int>{513, 300}, {4096, 2500}}) {
        const int V = cfg.first, peak = cfg.second;
        constexpr int R = 4;
        std::vector<bf16> h_logits(size_t(R) * V, to_bf16(-120.0f));
        for (int r = 0; r < R; ++r) {
          h_logits[size_t(r) * V + peak] = to_bf16(0.0f);
          h_logits[size_t(r) * V + peak + 1] = to_bf16(-1.0f);
        }
        const std::vector<float> h_u = {0.0f, 0.5f, 0.99999994f, 0.0f};
        const std::vector<float> h_invt = {1.0f};
        DeviceBuffer<bf16> d_logits;
        DeviceBuffer<float> d_u, d_invt, d_lp;
        DeviceBuffer<int> d_tok, d_bad;
        upload(d_logits, h_logits);
        upload(d_u, h_u);
        upload(d_invt, h_invt);
        d_lp.resize(R, "sample lp");
        d_tok.resize(R, "sample tok");
        d_bad.resize(1, "sample bad");
        d_bad.zero("zero sample bad");
        sample_logits_bf16(nullptr, R, V, d_logits.p, d_invt.p, d_u.p, d_tok.p,
                           d_lp.p, d_bad.p);
        const auto got_tok = download(d_tok);
        const auto got_lp = download(d_lp);
        const auto got_bad = download(d_bad);
        if (got_bad[0] != 0)
          throw std::runtime_error("sample_logits_bf16 flagged valid logits as bad");
        for (int r = 0; r < R; ++r) {
          if ((got_tok[r] != peak && got_tok[r] != peak + 1) ||
              !std::isfinite(got_lp[r]) || got_lp[r] < -5.0f) {
            throw std::runtime_error("sample_logits_bf16 picked zero-prob token");
          }
        }
      }
#endif

      // 2. transpose_bf16 non-multiple-of-32 regression (37 x 53).
      {
        constexpr int R = 37, C = 53;
        const auto hx = rand_bf16(R * C);
        DeviceBuffer<bf16> dx, dy;
        upload(dx, hx);
        dy.resize(R * C, "transpose out");
        transpose_bf16(R, C, dx.p, dy.p);
        const auto gy = download(dy);
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < C; ++c)
            if (to_float(gy[c * R + r]) != to_float(hx[r * C + c]))
              throw std::runtime_error("transpose_bf16 mismatch");
      }

      // 3. T==1 dense cmix_mix & tmix_mix6 fused shift-update regression.
      {
        constexpr int B = 3, C = 128;
        const auto hx = rand_bf16(B * C), hsh = rand_bf16(B * C),
                   hw = rand_bf16(C);
        DeviceBuffer<bf16> dx, dsh, dw, dy;
        upload(dx, hx);
        upload(dsh, hsh);
        upload(dw, hw);
        dy.resize(B * C, "cmix t1 out");
        rwkv7_cmix_mix_launch(nullptr, B, 1, C, dx.p, dsh.p, dw.p, dy.p);
        const auto gy = download(dy), gsh = download(dsh);
        for (int b = 0; b < B; ++b)
          for (int c = 0; c < C; ++c) {
            const float x0 = to_float(hx[b * C + c]);
            const float s0 = to_float(hsh[b * C + c]);
            const float m = to_float(hw[c]);
            const float ref = x0 + (s0 - x0) * m;
            near(to_float(gy[b * C + c]), ref, bf16_tol(ref), "cmix T=1 y");
            if (to_float(gsh[b * C + c]) != x0)
              throw std::runtime_error("cmix T=1 shift update mismatch");
          }
      }

#if !defined(RWKV_USE_HIP) || defined(RWKV_HIP_TRAINING_KERNELS_HARDENED)
      // 4. CE row_loss scratch growth (>4096 rows) + CUDA Graph capture safety.
      {
        cudaStream_t cap_s = nullptr;
        gpu_check(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking),
                  "ce cap stream");
        constexpr int R0 = 8, R_BIG = 4104, V = 16;
        const auto hl0 = rand_bf16(R0 * V);
        std::vector<int> ht0(R0, 3);
        DeviceBuffer<bf16> dl0, dg0, dl_big, dg_big;
        DeviceBuffer<int> dt0, dt_big;
        DeviceBuffer<float> dloss;
        upload(dl0, hl0);
        upload(dt0, ht0);
        dg0.resize(R0 * V, "ce dg0");
        dloss.resize(1, "ce loss");
        // Warm up thread_local scratch at 4096 elements.
        cross_entropy_forward_backward_bf16(cap_s, R0, V, dl0.p, dt0.p, -100,
                                            dloss.p, dg0.p);
        gpu_check(cudaStreamSynchronize(cap_s), "ce warmup sync");
        const float ref_loss = download(dloss)[0];
        // Capture CE into a CUDA Graph (must not bake mutable scratch pointer).
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        gpu_check(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal),
                  "ce begin capture");
        cross_entropy_forward_backward_bf16(cap_s, R0, V, dl0.p, dt0.p, -100,
                                            dloss.p, dg0.p);
        gpu_check(cudaStreamEndCapture(cap_s, &g), "ce end capture");
        gpu_check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0),
                  "ce instantiate graph");
        // Trigger scratch reallocation (>4096 rows) on same stream/thread.
        upload(dl_big, rand_bf16(R_BIG * V));
        upload(dt_big, std::vector<int>(R_BIG, 2));
        dg_big.resize(R_BIG * V, "ce dg_big");
        cross_entropy_forward_backward_bf16(cap_s, R_BIG, V, dl_big.p, dt_big.p,
                                            -100, dloss.p, dg_big.p);
        gpu_check(cudaStreamSynchronize(cap_s), "ce big sync");
        // Replay captured graph after old scratch was freed (would UAF before fix).
        gpu_check(cudaGraphLaunch(ge, cap_s), "ce replay graph");
        gpu_check(cudaStreamSynchronize(cap_s), "ce replay sync");
        const float got_loss = download(dloss)[0];
        near(got_loss, ref_loss, 1e-4, "CE graph replay after scratch grow");
        (void)cudaGraphExecDestroy(ge);
        (void)cudaGraphDestroy(g);
        (void)cudaStreamDestroy(cap_s);
      }
#endif
    }

    std::cout << "Native BF16 WKV finite differences (incl. checkpoint "
                 "replay, packed lanes, determinism), chunk adjoint, LN, "
                 "long-batch, masked, soft-UL, RKL CE, AdamW/clip, empty-lane shift, "
                 "PPO/GRPO/TIS/k3-KL, sparse BF16 CMix, unaligned BF16 GEMM, "
                 "and vectorized BF16 ops passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
