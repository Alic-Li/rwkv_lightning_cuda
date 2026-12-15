// Padding-free packed micro-batches must match per-sample backward() summed
// over the same samples: loss, initial-state gradient and adapter gradients.
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "bf16_model_fixture.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
using namespace rwkv_bf16_training;
namespace {
// Compare all four feature planes after an unrecorded prefix. An idle middle
// lane resumes on the last chunk while the first lane becomes empty.
void check_packed_prefill(const FrozenModelView &m) {
  Executor packed(m, 4, nullptr, 3), single(m, 4, nullptr);
  DeviceBuffer<float> initial;
  initial.resize(size_t(m.layers) * m.heads * 4096, "prefill initial state");
  initial.zero("prefill initial state");
  packed.reset(initial.p);
  const int prompt[] = {1, 2, 3, 4, 5, 6};
  packed.prefill_packed(m, prompt, {0, 3, 4, 6});
  const int middle[] = {7, 8, 9};
  packed.prefill_packed(m, middle, {0, 1, 1, 3});
  const int tail[] = {10, 11, 12, 13, 14};
  const size_t width = m.channels;
  DeviceBuffer<bf16> features;
  features.resize(4 * 5 * width, "prefill features");
  auto capture = [&](int rows) {
    auto p = features.p;
    const size_t n = rows * width;
    return ForwardFeatures{0, m.layers - 1, p, p + n, p + 2 * n, p + 3 * n};
  };
  auto read_features = [&](int rows) {
    std::vector<uint16_t> out(4 * rows * width);
    gpu_check(cudaMemcpy(out.data(), features.p, out.size() * sizeof(bf16),
                         cudaMemcpyDeviceToHost),
              "read prefill features");
    return out;
  };
  auto dst = capture(5);
  packed.prefill_packed(m, tail, {0, 0, 2, 5}, &dst);
  auto actual = read_features(5);
  for (int b = 1; b <= 2; ++b) {
    single.reset(initial.p);
    single.prefill(m, prompt + (b == 1 ? 3 : 4), b, LogitsMode::None);
    if (b == 2)
      single.prefill(m, middle + 1, 2, LogitsMode::None);
    int start = b == 1 ? 0 : 2, n = b + 1;
    single.prefill_features(m, tail + start, n, capture(n));
    auto expected = read_features(n);
    for (int i = 0; i < 4; ++i)
      if (!std::equal(expected.begin() + i * n * width,
                      expected.begin() + (i + 1) * n * width,
                      actual.begin() + (i * 5 + start) * width))
        throw std::runtime_error("packed prefill feature mismatch");
  }
}

std::vector<float> read(const float *p, size_t n) {
  std::vector<float> out(n);
  gpu_check(cudaMemcpy(out.data(), p, n * 4, cudaMemcpyDeviceToHost),
            "read test gradient");
  return out;
}
void compare(const std::vector<float> &a, const std::vector<float> &b,
             double tolerance, const std::string &name) {
  double error = 0, norm = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    error += std::pow(double(a[i]) - b[i], 2);
    norm += double(a[i]) * a[i];
  }
  const double relative = std::sqrt(error / std::max(norm, 1e-30));
  std::cout << name << " relative_l2=" << relative
            << " norm=" << std::sqrt(norm) << '\n';
  if (!std::isfinite(relative) || relative > tolerance || norm == 0)
    throw std::runtime_error(name);
}
struct Batch {
  std::vector<std::vector<int>> tokens;
  std::vector<std::vector<float>> weights;
  size_t normalizer = 0;
};
// Lengths straddle chunk boundaries; prefixes are masked like prompt turns.
// A fully masked sample leaves its lane empty for the whole call.
Batch make_batch(const std::vector<int> &lengths, int vocab, unsigned seed) {
  std::mt19937 rng(seed);
  Batch batch;
  for (int length : lengths) {
    std::vector<int> ids(length);
    std::vector<float> weights(length, 0);
    for (int &id : ids)
      id = 33 + int(rng() % std::min(vocab - 33, 20000));
    const int prompt = length > 8 ? length / 3 : length;
    for (int i = prompt + 1; i < length; ++i)
      weights[i] = 1;
    for (int i = 1; i < length; ++i)
      batch.normalizer += weights[i] != 0;
    batch.tokens.push_back(ids);
    batch.weights.push_back(weights);
  }
  return batch;
}
std::vector<float> adapter_gradients(const FrozenModelView &view) {
  std::vector<float> result;
  for (const auto &b : view.blocks)
    for (const auto &w : b.miss) {
      if (w.gradient) {
        auto g = read(w.gradient, size_t(w.out) * w.rank);
        result.insert(result.end(), g.begin(), g.end());
      }
      if (w.gradient_a) {
        auto g = read(w.gradient_a, size_t(w.rank) * w.in);
        result.insert(result.end(), g.begin(), g.end());
      }
    }
  return result;
}
void check(FrozenModelView view, const std::string &method, double tolerance) {
  constexpr int chunk = 16, lanes = 4;
  std::unique_ptr<rwkv_bf16_miss::Trainer> trainer;
  if (method != "state") {
    Json::Value config;
    if (method == "nora") {
      config["method"] = "nora";
      config["initialization"] = "nora_init";
    }
    trainer = std::make_unique<rwkv_bf16_miss::Trainer>(
        view, 16, 16, "all", chunk * lanes, config, nullptr);
  }
  Executor single(view, chunk, nullptr), packed(view, chunk, nullptr, lanes);
  const size_t states = size_t(view.layers) * view.heads * 4096;
  DeviceBuffer<float> initial;
  initial.resize(states, "test state");
  std::vector<float> host(states);
  for (size_t i = 0; i < host.size(); ++i)
    host[i] = .02f * std::sin(i * .07f);
  gpu_check(cudaMemcpy(initial.p, host.data(), host.size() * 4,
                       cudaMemcpyHostToDevice),
            "initial");
  const std::vector<std::vector<int>> cases = {
      {37, 5, 50, 18},
      {33, 6, 21},
      {64, 16, 17, 2},
      {29, 14, 41, 9, 23, 19}};
  for (int round = 0; round < 2; ++round) {
    for (size_t c = 0; c < cases.size(); ++c) {
      const auto batch = make_batch(cases[c], view.vocab, unsigned(c + 7));
      const std::string name =
          method + " round" + std::to_string(round) + " case" + std::to_string(c);
      if (trainer) {
        trainer->bind_tapes(single.tapes());
        trainer->zero_gradient();
      }
      float expected_loss = 0;
      std::vector<float> expected_state(states, 0);
      for (size_t i = 0; i < batch.tokens.size(); ++i) {
        expected_loss += single.backward(view, batch.tokens[i],
                                         batch.weights[i], initial.p,
                                         batch.normalizer);
        const auto g = read(single.state_gradient(), states);
        for (size_t j = 0; j < states; ++j)
          expected_state[j] += g[j];
      }
      std::vector<float> expected_adapter;
      if (trainer) {
        expected_adapter = adapter_gradients(view);
        trainer->bind_tapes(packed.tapes());
        trainer->zero_gradient();
      }
      const float loss = packed.backward_packed(
          view, batch.tokens, batch.weights, initial.p, batch.normalizer);
      std::cout << name << " loss " << expected_loss << " vs " << loss << '\n';
      if (std::abs(loss - expected_loss) > tolerance * std::abs(expected_loss))
        throw std::runtime_error(name + " loss");
      compare(expected_state, read(packed.state_gradient(), states), tolerance,
              name + " dState");
      if (trainer)
        compare(expected_adapter, adapter_gradients(view), tolerance,
                name + " adapter");
    }
    // A second round after one update makes NoRA/MiSS D nonzero, so NoRA's
    // A gradient and adapter forward contributions are exercised too.
    if (!trainer)
      break;
    trainer->update(1e-2f, 1);
  }
}
} // namespace
int main(int argc, char **argv) {
  if (argc > 2) {
    std::cerr << "usage: packed_batch_test [model.pth]\n";
    return 1;
  }
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
      return 77;
    std::unique_ptr<Model> model;
    std::unique_ptr<Bf16ModelFixture> fixture;
    if (argc == 2)
      model = std::make_unique<Model>(argv[1]);
    else
      fixture = std::make_unique<Bf16ModelFixture>();
    const auto view = model ? model->state_tuning_model_view() : fixture->view;
    // Consistent GEMMs make every row independent of packing, so only the
    // adapter-gradient row summation order may differ. The auto policy lets
    // cuBLAS pick kernels per row count; on these random-token inputs that
    // BF16 rounding alone moves gradients by percents (even between chunk
    // sizes of backward()), so it is not compared here.
    for (bool tensor_cores : {false, true}) {
      set_consistent_forward(true, tensor_cores);
      check_packed_prefill(view);
      for (const char *method : {"state", "miss", "nora"})
        check(view, method, 1e-5);
    }
    // Regression test for Defect #1: State Tuning under --gemm-mode auto with
    // micro-bsz > 1 triggers LPT virtual-stream packing (doc_start[0] = 1).
    // Verify BOTH state_gradient() AND lane_state_gradients() are non-zero and
    // match per-sample backward().
    {
      set_consistent_forward(false, true);
      constexpr int chunk = 16, lanes = 4;
      Executor single(view, chunk, nullptr), packed(view, chunk, nullptr, lanes);
      const size_t states = size_t(view.layers) * view.heads * 4096;
      const size_t lane_elems = size_t(view.heads) * 4096;
      DeviceBuffer<float> initial;
      initial.resize(states, "auto state test");
      std::vector<float> host(states);
      for (size_t i = 0; i < host.size(); ++i)
        host[i] = .02f * std::sin(i * .07f);
      gpu_check(cudaMemcpy(initial.p, host.data(), host.size() * 4,
                           cudaMemcpyHostToDevice),
                "auto initial");
      // 6 samples into 4 lanes forces best_S < valid_idx.size() -> doc_start=1.
      const auto batch = make_batch({29, 14, 41, 9, 23, 19}, view.vocab, 19);
      std::vector<float> expected_state(states, 0.0f);
      float expected_loss = 0.0f;
      for (size_t i = 0; i < batch.tokens.size(); ++i) {
        expected_loss += single.backward(view, batch.tokens[i], batch.weights[i],
                                         initial.p, batch.normalizer);
        const auto g = read(single.state_gradient(), states);
        for (size_t j = 0; j < states; ++j)
          expected_state[j] += g[j];
      }
      const float loss = packed.backward_packed(
          view, batch.tokens, batch.weights, initial.p, batch.normalizer);
      std::cout << "auto state LPT loss " << expected_loss << " vs " << loss
                << '\n';
      if (!std::isfinite(loss) ||
          std::abs(loss - expected_loss) > 0.05 * std::abs(expected_loss))
        throw std::runtime_error("auto state LPT loss mismatch");
      const auto got_reduced = read(packed.state_gradient(), states);
      compare(expected_state, got_reduced, 0.05, "auto state LPT reduced dState");
      const auto raw_lanes =
          read(packed.lane_state_gradients(), states * size_t(lanes));
      std::vector<float> summed_lanes(states, 0.0f);
      for (int l = 0; l < view.layers; ++l)
        for (int b = 0; b < lanes; ++b)
          for (size_t k = 0; k < lane_elems; ++k)
            summed_lanes[size_t(l) * lane_elems + k] +=
                raw_lanes[(size_t(l) * lanes + b) * lane_elems + k];
      compare(got_reduced, summed_lanes, 1e-5,
              "auto state LPT lane_state_gradients mirror");
    }
    std::cout << "Packed micro-batch matches per-sample accumulation\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
