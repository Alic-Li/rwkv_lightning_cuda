#include "online_rl/actor_decode.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "test_common.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

using namespace rwkv_bf16_training;

namespace {
template <class T> std::vector<T> read(const DeviceBuffer<T> &buffer) {
  std::vector<T> out(buffer.n);
  gpu_check(cudaMemcpy(out.data(), buffer.p, out.size() * sizeof(T),
                       cudaMemcpyDeviceToHost),
            "read training buffer");
  return out;
}
void fixture(const std::string &path) {
  constexpr int C = 64, F = 128, V = 256, R = 16;
  std::vector<llm_infer::WriteTensor> ts;
  std::mt19937 rng(1234);
  std::normal_distribution<float> normal(0, .06f);
  auto add = [&](std::string name, std::vector<int> shape, float value = NAN) {
    size_t n = 1;
    for (int x : shape)
      n *= x;
    llm_infer::WriteTensor t{name, shape, false, {}, true};
    t.data.resize(n * 2);
    for (size_t i = 0; i < n; ++i) {
      bf16 x = to_bf16(std::isnan(value) ? normal(rng) : value);
      std::memcpy(t.data.data() + 2 * i, &x, 2);
    }
    ts.push_back(std::move(t));
  };
  add("emb.weight", {V, C});
  add("head.weight", {V, C});
  add("ln_out.weight", {C}, 1);
  add("ln_out.bias", {C}, 0);
  for (int l = 0; l < 2; ++l) {
    auto p = "blocks." + std::to_string(l) + ".";
    for (auto norm : {"ln0", "ln1", "ln2"}) {
      if (l && std::string(norm) == "ln0")
        continue;
      add(p + norm + ".weight", {C}, 1);
      add(p + norm + ".bias", {C}, 0);
    }
    for (auto x : {"r", "w", "k", "v", "a", "g"})
      add(p + "att.x_" + x, {C}, .5f);
    for (auto x : {"receptance", "key", "value", "output"})
      add(p + "att." + x + ".weight", {C, C});
    for (auto x : {"w", "a", "g", "v"}) {
      if (!l && std::string(x) == "v")
        continue;
      add(p + "att." + x + "1", {C, R});
      add(p + "att." + x + "2", {R, C});
      if (std::string(x) != "g")
        add(p + "att." + x + "0", {C}, 0);
    }
    add(p + "att.k_k", {C}, 1);
    add(p + "att.k_a", {C}, 1);
    add(p + "att.r_k", {1, 64});
    add(p + "att.ln_x.weight", {C}, 1);
    add(p + "att.ln_x.bias", {C}, 0);
    add(p + "ffn.x_k", {C}, .5f);
    add(p + "ffn.key.weight", {F, C});
    add(p + "ffn.value.weight", {C, F});
  }
  llm_infer::write_pth(path, ts);
}

void check(const std::string &path, const std::string &decode_path) {
  Model training(path);
  auto view = training.state_tuning_model_view();
  Json::Value cfg;
  cfg["method"] = "nora";
  cfg["initialization"] = "nora_init";
  rwkv_bf16_miss::Trainer trainer(view, 16, 16, "all", 16, cfg, nullptr);
  auto snapshot = trainer.snapshot(view);
  auto data = read(snapshot);
  // Nonzero B and A exercise adapter installation, not only base inference.
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = to_bf16(.03f * std::sin(float(i) * .17f));
  rwkv_online_rl::ActorDecode actor(decode_path, 3, view.layers, view.channels,
                                    view.vocab);
  if (actor.ready())
    throw std::runtime_error("unsynchronized actor ready");
  Executor prefill(view, 16, nullptr);
  DeviceBuffer<float> zero;
  zero.resize(size_t(view.layers) * view.channels * 64, "zero initial state");
  zero.zero("initial state");
  prefill.reset(zero.p);
  const int prompt[] = {98, 99, 100, 101, 102};
  prefill.prefill(view, prompt, 5, LogitsMode::None);
  auto initial = read(prefill.state());
  auto shifts = read(prefill.shifts());
  std::vector<float> previous_logits;
  for (int version = 0; version < 2; ++version) {
    // Flip B only: flipping both factors leaves BA unchanged and cannot
    // detect a stale adapter lease after publication.
    for (const auto &t : trainer.targets())
      for (size_t i = 0; i < size_t(t.out) * t.rank; ++i)
        data[t.offset + i] = to_bf16(-to_float(data[t.offset + i]));
    actor.install(training.base_fingerprint(), trainer.targets(), data.data(),
                  data.size());
    actor.install(training.base_fingerprint(), trainer.targets(), data.data(),
                  data.size());
    actor.resize({}, 3, nullptr);
    for (int row = 0; row < 3; ++row)
      actor.load(row, prefill.state().p, prefill.shifts().p, 5, nullptr);
    gpu_check(cudaDeviceSynchronize(), "finish imports");
    // Independent backend state upload and CPU softmax reference.
    rwkv7_server::ModelBackend model(decode_path, true, true, "off");
    auto state = model.create_state(3);
    auto pkg = std::make_shared<rwkv7_miss::Package>();
    pkg->base = training.base_fingerprint();
    pkg->data.resize(data.size());
    std::memcpy(pkg->data.data(), data.data(), data.size() * 2);
    for (const auto &t : trainer.targets())
      pkg->tensors.push_back(
          {t.layer, t.target, t.in, t.out, t.rank, t.offset, t.a_offset});
    Json::Value meta;
    meta["method"] = "nora";
    meta["dtype"] = "bfloat16";
    meta["base_fingerprint"] = pkg->base;
    meta["rank"] = 16;
    meta["alpha"] = 16;
    pkg->manifest = rwkv7_miss::adapter_manifest(meta, pkg->tensors, pkg->data);
    pkg->version = pkg->manifest["content_version"].asString();
    rwkv7_server::bind_adapter(
        state, std::make_shared<rwkv7_miss::AdapterHandle>(pkg, 1.f));
    std::vector<float> wkv(initial.size() * 3);
    std::vector<half> shift(shifts.size() * 3);
    size_t lane = size_t(view.channels) * 64;
    for (int l = 0; l < view.layers; ++l)
      for (int r = 0; r < 3; ++r)
        std::copy_n(initial.data() + l * lane, lane,
                    wkv.data() + (l * 3 + r) * lane);
    for (int l = 0; l < 2 * view.layers; ++l)
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < view.channels; ++c)
          shift[(l * 3 + r) * view.channels + c] =
              __float2half(to_float(shifts[l * view.channels + c]));
    gpu_check(cudaMemcpy(state.wkv_state32.p, wkv.data(), wkv.size() * 4,
                         cudaMemcpyHostToDevice),
              "reference WKV");
    gpu_check(cudaMemcpy(state.shift.p, shift.data(), shift.size() * 2,
                         cudaMemcpyHostToDevice),
              "reference shifts");
    int elapsed[] = {5, 5, 5};
    gpu_check(cudaMemcpy(state.elapsed.p, elapsed, sizeof(elapsed),
                         cudaMemcpyHostToDevice),
              "reference elapsed");
    rwkv7_server::DeviceLogits logits;
    std::vector<int> feed{103, 104, 105};
    for (int step = 0; step < 3; ++step) {
      std::vector<int64_t> tokens(feed.begin(), feed.end());
      model.forward_decode(tokens, state, logits);
      auto values =
          rwkv_test::copy_device_buffer(logits.values, "reference logits");
      if (step == 0) {
        if (version && values == previous_logits)
          throw std::runtime_error("adapter replacement did not change logits");
        previous_logits = values;
      }
      float draws[] = {.22f, .48f, .74f}, lp[3];
      int ids[3];
      actor.sample(feed, .6f, draws, ids, lp);
      for (int r = 0; r < int(feed.size()); ++r) {
        const float *x = values.data() + r * view.vocab;
        double max = *std::max_element(x, x + view.vocab) / .6f, sum = 0,
               cdf = 0;
        for (int v = 0; v < view.vocab; ++v)
          sum += std::exp(double(x[v]) / .6f - max);
        int token = view.vocab - 1;
        for (int v = 0; v < view.vocab; ++v) {
          cdf += std::exp(double(x[v]) / .6f - max);
          if (cdf >= draws[r] * sum) {
            token = v;
            break;
          }
        }
        if (ids[r] != token || std::abs(lp[r] - (double(x[token]) / .6f - max -
                                                 std::log(sum))) > 2e-5)
          throw std::runtime_error("continuation token/logprob mismatch");
      }
      if (step == 0) {
        // Compact row 2 to row 0, then refill row 1 from the BF16 prefix.
        actor.resize({2}, 2, nullptr);
        actor.load(1, prefill.state().p, prefill.shifts().p, 5, nullptr);
        auto next = model.create_state(2);
        rwkv7_server::bind_adapter(next, state.adapter);
        model.copy_state_slice(state, 2, next, 0, 1);
        // Load an independent reference for the refilled row.
        for (int l = 0; l < view.layers; ++l)
          gpu_check(cudaMemcpy(next.wkv_state32.p + (l * 2 + 1) * lane,
                               initial.data() + l * lane, lane * 4,
                               cudaMemcpyHostToDevice),
                    "refill WKV");
        for (int l = 0; l < 2 * view.layers; ++l)
          gpu_check(cudaMemcpy(next.shift.p + (l * 2 + 1) * view.channels,
                               shift.data() + l * 3 * view.channels,
                               view.channels * 2, cudaMemcpyHostToDevice),
                    "refill shift");
        gpu_check(cudaMemcpy(next.elapsed.p + 1, elapsed, sizeof(int),
                             cudaMemcpyHostToDevice),
                  "refill time");
        state = std::move(next);
        gpu_check(cudaDeviceSynchronize(), "finish refill");
        feed = {106, 107};
      }
    }
  }
  // Verify failed adapter replacement leaves the previous adapter recoverable.
  {
    auto bad = data;
    bad[0] = to_bf16(100000.0f); // overflows FP16 dynamic range (>65504)
    bool threw = false;
    try {
      actor.install(training.base_fingerprint(), trainer.targets(), bad.data(),
                    bad.size());
    } catch (const std::exception &) {
      threw = true;
    }
    if (!threw)
      throw std::runtime_error("overflowing adapter replacement did not throw");
    if (!actor.ready())
      throw std::runtime_error("actor decode not ready after failed replace");
    actor.resize({}, 1, nullptr);
    actor.load(0, prefill.state().p, prefill.shifts().p, 5, nullptr);
    gpu_check(cudaDeviceSynchronize(), "finish recovery import");
    float draws[] = {.22f}, lp[1]{};
    int ids[1]{};
    actor.sample({103}, .6f, draws, ids, lp);
    const float *x = previous_logits.data();
    double max = *std::max_element(x, x + view.vocab) / .6f, sum = 0, cdf = 0;
    for (int v = 0; v < view.vocab; ++v)
      sum += std::exp(double(x[v]) / .6f - max);
    int token = view.vocab - 1;
    for (int v = 0; v < view.vocab; ++v) {
      cdf += std::exp(double(x[v]) / .6f - max);
      if (cdf >= draws[0] * sum) {
        token = v;
        break;
      }
    }
    if (ids[0] != token ||
        std::abs(lp[0] - (double(x[token]) / .6f - max - std::log(sum))) > 2e-5)
      throw std::runtime_error("recovered actor output mismatch");
  }
  std::cout << "actor continuation, compaction/refill and policy replacement "
               "passed\n";
}
} // namespace

int main(int argc, char **argv) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || !n)
    return 77;
  try {
    auto path = argc > 1 ? std::filesystem::path(argv[1])
                         : rwkv_test::unique_temp_path("actor_decode.pth");
    if (!std::filesystem::exists(path))
      fixture(path.string());
    check(path.string(), argc > 2 ? argv[2] : path.string());
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
