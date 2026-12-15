#include "bf16_model_fixture.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
using namespace rwkv_bf16_training;

namespace {
std::vector<float> gradients(const FrozenModelView &view, bool factor_a) {
  std::vector<float> out;
  auto append = [&](const float *p, size_t n) {
    if (!p)
      return;
    size_t offset = out.size();
    out.resize(offset + n);
    gpu_check(cudaMemcpy(out.data() + offset, p, n * sizeof(float),
                         cudaMemcpyDeviceToHost), "read NoRA gradients");
  };
  for (const auto &b : view.blocks)
    for (const auto &w : b.miss) {
      if (factor_a)
        append(w.gradient_a, size_t(w.rank) * w.in);
      else
        append(w.gradient, size_t(w.out) * w.rank);
    }
  return out;
}

void check(bool duplicates) {
  Bf16ModelFixture fixture(3);
  auto &view = fixture.view;
  Json::Value config;
  config["method"] = "nora";
  config["initialization"] = "nora_init";
  rwkv_bf16_miss::Trainer trainer(view, 16, 16, "all", 16, config, nullptr);
  Executor exec(view, 16, nullptr);
  DeviceBuffer<float> initial;
  const size_t states = size_t(view.layers) * view.heads * 4096;
  initial.resize(states, "initial state");
  std::vector<float> host(states);
  for (size_t i = 0; i < states; ++i)
    host[i] = 0.02f * std::sin(0.07f * i);
  gpu_check(cudaMemcpy(initial.p, host.data(), states * sizeof(float),
                       cudaMemcpyHostToDevice), "nonzero initial");
  // NoRA initializes B to zero. Move off that point so both dA and dB
  // (and the adapter contribution to the input adjoint) are exercised.
  std::vector<float> seed(trainer.gradient_size());
  for (size_t i = 0; i < seed.size(); ++i)
    seed[i] = std::sin(0.03f * i);
  gpu_check(cudaMemcpy(trainer.gradient_data(), seed.data(), seed.size() * sizeof(float),
                       cudaMemcpyHostToDevice), "seed adapter gradients");
  trainer.update(0.002f, 1);
  trainer.bind_tapes(exec.tapes());
  std::vector<RlSample> batch(4);
  std::vector<std::vector<int>> rows;
  std::vector<size_t> first;
  std::vector<std::vector<float>> expected;
  size_t count = 0, saved = 0;
  for (int i = 0; i < 4; ++i) {
    auto &s = batch[i];
    int k = duplicates ? 0 : i;
    for (int j = 0; j < 87 + k; ++j)
      s.tokens.push_back((j * 13 + (j < 36 ? 0 : j < 52 ? k / 2 : k)) % view.vocab);
    rows.push_back(s.tokens);
    first.push_back(53 + k);
    s.has_rl_meta = true;
    s.temperature = 0.75f;
    auto scores = exec.score(view, s.tokens, initial.p, s.temperature);
    expected.emplace_back(scores.begin() + first.back() - 1, scores.end());
    s.weights.resize(s.tokens.size());
    s.rl_meta.resize(s.tokens.size());
    for (size_t j = first.back(); j < s.tokens.size(); ++j) {
      if (j >= 63 && j < 76)
        continue;
      ++count;
      s.weights[j] = k % 2 ? -0.4f : 0.6f;
      s.rl_meta[j] = {scores[j - 1] - (j % 3 ? 0.0f : 0.6f),
                      scores[j - 1] - 0.3f};
    }
  }
  auto actual = exec.score_tree(view, rows, first, initial.p, 0.75f, saved);
  if (actual != expected || saved != (duplicates ? 144 : 128))
    throw std::runtime_error("suffix scores or fork plan mismatch");
  // Persist the first request's recurrent checkpoint and restore it into
  // another request with a different suffix and a different first target.
  DeviceBuffer<float> state;
  DeviceBuffer<bf16> shift;
  state.resize(exec.state().n, "test WKV cache");
  shift.resize(exec.shifts().n, "test shift cache");
  std::vector<int> key;
  size_t hits = 0;
  ScoreCheckpoints cache;
  cache.save = [&](const auto &ids, size_t n) {
    if (n != 32 || !key.empty())
      return;
    key.assign(ids.begin(), ids.begin() + n);
    gpu_check(cudaMemcpy(state.p, exec.state().p, state.n * sizeof(float),
                         cudaMemcpyDeviceToDevice), "save WKV");
    gpu_check(cudaMemcpy(shift.p, exec.shifts().p, shift.n * sizeof(bf16),
                         cudaMemcpyDeviceToDevice), "save shifts");
  };
  cache.restore = [&](const auto &ids, size_t start, size_t end) {
    if (key.size() <= start || key.size() > end ||
        !std::equal(key.begin(), key.end(), ids.begin()))
      return start;
    ++hits;
    gpu_check(cudaMemcpy(exec.state().p, state.p, state.n * sizeof(float),
                         cudaMemcpyDeviceToDevice), "restore WKV");
    gpu_check(cudaMemcpy(exec.shifts().p, shift.p, shift.n * sizeof(bf16),
                         cudaMemcpyDeviceToDevice), "restore shifts");
    return key.size();
  };
  for (size_t i : {0, 3}) {
    auto reply = exec.score_tree(view, {rows[i]}, {first[i]}, initial.p, 0.75f,
                                 saved, &cache);
    if (reply[0] != expected[i] || saved != 0)
      throw std::runtime_error("warm and cold reference scores differ");
  }
  exec.score_tree(view, {rows[0]}, {32}, initial.p, 0.75f, saved, &cache);
  auto changed = rows[0];
  changed[0] ^= 1;
  exec.score_tree(view, {changed}, {first[0]}, initial.p, 0.75f, saved, &cache);
  if (hits != 1)
    throw std::runtime_error("incorrect cross-request prefix match");
  auto compact = exec.score_tree(view, rows, first, initial.p, 0.75f, saved,
                                 nullptr, true);
  if (compact != expected)
    throw std::runtime_error("compact and full reference scores differ");
  BackwardOptions opts;
  opts.kl_beta = 0.03f;
  opts.ppo_clip_low = opts.ppo_clip_high = 0.2f;
  RlBackwardStats a, b;
  float base = 0, tree = 0;
  trainer.zero_gradient();
  for (const auto &s : batch)
    base += exec.backward(view, s.tokens, s.weights, initial.p, count,
                          s.temperature, nullptr, nullptr, opts, &s.rl_meta, &a);
  auto ref_a = gradients(view, true), ref_b = gradients(view, false);
  trainer.zero_gradient();
  if (!exec.backward_tree(view, batch, initial.p, count, opts, &b, tree, saved) ||
      !std::isfinite(tree) || std::abs(base - tree) > 1e-5 ||
      a.is_tokens != count || a.kl_tokens != count || b.is_tokens != count ||
      b.kl_tokens != count || !a.clipped_tokens || b.clipped_tokens != a.clipped_tokens)
    throw std::runtime_error("masked loss or RL statistics mismatch");
  for (bool factor_a : {true, false}) {
    auto got = gradients(view, factor_a);
    const auto &ref = factor_a ? ref_a : ref_b;
    for (int layer = 0; layer < view.layers; ++layer) {
      double norm = 0, diff = 0;
      for (size_t i = layer * ref.size() / view.layers;
           i < (layer + 1) * ref.size() / view.layers; ++i) {
        norm += double(ref[i]) * ref[i];
        diff += std::pow(double(ref[i]) - got[i], 2);
      }
      double rel = std::sqrt(diff / norm);
      std::cout << std::scientific << "duplicates=" << duplicates << " layer=" << layer
                << (factor_a ? " dA" : " dB") << " loss=" << tree
                << " saved=" << saved << " relative_l2=" << rel << '\n';
      if (!std::isfinite(rel) || rel > (duplicates ? 1e-5 : 0.01))
        throw std::runtime_error("NoRA gradient mismatch");
    }
  }
  // Compare the same fork order with and without the RL metrics path.
  // Disabling metrics bypasses tail caching, keeping all loss terms intact.
  if (std::getenv("RWKV_RL_TAIL_CACHE_CHUNKS")) {
    const auto cached_a = gradients(view, true);
    const auto cached_b = gradients(view, false);
    const auto cached_saved = saved;
    trainer.zero_gradient();
    float replay = 0;
    if (!exec.backward_tree(view, batch, initial.p, count, opts, nullptr,
                            replay, saved) ||
        saved != cached_saved || !std::isfinite(replay) ||
        std::abs(replay - tree) > 1e-5)
      throw std::runtime_error("tail replay loss mismatch");
    for (bool factor_a : {true, false}) {
      const auto &cached = factor_a ? cached_a : cached_b;
      auto direct = gradients(view, factor_a);
      double diff = 0, norm = 0;
      for (size_t i = 0; i < direct.size(); ++i) {
        double delta = double(direct[i]) - cached[i];
        diff += delta * delta;
        norm += double(direct[i]) * direct[i];
      }
      if (!std::isfinite(diff) || !(norm > 0) || diff > norm * 1e-10)
        throw std::runtime_error("tail replay gradient mismatch");
    }
  }
}
} // namespace

int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || !n)
    return 77;
  try {
    check(true);
    check(false);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
