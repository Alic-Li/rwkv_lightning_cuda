#include "progress.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "windows.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace mtp_train;
using namespace rwkv_bf16_training;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void windows() {
  for (int n :
       {0, 1, 2, 3, 4, 5, 511, 512, 513, 514, 515, 516, 517, 1025, 2049}) {
    std::vector<float> mask(n + 9, 1.f);
    mask[0] = mask[1] = mask[n + 2] = mask[n + 3] = 0;
    Counts seen{};
    runs(mask, [&](int a, int b) {
      std::array<int, K> next{a, a, a};
      tiles(a, b, [&](int first, int rows, int skip, int available) {
        require(first >= a && first + available == b && rows <= 2 * Window,
                "window bounds");
        require(skip == 0 || skip == Window, "incomplete history");
        for (int d = 0; d < K; ++d)
          for (int i = skip; i < std::min(rows, available - 2 - d); ++i) {
            require(first + i == next[d]++, "missing or duplicate anchor");
            require(first + i + d + 2 < b, "target beyond mask");
            ++seen[d];
          }
      });
    });
    require(seen == targets(mask), "invalid normalization");
    for (int d = 0; d < K; ++d)
      require(seen[d] == size_t(std::max(0, n - 2 - d) + 3 - d), "wrong count");
  }
}

template <class T>
void dump(std::filesystem::path path, const T *src, size_t count) {
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<T> host(std::min<size_t>(1 << 20, count));
  while (count) {
    size_t n = std::min(count, host.size());
    gpu_check(
        cudaMemcpy(host.data(), src, sizeof(T) * n, cudaMemcpyDeviceToHost),
        "download test buffer");
    out.write(reinterpret_cast<const char *>(host.data()), sizeof(T) * n);
    count -= n;
    src += n;
  }
}

int main(int argc, char **argv) {
  const StepMetrics sample{101, 1, 202, {8063, 8054, 8045},
                           {0.75f, 1.f, 1.25f}, 0.875, 0.000505f};
  require(sample.log_line() ==
              "step=101 epoch=1 row=202 targets=8063,8054,8045 "
              "kl=0.75,1,1.25 loss=1 grad_norm=0.875 lr=0.000505",
          "MTP per-step log format");
  constexpr float peak = 1e-3f;
  const LearningRateSchedule constant{peak, peak, 0, 1000};
  require(constant(1) == peak && constant(1000) == peak, "disabled warm-up");
  const LearningRateSchedule warmup{peak, peak, 200, 1000};
  require(std::abs(warmup(1) - 5e-6f) < 1e-11f &&
              warmup(100) == peak / 2 && warmup(199) < peak &&
              warmup(200) == peak && warmup(201) == peak,
          "linear warm-up schedule");
  const LearningRateSchedule cosine{2e-5f, 2e-6f, 10, 14};
  require(std::abs(cosine(1) - 2e-6f) < 1e-11f && cosine(10) == 2e-5f &&
              std::abs(cosine(11) - 1.7363961e-5f) < 1e-11f &&
              std::abs(cosine(12) - 1.1e-5f) < 1e-11f &&
              std::abs(cosine(13) - 4.636039e-6f) < 1e-11f &&
              cosine(14) == 2e-6f,
          "cosine decay after warm-up");
  const LearningRateSchedule no_warmup{2e-5f, 2e-6f, 0, 5};
  require(no_warmup(1) == cosine(10) && no_warmup(2) == cosine(11) &&
              no_warmup(5) == cosine(14),
          "cosine decay from the first update");
  require(LearningRateSchedule{peak, 1e-5f, 0, 1}(1) == peak &&
              LearningRateSchedule{peak, 1e-5f, 10, 5}(5) == peak / 2 &&
              LearningRateSchedule{peak, 1e-5f, 10, 10}(10) == peak,
          "short runs preserve the peak and warm-up");
  windows();
  if (argc == 2 && std::string(argv[1]) == "--windows")
    return 0;
  auto path = std::getenv("RWKV_TEST_MODEL_PATH"),
       side = std::getenv("RWKV_TEST_MTP_PATH");
  if (!path || !side)
    return 77;
  Model model(path);
  auto m = model.state_tuning_model_view();
  require(m.channels == C && m.layers == Layers && m.vocab == V,
          "G1l 7.2B expected");
  constexpr int length = 16, plane = (length - 1) * C;
  int ids[length] = {0,  100, 201, 304, 500, 67, 13, 16,
                     45, 135, 6,   24,  17,  75, 1,  217};
  DeviceBuffer<bf16> features;
  features.resize(4 * plane, "test features");
  auto p = features.p;
  ForwardFeatures f{FirstTap,  SecondTap,     p,
                    p + plane, p + 2 * plane, p + 3 * plane};
  Executor ex(m, length, nullptr);
  DeviceBuffer<float> zero, weights;
  zero.resize(Layers * C * HeadSize, "initial");
  zero.zero("initial");
  ex.reset(zero.p);
  ex.prefill_features(m, ids, length - 1, f);
  Weights w(side);
  Drafter draft(w, m.head_weight_orig);
  std::vector<float> mask(length, 1.f);
  mask[7] = 0.5f;
  weights.resize(length, "mask");
  gpu_check(
      cudaMemcpy(weights.p, mask.data(), length * 4, cudaMemcpyHostToDevice),
      "mask");
  auto run = [&] {
    draft.reset();
    draft.train({{f, length - 2, 0, length, weights.p, 0}}, targets(mask));
    auto losses = draft.losses();
    for (float v : losses)
      require(v > 0 && std::isfinite(v), "invalid KL");
    return losses;
  };
  auto loss = run();
  if (argc == 2) {
    std::filesystem::path root(argv[1]);
    dump(root / "features", p, 4 * plane);
    std::ofstream out(root / "kl");
    for (float v : loss)
      out << v << '\n';
    for (auto &[key, e] : w.entries)
      dump(root / key, w.grad.p + e.offset, e.size);
  }
  std::vector<float> dep(C * MaxDepth);
  gpu_check(cudaMemcpy(dep.data(), w["dep"].g, dep.size() * 4,
                       cudaMemcpyDeviceToHost),
            "dep");
  for (int d = 0; d < MaxDepth; ++d) {
    auto start = dep.begin() + C * d;
    require(std::any_of(start, start + C, [](float v) { return v != 0; }) ==
                (d < K),
            "wrong trained depths");
  }
  require(w.update(1e-5f, 1, 1) > 0, "zero gradient");
  auto after = run();
  std::cout << "before=" << loss[0] << "," << loss[1] << "," << loss[2]
            << " after=" << after[0] << "," << after[1] << "," << after[2]
            << std::endl;
  require(after[0] + after[1] + after[2] < loss[0] + loss[1] + loss[2],
          "loss did not decrease");

  // Compare joint vs accumulated gradients at identical weights. Include a
  // replay prefix and a short lane with no depth-2 or depth-3 supervision.
  set_consistent_forward(true, true, 2048);
  const std::vector<DraftTile> group = {{f, 9, 2, 11, weights.p, 512},
                                        {f, 1, 0, 3, weights.p, 0},
                                        {f, 14, 0, 16, weights.p, 0}};
  const Counts counts{22, 19, 17};
  auto compare_run = [&](bool packed) {
    w.grad.zero("reset MTP gradient");
    draft.reset();
    if (packed)
      draft.train(group, counts);
    else
      for (const auto &t : group)
        draft.train({t}, counts);
    std::vector<float> gradients;
    for (auto key : {"dep", "attn.q_norm.weight", "attn.k_norm.weight",
                     "blk.ffn.x_k", "lf.0.weight", "lo.weight"}) {
      const auto &entry = w.entries.at(key);
      auto offset = gradients.size();
      gradients.resize(offset + entry.size);
      gpu_check(cudaMemcpy(gradients.data() + offset, w[key].g,
                           entry.size * sizeof(float), cudaMemcpyDeviceToHost),
                "read MTP gradients");
    }
    return std::make_pair(draft.losses(), gradients);
  };
  auto serial = compare_run(false), packed = compare_run(true);
  for (int d = 0; d < K; ++d)
    require(std::abs(serial.first[d] - packed.first[d]) < 1e-5f,
            "packed MTP KL mismatch");
  double error = 0, norm = 0;
  for (size_t i = 0; i < serial.second.size(); ++i) {
    double x = serial.second[i], diff = x - packed.second[i];
    error += diff * diff;
    norm += x * x;
  }
  std::cout << "packed MTP gradient relative L2=" << std::sqrt(error / norm)
            << std::endl;
  require(norm > 0 && std::sqrt(error / norm) < 1e-3,
          "packed MTP gradient mismatch");
}
