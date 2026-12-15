#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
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
    draft.train(f, length - 2, 0, length, weights.p, targets(mask), 0);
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
}
