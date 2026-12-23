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
#include <random>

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

void test_attend_gpu() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    std::exit(77);

  auto check_case = [](int rows, int depth,
                       const std::vector<PackedRow> &host_layout,
                       bool check_cpu_ref) {
    std::mt19937 gen(42 + rows * 7 + depth * 13 + int(host_layout.size()));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto make_bf16 = [&](size_t n) {
      std::vector<bf16> v(n);
      for (auto &x : v)
        x = __float2bfloat16_rn(dist(gen));
      return v;
    };
    auto make_f32 = [&](size_t n) {
      std::vector<float> v(n);
      for (auto &x : v)
        x = dist(gen);
      return v;
    };

    const size_t q_elems = size_t(rows) * H * D;
    const size_t kv_elems = size_t(rows) * KV * D;
    auto h_qx = make_bf16(q_elems), h_gx = make_bf16(q_elems);
    auto h_yg = make_f32(q_elems);
    auto h_qg_init = make_f32(q_elems), h_gg_init = make_f32(q_elems);
    std::vector<bf16> h_kx[K], h_vx[K];
    std::vector<float> h_kg_init[K], h_vg_init[K];
    for (int d = 0; d <= depth; ++d) {
      h_kx[d] = make_bf16(kv_elems);
      h_vx[d] = make_bf16(kv_elems);
      h_kg_init[d] = make_f32(kv_elems);
      h_vg_init[d] = make_f32(kv_elems);
    }

    DeviceBuffer<bf16> d_qx, d_gx, d_yx, d_kx[K], d_vx[K];
    DeviceBuffer<float> d_qg, d_gg, d_yg, d_kg[K], d_vg[K], d_probs, d_scratch;
    DeviceBuffer<PackedRow> d_layout;
    d_qx.resize(q_elems, "qx");
    d_gx.resize(q_elems, "gx");
    d_yx.resize(q_elems, "yx");
    d_qg.resize(q_elems, "qg");
    d_gg.resize(q_elems, "gg");
    d_yg.resize(q_elems, "yg");
    d_probs.resize(size_t(rows) * H * Window, "probs");
    d_scratch.resize(attend_backward_scratch_elements(rows), "scratch");
    gpu_check(cudaMemcpy(d_qx.p, h_qx.data(), q_elems * 2,
                         cudaMemcpyHostToDevice),
              "qx");
    gpu_check(cudaMemcpy(d_gx.p, h_gx.data(), q_elems * 2,
                         cudaMemcpyHostToDevice),
              "gx");
    gpu_check(cudaMemcpy(d_yg.p, h_yg.data(), q_elems * 4,
                         cudaMemcpyHostToDevice),
              "yg");
    const PackedRow *layout_ptr = nullptr;
    if (!host_layout.empty()) {
      d_layout.resize(host_layout.size(), "layout");
      gpu_check(cudaMemcpy(d_layout.p, host_layout.data(),
                           host_layout.size() * sizeof(PackedRow),
                           cudaMemcpyHostToDevice),
                "layout");
      layout_ptr = d_layout.p;
    }

    Branch branch{};
    for (int d = 0; d <= depth; ++d) {
      d_kx[d].resize(kv_elems, "kx");
      d_vx[d].resize(kv_elems, "vx");
      d_kg[d].resize(kv_elems, "kg");
      d_vg[d].resize(kv_elems, "vg");
      gpu_check(cudaMemcpy(d_kx[d].p, h_kx[d].data(), kv_elems * 2,
                           cudaMemcpyHostToDevice),
                "kx");
      gpu_check(cudaMemcpy(d_vx[d].p, h_vx[d].data(), kv_elems * 2,
                           cudaMemcpyHostToDevice),
                "vx");
      branch.key[d] = {d_kx[d].p, d_kg[d].p};
      branch.value[d] = {d_vx[d].p, d_vg[d].p};
    }

    auto run_once = [&]() {
      gpu_check(cudaMemcpy(d_qg.p, h_qg_init.data(), q_elems * 4,
                           cudaMemcpyHostToDevice),
                "qg init");
      gpu_check(cudaMemcpy(d_gg.p, h_gg_init.data(), q_elems * 4,
                           cudaMemcpyHostToDevice),
                "gg init");
      for (int d = 0; d <= depth; ++d) {
        gpu_check(cudaMemcpy(d_kg[d].p, h_kg_init[d].data(), kv_elems * 4,
                             cudaMemcpyHostToDevice),
                  "kg init");
        gpu_check(cudaMemcpy(d_vg[d].p, h_vg_init[d].data(), kv_elems * 4,
                             cudaMemcpyHostToDevice),
                  "vg init");
      }
      Tensor qt{d_qx.p, d_qg.p}, gt{d_gx.p, d_gg.p}, yt{d_yx.p, d_yg.p};
      attend(false, rows, depth, branch, qt, gt, yt, d_probs.p, layout_ptr);
      attend(true, rows, depth, branch, qt, gt, yt, d_probs.p, layout_ptr,
             d_scratch.p);
      gpu_check(cudaDeviceSynchronize(), "attend sync");
    };

    run_once();
    std::vector<bf16> y0(q_elems);
    std::vector<float> qg0(q_elems), gg0(q_elems), kg0[K], vg0[K];
    gpu_check(cudaMemcpy(y0.data(), d_yx.p, q_elems * 2, cudaMemcpyDeviceToHost),
              "y0");
    gpu_check(
        cudaMemcpy(qg0.data(), d_qg.p, q_elems * 4, cudaMemcpyDeviceToHost),
        "qg0");
    gpu_check(
        cudaMemcpy(gg0.data(), d_gg.p, q_elems * 4, cudaMemcpyDeviceToHost),
        "gg0");
    for (int d = 0; d <= depth; ++d) {
      kg0[d].resize(kv_elems);
      vg0[d].resize(kv_elems);
      gpu_check(cudaMemcpy(kg0[d].data(), d_kg[d].p, kv_elems * 4,
                           cudaMemcpyDeviceToHost),
                "kg0");
      gpu_check(cudaMemcpy(vg0[d].data(), d_vg[d].p, kv_elems * 4,
                           cudaMemcpyDeviceToHost),
                "vg0");
    }

    // Second run must be bit-identical (zero atomic non-determinism).
    run_once();
    std::vector<float> qg1(q_elems), gg1(q_elems), tmp(kv_elems);
    gpu_check(
        cudaMemcpy(qg1.data(), d_qg.p, q_elems * 4, cudaMemcpyDeviceToHost),
        "qg1");
    gpu_check(
        cudaMemcpy(gg1.data(), d_gg.p, q_elems * 4, cudaMemcpyDeviceToHost),
        "gg1");
    require(qg0 == qg1 && gg0 == gg1, "attend dQ/dGate not bit-deterministic");
    for (int d = 0; d <= depth; ++d) {
      gpu_check(cudaMemcpy(tmp.data(), d_kg[d].p, kv_elems * 4,
                           cudaMemcpyDeviceToHost),
                "kg1");
      require(tmp == kg0[d], "attend dK not bit-deterministic");
      gpu_check(cudaMemcpy(tmp.data(), d_vg[d].p, kv_elems * 4,
                           cudaMemcpyDeviceToHost),
                "vg1");
      require(tmp == vg0[d], "attend dV not bit-deterministic");
    }

    if (!check_cpu_ref)
      return;

    std::vector<double> ref_qg(h_qg_init.begin(), h_qg_init.end());
    std::vector<double> ref_gg(h_gg_init.begin(), h_gg_init.end());
    std::vector<double> ref_kg[K], ref_vg[K];
    for (int d = 0; d <= depth; ++d) {
      ref_kg[d].assign(h_kg_init[d].begin(), h_kg_init[d].end());
      ref_vg[d].assign(h_vg_init[d].begin(), h_vg_init[d].end());
    }
    const double inv_sqrt_d = 1.0 / std::sqrt(double(D));
    for (int t = 0; t < rows; ++t) {
      const int begin = std::max(host_layout.empty() ? 0 : host_layout[t].begin,
                                 t + depth + 1 - Window);
      const int len = t + depth + 1 - begin;
      for (int h = 0; h < H; ++h) {
        const size_t base = (size_t(t) * H + h) * D;
        std::vector<double> sc(len), pr(len), dp(len), ds(len);
        double mx = -1e30;
        for (int i = 0; i < len; ++i) {
          const int pos = begin + i, d = std::max(0, pos - t);
          const size_t j = (size_t(std::min(t, pos)) * KV + h / Group) * D;
          double dot = 0;
          for (int c = 0; c < D; ++c)
            dot += double(__bfloat162float(h_kx[d][j + c])) *
                   double(__bfloat162float(h_qx[base + c]));
          sc[i] = dot;
          mx = std::max(mx, dot);
        }
        double den = 0;
        for (int i = 0; i < len; ++i) {
          pr[i] = std::exp((sc[i] - mx) * inv_sqrt_d);
          den += pr[i];
        }
        for (int i = 0; i < len; ++i)
          pr[i] /= den;
        std::vector<double> out(D, 0.0), dy(D), sig(D);
        for (int c = 0; c < D; ++c) {
          sig[c] = 1.0 / (1.0 + std::exp(-double(__bfloat162float(h_gx[base + c]))));
          dy[c] = double(h_yg[base + c]) * sig[c];
        }
        for (int i = 0; i < len; ++i) {
          const int pos = begin + i, d = std::max(0, pos - t);
          const size_t j = (size_t(std::min(t, pos)) * KV + h / Group) * D;
          double d_p = 0;
          for (int c = 0; c < D; ++c) {
            const double vv = double(__bfloat162float(h_vx[d][j + c]));
            out[c] += pr[i] * vv;
            d_p += vv * dy[c];
          }
          dp[i] = d_p;
        }
        double p_dot = 0;
        for (int i = 0; i < len; ++i)
          p_dot += pr[i] * dp[i];
        for (int i = 0; i < len; ++i)
          ds[i] = pr[i] * (dp[i] - p_dot) * inv_sqrt_d;
        for (int c = 0; c < D; ++c) {
          const float got_y = __bfloat162float(y0[base + c]);
          const float exp_y = __bfloat162float(__float2bfloat16_rn(float(out[c] * sig[c])));
          require(std::abs(got_y - exp_y) <= 2e-2f, "attend forward mismatch");
          ref_gg[base + c] += out[c] * dy[c] * (1.0 - sig[c]);
        }
        for (int i = 0; i < len; ++i) {
          const int pos = begin + i, d = std::max(0, pos - t);
          const size_t j = (size_t(std::min(t, pos)) * KV + h / Group) * D;
          for (int c = 0; c < D; ++c) {
            ref_qg[base + c] += ds[i] * double(__bfloat162float(h_kx[d][j + c]));
            ref_kg[d][j + c] += ds[i] * double(__bfloat162float(h_qx[base + c]));
            ref_vg[d][j + c] += pr[i] * dy[c];
          }
        }
      }
    }
    auto check_vec = [](const std::vector<float> &got,
                        const std::vector<double> &ref, const char *label) {
      double err2 = 0, norm2 = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double diff = double(got[i]) - ref[i];
        err2 += diff * diff;
        norm2 += ref[i] * ref[i];
        require(std::abs(diff) < 1e-4 + 1e-4 * std::abs(ref[i]), label);
      }
      require(norm2 > 0 && std::sqrt(err2 / norm2) < 1e-5, label);
    };
    check_vec(qg0, ref_qg, "attend dQ mismatch");
    check_vec(gg0, ref_gg, "attend dGate mismatch");
    for (int d = 0; d <= depth; ++d) {
      check_vec(kg0[d], ref_kg[d], "attend dK mismatch");
      check_vec(vg0[d], ref_vg[d], "attend dV mismatch");
    }
  };

  std::vector<PackedRow> packed_small;
  for (int seg : {5, 1, 13}) {
    const int begin = int(packed_small.size());
    for (int i = 0; i < seg; ++i)
      packed_small.push_back({begin, i});
  }
  for (int depth = 0; depth < K; ++depth) {
    check_case(19, depth, {}, true);
    check_case(int(packed_small.size()), depth, packed_small, true);
  }
  // Exercise sliding-window wraparound (rows > Window) and packed boundary.
  std::vector<PackedRow> packed_long;
  for (int seg : {Window + 15, 22}) {
    const int begin = int(packed_long.size());
    for (int i = 0; i < seg; ++i)
      packed_long.push_back({begin, i});
  }
  check_case(Window + 25, 2, {}, false);
  check_case(int(packed_long.size()), 2, packed_long, false);
  std::cout << "MTP sliding attention forward/backward exact & deterministic passed\n";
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
  if (argc == 2 && std::string(argv[1]) == "--attention") {
    test_attend_gpu();
    return 0;
  }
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
