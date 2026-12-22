#include "bf16_model_fixture.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/runtime/rwkv_nora.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
using rwkv_bf16_training::DeviceBuffer;
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> void upload(DeviceBuffer<T> &d, const std::vector<T> &h) {
  d.resize(h.size(), "NoRA test");
  check(
      cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> read(const DeviceBuffer<T> &d) {
  std::vector<T> h(d.n);
  check(
      cudaMemcpy(h.data(), d.p, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
void near(double a, double b, double tol, const char *label = "NoRA mismatch") {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol)
    throw std::runtime_error(std::string(label) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}
void numerical(int rows, int in, int out, int rank) {
  std::vector<bf16> x(rows * in), a(rank * in), b(out * rank), g(rows * out),
      y(rows * out), dx(rows * in);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = to_bf16(.1f * std::sin(i * .17f));
  for (size_t i = 0; i < a.size(); ++i)
    a[i] = to_bf16(.1f * std::cos(i * .31f));
  for (size_t i = 0; i < b.size(); ++i)
    b[i] = to_bf16(.1f * std::sin(i * .21f));
  for (size_t i = 0; i < g.size(); ++i)
    g[i] = to_bf16(.1f * std::cos(i * .11f));
  for (auto &v : y)
    v = to_bf16(.01f);
  for (auto &v : dx)
    v = to_bf16(.02f);
  DeviceBuffer<bf16> X, A, B, G, Y, DX;
  DeviceBuffer<float> S, DS, DA, DB;
  upload(X, x);
  upload(A, a);
  upload(B, b);
  upload(G, g);
  upload(Y, y);
  upload(DX, dx);
  S.resize(rows * rank, "S");
  DS.resize(rows * rank, "DS");
  upload(DA, std::vector<float>(a.size(), .03f));
  upload(DB, std::vector<float>(b.size(), .04f));
  rwkv_bf16_miss::Linear w{in, out, rank, 1, B.p, DB.p, A.p, DA.p};
  rwkv_bf16_miss::forward(nullptr, rows, w, X.p, Y.p, S.p);
  rwkv_bf16_nora::backward(nullptr, rows, w, X.p, S.p, G.p, DX.p, DS.p);
  auto yy = read(Y), ddx = read(DX);
  auto da = read(DA), db = read(DB);
  // Independent double-precision reference of the full BA product and its
  // derivatives; includes nonzero base dX and accumulated parameter gradients.
  std::vector<double> s(rows * rank), ds(rows * rank);
  for (int t = 0; t < rows; ++t)
    for (int j = 0; j < rank; ++j) {
      for (int k = 0; k < in; ++k)
        s[t * rank + j] +=
            double(to_float(x[t * in + k])) * to_float(a[j * in + k]);
      for (int o = 0; o < out; ++o)
        ds[t * rank + j] +=
            double(to_float(g[t * out + o])) * to_float(b[o * rank + j]);
    }
  for (int t = 0; t < rows; ++t) {
    for (int o = 0; o < out; ++o) {
      double v = to_float(y[t * out + o]);
      for (int j = 0; j < rank; ++j)
        v += s[t * rank + j] * to_float(b[o * rank + j]);
      near(to_float(yy[t * out + o]), v, 1e-5 + std::abs(v) * .004);
    }
    for (int k = 0; k < in; ++k) {
      double v = to_float(dx[t * in + k]);
      for (int j = 0; j < rank; ++j)
        v += ds[t * rank + j] * to_float(a[j * in + k]);
      near(to_float(ddx[t * in + k]), v, 1e-5 + std::abs(v) * .004);
    }
  }
  for (int j = 0; j < rank; ++j) {
    for (int k = 0; k < in; ++k) {
      double v = .03f;
      for (int t = 0; t < rows; ++t)
        v += ds[t * rank + j] * to_float(x[t * in + k]);
      near(da[j * in + k], v, 2e-6);
    }
    for (int o = 0; o < out; ++o) {
      double v = .04f;
      for (int t = 0; t < rows; ++t)
        v += s[t * rank + j] * to_float(g[t * out + o]);
      near(db[o * rank + j], v, 2e-6);
    }
  }
  // Same values fit exactly in FP16; verify separate and scratch-free paths.
  auto halfs = [](const auto &v) {
    std::vector<half> h;
    for (auto e : v)
      h.push_back(__float2half(to_float(e)));
    return h;
  };
  DeviceBuffer<half> HX, HA, HB, HY, HF;
  upload(HX, halfs(x));
  upload(HA, halfs(a));
  upload(HB, halfs(b));
  upload(HY, halfs(y));
  upload(HF, halfs(y));
  rwkv7_miss::Linear hw{in, out, rank, 1, HB.p, HA.p};
  rwkv7_miss::forward(nullptr, rows, hw, HX.p, HY.p, S.p);
  rwkv7_miss::forward(nullptr, rows, hw, HX.p, HF.p);
  auto hy = read(HY), hf = read(HF);
  for (size_t i = 0; i < hy.size(); ++i) {
    double v = to_float(y[i]);
    for (int j = 0; j < rank; ++j)
      v += s[(i / out) * rank + j] * to_float(b[(i % out) * rank + j]);
    near(__half2float(hy[i]), v, 1e-6 + std::abs(v) * .0006);
    near(__half2float(hf[i]), v, 1e-6 + std::abs(v) * .0006);
  }
}

void frozen_a_and_graph_safety() {
  using namespace rwkv_bf16_training;
  // 1. Frozen-A (--lr-a-mult 0) must not compute or leak A gradients across
  // single-GPU steps, and grad_norm must reflect only trainable B gradients.
  {
    Bf16ModelFixture fx(2);
    auto view = fx.view;
    Json::Value cfg;
    cfg["base_fingerprint"] = "fixture";
    cfg["method"] = "nora";
    cfg["initialization"] = "nora_init";
    cfg["lora_init"] = "ortho";
    cfg["lr_a_mult"] = 0.0f;
    cfg["adam_eps"] = 1.0e-10f;
    rwkv_bf16_miss::Trainer trainer(view, 8, 8.0f, "all", 16, cfg, nullptr);
    for (const auto &blk : view.blocks)
      for (const auto &lin : blk.miss)
        if (lin.gradient_a != nullptr)
          throw std::runtime_error("frozen A must leave gradient_a null");

    Executor exec(view, 16, nullptr);
    trainer.bind_tapes(exec.tapes());
    DeviceBuffer<float> init_state;
    init_state.resize(size_t(view.layers) * view.heads * 4096, "init state");
    init_state.zero("zero init state");

    std::vector<int> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> weights(tokens.size(), 1.0f);
    weights[0] = 0.0f;

    auto read_all_a = [&] {
      std::vector<bf16> out;
      for (const auto &blk : view.blocks)
        for (const auto &lin : blk.miss) {
          std::vector<bf16> h(size_t(lin.rank) * lin.in);
          check(cudaMemcpy(h.data(), lin.a, h.size() * sizeof(bf16),
                           cudaMemcpyDeviceToHost));
          out.insert(out.end(), h.begin(), h.end());
        }
      return out;
    };
    const auto a_before = read_all_a();

    for (uint64_t step = 1; step <= 3; ++step) {
      // Deliberately omit zero_gradient() to match single-GPU rwkv_nora_tune.
      exec.backward(view, tokens, weights, init_state.p, tokens.size() - 1);
      // Verify grad_norm matches B-only gradient norm and A grads remain zero.
      double b_norm_sq = 0.0;
      std::vector<float> all_grad(trainer.gradient_size());
      check(cudaMemcpy(all_grad.data(), trainer.gradient_data(),
                       all_grad.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
      double total_norm_sq = 0.0;
      for (float g : all_grad)
        total_norm_sq += double(g) * g;
      for (const auto &blk : view.blocks)
        for (const auto &lin : blk.miss) {
          std::vector<float> gb(size_t(lin.out) * lin.rank);
          check(cudaMemcpy(gb.data(), lin.gradient, gb.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
          for (float g : gb)
            b_norm_sq += double(g) * g;
        }
      near(std::sqrt(total_norm_sq), std::sqrt(b_norm_sq), 1e-5,
           "frozen-A grad buffer must contain zero A gradients");
      const double gn = trainer.update(1e-3f, step, 1.0f);
      near(gn, std::sqrt(b_norm_sq), 1e-5,
           "frozen-A update grad_norm must match B-only norm");
      if (gn <= 0.0)
        throw std::runtime_error("expected nonzero B gradient norm");
    }
    const auto a_after = read_all_a();
    if (a_before.size() != a_after.size() ||
        std::memcmp(a_before.data(), a_after.data(),
                    a_before.size() * sizeof(bf16)) != 0)
      throw std::runtime_error("frozen A weights mutated under lr_a_mult=0");
  }

  // 2. CUDA BatchDecoder Graph safety when NoRA thread-local scratch grows
  // between captured graphs, and GraphKey isolation for subset targets.
  {
    set_consistent_forward(false);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream));
    try {
      Bf16ModelFixture fx(2);
      auto view_a = fx.view;
      Json::Value cfg;
      cfg["base_fingerprint"] = "fixture";
      cfg["method"] = "nora";
      cfg["initialization"] = "nora_init";
      // Use subset target "att.key.weight" (neither miss[0] nor miss[5]) to
      // also test full-target GraphKey hashing.
      rwkv_bf16_miss::Trainer tr1(view_a, 8, 8.0f, "att.key.weight", 64, cfg,
                                  stream);
      auto view_b = fx.view;
      rwkv_bf16_miss::Trainer tr2(view_b, 8, 8.0f, "att.key.weight", 64, cfg,
                                  stream);
      // Give tr1 and tr2 distinct nonzero B weights so their logits diverge.
      auto fill_nonzero_b = [&](rwkv_bf16_miss::Trainer &tr,
                                FrozenModelView &mv, float val) {
        DeviceBuffer<float> tmp_init;
        tmp_init.resize(size_t(mv.layers) * mv.heads * 4096, "tmp init");
        tmp_init.zero("zero tmp init");
        Executor ex(mv, 16, stream);
        tr.bind_tapes(ex.tapes());
        std::vector<int> toks = {1, 2, 3, 4, 5, 6};
        std::vector<float> wts = {0.f, val, val, val, val, val};
        ex.backward(mv, toks, wts, tmp_init.p, 5);
        tr.update(0.05f, 1, 0.0f);
      };
      fill_nonzero_b(tr1, view_a, 1.0f);
      fill_nonzero_b(tr2, view_b, -1.0f);

      auto snap_a = view_a;
      auto buf_a = tr1.snapshot(snap_a);
      auto snap_b = view_b;
      auto buf_b = tr2.snapshot(snap_b);

      // Verify snapshot packs non-aliasing d_twice/a_twice inside buf_a when
      // fast_bf16 is off so actor inference can reuse Tensor Core repeated factors
      // without racing subsequent trainer updates.
      if (!rwkv_bf16_nora::fast_bf16_enabled()) {
        int checked = 0;
        for (int idx = 0; idx < rwkv_bf16_miss::TargetCount; ++idx) {
          const auto &lin_a = snap_a.blocks[0].miss[idx];
          const auto &orig_a = view_a.blocks[0].miss[idx];
          if (!lin_a.d) continue;
          ++checked;
          if (!lin_a.d_twice || !lin_a.a_twice)
            throw std::runtime_error("expected snapshot to populate d_twice/a_twice");
          if (lin_a.d_twice == orig_a.d_twice || lin_a.a_twice == orig_a.a_twice)
            throw std::runtime_error("snapshot d_twice/a_twice must not alias trainer buffer");
          if (lin_a.d_twice < buf_a.p || lin_a.d_twice >= buf_a.p + buf_a.n ||
              lin_a.a_twice < buf_a.p || lin_a.a_twice >= buf_a.p + buf_a.n)
            throw std::runtime_error("snapshot d_twice/a_twice out of snapshot buffer bounds");
        }
        if (checked == 0)
          throw std::runtime_error("expected at least one active adapter target in snapshot");
      }

      DeviceBuffer<float> init_state;
      init_state.resize(size_t(snap_a.layers) * snap_a.heads * 4096, "init");
      init_state.zero("zero init");
      Executor eager(snap_a, 64, stream);
      BatchDecoder dec(snap_a, 4, stream);

      // Capture CUDA Graph at B=1 (warm, capture, launch).
      dec.reset_rows(1);
      eager.reset(init_state.p);
      dec.load(0, eager.state().p, eager.shifts().p);
      int tok1 = 7;
      for (int s = 0; s < 3; ++s) {
        tok1 = 7 + s;
        dec.forward(snap_a, &tok1);
      }

      // Grow thread-local NoRA scratch via larger prefill & B=4 decode so
      // previously captured B=1 scratch pointers are freed/reallocated.
      const uint64_t gen_before = rwkv_bf16_nora::scratch_generation();
      std::vector<int> long_prompt(64, 9);
      eager.reset(init_state.p);
      eager.prefill(snap_a, long_prompt.data(), int(long_prompt.size()),
                    LogitsMode::Last);
      dec.reset_rows(4);
      for (int r = 0; r < 4; ++r)
        dec.load(r, eager.state().p, eager.shifts().p);
      std::vector<int> toks4 = {10, 11, 12, 13};
      dec.forward(snap_a, toks4.data());
      if (rwkv_bf16_nora::scratch_generation() <= gen_before)
        throw std::runtime_error(
            "expected NoRA scratch_generation() to advance on 64-row prefill");

      // Return to B=1 on snap_a and compare against eager reference.
      dec.reset_rows(1);
      eager.reset(init_state.p);
      dec.load(0, eager.state().p, eager.shifts().p);
      int t_check = 15;
      dec.forward(snap_a, &t_check);
      auto dec_a = dec.logits();
      eager.forward(snap_a, &t_check, 1, LogitsMode::Last);
      auto ref_a = eager.last_logits();
      for (size_t i = 0; i < ref_a.size(); ++i)
        near(dec_a[i], ref_a[i], 2e-2, "BatchDecoder B=1 after scratch growth");

      // Capture B=1 graph for snap_a, then switch to subset-target snap_b:
      // GraphKey must distinguish snap_b (targets=key) from snap_a!
      for (int s = 0; s < 2; ++s)
        dec.forward(snap_a, &t_check);
      eager.reset(init_state.p);
      dec.load(0, eager.state().p, eager.shifts().p);
      dec.forward(snap_b, &t_check);
      auto dec_b = dec.logits();
      eager.forward(snap_b, &t_check, 1, LogitsMode::Last);
      auto ref_b = eager.last_logits();
      double diff_ab = 0.0;
      for (size_t i = 0; i < ref_b.size(); ++i) {
        near(dec_b[i], ref_b[i], 2e-2, "subset-target GraphKey isolation");
        diff_ab = std::max(diff_ab, std::abs(double(ref_a[i]) - double(ref_b[i])));
      }
      if (diff_ab < 1e-3)
        throw std::runtime_error("expected distinct logits between snap_a/snap_b");

      // Mutate tr1 weights after snapshot and confirm snap_a logits stay unchanged.
      fill_nonzero_b(tr1, view_a, 5.0f);
      eager.reset(init_state.p);
      eager.forward(snap_a, &t_check, 1, LogitsMode::Last);
      auto ref_a_after_mutate = eager.last_logits();
      for (size_t i = 0; i < ref_a.size(); ++i)
        near(ref_a_after_mutate[i], ref_a[i], 1e-6, "snapshot isolation after trainer update");
      check(cudaStreamDestroy(stream));
    } catch (...) {
      (void)cudaStreamDestroy(stream);
      throw;
    }
  }
}
int main() {
  try {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n)
      return 77;
    numerical(1, 67, 35, 1);
    numerical(17, 67, 35, 16);
    numerical(17, 257, 259, 16); // optimized projections, including partial tiles
    numerical(33, 19, 37, 32);
    numerical(3, 7, 5, 1024);
    frozen_a_and_graph_safety();
    std::cout << "NoRA forward/dA/dB/dX, FP16 inference, frozen-A, and BatchDecoder graph safety passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
