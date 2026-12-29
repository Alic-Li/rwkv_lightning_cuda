#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "rwkv7_fast_v4_kernels.cuh"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "test_common.hpp"

namespace {

using rwkv7_fast_v4::DeviceBuffer;
using rwkv_test::copy_device_buffer;
using rwkv_test::copy_host_to_device;
using rwkv_test::require_cuda;

constexpr int N = 64;

void cpu_wkv7_fp64(
    int B, int T, int H,
    std::vector<double>& state,
    const std::vector<half>& r,
    const std::vector<half>& w,
    const std::vector<half>* w0,
    const std::vector<half>& k,
    const std::vector<half>& v,
    const std::vector<half>& a,
    const std::vector<half>& b,
    std::vector<double>& y) {
  const int C = H * N;
  y.assign(static_cast<size_t>(B) * T * C, 0.0);
  const double nexp_half = -std::exp(-0.5);
  for (int b_id = 0; b_id < B; ++b_id) {
    for (int h = 0; h < H; ++h) {
      double* S = state.data() + (static_cast<size_t>(b_id) * H + h) * N * N;
      for (int tt = 0; tt < T; ++tt) {
        const size_t base = (static_cast<size_t>(b_id) * T + tt) * C + h * N;
        double rv[N], dv[N], kv[N], vv[N], av[N], bv[N];
        for (int j = 0; j < N; ++j) {
          rv[j] = __half2float(r[base + j]);
          double wv = __half2float(w[base + j]);
          if (w0) wv += __half2float((*w0)[h * N + j]);
          dv[j] = std::exp(nexp_half / (1.0 + std::exp(-wv)));
          kv[j] = __half2float(k[base + j]);
          vv[j] = __half2float(v[base + j]);
          av[j] = __half2float(a[base + j]);
          bv[j] = __half2float(b[base + j]);
        }
        double sa[N];
        for (int i = 0; i < N; ++i) {
          double acc = 0.0;
          for (int j = 0; j < N; ++j) acc += av[j] * S[j * N + i];
          sa[i] = acc;
        }
        for (int j = 0; j < N; ++j) {
          for (int i = 0; i < N; ++i) {
            S[j * N + i] = S[j * N + i] * dv[j] + sa[i] * bv[j] + kv[j] * vv[i];
          }
        }
        for (int i = 0; i < N; ++i) {
          double acc = 0.0;
          for (int j = 0; j < N; ++j) acc += rv[j] * S[j * N + i];
          y[base + i] = acc;
        }
      }
    }
  }
}

struct ErrStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cos_sim = 1.0;
};

ErrStats compare_h_vs_d(const std::vector<half>& got, const std::vector<double>& ref) {
  ErrStats s;
  double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = __half2float(got[i]);
    const double r = ref[i];
    if (!std::isfinite(g)) throw std::runtime_error("non-finite output detected at index " + std::to_string(i));
    const double d = std::abs(g - r);
    if (d > s.max_abs) s.max_abs = d;
    diff2 += d * d;
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  s.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
  s.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
  return s;
}

void run_parity_case(
    const std::string& name, int B, int T, int H,
    bool use_w0, bool nonzero_init_state, bool extreme_decay, unsigned seed) {
  const int C = H * N;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist_unit(-0.4f, 0.4f);
  std::uniform_real_distribution<float> dist_w(extreme_decay ? 3.0f : -2.0f, extreme_decay ? 6.0f : 2.0f);
  std::uniform_real_distribution<float> dist_bk(extreme_decay ? -8.0f : -0.35f, extreme_decay ? 8.0f : 0.35f);

  const size_t total = static_cast<size_t>(B) * T * C;
  const size_t state_n = static_cast<size_t>(B) * C * N;
  std::vector<half> r(total), w(total), k(total), v(total), a(total), b(total), w0(C);
  std::vector<half> init_s_h(state_n, __float2half(0.0f));
  std::vector<double> ref_s(state_n, 0.0);

  for (size_t i = 0; i < total; ++i) {
    r[i] = __float2half(dist_unit(rng));
    w[i] = __float2half(dist_w(rng));
    k[i] = __float2half(dist_bk(rng));
    v[i] = __float2half(dist_unit(rng));
    // RWKV-7: a = -kk (unit-norm-ish per head), b = kk * iclr (small)
    const float kk = dist_unit(rng) * 0.25f;
    a[i] = __float2half(-kk);
    b[i] = __float2half(extreme_decay ? (dist_bk(rng) * 0.12f) : (kk * 0.35f));
  }
  for (int i = 0; i < C; ++i) {
    w0[i] = __float2half(use_w0 ? dist_unit(rng) : 0.0f);
  }
  if (nonzero_init_state) {
    for (size_t i = 0; i < state_n; ++i) {
      const float sv = dist_unit(rng) * 0.5f;
      init_s_h[i] = __float2half(sv);
      ref_s[i] = __half2float(init_s_h[i]);
    }
  }

  std::vector<double> ref_y;
  cpu_wkv7_fp64(B, T, H, ref_s, r, w, use_w0 ? &w0 : nullptr, k, v, a, b, ref_y);

  DeviceBuffer<half> d_s, d_r, d_w, d_w0, d_k, d_v, d_a, d_b, d_y;
  DeviceBuffer<int> d_elapsed;
  copy_host_to_device(init_s_h, d_s, "s", "s");
  copy_host_to_device(r, d_r, "r", "r");
  copy_host_to_device(w, d_w, "w", "w");
  copy_host_to_device(w0, d_w0, "w0", "w0");
  copy_host_to_device(k, d_k, "k", "k");
  copy_host_to_device(v, d_v, "v", "v");
  copy_host_to_device(a, d_a, "a", "a");
  copy_host_to_device(b, d_b, "b", "b");
  d_y.resize(total, "y");
  copy_host_to_device(std::vector<int>(B, 0), d_elapsed, "e", "e");

  if (use_w0) {
    rwkv7_wkv_fp16_seq_w0_launch(nullptr, B, T, C, H, d_s.p, d_r.p, d_w.p, d_w0.p, d_k.p, d_v.p, d_a.p, d_b.p, d_y.p, d_elapsed.p);
  } else {
    rwkv7_wkv_fp16_seq_launch(nullptr, B, T, C, H, d_s.p, d_r.p, d_w.p, d_k.p, d_v.p, d_a.p, d_b.p, d_y.p, d_elapsed.p);
  }
  require_cuda(cudaDeviceSynchronize(), "sync");

  auto got_y = copy_device_buffer(d_y, "copy y");
  auto got_s = copy_device_buffer(d_s, "copy s");
  auto ey = compare_h_vs_d(got_y, ref_y);
  auto es = compare_h_vs_d(got_s, ref_s);

  std::cout << std::left << std::setw(26) << name
            << " | Y: rel_l2=" << std::scientific << std::setprecision(3) << ey.rel_l2
            << " cos=" << std::fixed << std::setprecision(6) << ey.cos_sim
            << " max=" << std::scientific << std::setprecision(2) << ey.max_abs
            << " | S: rel_l2=" << std::scientific << std::setprecision(3) << es.rel_l2
            << " cos=" << std::fixed << std::setprecision(6) << es.cos_sim << "\n";

  TEST_CHECK(ey.cos_sim > 0.9999);
  TEST_CHECK(es.cos_sim > 0.9999);
  TEST_CHECK(ey.rel_l2 < 5e-3);
  TEST_CHECK(es.rel_l2 < 5e-3);
}

void run_fused_dplr_parity_case(const std::string& name, int B, int T, int H, unsigned seed) {
  const int C = H * N;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  std::uniform_real_distribution<float> dist_w(-2.0f, 2.0f);
  const size_t total = static_cast<size_t>(B) * T * C;
  const size_t state_n = static_cast<size_t>(B) * C * N;
  auto gen = [&](size_t n, std::uniform_real_distribution<float>& d) {
    std::vector<half> out(n);
    for (auto& v : out) v = __float2half(d(rng));
    return out;
  };
  auto r = gen(total, dist), w12 = gen(total, dist_w), k = gen(total, dist),
       a12 = gen(total, dist), v = gen(total, dist), g = gen(total, dist);
  auto w0 = gen(C, dist), k_k = gen(C, dist), a0 = gen(C, dist), k_a = gen(C, dist),
       r_k = gen(C, dist), lnw = gen(C, dist), lnb = gen(C, dist);
  auto init_s = gen(state_n, dist);

  DeviceBuffer<half> d_r, d_w12, d_w0, d_k, d_kk, d_a0, d_a12, d_ka, d_v, d_rk, d_lnw, d_lnb, d_g;
  DeviceBuffer<half> d_s_ref, d_s_fus, d_k2, d_neg_kk, d_kka, d_y_ref, d_y2_ref, d_y2_fus;
  DeviceBuffer<int> d_elapsed;
  copy_host_to_device(r, d_r, "r", "r");
  copy_host_to_device(w12, d_w12, "w12", "w12");
  copy_host_to_device(w0, d_w0, "w0", "w0");
  copy_host_to_device(k, d_k, "k", "k");
  copy_host_to_device(k_k, d_kk, "kk", "kk");
  copy_host_to_device(a0, d_a0, "a0", "a0");
  copy_host_to_device(a12, d_a12, "a12", "a12");
  copy_host_to_device(k_a, d_ka, "ka", "ka");
  copy_host_to_device(v, d_v, "v", "v");
  copy_host_to_device(r_k, d_rk, "rk", "rk");
  copy_host_to_device(lnw, d_lnw, "lnw", "lnw");
  copy_host_to_device(lnb, d_lnb, "lnb", "lnb");
  copy_host_to_device(g, d_g, "g", "g");
  copy_host_to_device(init_s, d_s_ref, "s_ref", "s_ref");
  copy_host_to_device(init_s, d_s_fus, "s_fus", "s_fus");
  copy_host_to_device(std::vector<int>(B, 0), d_elapsed, "e", "e");
  d_k2.resize(total, "k2");
  d_neg_kk.resize(total, "neg_kk");
  d_kka.resize(total, "kka");
  d_y_ref.resize(total, "y_ref");
  d_y2_ref.resize(total, "y2_ref");
  d_y2_fus.resize(total, "y2_fus");

  // Unfused reference (kk_a_gate + chunk_dplr + lnx_rkvres_xg)
  rwkv7_tmix_kk_a_gate_launch(nullptr, B, T, C, H, d_k.p, d_kk.p, d_a0.p, d_a12.p, d_ka.p, d_k2.p, d_neg_kk.p, d_kka.p);
  rwkv7_wkv_fp16_seq_w0_launch(nullptr, B, T, C, H, d_s_ref.p, d_r.p, d_w12.p, d_w0.p, d_k2.p, d_v.p, d_neg_kk.p, d_kka.p, d_y_ref.p, d_elapsed.p);
  rwkv7_tmix_lnx_rkvres_xg_launch(nullptr, B, T, C, H, d_y_ref.p, d_r.p, d_k2.p, d_v.p, d_rk.p, d_lnw.p, d_lnb.p, d_g.p, d_y2_ref.p);

  // 4-in-1 fused Chunk DPLR kernel
  rwkv7_wkv_fp16_seq_fused_launch(
      nullptr, B, T, C, H, d_s_fus.p,
      d_r.p, d_w12.p, d_w0.p, d_k.p, d_kk.p, d_a0.p, d_a12.p, d_ka.p,
      d_v.p, d_rk.p, d_lnw.p, d_lnb.p, d_g.p, d_y2_fus.p, d_elapsed.p);
  require_cuda(cudaDeviceSynchronize(), "sync fused dplr");

  auto y_ref_h = copy_device_buffer(d_y2_ref, "y2_ref");
  auto y_fus_h = copy_device_buffer(d_y2_fus, "y2_fus");
  auto s_ref_h = copy_device_buffer(d_s_ref, "s_ref");
  auto s_fus_h = copy_device_buffer(d_s_fus, "s_fus");
  std::vector<double> y_ref_d(total), s_ref_d(state_n);
  for (size_t i = 0; i < total; ++i) y_ref_d[i] = __half2float(y_ref_h[i]);
  for (size_t i = 0; i < state_n; ++i) s_ref_d[i] = __half2float(s_ref_h[i]);
  auto ey = compare_h_vs_d(y_fus_h, y_ref_d);
  auto es = compare_h_vs_d(s_fus_h, s_ref_d);
  std::cout << std::left << std::setw(26) << name
            << " | Y2: rel_l2=" << std::scientific << std::setprecision(3) << ey.rel_l2
            << " cos=" << std::fixed << std::setprecision(6) << ey.cos_sim
            << " max=" << std::scientific << std::setprecision(2) << ey.max_abs
            << " | S: rel_l2=" << std::scientific << std::setprecision(3) << es.rel_l2
            << " cos=" << std::fixed << std::setprecision(6) << es.cos_sim << "\n";
  TEST_CHECK(ey.cos_sim > 0.99999);
  TEST_CHECK(es.cos_sim > 0.99999);
  TEST_CHECK(ey.rel_l2 < 1e-3);
  TEST_CHECK(es.rel_l2 < 1e-3);
}

void bench_shape(int B, int T, int H) {
  int dev = 0, sm_count = 0;
  require_cuda(cudaGetDevice(&dev), "get dev");
  require_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev), "sm_count");

  const int C = H * N;
  const size_t total = static_cast<size_t>(B) * T * C;
  const size_t state_n = static_cast<size_t>(B) * C * N;
  DeviceBuffer<half> d_s, d_r, d_w, d_k, d_v, d_a, d_b, d_y;
  DeviceBuffer<int> d_elapsed;
  d_s.resize(state_n, "s");
  d_r.resize(total, "r");
  d_w.resize(total, "w");
  d_k.resize(total, "k");
  d_v.resize(total, "v");
  d_a.resize(total, "a");
  d_b.resize(total, "b");
  d_y.resize(total, "y");
  d_elapsed.resize(B, "e");
  require_cuda(cudaMemset(d_s.p, 0, state_n * sizeof(half)), "memset s");
  require_cuda(cudaMemset(d_r.p, 0x34, total * sizeof(half)), "memset r");
  require_cuda(cudaMemset(d_w.p, 0x38, total * sizeof(half)), "memset w");
  require_cuda(cudaMemset(d_k.p, 0x34, total * sizeof(half)), "memset k");
  require_cuda(cudaMemset(d_v.p, 0x34, total * sizeof(half)), "memset v");
  require_cuda(cudaMemset(d_a.p, 0xb4, total * sizeof(half)), "memset a");
  require_cuda(cudaMemset(d_b.p, 0x30, total * sizeof(half)), "memset b");
  require_cuda(cudaMemset(d_elapsed.p, 0, B * sizeof(int)), "memset e");

  cudaEvent_t ev0, ev1;
  require_cuda(cudaEventCreate(&ev0), "ev0");
  require_cuda(cudaEventCreate(&ev1), "ev1");
  for (int i = 0; i < 5; ++i) {
    rwkv7_wkv_fp16_seq_launch(nullptr, B, T, C, H, d_s.p, d_r.p, d_w.p, d_k.p, d_v.p, d_a.p, d_b.p, d_y.p, d_elapsed.p);
  }
  require_cuda(cudaDeviceSynchronize(), "warm");
  const int kIters = (static_cast<int64_t>(B) * T * H >= 500000) ? 15 : 40;
  require_cuda(cudaEventRecord(ev0, nullptr), "rec0");
  for (int i = 0; i < kIters; ++i) {
    rwkv7_wkv_fp16_seq_launch(nullptr, B, T, C, H, d_s.p, d_r.p, d_w.p, d_k.p, d_v.p, d_a.p, d_b.p, d_y.p, d_elapsed.p);
  }
  require_cuda(cudaEventRecord(ev1, nullptr), "rec1");
  require_cuda(cudaEventSynchronize(ev1), "sync1");
  float ms = 0.0f;
  require_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  const double us = (ms * 1000.0) / kIters;
  const double blk_per_sm = sm_count > 0 ? (static_cast<double>(B) * H / sm_count) : 0.0;
  const char* impl = rwkv7_wkv_fp16_uses_chunk_dplr(B, T, H) ? "dplr" : "seq_v2";
  std::cout << "  BENCH B=" << std::setw(2) << B << " T=" << std::setw(4) << T
            << " H=" << std::setw(2) << H << " [" << std::left << std::setw(6) << impl << std::right
            << "] (blk=" << std::setw(4) << (B * H)
            << ", " << std::fixed << std::setprecision(1) << std::setw(5) << blk_per_sm
            << "/SM, SMs=" << sm_count << ") -> " << std::setw(7) << us << " us/call\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (!rwkv_test::cuda_device_available()) return 77;
  try {
    if (argc == 5 && std::string(argv[1]) == "--bench") {
      bench_shape(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
      return 0;
    }

    // Force chunk_dplr during unit parity tests unless the caller explicitly
    // overrode RWKV_WKV_DPLR, so short/partial edge cases (T=16,17,31,50) are
    // still verified against the DPLR kernel even when auto-routing picks seq_v2.
    if (!std::getenv("RWKV_WKV_DPLR")) {
#ifdef _WIN32
      _putenv_s("RWKV_WKV_DPLR", "1");
#else
      setenv("RWKV_WKV_DPLR", "1", 0);
#endif
    }

    run_parity_case("exact_1chunk_T16",       1,  16,  4, false, false, false, 101);
    run_parity_case("partial_T17_w0_s0",      2,  17,  4, true,  true,  false, 102);
    run_parity_case("partial_T31_s0",         2,  31,  4, false, true,  false, 103);
    run_parity_case("partial_T50_w0",         1,  50,  8, true,  true,  false, 104);
    run_parity_case("multi_T128_B2_H8",       2, 128,  8, true,  true,  false, 105);
    run_parity_case("long_T512_B1_H4",        1, 512,  4, false, true,  false, 106);
    run_parity_case("extreme_decay_T32",      1,  32,  4, true,  true,  true,  107);
    run_parity_case("non4096_H40_T64",        1,  64, 40, true,  true,  false, 108);

    run_fused_dplr_parity_case("fused_T16_B1_H4",    1,  16,  4, 201);
    run_fused_dplr_parity_case("fused_T50_B2_H8",    2,  50,  8, 202);
    run_fused_dplr_parity_case("fused_T128_B1_H40",  1, 128, 40, 203);

    if (const char* b = std::getenv("RWKV_WKV_DPLR_BENCH"); b && b[0] == '1') {
      std::cout << "--- Raw WKV Kernel Microbenchmark ---\n";
      bench_shape(1, 128, 40);
      bench_shape(1, 512, 40);
      bench_shape(8, 128, 40);
      bench_shape(1, 128, 64);
      bench_shape(1, 512, 64);
      bench_shape(1, 1024, 64);
      bench_shape(8, 128, 64);
    }
    std::cout << "wkv_dplr_test passed!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "wkv_dplr_test FAILED: " << e.what() << "\n";
    return 1;
  }
}
