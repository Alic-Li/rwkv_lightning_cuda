#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RWKV_USE_VULKAN
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv7_fast_v4_kernels.vk.hpp"
#elif defined(RWKV_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#endif
#include "test_common.hpp"

namespace {

using rwkv7_fast_v4::DeviceBuffer;
using rwkv_test::copy_device_buffer;
using rwkv_test::copy_host_to_device;
using rwkv_test::require_cuda;

constexpr int kN = 64;

void check_err(const std::string& label, const std::vector<float>& got,
               const std::vector<float>& ref, float max_tol) {
  if (got.size() != ref.size()) {
    throw std::runtime_error(label + ": size mismatch");
  }
  float max_abs = 0.0f;
  double dot = 0.0, ng = 0.0, nr = 0.0;
  int got_argmax = 0, ref_argmax = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      throw std::runtime_error(label + ": non-finite output at " + std::to_string(i));
    }
    const float d = std::fabs(got[i] - ref[i]);
    if (d > max_abs) max_abs = d;
    dot += static_cast<double>(got[i]) * ref[i];
    ng += static_cast<double>(got[i]) * got[i];
    nr += static_cast<double>(ref[i]) * ref[i];
    if (got[i] > got[static_cast<std::size_t>(got_argmax)]) got_argmax = static_cast<int>(i);
    if (ref[i] > ref[static_cast<std::size_t>(ref_argmax)]) ref_argmax = static_cast<int>(i);
  }
  const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
  if (got.size() > 1024) {
    std::cout << std::setprecision(8) << "  " << label << ": max_abs=" << max_abs << " cos=" << cos_sim
              << " argmax=" << got_argmax << "/" << ref_argmax << "\n";
  }
  if (max_abs > max_tol || cos_sim < 0.9999) {
    throw std::runtime_error(label + ": max_abs=" + std::to_string(max_abs) +
                             " cos=" + std::to_string(cos_sim) +
                             " > tol=" + std::to_string(max_tol));
  }
  if (got.size() > 1024 && got_argmax != ref_argmax) {
    const float ref_gap = ref[static_cast<std::size_t>(ref_argmax)] -
                          ref[static_cast<std::size_t>(got_argmax)];
    if (ref_gap > max_tol) {
      throw std::runtime_error(label + ": argmax mismatch got=" + std::to_string(got_argmax) +
                               " ref=" + std::to_string(ref_argmax) +
                               " ref_gap=" + std::to_string(ref_gap));
    }
  }
}

void test_varlen_wkv_and_mix_kernels() {
  constexpr int H = 4;
  constexpr int C = H * kN;
  constexpr int S = 8;
  // 2 decode seqs (len=1) + 3 prefill seqs (len=5, 19, 40) on scrambled slots.
  const std::vector<int> lens = {1, 1, 5, 19, 40};
  const std::vector<int32_t> slots = {5, 2, 7, 0, 3};
  const int num_seqs = static_cast<int>(lens.size());
  const int num_decode = 2;
  std::vector<int32_t> cu_seqlens(static_cast<std::size_t>(num_seqs + 1), 0);
  int max_prefill = 0;
  for (int s = 0; s < num_seqs; ++s) {
    cu_seqlens[static_cast<std::size_t>(s + 1)] = cu_seqlens[static_cast<std::size_t>(s)] + lens[static_cast<std::size_t>(s)];
    if (s >= num_decode && lens[static_cast<std::size_t>(s)] > max_prefill) {
      max_prefill = lens[static_cast<std::size_t>(s)];
    }
  }
  const int total_tokens = cu_seqlens.back();

  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  auto rand_h = [&](std::size_t n) {
    std::vector<half> out(n);
    for (auto& v : out) v = __float2half(dist(rng));
    return out;
  };

  const auto r_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto w_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto w0_h = rand_h(C);
  const auto k_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto v_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto a_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto b_h = rand_h(static_cast<std::size_t>(total_tokens) * C);
  const auto init_pool_h = rand_h(static_cast<std::size_t>(S) * H * kN * kN);
  std::vector<int> elapsed_h(S, 0);
  for (int s = 0; s < S; ++s) elapsed_h[static_cast<std::size_t>(s)] = s * 13;

  DeviceBuffer<half> d_r, d_w, d_w0, d_k, d_v, d_a, d_b, d_y_var, d_pool;
  DeviceBuffer<int> d_elapsed;
  DeviceBuffer<int32_t> d_cu, d_slots;
  auto upload = [](const auto& h, auto& d, const char* name) {
    copy_host_to_device(h, d, name, name);
  };
  upload(r_h, d_r, "r");
  upload(w_h, d_w, "w");
  upload(w0_h, d_w0, "w0");
  upload(k_h, d_k, "k");
  upload(v_h, d_v, "v");
  upload(a_h, d_a, "a");
  upload(b_h, d_b, "b");
  upload(init_pool_h, d_pool, "pool");
  upload(elapsed_h, d_elapsed, "elapsed");
  upload(cu_seqlens, d_cu, "cu");
  upload(slots, d_slots, "slots");
  d_y_var.resize(static_cast<std::size_t>(total_tokens) * C, "y_var");

  rwkv7_wkv_fp16_varlen_w0_launch(
      nullptr, num_seqs, num_decode, max_prefill, C, H,
      d_pool.p, d_cu.p, d_slots.p,
      d_r.p, d_w.p, d_w0.p, d_k.p, d_v.p, d_a.p, d_b.p, d_y_var.p, d_elapsed.p);
  rwkv7_fast_v4::check_cuda(cudaDeviceSynchronize(), "sync varlen wkv");

  const auto y_var = copy_device_buffer(d_y_var, "read y_var");
  const auto pool_after = copy_device_buffer(d_pool, "read pool");

  // Compare every sequence against standalone rwkv7_wkv_fp16_seq_w0_launch.
  const std::size_t state_elems = static_cast<std::size_t>(H) * kN * kN;
  for (int s = 0; s < num_seqs; ++s) {
    const int start = cu_seqlens[static_cast<std::size_t>(s)];
    const int T = lens[static_cast<std::size_t>(s)];
    const int slot = slots[static_cast<std::size_t>(s)];
    std::vector<half> st_ref(
        init_pool_h.begin() + static_cast<std::ptrdiff_t>(slot * state_elems),
        init_pool_h.begin() + static_cast<std::ptrdiff_t>((slot + 1) * state_elems));
    DeviceBuffer<half> ds_ref, dy_ref;
    DeviceBuffer<int> de_ref;
    copy_host_to_device(st_ref, ds_ref, "st_ref", "st_ref");
    std::vector<int> e_one{elapsed_h[static_cast<std::size_t>(slot)]};
    copy_host_to_device(e_one, de_ref, "e_ref", "e_ref");
    dy_ref.resize(static_cast<std::size_t>(T) * C, "dy_ref");
    rwkv7_wkv_fp16_seq_w0_launch(
        nullptr, 1, T, C, H, ds_ref.p,
        d_r.p + static_cast<std::size_t>(start) * C,
        d_w.p + static_cast<std::size_t>(start) * C,
        d_w0.p,
        d_k.p + static_cast<std::size_t>(start) * C,
        d_v.p + static_cast<std::size_t>(start) * C,
        d_a.p + static_cast<std::size_t>(start) * C,
        d_b.p + static_cast<std::size_t>(start) * C,
        dy_ref.p, de_ref.p);
    rwkv7_fast_v4::check_cuda(cudaDeviceSynchronize(), "sync ref wkv");
    const auto y_ref = copy_device_buffer(dy_ref, "read y_ref");
    const auto st_out = copy_device_buffer(ds_ref, "read st_out");

    std::vector<float> got_f(y_ref.size()), ref_f(y_ref.size());
    for (std::size_t i = 0; i < y_ref.size(); ++i) {
      got_f[i] = __half2float(y_var[static_cast<std::size_t>(start) * C + i]);
      ref_f[i] = __half2float(y_ref[i]);
    }
    // Chunk DPLR (T=40) vs seq_v2 differs only by FP16 rounding (~1e-3); T<32 is bit-identical.
    check_err("wkv_varlen_y_seq" + std::to_string(s), got_f, ref_f, T >= 32 ? 2.0e-3f : 1.0e-4f);

    std::vector<float> gs_f(state_elems), rs_f(state_elems);
    for (std::size_t i = 0; i < state_elems; ++i) {
      gs_f[i] = __half2float(pool_after[static_cast<std::size_t>(slot) * state_elems + i]);
      rs_f[i] = __half2float(st_out[i]);
    }
    check_err("wkv_varlen_state_seq" + std::to_string(s), gs_f, rs_f, T >= 32 ? 2.0e-3f : 1.0e-4f);
  }

  // Verify untouched slots (1, 4, 6) are bit-identical to initial pool.
  auto half_bits = [](half h) {
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
  };
  for (int unused : {1, 4, 6}) {
    for (std::size_t i = 0; i < state_elems; ++i) {
      const std::size_t idx = static_cast<std::size_t>(unused) * state_elems + i;
      if (half_bits(pool_after[idx]) != half_bits(init_pool_h[idx])) {
        throw std::runtime_error("untouched slot " + std::to_string(unused) + " was modified!");
      }
    }
  }
  std::cout << "varlen_wkv_kernel_parity passed\n";
}

#ifdef RWKV_USE_HIP
// Compare bucketed decode against eight independent single-row references.
// Revisit a small bucket after the workspace grows to catch stale graph buffers.
void test_sparse_decode_buckets(rwkv7_server::ModelBackend& model) {
  constexpr int steps = 3, capacity = 8;
  const int vocab = model.vocab_size();
  auto token = [](int row, int step) { return 100 + 17 * row + step; };
  std::vector<std::vector<float>> reference(capacity * steps);
  for (int row = 0; row < capacity; ++row) {
    auto state = model.create_state(1);
    rwkv7_server::DeviceLogits logits;
    for (int step = 0; step < steps; ++step) {
      model.forward_decode({token(row, step)}, state, logits);
      reference[row * steps + step] = copy_device_buffer(logits.values, "single decode");
    }
  }

  rwkv7_server::DeviceLogits logits;
  for (int batch : {1, 2, 3, 4, 5, 6, 7, 8, 2}) {
    auto state = model.create_state(capacity);
    double worst = 0;
    for (int step = 0; step < steps; ++step) {
      std::vector<int64_t> tokens;
      std::vector<int32_t> slots;
      for (int row = 0; row < batch; ++row) {
        tokens.push_back(token(row, step));
        slots.push_back(capacity - 1 - row);
      }
      model.forward_decode_indexed_async(tokens, slots, state, logits);
      model.sync_decode(logits);
      const auto got = copy_device_buffer(logits.values, "indexed decode");
      for (int row = 0; row < batch; ++row) {
        const auto& ref = reference[row * steps + step];
        double err = 0, energy = 0;
        for (int i = 0; i < vocab; ++i) {
          const double delta = got[slots[row] * vocab + i] - ref[i];
          err += delta * delta;
          energy += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(err / energy);
        if (!(rel < 0.01)) throw std::runtime_error("indexed logits mismatch at B=" + std::to_string(batch));
        worst = std::max(worst, rel);
      }
    }
    const auto elapsed = copy_device_buffer(state.elapsed, "indexed elapsed");
    for (int i = 0; i < capacity; ++i) TEST_EQ(elapsed[i], i < capacity - batch ? 0 : steps);
    std::cout << "indexed B=" << batch << " worst relative logits error " << std::scientific
              << std::setprecision(6) << worst << std::defaultfloat << '\n';
  }
}
#endif

void test_model_varlen_and_indexed_parity(const std::string& model_path) {
  auto model = std::make_shared<rwkv7_server::ModelBackend>(model_path, std::getenv("RWKV_TEST_WKV32") != nullptr, true, "no-fc");
#ifdef RWKV_USE_HIP
  test_sparse_decode_buckets(*model);
#endif
  const int V = model->vocab_size();

  // 5 prompts with varying lengths (testing mixed decode + short/medium/long prefill).
  const std::vector<std::vector<int64_t>> prompts = {
      {12, 345, 678, 910, 1112, 1314},
      {55, 66, 77, 88, 99, 101, 202, 303, 404},
      {10, 20, 30, 40, 50, 60, 70},
      {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900},
      {42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
       62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
       82, 83, 84, 85, 86, 87, 88, 89, 90, 91},
  };
  const std::vector<int64_t> decode_toks = {777, 888, 999, 1111, 2222};
  const std::vector<int32_t> slots = {6, 1, 4, 0, 3};  // scrambled inside S=8 pool

  // 1) Reference: independent sequential forward_prefill + 4 steps of forward_decode.
  std::vector<std::vector<float>> ref_prefill_logits(5), ref_decode1_logits(2),
      ref_decode3_logits(5), ref_decode4_logits(5);
  for (int i = 0; i < 5; ++i) {
    auto st = model->create_state(1);
    rwkv7_server::DeviceLogits lg;
    model->forward_prefill({prompts[static_cast<std::size_t>(i)]}, st, lg);
    ref_prefill_logits[static_cast<std::size_t>(i)] = copy_device_buffer(lg.values, "ref prefill");
    for (int step = 0; step < 3; ++step) {
      model->forward_decode({decode_toks[static_cast<std::size_t>(i)] + step}, st, lg);
      if (step == 0 && i < 2) ref_decode1_logits[i] = copy_device_buffer(lg.values, "ref decode1");
    }
    ref_decode3_logits[static_cast<std::size_t>(i)] = copy_device_buffer(lg.values, "ref decode3");
    model->forward_decode({decode_toks[i] + 3}, st, lg);
    ref_decode4_logits[i] = copy_device_buffer(lg.values, "ref decode4");
  }

  // 2) Hybrid varlen + bucketed indexed decode on persistent S=8 slot pool:
  //    Pass A: prefill seq 0 and seq 1 via varlen (len=6, len=9) -> slots {6, 1}
  //    Pass B (TRUE HYBRID): decode step 0 for seq 0 & 1 (len=1 each) + prefill seq 2, 3, 4 (len=7, 19, 50) in ONE pass!
  //    Pass C..E: indexed decode with bucketed CUDA Graph capture + replay!
  auto pool_state = model->create_state(8);
  pool_state.row_capacity = 8;
  rwkv7_server::DeviceLogits pool_logits;

  auto extract_slot_logits = [&](int slot) {
    std::vector<float> all = copy_device_buffer(pool_logits.values, "pool logits");
    return std::vector<float>(
        all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(slot) * V),
        all.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(slot + 1) * V));
  };

  // Pass A: prefill seq 0, 1
  {
    rwkv7_server::VarlenForwardBatch b;
    b.num_decode_seqs = 0;
    b.cu_seqlens.push_back(0);
    for (int i = 0; i < 2; ++i) {
      b.tokens.insert(b.tokens.end(), prompts[static_cast<std::size_t>(i)].begin(), prompts[static_cast<std::size_t>(i)].end());
      b.cu_seqlens.push_back(static_cast<int32_t>(b.tokens.size()));
      b.slot_indices.push_back(slots[static_cast<std::size_t>(i)]);
      b.output_seqs.push_back(i);
      b.output_slots.push_back(slots[static_cast<std::size_t>(i)]);
    }
    model->forward_varlen_async(b, pool_state, pool_logits);
    model->sync_decode(pool_logits);
    for (int i = 0; i < 2; ++i) {
      check_err("model_varlen_passA_seq" + std::to_string(i),
                extract_slot_logits(slots[static_cast<std::size_t>(i)]),
                ref_prefill_logits[static_cast<std::size_t>(i)], 0.25f);
    }
  }

  // Pass B: HYBRID decode (seq 0,1 step 0) + prefill (seq 2,3,4) in ONE forward!
  {
    rwkv7_server::VarlenForwardBatch b;
    b.num_decode_seqs = 2;
    b.cu_seqlens.push_back(0);
    for (int i = 0; i < 2; ++i) {
      b.tokens.push_back(decode_toks[static_cast<std::size_t>(i)] + 0);
      b.cu_seqlens.push_back(static_cast<int32_t>(b.tokens.size()));
      b.slot_indices.push_back(slots[static_cast<std::size_t>(i)]);
      b.output_seqs.push_back(i);
      b.output_slots.push_back(slots[static_cast<std::size_t>(i)]);
    }
    for (int i = 2; i < 5; ++i) {
      b.tokens.insert(b.tokens.end(), prompts[static_cast<std::size_t>(i)].begin(), prompts[static_cast<std::size_t>(i)].end());
      b.cu_seqlens.push_back(static_cast<int32_t>(b.tokens.size()));
      b.slot_indices.push_back(slots[static_cast<std::size_t>(i)]);
      b.output_seqs.push_back(i);
      b.output_slots.push_back(slots[static_cast<std::size_t>(i)]);
    }
    model->forward_varlen_async(b, pool_state, pool_logits);
    model->sync_decode(pool_logits);
    for (int i = 0; i < 2; ++i) {
      check_err("model_hybrid_decode_seq" + std::to_string(i),
                extract_slot_logits(slots[i]), ref_decode1_logits[i], 0.25f);
    }
    for (int i = 2; i < 5; ++i) {
      check_err("model_varlen_hybrid_prefill_seq" + std::to_string(i),
                extract_slot_logits(slots[static_cast<std::size_t>(i)]),
                ref_prefill_logits[static_cast<std::size_t>(i)], 0.25f);
    }
  }

  // Pass C..E: Bucketed indexed decode (seq 0,1 do steps 1,2; seq 2,3,4 do steps 0,1,2)
  // Step 1 for seq 0,1 + step 0 for seq 2,3,4 (active_B=5 -> bucket_B=6, eager)
  model->forward_decode_indexed_async(
      {decode_toks[0] + 1, decode_toks[1] + 1, decode_toks[2] + 0, decode_toks[3] + 0, decode_toks[4] + 0},
      slots, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  // Step 2 for seq 0,1 + step 1 for seq 2,3,4 (active_B=5 -> bucket_B=6, CAPTURES GRAPH!)
  model->forward_decode_indexed_async(
      {decode_toks[0] + 2, decode_toks[1] + 2, decode_toks[2] + 1, decode_toks[3] + 1, decode_toks[4] + 1},
      slots, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  for (int i = 0; i < 2; ++i) {
    check_err("model_indexed_graph_seq" + std::to_string(i),
              extract_slot_logits(slots[static_cast<std::size_t>(i)]),
              ref_decode3_logits[static_cast<std::size_t>(i)], 0.25f);
  }
  // Step 2 for seq 2,3,4 ONLY (active_B=3 -> bucket_B=3, seq 0 & 1 dropped!)
  model->forward_decode_indexed_async(
      {decode_toks[2] + 2, decode_toks[3] + 2, decode_toks[4] + 2},
      {slots[2], slots[3], slots[4]}, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  for (int i = 2; i < 5; ++i) {
    check_err("model_indexed_after_churn_seq" + std::to_string(i),
              extract_slot_logits(slots[static_cast<std::size_t>(i)]),
              ref_decode3_logits[static_cast<std::size_t>(i)], 0.25f);
  }
#ifdef RWKV_USE_HIP
  // Intermediate prefill chunks advance state without producing any logits.
  rwkv7_server::VarlenForwardBatch chunk;
  chunk.tokens = prompts[1];
  chunk.cu_seqlens = {0, static_cast<int32_t>(chunk.tokens.size())};
  chunk.slot_indices = {7};
  model->forward_varlen_async(chunk, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  TEST_EQ(pool_logits.rows, 0);
#endif

  // Reuse the captured bucket with new tokens and a different slot order.
  std::vector<int64_t> reversed_tokens;
  for (auto it = decode_toks.rbegin(); it != decode_toks.rend(); ++it)
    reversed_tokens.push_back(*it + 3);
  const std::vector<int32_t> reversed_slots(slots.rbegin(), slots.rend());
  model->forward_decode_indexed_async(reversed_tokens, reversed_slots, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  auto elapsed = copy_device_buffer(pool_state.elapsed, "elapsed");
  for (int i = 0; i < 5; ++i) {
    check_err("model_indexed_replay_seq" + std::to_string(i),
              extract_slot_logits(slots[i]), ref_decode4_logits[i], 0.25f);
    TEST_EQ(elapsed[slots[i]], static_cast<int>(prompts[i].size()) + 4);
  }
  TEST_EQ(elapsed[2], 0);
  TEST_EQ(elapsed[5], 0);
#ifdef RWKV_USE_HIP
  TEST_EQ(elapsed[7], static_cast<int>(chunk.tokens.size()));
  chunk.tokens = {decode_toks[1]};
  chunk.cu_seqlens = {0, 1};
  chunk.output_seqs = {0};
  model->forward_varlen_async(chunk, pool_state, pool_logits);
  model->sync_decode(pool_logits);
  TEST_EQ(pool_logits.rows, 1);
  check_err("model_chunk_dense_output", extract_slot_logits(0), ref_decode1_logits[1], 0.25f);
#endif
  std::cout << "model_varlen_and_indexed_parity passed!\n";
}

}  // namespace

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    test_varlen_wkv_and_mix_kernels();
    if (const char* path = std::getenv("RWKV_TEST_MODEL_PATH"); path && *path) {
      test_model_varlen_and_indexed_parity(path);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "varlen_parity_test FAILED: " << e.what() << "\n";
    return 1;
  }
}
