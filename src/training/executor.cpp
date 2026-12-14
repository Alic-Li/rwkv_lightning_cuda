#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
namespace rwkv_bf16_training {
namespace {
bool train_profile_summary_enabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("RWKV_PROFILE_SUMMARY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
  }();
  return enabled;
}
struct TrainProfileSummary {
  std::atomic<std::uint64_t> windowed_calls{0};
  std::atomic<std::uint64_t> stride1_calls{0};
  std::atomic<std::uint64_t> stride2_calls{0};
  std::atomic<std::uint64_t> total_chunks{0};
  std::atomic<std::uint64_t> total_rows{0};
  std::atomic<std::uint64_t> rkl_complete_spans{0};
  std::atomic<std::uint64_t> rkl_fallback_spans{0};
  std::atomic<std::uint64_t> rkl_multi_positions{0};
  std::atomic<std::uint64_t> rkl_fallback_positions{0};

  ~TrainProfileSummary() {
    const auto wc = windowed_calls.load();
    const auto mp = rkl_multi_positions.load();
    if (wc == 0 && mp == 0)
      return;
    const auto fp = rkl_fallback_positions.load();
    std::fprintf(
        stderr,
        "\n[RWKV_PROFILE_SUMMARY] Training executor:\n"
        "  windowed_backward=%llu (x_stride=1: %llu, x_stride=2: %llu) "
        "chunks=%llu rows=%llu\n",
        static_cast<unsigned long long>(wc),
        static_cast<unsigned long long>(stride1_calls.load()),
        static_cast<unsigned long long>(stride2_calls.load()),
        static_cast<unsigned long long>(total_chunks.load()),
        static_cast<unsigned long long>(total_rows.load()));
    if (mp > 0) {
      const double ratio = static_cast<double>(fp) / static_cast<double>(mp);
      std::fprintf(
          stderr,
          "  rkl_complete_spans=%llu rkl_fallback_spans=%llu "
          "rkl_multi_positions=%llu rkl_fallback_positions=%llu "
          "rkl_fallback_token_ratio=%.4f\n",
          static_cast<unsigned long long>(rkl_complete_spans.load()),
          static_cast<unsigned long long>(rkl_fallback_spans.load()),
          static_cast<unsigned long long>(mp),
          static_cast<unsigned long long>(fp), ratio);
    }
  }
};
TrainProfileSummary &train_profile_summary() {
  static TrainProfileSummary summary;
  return summary;
}
struct OwnedTape {
  DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka,
      w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate, x_after_att,
      ln2, ffn_hid, xr, xk, xv, att_post, ffn_mixed, nora_att_shift,
      nora_ffn_shift;
  DeviceBuffer<float> wkv_initial;
  std::array<DeviceBuffer<float>, rwkv_bf16_miss::TargetCount> miss_reduced;
  BlockTapeView view;

  void allocate(int time, const FrozenBlockWeights &w, bf16 *v_first,
                float *shared_tape, std::size_t shared_tape_elems,
                bool replay = true, float *shared_final = nullptr,
                int lanes = 1) {
    const std::size_t row = static_cast<std::size_t>(time) * w.channels;
    auto alloc = [row](DeviceBuffer<bf16> &buffer, const char *name) {
      buffer.resize(row, name);
    };
    alloc(x, "tune tape x");
    alloc(ln1, "tune tape ln1");
    alloc(r, "tune tape r");
    alloc(raw_w, "tune tape raw_w");
    alloc(k, "tune tape k");
    alloc(v_base, "tune tape v_base");
    alloc(v, "tune tape v");
    alloc(alpha, "tune tape alpha");
    alloc(neg_kk, "tune tape neg_kk");
    alloc(wkv_k, "tune tape wkv_k");
    alloc(kka, "tune tape kka");
    w1_tanh.resize(static_cast<std::size_t>(time) * w.rank_w,
                   "tune tape w1 tanh");
    g1_sigmoid.resize(static_cast<std::size_t>(time) * w.rank_g,
                      "tune tape g1 sigmoid");
    if (w.rank_v > 0)
      alloc(v_gate, "tune tape v gate");
    alloc(wkv_y, "tune tape wkv y");
    alloc(att_group_norm, "tune tape att group norm");
    alloc(att_gate, "tune tape att gate");
    alloc(x_after_att, "tune tape x after att");
    alloc(ln2, "tune tape ln2");
    ffn_hid.resize(static_cast<std::size_t>(time) * w.ffn, "tune tape ffn hid");
    if (replay) {
      alloc(xr, "tune tape xr");
      alloc(xk, "tune tape xk");
      alloc(xv, "tune tape xv");
      alloc(att_post, "tune tape att_post");
      alloc(ffn_mixed, "tune tape ffn_mixed");
      if (shared_final) {
        wkv_initial.resize(static_cast<std::size_t>(lanes) * w.heads * 64 * 64,
                           "tune WKV replay initial");
        view.wkv_replay_initial = wkv_initial.p;
        view.wkv_replay_final = shared_final;
        nora_att_shift.resize(size_t(lanes) * w.channels,
                              "NoRA incoming attention shift");
        nora_ffn_shift.resize(size_t(lanes) * w.channels,
                              "NoRA incoming FFN shift");
        view.nora_att_shift = nora_att_shift.p;
        view.nora_ffn_shift = nora_ffn_shift.p;
      } else {
        view.wkv_replay_initial = nullptr;
        view.wkv_replay_final = nullptr;
      }
      view.wkv = {shared_tape, shared_tape_elems};
    }
    view.batch = 1;
    view.time = time;
    view.x = x.p;
    view.ln1 = ln1.p;
    view.r = r.p;
    view.raw_w = raw_w.p;
    view.k = k.p;
    view.v_base = v_base.p;
    view.v_first = v_first;
    view.v = v.p;
    view.alpha = alpha.p;
    view.neg_kk = neg_kk.p;
    view.wkv_k = wkv_k.p;
    view.kka = kka.p;
    view.w1_tanh = w1_tanh.p;
    view.g1_sigmoid = g1_sigmoid.p;
    view.v_gate = v_gate.p;
    view.wkv_y = wkv_y.p;
    view.att_group_norm = att_group_norm.p;
    view.att_gate = att_gate.p;
    view.x_after_att = x_after_att.p;
    view.ln2 = ln2.p;
    view.ffn_hid = ffn_hid.p;
    view.xr = xr.p;
    view.xk = xk.p;
    view.xv = xv.p;
    view.att_post = att_post.p;
    view.ffn_mixed = ffn_mixed.p;
    if (!replay) {
      for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i)
        if (w.miss[i].d && !w.miss[i].gradient) {
          miss_reduced[i].resize(size_t(time) * w.miss[i].rank,
                                 "frozen MiSS reduced");
          view.miss_reduced[i] = miss_reduced[i].p;
        }
    }
  }
};

struct FrozenMissLayerScratch {
  std::array<DeviceBuffer<float>, rwkv_bf16_miss::TargetCount> miss_reduced;
};

struct DeviceHwInfo {
  int sm_count = 108;
  int max_l2_lanes = 6;
};

DeviceHwInfo query_device_hw(int heads) {
  static thread_local int cached_dev = -1;
  static thread_local DeviceHwInfo cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
    dev = 0;
  if (dev != cached_dev) {
    int sms = 0, l2 = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess ||
        sms <= 0)
      sms = 108;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) !=
            cudaSuccess ||
        l2 <= 0)
      l2 = 40 * 1024 * 1024;
#ifdef RWKV_USE_HIP
    // HIP exact_backward_kernel_w4 keeps all K=4 replay states in VGPRs (0 HBM history).
    const int max_lanes = 16;
#else
    const size_t per_lane =
        size_t(heads) * rwkv7_state_tuning::kWkvCheckpointInterval * 64 * 64 * 4;
    const size_t budget = (size_t(l2) * 7) / 8;
    const int max_lanes =
        std::clamp(int(budget / (per_lane ? per_lane : 1)), 2, 16);
#endif
    cached_dev = dev;
    cached = {sms, max_lanes};
  }
  return cached;
}

int wkv_sm_waves(int lanes, int heads, const DeviceHwInfo &hw) {
  if (lanes <= 0)
    return 0;
  auto waves_of = [&](int b) {
    return (b * heads + hw.sm_count - 1) / hw.sm_count;
  };
#ifdef RWKV_USE_HIP
  // HIP WKV backward launches all active lanes in a single dim3(heads, lanes) grid.
  return waves_of(lanes);
#else
  if (lanes <= hw.max_l2_lanes)
    return waves_of(lanes);
  constexpr int kMaxB = 64;
  if (lanes <= kMaxB) {
    int dp[kMaxB + 1];
    dp[0] = 0;
    for (int r = 1; r <= lanes; ++r) {
      dp[r] = 1 << 28;
      const int lim = std::min(r, hw.max_l2_lanes);
      for (int s = lim; s >= 1; --s)
        dp[r] = std::min(dp[r], waves_of(s) + dp[r - s]);
    }
    return dp[lanes];
  }
  const int full = lanes / hw.max_l2_lanes;
  const int rem = lanes % hw.max_l2_lanes;
  return full * waves_of(hw.max_l2_lanes) + (rem ? waves_of(rem) : 0);
#endif
}

} // namespace
struct Executor::Impl {
  static constexpr int kOutputTileRows = 2048;
  int L, C, H, V, chunk, B, capacity, last_time = 0;
  size_t lane, states, shift_count;
  cudaStream_t stream;
  DeviceBuffer<bf16> input, ping, pong, norm, logits, gping, gpong,
      shifts, shift_grad, first, first_grad, workspace, terminal_shift,
      nora_input, replay_shifts;
  DeviceBuffer<float> nora_ds;
  DeviceBuffer<int> targets, offsets, active_rows_dev, span_start_dev,
      span_len_dev;
  DeviceBuffer<uint8_t> doc_start_dev, win_doc_start;
  DeviceBuffer<float> state_gradient, per_batch_gradient, doc_state_grad,
      doc_init_dev, state_batch, state_final, loss, chunk_losses, shared_tape,
      aux_wkv_tape, shared_final, carried, weights, reduced_gradient,
      teacher_lp_dev, rkl_student_lp_scratch, behavior_lp_dev, ref_lp_dev,
      rl_metrics_dev;
  bool rkl_buffers_ready = false;
  bool rl_buffers_ready = false;
  OwnedTape shared_owned, aux_owned;
  FrozenBlockWeights proto_weights{};
  bool aux_allocated = false;
  std::vector<OwnedTape> full_owned;
  std::vector<OwnedTape> selective_tapes;
  int selective_layers = 0;
  int selective_row_cap = 0;
  bool selective_initialized = false;
  std::function<void(int)> layer_bwd_hook;
  std::vector<FrozenMissLayerScratch> frozen_miss_scratch;
  std::vector<BlockTapeView> tapes;
  std::vector<BlockBackwardState> gradients;
  std::vector<DeviceBuffer<float>> checkpoints;
  std::vector<DeviceBuffer<bf16>> shift_checkpoints;
  // Windowed 1-pass layer-input cache: stores layers 1..L-1 (layer 0 uses
  // uploaded embeddings directly) and skips dead ffn_value GEMMs on recompute.
  DeviceBuffer<bf16> x_window, d_out_window, win_shift_init;
  DeviceBuffer<float> win_wkv_init;
  DeviceBuffer<int> win_offsets;
  int win_chunk_cap = 0;
  size_t win_slot_rows = 0; // total (layer_slot * row) capacity in x_window
  size_t win_dout_cap = 0;  // total row capacity in d_out_window / win_doc_start
  std::vector<uint16_t> host_input;
  std::vector<float> host_losses;
  struct PinnedSlot {
    uint16_t *input = nullptr;
    int *offsets = nullptr;
    uint8_t *doc_start = nullptr;
    int *targets = nullptr;
    int *active_rows = nullptr;
    float *weights = nullptr;
    float *teacher_lp = nullptr;
    float *behavior_lp = nullptr;
    float *ref_lp = nullptr;
    int *span_start = nullptr;
    int *span_len = nullptr;
    cudaEvent_t copied = nullptr;
    bool in_flight = false;
  } staging[2];
  int next_slot = 0;
  const bf16 *final_block = nullptr;
  Impl(const FrozenModelView &m, int time, cudaStream_t s, int lanes)
      : L(m.layers), C(m.channels), H(m.heads), V(m.vocab), chunk(time),
        B(lanes), capacity(time * lanes), lane(size_t(H) * 4096),
        states(size_t(L) * lanes * lane),
        shift_count(size_t(L) * 2 * lanes * C), stream(s) {
    if (time <= 0 || lanes <= 0 || L <= 0 || H <= 0 || C != H * 64 ||
        V <= 0 || size_t(time) * lanes > 65535)
      throw std::invalid_argument("invalid BF16 executor dimensions/chunk");
    const size_t rows = size_t(capacity) * C;
    for (auto *b :
         {&input, &ping, &pong, &norm, &gping, &gpong, &first, &first_grad})
      b->resize(rows, "executor activations");
    for (auto *b : {&shifts, &shift_grad, &terminal_shift})
      b->resize(shift_count, "executor shifts");
    // Slots 0..3 preserve incoming NoRA shifts for backward. Replaying
    // forward mutates slots 4..7 independently of those saved inputs.
    replay_shifts.resize(size_t(8) * B * C, "executor layer replay shifts");
    const int logit_rows = std::min(capacity, kOutputTileRows);
    logits.resize(size_t(logit_rows) * V, "executor tiled logits");
    targets.resize(capacity, "executor targets");
    weights.resize(capacity, "CE row weights");
    active_rows_dev.resize(capacity, "active CE row indices");
    offsets.resize(B + 1, "packed lane offsets");
    doc_start_dev.resize(capacity, "packed document start flags");
    for (auto *b :
         {&state_gradient, &per_batch_gradient, &doc_state_grad, &carried})
      b->resize(states, "executor states");
    doc_init_dev.resize(size_t(L) * lane, "executor doc initial state");
    if (B > 1)
      reduced_gradient.resize(size_t(L) * lane, "executor lane-summed dState");
    for (auto *b : {&state_batch, &state_final, &shared_final})
      b->resize(B * lane, "executor state scratch");
    loss.resize(1, "executor loss");
    shared_tape.resize(wkv_tape_elements({B, chunk, H, 64}),
                       "shared WKV replay tape");
    for (auto &slot : staging) {
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.input),
                              rows * sizeof(uint16_t), cudaHostAllocDefault),
                "alloc pinned input");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.offsets),
                              (B + 1) * sizeof(int), cudaHostAllocDefault),
                "alloc pinned offsets");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.doc_start),
                              capacity * sizeof(uint8_t), cudaHostAllocDefault),
                "alloc pinned doc_start");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.targets),
                              capacity * sizeof(int), cudaHostAllocDefault),
                "alloc pinned targets");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.active_rows),
                              capacity * sizeof(int), cudaHostAllocDefault),
                "alloc pinned active rows");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.weights),
                              capacity * sizeof(float), cudaHostAllocDefault),
                "alloc pinned weights");
      gpu_check(cudaEventCreateWithFlags(&slot.copied, cudaEventDisableTiming),
                "create staging event");
    }
    proto_weights = m.blocks[0];
    for (int l = 1; l < L; ++l) {
      proto_weights.ffn = std::max(proto_weights.ffn, m.blocks[l].ffn);
      proto_weights.rank_w = std::max(proto_weights.rank_w, m.blocks[l].rank_w);
      proto_weights.rank_a = std::max(proto_weights.rank_a, m.blocks[l].rank_a);
      proto_weights.rank_g = std::max(proto_weights.rank_g, m.blocks[l].rank_g);
      proto_weights.rank_v = std::max(proto_weights.rank_v, m.blocks[l].rank_v);
    }
    shared_owned.allocate(capacity, proto_weights, first.p, shared_tape.p,
                          shared_tape.n, true);
    frozen_miss_scratch.resize(L);
    tapes.resize(L);
    gradients.resize(L);
    size_t scratch = 0;
    for (int l = 0; l < L; ++l) {
      tapes[l] = shared_owned.view;
      tapes[l].nora_att_shift = replay_shifts.p;
      tapes[l].nora_ffn_shift = replay_shifts.p + size_t(B) * C;
      for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i) {
        if (m.blocks[l].miss[i].d && !m.blocks[l].miss[i].gradient) {
          frozen_miss_scratch[l].miss_reduced[i].resize(
              size_t(capacity) * m.blocks[l].miss[i].rank,
              "frozen MiSS reduced");
          tapes[l].miss_reduced[i] =
              frozen_miss_scratch[l].miss_reduced[i].p;
        }
      }
      scratch = std::max(
          {scratch,
           block_forward_workspace_bf16_elements(1, capacity, m.blocks[l]),
           block_backward_workspace_bf16_elements(1, capacity, m.blocks[l])});
      const size_t state_at = size_t(l) * B * lane,
                   shift_at = size_t(l) * 2 * B * C;
      gradients[l] = {state_gradient.p + state_at,
                      per_batch_gradient.p + state_at,
                      l == 0 ? nullptr : shift_grad.p + shift_at,
                      shift_grad.p + shift_at + size_t(B) * C,
                      first_grad.p,
                      l == 0 ? nullptr : terminal_shift.p + shift_at,
                      terminal_shift.p + shift_at + size_t(B) * C,
                      nullptr};
    }
    size_t nora_in = 0, nora_rank = 0;
    for (const auto &b : m.blocks)
      for (const auto &a : b.miss)
        if (a.a) {
          nora_in = std::max(nora_in, size_t(capacity) * a.in);
          nora_rank = std::max(nora_rank, size_t(capacity) * a.rank);
        }
    if (nora_in) {
      nora_input.resize(nora_in, "NoRA shared input replay");
      nora_ds.resize(nora_rank, "NoRA shared latent adjoint");
      for (auto &t : tapes) {
        t.nora_input = nora_input.p;
        t.nora_ds = nora_ds.p;
      }
    }
    workspace.resize(scratch, "executor block workspace");
    reserve_coarse_checkpoints(2);
  }
  ~Impl() {
    for (auto &slot : staging) {
      if (slot.in_flight && slot.copied)
        rwkv_gpu::check_cleanup(cudaEventSynchronize(slot.copied), "cudaEventSynchronize");
      if (slot.copied)
        rwkv_gpu::check_cleanup(cudaEventDestroy(slot.copied), "cudaEventDestroy");
      if (slot.input)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.input), "cudaFreeHost");
      if (slot.offsets)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.offsets), "cudaFreeHost");
      if (slot.doc_start)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.doc_start), "cudaFreeHost");
      if (slot.targets)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.targets), "cudaFreeHost");
      if (slot.active_rows)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.active_rows), "cudaFreeHost");
      if (slot.weights)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.weights), "cudaFreeHost");
      if (slot.teacher_lp)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.teacher_lp), "cudaFreeHost");
      if (slot.behavior_lp)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.behavior_lp), "cudaFreeHost");
      if (slot.ref_lp)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.ref_lp), "cudaFreeHost");
      if (slot.span_start)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.span_start), "cudaFreeHost");
      if (slot.span_len)
        rwkv_gpu::check_cleanup(cudaFreeHost(slot.span_len), "cudaFreeHost");
    }
  }
  void ensure_rkl_buffers() {
    if (rkl_buffers_ready)
      return;
    teacher_lp_dev.resize(capacity, "RKL teacher log-probs");
    span_start_dev.resize(capacity, "RKL span start indices");
    span_len_dev.resize(capacity, "RKL span lengths");
    rkl_student_lp_scratch.resize(kOutputTileRows,
                                  "RKL multi-token span student log-probs");
    for (auto &slot : staging) {
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.teacher_lp),
                              capacity * sizeof(float), cudaHostAllocDefault),
                "alloc pinned RKL teacher log-probs");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.span_start),
                              capacity * sizeof(int), cudaHostAllocDefault),
                "alloc pinned RKL span starts");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.span_len),
                              capacity * sizeof(int), cudaHostAllocDefault),
                "alloc pinned RKL span lengths");
    }
    rkl_buffers_ready = true;
  }
  void ensure_rl_buffers() {
    if (rl_buffers_ready)
      return;
    behavior_lp_dev.resize(capacity, "RL behavior log-probs");
    ref_lp_dev.resize(capacity, "RL reference log-probs");
    rl_metrics_dev.resize(6, "RL backward metrics");
    for (auto &slot : staging) {
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.behavior_lp),
                              capacity * sizeof(float), cudaHostAllocDefault),
                "alloc pinned RL behavior log-probs");
      gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.ref_lp),
                              capacity * sizeof(float), cudaHostAllocDefault),
                "alloc pinned RL reference log-probs");
    }
    rl_buffers_ready = true;
  }
  PinnedSlot &acquire_slot() {
    PinnedSlot &s = staging[next_slot++ & 1];
    if (s.in_flight) {
      gpu_check(cudaEventSynchronize(s.copied), "wait staging slot");
      s.in_flight = false;
    }
    return s;
  }
  void record_slot(PinnedSlot &s) {
    gpu_check(cudaEventRecord(s.copied, stream), "record staging slot");
    s.in_flight = true;
  }
  void copy(void *to, const void *from, size_t n) {
    gpu_check(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, stream),
              "copy boundary");
  }
  void carry_shift_gradient() {
    const size_t first_off = size_t(B) * C;
    copy(terminal_shift.p + first_off, shift_grad.p + first_off,
         (shift_count - first_off) * sizeof(bf16));
  }
  void reserve_coarse_checkpoints(int count) {
    if (checkpoints.size() < size_t(count)) {
      checkpoints.resize(count);
      shift_checkpoints.resize(count);
    }
    for (int j = 0; j < count; ++j) {
      checkpoints[j].resize(states, "WKV coarse window checkpoint");
      shift_checkpoints[j].resize(shift_count, "shift coarse window checkpoint");
    }
  }
  void reserve_loss_slots(int steps) {
    if (chunk_losses.n < size_t(steps))
      chunk_losses.resize(steps, "chunk losses");
    if (host_losses.size() < size_t(steps))
      host_losses.resize(steps);
  }
  void ensure_window_pool(int needed_chunks, size_t needed_rows) {
    needed_chunks = std::max(1, needed_chunks);
    needed_rows = std::max<size_t>(size_t(capacity), needed_rows);
    const size_t slots_s2 = size_t(std::max(1, (L - 1) / 2));
    const size_t cur_max_rows =
        std::min(win_dout_cap, win_slot_rows / slots_s2);
    if (needed_chunks <= win_chunk_cap && needed_rows <= cur_max_rows)
      return;

    const size_t dout_bytes_per_row = C * sizeof(bf16) + 1;
    const size_t bytes_per_chunk =
        states * sizeof(float) + shift_count * sizeof(bf16) +
        size_t(B + 1) * sizeof(int);

    const int old_chunk_cap = win_chunk_cap;
    const size_t old_dout_cap = win_dout_cap;
    win_chunk_cap = 0;
    win_dout_cap = win_slot_rows = 0;
    x_window = DeviceBuffer<bf16>{};
    d_out_window = DeviceBuffer<bf16>{};
    win_doc_start = DeviceBuffer<uint8_t>{};
    win_wkv_init = DeviceBuffer<float>{};
    win_shift_init = DeviceBuffer<bf16>{};
    win_offsets = DeviceBuffer<int>{};

    size_t free_b = 0, total_b = 0;
    gpu_check(cudaMemGetInfo(&free_b, &total_b), "query VRAM for window pool");
    size_t safety_reserve =
        std::max<size_t>(size_t(7) << 29, total_b / 28);
    if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB")) {
      if (*res_env)
        safety_reserve = std::max<size_t>(
            safety_reserve, static_cast<size_t>(std::stoull(res_env)) << 20);
    }
    const size_t budget_b =
        free_b > safety_reserve ? (free_b - safety_reserve) : 0;

    const int max_afford_chunks = std::max(
        1, int((budget_b * 2 / 5) / (bytes_per_chunk ? bytes_per_chunk : 1)));
#ifdef RWKV_USE_HIP
    constexpr int chunk_limit = 128;
#else
    constexpr int chunk_limit = 56;
#endif
    const int target_chunks =
        std::max(1, std::min(std::max(old_chunk_cap, needed_chunks),
                             std::min(max_afford_chunks, chunk_limit)));
    const size_t chunk_bytes = size_t(target_chunks) * bytes_per_chunk;
    const size_t rem_after_chunks =
        budget_b > chunk_bytes ? (budget_b - chunk_bytes) : 0;

    // Allocate d_out + doc_start up to 327,680 rows (~2.5 GiB) and dedicate all
    // remaining VRAM to x_window so stride=1 covers ~200k+ rows and stride=2
    // covers ~327k+ rows in a single 1-pass window (even on 80G H100!).
    const size_t max_dout_afford = std::max<size_t>(
        size_t(capacity),
        rem_after_chunks / (dout_bytes_per_row + slots_s2 * C * sizeof(bf16)));
    const size_t target_dout = std::max<size_t>(
        size_t(capacity),
        std::min(std::max(needed_rows, old_dout_cap), max_dout_afford));
    const size_t dout_bytes = target_dout * dout_bytes_per_row;
    const size_t x_budget =
        rem_after_chunks > dout_bytes ? (rem_after_chunks - dout_bytes) : 0;
    const size_t slots_s1 = size_t(std::max(1, L - 1));
    const size_t max_slot_afford =
        std::max<size_t>(slots_s1 * size_t(capacity),
                         x_budget / (size_t(C) * sizeof(bf16)));
    const size_t target_slot_rows =
        std::min(max_slot_afford, slots_s1 * target_dout);

    DeviceBuffer<bf16> x, dout, shifts;
    DeviceBuffer<uint8_t> starts;
    DeviceBuffer<float> wkv;
    DeviceBuffer<int> offsets;
    x.resize(target_slot_rows * C, "window layer-input x pool");
    dout.resize(target_dout * C, "window head d_out pool");
    starts.resize(target_dout, "window doc_start pool");
    wkv.resize(size_t(target_chunks) * states, "window layer WKV initial states");
    shifts.resize(size_t(target_chunks) * shift_count,
                  "window layer incoming shifts");
    offsets.resize(size_t(target_chunks) * (B + 1), "window packed offsets");

    x_window = std::move(x);
    d_out_window = std::move(dout);
    win_doc_start = std::move(starts);
    win_wkv_init = std::move(wkv);
    win_shift_init = std::move(shifts);
    win_offsets = std::move(offsets);
    win_chunk_cap = target_chunks;
    win_dout_cap = target_dout;
    win_slot_rows = target_slot_rows;
  }
  bf16 *win_x_ptr(int stride, size_t eff_cap, int l, size_t row_off) {
    const size_t slot = (stride == 1) ? size_t(l - 1) : size_t(l / 2 - 1);
    return x_window.p + (slot * eff_cap + row_off) * C;
  }
  bf16 *win_dout_ptr(size_t row_off) { return d_out_window.p + row_off * C; }
  uint8_t *win_doc_ptr(size_t row_off) { return win_doc_start.p + row_off; }
  float *win_wkv_ptr(int slot, int l) {
    return win_wkv_init.p + (size_t(slot) * L + l) * B * lane;
  }
  bf16 *win_shift_ptr(int slot, int l) {
    return win_shift_init.p + (size_t(slot) * L + l) * 2 * B * C;
  }
  int *win_offsets_ptr(int slot) {
    return win_offsets.p + size_t(slot) * (B + 1);
  }

  void zero(void *to, size_t n) {
    gpu_check(cudaMemsetAsync(to, 0, n, stream), "clear adjoint");
  }
  void sync() {
    gpu_check(cudaStreamSynchronize(stream), "BF16 execution");
    for (auto &slot : staging)
      slot.in_flight = false;
  }
  void single_lane() const {
    if (B != 1)
      throw std::logic_error("single-sequence executor call needs lanes=1");
  }
  void upload_embeddings_and_offsets(const FrozenModelView &m, const int *toks,
                                     int rows, const int *host_offs,
                                     int offs_count, int *dev_offs_dst,
                                     const uint8_t *host_doc = nullptr,
                                     uint8_t *dev_doc_dst = nullptr) {
    PinnedSlot &slot = acquire_slot();
    for (int t = 0; t < rows; ++t) {
      if (toks[t] < 0 || toks[t] >= V)
        throw std::invalid_argument("token out of range");
      std::copy_n(m.cpu_emb_ln0_bf16 + size_t(toks[t]) * C, C,
                  slot.input + size_t(t) * C);
    }
    gpu_check(cudaMemcpyAsync(input.p, slot.input, size_t(rows) * C * 2,
                              cudaMemcpyHostToDevice, stream),
              "upload embeddings");
    if (host_offs && dev_offs_dst && offs_count > 0) {
      std::copy_n(host_offs, offs_count, slot.offsets);
      gpu_check(cudaMemcpyAsync(dev_offs_dst, slot.offsets,
                                size_t(offs_count) * sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "upload lane offsets");
    }
    if (host_doc && dev_doc_dst && rows > 0) {
      std::copy_n(host_doc, rows, slot.doc_start);
      gpu_check(cudaMemcpyAsync(dev_doc_dst, slot.doc_start,
                                size_t(rows) * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, stream),
                "upload doc_start flags");
    }
    record_slot(slot);
  }
  static void assign_tape_activations(BlockTapeView &dst,
                                      const BlockTapeView &src) {
    const auto saved_miss = dst.miss_reduced;
    bf16 *const saved_nora_in = dst.nora_input;
    float *const saved_nora_ds = dst.nora_ds;
    const float *const saved_doc_init = dst.doc_initial_state;
    dst = src;
    dst.miss_reduced = saved_miss;
    dst.nora_input = saved_nora_in;
    dst.nora_ds = saved_nora_ds;
    dst.doc_initial_state = saved_doc_init;
  }
  void ensure_aux_tape() {
    if (aux_allocated || L <= 1)
      return;
    aux_wkv_tape.resize(wkv_tape_elements({B, chunk, H, 64}),
                        "aux WKV replay tape");
    aux_owned.allocate(capacity, proto_weights, first.p, aux_wkv_tape.p,
                       aux_wkv_tape.n, true);
    aux_allocated = true;
  }
  void bind_window_tapes(int x_stride) {
    for (int l = 0; l < L; ++l) {
      const bool use_aux = (x_stride == 2) && (L > 1) && ((l & 1) != 0);
      assign_tape_activations(tapes[l],
                              use_aux ? aux_owned.view : shared_owned.view);
      tapes[l].nora_att_shift =
          replay_shifts.p + (use_aux ? size_t(2) * B * C : 0);
      tapes[l].nora_ffn_shift =
          replay_shifts.p + (use_aux ? size_t(3) * B * C : size_t(B) * C);
    }
  }
  void ensure_selective_cache(int rows) {
    if (selective_initialized || L <= 0)
      return;
    selective_initialized = true;
    int req = -1; // -1 = auto
    if (const char *env = std::getenv("RWKV_SELECTIVE_CACHE_LAYERS");
        env && *env) {
      const std::string val(env);
      if (val == "0" || val == "off" || val == "false")
        return;
      if (val != "auto")
        req = std::max(0, std::atoi(env));
      if (req == 0)
        return;
    }
    const int row_cap = std::min(capacity, std::max(chunk, rows));
    if (row_cap <= 0)
      return;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
      return;
    // Keep generous VRAM headroom (>= 6 GiB or 10% total VRAM) for hipBLASLt
    // workspaces, RCCL buffers, and dynamic peak allocations.
    size_t min_free = std::max<size_t>(6ULL << 30, total_b / 10);
    if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB");
        res_env && *res_env) {
      min_free = std::max<size_t>(
          min_free, static_cast<size_t>(std::stoull(res_env)) << 20);
    }
    const size_t bf16_elems =
        size_t(row_cap) *
            (size_t(24) * C + size_t(proto_weights.ffn) +
             size_t(proto_weights.rank_w) + size_t(proto_weights.rank_g)) +
        size_t(2) * B * C;
    const size_t per_layer_b =
        bf16_elems * sizeof(bf16) + size_t(B) * lane * sizeof(float);
    if (per_layer_b == 0 || free_b <= min_free + per_layer_b)
      return;
    const int afford = int((free_b - min_free) / per_layer_b);
    const int target = (req > 0) ? std::min({req, afford, L}) : std::min(afford, L);
    if (target <= 0)
      return;
    try {
      std::vector<OwnedTape> pending(target);
      for (int k = 0; k < target; ++k) {
        pending[k].allocate(row_cap, proto_weights, first.p, shared_tape.p,
                            shared_tape.n, true, shared_final.p, B);
      }
      selective_tapes.swap(pending);
      selective_layers = target;
      selective_row_cap = row_cap;
      std::fprintf(
          stderr,
          "BF16 executor selective_cache_layers=%d/%d row_cap=%d (~%.2f GiB)\n",
          selective_layers, L, selective_row_cap,
          double(size_t(selective_layers) * per_layer_b) /
              double(1024ULL * 1024ULL * 1024ULL));
    } catch (...) {
      selective_tapes.clear();
      selective_layers = 0;
      selective_row_cap = 0;
    }
  }
  void ensure_full_tapes(const FrozenModelView &m) {
    if (full_owned.empty()) {
      std::vector<OwnedTape> pending(L);
      for (int l = 0; l < L; ++l)
        pending[l].allocate(capacity, m.blocks[l], first.p, shared_tape.p,
                            shared_tape.n, true, shared_final.p, B);
      full_owned.swap(pending);
    }
    for (int l = 0; l < L; ++l)
      assign_tape_activations(tapes[l], full_owned[l].view);
  }
  void forward(const FrozenModelView &m, const int *tokens, int T,
               LogitsMode mode = LogitsMode::All, bool sync_host = true,
               bool record_tape = true) {
    single_lane();
    if (T <= 0 || T > chunk)
      throw std::invalid_argument("forward chunk length");
    upload_embeddings_and_offsets(m, tokens, T, nullptr, 0, nullptr);
    if (record_tape) {
      ensure_full_tapes(m);
      for (auto &t : tapes) {
        t.time = T;
        t.doc_initial_state = nullptr;
      }
    } else {
      for (auto &t : tapes) {
        t.x = shared_owned.x.p;
        t.time = T;
        t.doc_initial_state = nullptr;
      }
    }
    if (mode == LogitsMode::All && logits.n < size_t(T) * V)
      logits.resize(size_t(T) * V, "executor forward logits");
    final_block = model_forward_state_tuning_bf16(
        stream, L, 1, T, m.blocks.data(), tapes.data(), input.p, carried.p,
        shifts.p, m.ln_out_weight, m.ln_out_bias, m.head_weight_orig, V, ping.p,
        pong.p, state_batch.p, state_final.p, workspace.p, workspace.n, norm.p,
        logits.p, carried.p, mode == LogitsMode::All, nullptr, record_tape);
    if (mode == LogitsMode::Last) {
      rwkv7_v3a_layer_norm_bf16_launch(
          stream, 1, C, final_block + size_t(T - 1) * C, m.ln_out_weight,
          m.ln_out_bias, norm.p, 1.0e-5f);
      rwkv7_v3a_linear_bf16_orig_launch(stream, 1, C, V, norm.p,
                                        m.head_weight_orig, logits.p);
    }
    last_time = mode == LogitsMode::None ? 0 : mode == LogitsMode::Last ? 1 : T;
    if (sync_host)
      sync();
  }
  void compute_output_head_grad(const FrozenModelView &m, int rows,
                                const bf16 *final_act, const int *chunk_targets,
                                const float *row_weights,
                                const TokenRklMeta *chunk_rkl_meta,
                                const TokenRlMeta *chunk_rl_meta,
                                float inv_normalizer, float temperature,
                                const BackwardOptions &options,
                                float *chunk_loss_out, bf16 *d_out_dst,
                                float *rl_metrics_ptr) {
    PinnedSlot &slot = acquire_slot();
    int active = 0;
    bool has_beh = false;
    bool has_ref = false;
    std::vector<TokenRklMeta> active_rkl;
    if (chunk_rkl_meta)
      active_rkl.reserve(rows);
    if (chunk_rl_meta)
      ensure_rl_buffers();
    for (int r = 0; r < rows; ++r) {
      const bool row_has_kl =
          chunk_rl_meta && options.kl_beta > 0.0f &&
          std::isfinite(chunk_rl_meta[r].ref_logp);
      if (row_weights[r] != 0.0f || row_has_kl) {
        slot.active_rows[active] = r;
        slot.targets[active] = chunk_targets[r];
        slot.weights[active] = row_weights[r];
        if (chunk_rkl_meta)
          active_rkl.push_back(chunk_rkl_meta[r]);
        if (chunk_rl_meta) {
          const float b = chunk_rl_meta[r].behavior_logp;
          const float rf = chunk_rl_meta[r].ref_logp;
          slot.behavior_lp[active] = b;
          slot.ref_lp[active] = rf;
          has_beh |= std::isfinite(b);
          has_ref |= (options.kl_beta > 0.0f && std::isfinite(rf));
        }
        ++active;
      }
    }
    if (active == 0) {
      zero(d_out_dst, size_t(rows) * C * sizeof(bf16));
      zero(chunk_loss_out, sizeof(float));
      return;
    }
    if (has_beh) {
      gpu_check(cudaMemcpyAsync(behavior_lp_dev.p, slot.behavior_lp,
                                active * sizeof(float), cudaMemcpyHostToDevice,
                                stream),
                "upload RL behavior log-probs");
    }
    if (has_ref) {
      gpu_check(cudaMemcpyAsync(ref_lp_dev.p, slot.ref_lp,
                                active * sizeof(float), cudaMemcpyHostToDevice,
                                stream),
                "upload RL reference log-probs");
    }
    std::vector<RklTileSummary> tile_summaries;
    bool any_tile_rkl = false;
    bool any_tile_multi_rkl = false;
    if (chunk_rkl_meta) {
      ensure_rkl_buffers();
      const int num_tiles = (active + kOutputTileRows - 1) / kOutputTileRows;
      tile_summaries.resize(num_tiles);
      for (int t = 0; t < num_tiles; ++t) {
        const int off = t * kOutputTileRows;
        const int cnt = std::min(kOutputTileRows, active - off);
        tile_summaries[t] = resolve_rkl_tile_spans(
            active_rkl.data() + off, cnt, slot.teacher_lp + off,
            slot.span_start + off, slot.span_len + off);
        any_tile_rkl |= tile_summaries[t].has_rkl;
        any_tile_multi_rkl |= tile_summaries[t].has_multi_token_spans;
        if (train_profile_summary_enabled() &&
            tile_summaries[t].multi_token_positions > 0) {
          auto &ps = train_profile_summary();
          ps.rkl_complete_spans.fetch_add(
              static_cast<std::uint64_t>(tile_summaries[t].complete_spans),
              std::memory_order_relaxed);
          ps.rkl_fallback_spans.fetch_add(
              static_cast<std::uint64_t>(tile_summaries[t].fallback_spans),
              std::memory_order_relaxed);
          ps.rkl_multi_positions.fetch_add(
              static_cast<std::uint64_t>(tile_summaries[t].multi_token_positions),
              std::memory_order_relaxed);
          ps.rkl_fallback_positions.fetch_add(
              static_cast<std::uint64_t>(tile_summaries[t].fallback_positions),
              std::memory_order_relaxed);
        }
      }
      if (any_tile_rkl) {
        gpu_check(cudaMemcpyAsync(teacher_lp_dev.p, slot.teacher_lp,
                                  active * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "upload RKL teacher log-probs");
      }
      if (any_tile_multi_rkl) {
        gpu_check(cudaMemcpyAsync(span_start_dev.p, slot.span_start,
                                  active * sizeof(int), cudaMemcpyHostToDevice,
                                  stream),
                  "upload RKL span starts");
        gpu_check(cudaMemcpyAsync(span_len_dev.p, slot.span_len,
                                  active * sizeof(int), cudaMemcpyHostToDevice,
                                  stream),
                  "upload RKL span lengths");
      }
    }
    auto make_ce_opts = [&](int tile_idx, int off) {
      CrossEntropyOptions ce_opts;
      ce_opts.soft_unlikelihood = options.soft_unlikelihood;
      ce_opts.rkl_clip = options.rkl_clip;
      if (any_tile_rkl && tile_summaries[tile_idx].has_rkl) {
        ce_opts.teacher_logprobs = teacher_lp_dev.p + off;
        if (tile_summaries[tile_idx].has_multi_token_spans) {
          ce_opts.span_start = span_start_dev.p + off;
          ce_opts.span_len = span_len_dev.p + off;
          ce_opts.student_logprobs_scratch = rkl_student_lp_scratch.p;
          ce_opts.has_multi_token_rkl_spans = true;
        }
      }
      if (has_beh)
        ce_opts.behavior_logprobs = behavior_lp_dev.p + off;
      if (has_ref)
        ce_opts.ref_logprobs = ref_lp_dev.p + off;
      ce_opts.ppo_clip_low = options.ppo_clip_low;
      ce_opts.ppo_clip_high = options.ppo_clip_high;
      ce_opts.tis_cap = options.tis_cap;
      ce_opts.kl_beta = options.kl_beta;
      ce_opts.kl_exp_cap = options.kl_exp_cap;
      ce_opts.rl_metrics_out = rl_metrics_ptr;
      return ce_opts;
    };
    if (active == rows) {
      gpu_check(cudaMemcpyAsync(targets.p, slot.targets, rows * sizeof(int),
                                cudaMemcpyHostToDevice, stream),
                "upload targets");
      gpu_check(cudaMemcpyAsync(weights.p, slot.weights, rows * sizeof(float),
                                cudaMemcpyHostToDevice, stream),
                "upload loss weights");
      record_slot(slot);
      int tile_idx = 0;
      for (int off = 0; off < rows; off += kOutputTileRows, ++tile_idx) {
        const int cnt = std::min(kOutputTileRows, rows - off);
        const bf16 *x_tile = final_act + size_t(off) * C;
        rwkv7_v3a_layer_norm_bf16_launch(stream, cnt, C, x_tile,
                                         m.ln_out_weight, m.ln_out_bias, norm.p,
                                         1.0e-5f);
        rwkv7_v3a_linear_bf16_orig_launch(stream, cnt, C, V, norm.p,
                                          m.head_weight_orig, logits.p);
        cross_entropy_forward_backward_bf16(
            stream, cnt, V, logits.p, targets.p + off, -1, chunk_loss_out,
            logits.p, float(cnt) * inv_normalizer, weights.p + off, temperature,
            off > 0, make_ce_opts(tile_idx, off));
        linear_orig_backward_input_bf16(stream, cnt, C, V, logits.p,
                                        m.head_weight_orig, gping.p);
        layer_norm_backward_input_bf16(stream, cnt, C, x_tile, m.ln_out_weight,
                                       gping.p, d_out_dst + size_t(off) * C,
                                       1.0e-5f);
      }
      return;
    }
    gpu_check(cudaMemcpyAsync(active_rows_dev.p, slot.active_rows,
                              active * sizeof(int), cudaMemcpyHostToDevice,
                              stream),
              "upload active row indices");
    gpu_check(cudaMemcpyAsync(targets.p, slot.targets, active * sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              "upload active targets");
    gpu_check(cudaMemcpyAsync(weights.p, slot.weights, active * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "upload active loss weights");
    record_slot(slot);
    rwkv7_gather_rows_bf16_launch(stream, active, C, final_act,
                                  active_rows_dev.p, gping.p);
    int tile_idx = 0;
    for (int off = 0; off < active; off += kOutputTileRows, ++tile_idx) {
      const int cnt = std::min(kOutputTileRows, active - off);
      const bf16 *x_tile = gping.p + size_t(off) * C;
      bf16 *norm_tile = norm.p + size_t(off) * C;
      rwkv7_v3a_layer_norm_bf16_launch(stream, cnt, C, x_tile, m.ln_out_weight,
                                       m.ln_out_bias, norm_tile, 1.0e-5f);
      rwkv7_v3a_linear_bf16_orig_launch(stream, cnt, C, V, norm_tile,
                                        m.head_weight_orig, logits.p);
      cross_entropy_forward_backward_bf16(
          stream, cnt, V, logits.p, targets.p + off, -1, chunk_loss_out,
          logits.p, float(cnt) * inv_normalizer, weights.p + off, temperature,
          off > 0, make_ce_opts(tile_idx, off));
      linear_orig_backward_input_bf16(stream, cnt, C, V, logits.p,
                                      m.head_weight_orig, gpong.p);
      layer_norm_backward_input_bf16(stream, cnt, C, x_tile, m.ln_out_weight,
                                     gpong.p, norm_tile, 1.0e-5f);
    }
    rwkv7_scatter_rows_bf16_launch(stream, rows, active, C, norm.p,
                                   active_rows_dev.p, d_out_dst);
  }
  void compute_layer0_v_first(const FrozenBlockWeights &w0, int B_arg,
                              int T_arg, int rows, const bf16 *x0,
                              const bf16 *att_shift0, const int *dev_offs,
                              const uint8_t *dev_doc) {
    rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, x0, w0.ln1_weight,
                                     w0.ln1_bias, shared_owned.ln1.p, 1.0e-5f);
    copy(replay_shifts.p, att_shift0, size_t(B_arg) * C * sizeof(bf16));
    rwkv7_cmix_mix_launch(stream, B_arg, T_arg, C, shared_owned.ln1.p,
                          replay_shifts.p, w0.mix_v, shared_owned.xv.p,
                          dev_offs, dev_doc);
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, shared_owned.xv.p,
                                      w0.value, first.p);
    rwkv_bf16_miss::forward(stream, rows, w0.miss[2], shared_owned.xv.p,
                            first.p, nullptr);
  }
  struct ChunkSpec {
    int rows = 0;
    float inv_normalizer = 1.0f;
    int active_lanes = 1;
    bool packed = false;
    bool has_doc_start = false;
    std::vector<int> offsets;
    std::vector<uint8_t> doc_start;
    std::vector<int> inputs;
    std::vector<int> targets;
    std::vector<float> weights;
    std::vector<TokenRklMeta> rkl;
    std::vector<TokenRlMeta> rl;
  };
  float execute_windowed_backward(const FrozenModelView &m,
                                  const std::vector<ChunkSpec> &chunks_vec,
                                  const float *initial, float temperature,
                                  const BackwardOptions &options,
                                  Executor &outer, bool any_doc_start,
                                  RlBackwardStats *rl_stats = nullptr) {
    const int steps = int(chunks_vec.size());
    size_t total_rows = 0;
    for (const auto &c : chunks_vec)
      total_rows += size_t(c.rows);
    reserve_loss_slots(steps);
    ensure_window_pool(steps, total_rows);

    const size_t slots_s1 = size_t(std::max(1, L - 1));
    size_t cap_s1 = std::min(win_dout_cap, win_slot_rows / slots_s1);
    int x_stride = (L <= 1 || total_rows <= cap_s1) ? 1 : 2;
    if (x_stride == 2 && !aux_allocated && L > 1) {
      win_chunk_cap = 0;
      win_dout_cap = 0;
      win_slot_rows = 0;
      x_window = DeviceBuffer<bf16>{};
      d_out_window = DeviceBuffer<bf16>{};
      win_doc_start = DeviceBuffer<uint8_t>{};
      ensure_aux_tape();
      ensure_window_pool(steps, total_rows);
      cap_s1 = std::min(win_dout_cap, win_slot_rows / slots_s1);
    }
    const size_t cap_s2 =
        (L <= 2) ? win_dout_cap
                 : std::min(win_dout_cap, win_slot_rows / size_t((L - 1) / 2));
    const size_t eff_row_cap = (x_stride == 1) ? cap_s1 : cap_s2;
    if (train_profile_summary_enabled()) {
      auto &ps = train_profile_summary();
      ps.windowed_calls.fetch_add(1, std::memory_order_relaxed);
      if (x_stride == 1)
        ps.stride1_calls.fetch_add(1, std::memory_order_relaxed);
      else
        ps.stride2_calls.fetch_add(1, std::memory_order_relaxed);
      ps.total_chunks.fetch_add(static_cast<std::uint64_t>(steps),
                                std::memory_order_relaxed);
      ps.total_rows.fetch_add(static_cast<std::uint64_t>(total_rows),
                              std::memory_order_relaxed);
    }

    struct Window {
      int begin = 0, end = 0;
    };
    std::vector<Window> windows;
    for (int j = 0; j < steps;) {
      int k = j;
      size_t rsum = 0;
      while (k < steps && (k - j) < win_chunk_cap &&
             rsum + size_t(chunks_vec[k].rows) <= eff_row_cap) {
        rsum += size_t(chunks_vec[k].rows);
        ++k;
      }
      if (k == j)
        throw std::logic_error("window capacity smaller than single chunk");
      windows.push_back({j, k});
      j = k;
    }

    const int num_win = int(windows.size());
    reserve_coarse_checkpoints(num_win);
    bind_window_tapes(x_stride);
    if (x_stride == 1 && num_win == 1 && steps == 1)
      ensure_selective_cache(chunks_vec[0].rows);
    const bool use_selective =
        (x_stride == 1 && num_win == 1 && steps == 1 && selective_layers > 0 &&
         chunks_vec[0].rows <= selective_row_cap);
    const int first_cached = use_selective ? (L - selective_layers) : L;
    outer.reset(initial);

    if (any_doc_start) {
      copy(doc_init_dev.p, initial, size_t(L) * lane * sizeof(float));
      zero(doc_state_grad.p, states * sizeof(float));
      for (int l = 0; l < L; ++l) {
        tapes[l].doc_initial_state = doc_init_dev.p + size_t(l) * lane;
        gradients[l].doc_state_grad = doc_state_grad.p + size_t(l) * B * lane;
      }
    } else {
      for (int l = 0; l < L; ++l) {
        tapes[l].doc_initial_state = nullptr;
        gradients[l].doc_state_grad = nullptr;
      }
    }

    zero(per_batch_gradient.p, states * sizeof(float));
    zero(shift_grad.p, shift_count * sizeof(bf16));
    float *rl_metrics_ptr = nullptr;
    if (rl_stats) {
      ensure_rl_buffers();
      zero(rl_metrics_dev.p, 6 * sizeof(float));
      rl_metrics_ptr = rl_metrics_dev.p;
    }

    // Coarse Pass 1: ONLY runs when total_rows exceeds window pool (num_win > 1).
    for (int g = 0; g < num_win; ++g) {
      copy(checkpoints[g].p, carried.p, states * sizeof(float));
      copy(shift_checkpoints[g].p, shifts.p, shift_count * sizeof(bf16));
      if (g + 1 < num_win) {
        for (int j = windows[g].begin; j < windows[g].end; ++j) {
          const auto &ch = chunks_vec[j];
          const int B_arg = ch.packed ? ch.active_lanes : 1;
          upload_embeddings_and_offsets(
              m, ch.inputs.data(), ch.rows,
              ch.packed ? ch.offsets.data() : nullptr,
              ch.packed ? (B_arg + 1) : 0, ch.packed ? offsets.p : nullptr,
              ch.has_doc_start ? ch.doc_start.data() : nullptr,
              ch.has_doc_start ? doc_start_dev.p : nullptr);
          const int *offs_arg = ch.packed ? offsets.p : nullptr;
          const uint8_t *doc_arg = ch.has_doc_start ? doc_start_dev.p : nullptr;
          for (auto &t : tapes)
            t.x = shared_owned.x.p;
          // Advance each block explicitly with B_arg active lanes while keeping
          // full [L, B, ...] strides on carried and shifts.
          const bf16 *cur_act = input.p;
          bf16 *nxt_act = pong.p;
          for (int l = 0; l < L; ++l) {
            float *wkv_state = carried.p + size_t(l) * B * lane;
            bf16 *att_s = shifts.p + size_t(l) * 2 * B * C;
            bf16 *ffn_s = att_s + size_t(B) * C;
            block_forward_state_tuning_bf16(
                stream, B_arg, ch.rows, cur_act, att_s, ffn_s, wkv_state,
                wkv_state, first.p, nxt_act, m.blocks[l], tapes[l], workspace.p,
                workspace.n, l == 0, offs_arg, false, doc_arg);
            cur_act = nxt_act;
            nxt_act = (nxt_act == ping.p) ? pong.p : ping.p;
          }
        }
      }
    }

    std::vector<size_t> slot_row_off;
    for (int g = num_win - 1; g >= 0; --g) {
      const int c_begin = windows[g].begin;
      const int c_end = windows[g].end;
      const int win_len = c_end - c_begin;
      slot_row_off.assign(win_len, 0);
      copy(carried.p, checkpoints[g].p, states * sizeof(float));
      copy(shifts.p, shift_checkpoints[g].p, shift_count * sizeof(bf16));

      size_t cur_off = 0;
      for (int j = c_begin; j < c_end; ++j) {
        const int slot = j - c_begin;
        const auto &ch = chunks_vec[j];
        slot_row_off[slot] = cur_off;
        const int B_arg = ch.packed ? ch.active_lanes : 1;
        int *dev_offs = ch.packed ? win_offsets_ptr(slot) : nullptr;
        uint8_t *dev_doc = ch.has_doc_start ? win_doc_ptr(cur_off) : nullptr;
        upload_embeddings_and_offsets(
            m, ch.inputs.data(), ch.rows,
            ch.packed ? ch.offsets.data() : nullptr,
            ch.packed ? (B_arg + 1) : 0, dev_offs,
            ch.has_doc_start ? ch.doc_start.data() : nullptr, dev_doc);
        const bf16 *cur_act = input.p;
        bf16 *nxt_act = pong.p;
        for (int l = 0; l < L; ++l) {
          float *wkv_state = carried.p + size_t(l) * B * lane;
          bf16 *att_s = shifts.p + size_t(l) * 2 * B * C;
          bf16 *ffn_s = att_s + size_t(B) * C;
          const bool cached_layer = (l >= first_cached);
          if (!cached_layer && l > 0 && (x_stride == 1 || (l & 1) == 0)) {
            copy(win_x_ptr(x_stride, eff_row_cap, l, cur_off), cur_act,
                 size_t(ch.rows) * C * sizeof(bf16));
          }
          if (!cached_layer) {
            copy(win_wkv_ptr(slot, l), wkv_state,
                 size_t(B_arg) * lane * sizeof(float));
            copy(win_shift_ptr(slot, l), att_s,
                 size_t(B_arg) * C * sizeof(bf16));
            copy(win_shift_ptr(slot, l) + size_t(B) * C, ffn_s,
                 size_t(B_arg) * C * sizeof(bf16));
            tapes[l].x = shared_owned.x.p;
          } else {
            assign_tape_activations(tapes[l],
                                    selective_tapes[l - first_cached].view);
          }
          block_forward_state_tuning_bf16(
              stream, B_arg, ch.rows, cur_act, att_s, ffn_s, wkv_state,
              wkv_state, first.p, nxt_act, m.blocks[l], tapes[l], workspace.p,
              workspace.n, l == 0, dev_offs, cached_layer, dev_doc);
          cur_act = nxt_act;
          nxt_act = (nxt_act == ping.p) ? pong.p : ping.p;
        }
        compute_output_head_grad(m, ch.rows, cur_act, ch.targets.data(),
                                 ch.weights.data(),
                                 ch.rkl.empty() ? nullptr : ch.rkl.data(),
                                 ch.rl.empty() ? nullptr : ch.rl.data(),
                                 ch.inv_normalizer, temperature, options,
                                 chunk_losses.p + j, win_dout_ptr(cur_off),
                                 rl_metrics_ptr);
        cur_off += size_t(ch.rows);
      }

      // Reverse chunk & layer backward over window g (stride=1 or stride=2):
      for (int j = c_end - 1; j >= c_begin; --j) {
        const int slot = j - c_begin;
        const auto &ch = chunks_vec[j];
        const size_t r_off = slot_row_off[slot];
        const int B_arg = ch.packed ? ch.active_lanes : 1;
        const int *dev_offs = ch.packed ? win_offsets_ptr(slot) : nullptr;
        const uint8_t *dev_doc =
            ch.has_doc_start ? win_doc_ptr(r_off) : nullptr;

        // The last forward chunk (j == c_end - 1) is already resident in input.p,
        // avoiding a redundant CPU gather + PCIe H2D upload on single-chunk batches.
        if (j != c_end - 1) {
          upload_embeddings_and_offsets(m, ch.inputs.data(), ch.rows, nullptr,
                                        0, nullptr);
        }
        if (L > 1) {
          zero(first_grad.p, size_t(ch.rows) * C * sizeof(bf16));
          // For j == c_end - 1, first.p already holds layer 0's v_first from
          // the forward pass just completed (also required if layer 0 is cached).
          if (j != c_end - 1) {
            compute_layer0_v_first(m.blocks[0], B_arg, ch.rows, ch.rows,
                                   input.p, win_shift_ptr(slot, 0), dev_offs,
                                   dev_doc);
          }
        }
        auto recompute_layer = [&](int l, bf16 *x_in, bf16 *y_out) {
          const size_t sh_off =
              ((x_stride == 2) && (L > 1) && ((l & 1) != 0))
                  ? size_t(6) * B * C
                  : size_t(4) * B * C;
          bf16 *att_rep = replay_shifts.p + sh_off;
          bf16 *ffn_rep = att_rep + size_t(B) * C;
          copy(att_rep, win_shift_ptr(slot, l),
               size_t(B_arg) * C * sizeof(bf16));
          copy(ffn_rep, win_shift_ptr(slot, l) + size_t(B) * C,
               size_t(B_arg) * C * sizeof(bf16));
          tapes[l].x = x_in;
          block_forward_state_tuning_bf16(
              stream, B_arg, ch.rows, x_in, att_rep, ffn_rep,
              win_wkv_ptr(slot, l), shared_final.p, first.p, y_out, m.blocks[l],
              tapes[l], workspace.p, workspace.n, l == 0, dev_offs, true,
              dev_doc);
        };
        const bf16 *cur_grad = win_dout_ptr(r_off);
        bf16 *nxt_grad = gpong.p;
        if (x_stride == 1) {
          for (int l = L - 1; l >= 0; --l) {
            if (l < first_cached) {
              bf16 *x_l =
                  (l == 0) ? input.p : win_x_ptr(1, eff_row_cap, l, r_off);
              recompute_layer(l, x_l, nullptr);
            }
            bf16 *grad_in = (l == 0) ? nullptr : nxt_grad;
            if (L > 1)
              gradients[l].v_first_grad = first_grad.p;
            block_backward_state_only(stream, cur_grad, grad_in, gradients[l],
                                      tapes[l], m.blocks[l], workspace.p,
                                      workspace.n, l == 0);
            if (g == 0 && j == 0 && layer_bwd_hook)
              layer_bwd_hook(l);
            cur_grad = grad_in;
            nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
          }
        } else {
          int l_top = L - 1;
          if ((L & 1) != 0) {
            bf16 *x_l = (l_top == 0)
                            ? input.p
                            : win_x_ptr(2, eff_row_cap, l_top, r_off);
            recompute_layer(l_top, x_l, nullptr);
            bf16 *grad_in = (l_top == 0) ? nullptr : nxt_grad;
            if (L > 1)
              gradients[l_top].v_first_grad = first_grad.p;
            block_backward_state_only(
                stream, cur_grad, grad_in, gradients[l_top], tapes[l_top],
                m.blocks[l_top], workspace.p, workspace.n, l_top == 0);
            if (g == 0 && j == 0 && layer_bwd_hook)
              layer_bwd_hook(l_top);
            cur_grad = grad_in;
            nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
            --l_top;
          }
          for (int l0 = l_top - 1; l0 >= 0; l0 -= 2) {
            const int l1 = l0 + 1;
            bf16 *x_l0 =
                (l0 == 0) ? input.p : win_x_ptr(2, eff_row_cap, l0, r_off);
            recompute_layer(l0, x_l0, ping.p);
            recompute_layer(l1, ping.p, nullptr);
            if (L > 1) {
              gradients[l1].v_first_grad = first_grad.p;
              gradients[l0].v_first_grad = first_grad.p;
            }
            block_backward_state_only(stream, cur_grad, nxt_grad, gradients[l1],
                                      tapes[l1], m.blocks[l1], workspace.p,
                                      workspace.n, false);
            if (g == 0 && j == 0 && layer_bwd_hook)
              layer_bwd_hook(l1);
            cur_grad = nxt_grad;
            nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
            bf16 *grad_in0 = (l0 == 0) ? nullptr : nxt_grad;
            block_backward_state_only(stream, cur_grad, grad_in0, gradients[l0],
                                      tapes[l0], m.blocks[l0], workspace.p,
                                      workspace.n, l0 == 0);
            if (g == 0 && j == 0 && layer_bwd_hook)
              layer_bwd_hook(l0);
            cur_grad = grad_in0;
            nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
          }
        }
        copy(state_gradient.p, per_batch_gradient.p, states * sizeof(float));
        if (j > 0)
          carry_shift_gradient();
      }
    }

    gpu_check(cudaMemcpyAsync(host_losses.data(), chunk_losses.p,
                              steps * sizeof(float), cudaMemcpyDeviceToHost,
                              stream),
              "read chunk losses");
    const float *grad_src = any_doc_start ? doc_state_grad.p : state_gradient.p;
    if (B > 1) {
      if (any_doc_start) {
        // Mirror doc_state_grad into state_gradient so callers reading
        // lane_state_gradients() never observe silent zeros under LPT packing.
        copy(state_gradient.p, doc_state_grad.p, states * sizeof(float));
      }
      float *summed = reduced_gradient.p;
      for (int l = 0; l < L; ++l)
        reduce_state_gradient_f32(stream, B, H, 64,
                                  grad_src + size_t(l) * B * lane,
                                  summed + size_t(l) * lane, false);
    } else if (any_doc_start) {
      copy(state_gradient.p, doc_state_grad.p, states * sizeof(float));
    }
    float host_rl_metrics[6] = {0, 0, 0, 0, 0, 0};
    if (rl_metrics_ptr) {
      gpu_check(cudaMemcpyAsync(host_rl_metrics, rl_metrics_dev.p,
                                6 * sizeof(float), cudaMemcpyDeviceToHost,
                                stream),
                "read RL backward metrics");
    }
    sync();
    if (rl_stats && rl_metrics_ptr) {
      rl_stats->kl_k3_sum += double(host_rl_metrics[0]);
      rl_stats->is_ratio_sum += double(host_rl_metrics[1]);
      rl_stats->is_tokens +=
          static_cast<std::uint64_t>(std::llround(double(host_rl_metrics[2])));
      rl_stats->kl_tokens +=
          static_cast<std::uint64_t>(std::llround(double(host_rl_metrics[3])));
      rl_stats->clipped_tokens +=
          static_cast<std::uint64_t>(std::llround(double(host_rl_metrics[4])));
      rl_stats->tis_capped_tokens +=
          static_cast<std::uint64_t>(std::llround(double(host_rl_metrics[5])));
    }
    float total = 0;
    for (int j = steps - 1; j >= 0; --j) {
      const float lval = host_losses[j];
      if (!std::isfinite(lval))
        throw std::runtime_error("nonfinite loss; optimizer not executed");
      total += lval;
    }
    return total;
  }
};
Executor::Executor(const FrozenModelView &m, int chunk, cudaStream_t s,
                   int lanes)
    : impl_(std::make_unique<Impl>(m, chunk, s, lanes)) {}
Executor::~Executor() = default;
std::vector<BlockTapeView> &Executor::tapes() { return impl_->tapes; }
DeviceBuffer<float> &Executor::state() { return impl_->carried; }
DeviceBuffer<bf16> &Executor::shifts() { return impl_->shifts; }
const float *Executor::state_gradient() const {
  return impl_->B == 1 ? impl_->state_gradient.p : impl_->reduced_gradient.p;
}
const float *Executor::lane_state_gradients() const {
  return impl_->state_gradient.p;
}
int Executor::lanes() const { return impl_->B; }
void Executor::reset(const float *initial) {
  auto &w = *impl_;
  for (int b = 0; b < w.B; ++b)
    gpu_check(cudaMemcpy2DAsync(w.carried.p + size_t(b) * w.lane,
                                size_t(w.B) * w.lane * 4, initial, w.lane * 4,
                                w.lane * 4, w.L, cudaMemcpyDeviceToDevice,
                                w.stream),
              "broadcast initial state");
  w.zero(w.shifts.p, w.shift_count * 2);
}
void Executor::forward(const FrozenModelView &m, const int *tokens, int count,
                       LogitsMode mode) {
  impl_->forward(m, tokens, count, mode);
}
void Executor::prefill(const FrozenModelView &m, const int *tokens, int count,
                       LogitsMode mode) {
  impl_->forward(m, tokens, count, mode, true, false);
}
std::vector<float> Executor::last_logits() const {
  auto &w = *impl_;
  if (!w.last_time)
    throw std::logic_error("no forward logits");
  std::vector<bf16> bits(w.V);
  gpu_check(cudaMemcpyAsync(bits.data(),
                            w.logits.p + size_t(w.last_time - 1) * w.V,
                            size_t(w.V) * 2, cudaMemcpyDeviceToHost, w.stream),
            "download logits");
  w.sync();
  std::vector<float> result(w.V);
  for (int i = 0; i < w.V; ++i)
    result[i] = to_float(bits[i]);
  return result;
}
void Executor::reserve_sequence(int tokens) {
  if (tokens < 1)
    throw std::invalid_argument("reserve_sequence needs positive tokens");
  const int typ_chunks =
      std::min(1 + (tokens - 1) / impl_->chunk, std::max(8, 18432 / impl_->chunk));
  const size_t est_rows =
      std::min<size_t>(size_t(tokens) * size_t(impl_->B), 262144);
  impl_->ensure_window_pool(typ_chunks, est_rows);
}
size_t Executor::stride1_row_capacity() const {
  const auto &w = *impl_;
  const size_t slots_s1 = size_t(std::max(1, w.L - 1));
  return std::min(w.win_dout_cap, w.win_slot_rows / slots_s1);
}
void Executor::set_layer_backward_hook(std::function<void(int)> hook) {
  impl_->layer_bwd_hook = std::move(hook);
}
float Executor::backward(const FrozenModelView &m,
                         const std::vector<int> &tokens,
                         const std::vector<float> &weights,
                         const float *initial, size_t normalizer,
                         float temperature, const std::vector<int> *label_ids,
                         const std::vector<TokenRklMeta> *rkl_meta,
                         const BackwardOptions &options,
                         const std::vector<TokenRlMeta> *rl_meta,
                         RlBackwardStats *rl_stats) {
  auto &w = *impl_;
  w.single_lane();
  if (tokens.size() < 2 || weights.size() != tokens.size() || !normalizer ||
      !std::isfinite(temperature) || temperature <= 0 ||
      !std::isfinite(options.rkl_clip) || options.rkl_clip <= 0.0f)
    throw std::invalid_argument("backward tokens/weights/normalizer");
  for (size_t i = 0; i < tokens.size(); ++i)
    if (tokens[i] < 0 || tokens[i] >= w.V || !std::isfinite(weights[i]))
      throw std::invalid_argument("invalid backward token/weight");
  if (label_ids) {
    if (label_ids->size() != tokens.size())
      throw std::invalid_argument("label size mismatch");
    for (const int id : *label_ids)
      if (id < 0 || id >= w.V)
        throw std::invalid_argument("invalid label id");
  }
  if (rkl_meta && rkl_meta->size() != tokens.size())
    throw std::invalid_argument("rkl_meta size mismatch");
  if (rl_meta && rl_meta->size() != tokens.size())
    throw std::invalid_argument("rl_meta size mismatch");
  const auto &labels = label_ids ? *label_ids : tokens;
  int length = int(tokens.size()) - 1;
  while (length > 0 && weights[length] == 0.0f &&
         !(rl_meta && options.kl_beta > 0.0f &&
           std::isfinite((*rl_meta)[length].ref_logp)))
    --length;
  w.zero(w.state_gradient.p, w.states * 4);
  w.zero(w.terminal_shift.p, w.shift_count * 2);
  if (!length) {
    w.sync();
    return 0;
  }
  const int chunks = 1 + (length - 1) / w.chunk;
  const float inv_norm = 1.0f / float(normalizer);
  std::vector<Impl::ChunkSpec> specs(chunks);
  for (int j = 0; j < chunks; ++j) {
    const int off = j * w.chunk;
    const int T = std::min(w.chunk, length - off);
    auto &sp = specs[j];
    sp.rows = T;
    sp.inv_normalizer = inv_norm;
    sp.active_lanes = 1;
    sp.packed = false;
    sp.inputs.assign(tokens.begin() + off, tokens.begin() + off + T);
    sp.targets.assign(labels.begin() + off + 1, labels.begin() + off + 1 + T);
    sp.weights.assign(weights.begin() + off + 1, weights.begin() + off + 1 + T);
    if (rkl_meta)
      sp.rkl.assign(rkl_meta->begin() + off + 1,
                    rkl_meta->begin() + off + 1 + T);
    if (rl_meta)
      sp.rl.assign(rl_meta->begin() + off + 1,
                   rl_meta->begin() + off + 1 + T);
  }
  return w.execute_windowed_backward(m, specs, initial, temperature, options,
                                     *this, false, rl_stats);
}
float Executor::backward_packed(
    const FrozenModelView &m, const std::vector<std::vector<int>> &tokens,
    const std::vector<std::vector<float>> &weights, const float *initial,
    size_t normalizer, float temperature,
    const std::vector<std::vector<int>> *label_ids,
    const std::vector<std::vector<TokenRklMeta>> *rkl_meta,
    const BackwardOptions &options,
    const std::vector<std::vector<TokenRlMeta>> *rl_meta,
    RlBackwardStats *rl_stats) {
  auto &w = *impl_;
  const int n = int(tokens.size());
  if (n < 1 || weights.size() != tokens.size() || !normalizer ||
      !std::isfinite(temperature) || temperature <= 0 ||
      !std::isfinite(options.rkl_clip) || options.rkl_clip <= 0.0f)
    throw std::invalid_argument("packed backward samples/normalizer");
  if (label_ids) {
    if (label_ids->size() != tokens.size())
      throw std::invalid_argument("packed label size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*label_ids)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed label length mismatch");
      for (const int id : (*label_ids)[b])
        if (id < 0 || id >= w.V)
          throw std::invalid_argument("invalid packed label id");
    }
  }
  if (rkl_meta) {
    if (rkl_meta->size() != tokens.size())
      throw std::invalid_argument("packed rkl_meta size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*rkl_meta)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed rkl_meta length mismatch");
    }
  }
  if (rl_meta) {
    if (rl_meta->size() != tokens.size())
      throw std::invalid_argument("packed rl_meta size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*rl_meta)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed rl_meta length mismatch");
    }
  }

  std::vector<int> sample_len(n, 0);
  int active_samples = 0;
  for (int b = 0; b < n; ++b) {
    const auto &tok = tokens[b];
    const auto &wt = weights[b];
    if (tok.size() < 2 || wt.size() != tok.size())
      throw std::invalid_argument("packed backward tokens/weights");
    for (size_t i = 0; i < tok.size(); ++i)
      if (tok[i] < 0 || tok[i] >= w.V || !std::isfinite(wt[i]))
        throw std::invalid_argument("invalid backward token/weight");
    int len = int(tok.size()) - 1;
    while (len > 0 && wt[len] == 0.0f &&
           !(rl_meta && options.kl_beta > 0.0f &&
             std::isfinite((*rl_meta)[b][len].ref_logp)))
      --len;
    sample_len[b] = len;
    if (len > 0)
      ++active_samples;
  }

  w.zero(w.state_gradient.p, w.states * 4);
  w.zero(w.terminal_shift.p, w.shift_count * 2);
  float *summed = w.B == 1 ? w.state_gradient.p : w.reduced_gradient.p;
  if (!active_samples) {
    w.zero(summed, size_t(w.L) * w.lane * 4);
    w.sync();
    return 0;
  }

  // Legacy sample-ordered 1-sample-per-lane path when consistent GEMM mode is
  // enabled AND sample count fits in w.B (preserves bit-exact per-lane dState).
  const float inv_norm = 1.0f / float(normalizer);
  if (consistent_forward_enabled() && n <= w.B) {
    int steps = 0;
    for (int b = 0; b < n; ++b)
      steps = std::max(steps, (sample_len[b] + w.chunk - 1) / w.chunk);
    std::vector<Impl::ChunkSpec> specs(steps);
    for (int j = 0; j < steps; ++j) {
      auto &sp = specs[j];
      sp.inv_normalizer = inv_norm;
      sp.packed = true;
      sp.active_lanes = w.B;
      sp.offsets.assign(1, 0);
      for (int b = 0; b < w.B; ++b) {
        const int len = b < n ? sample_len[b] : 0;
        const int off = j * w.chunk;
        const int T = std::clamp(len - off, 0, w.chunk);
        for (int t = off; t < off + T; ++t) {
          sp.inputs.push_back(tokens[b][t]);
          sp.targets.push_back(label_ids ? (*label_ids)[b][t + 1]
                                         : tokens[b][t + 1]);
          sp.weights.push_back(weights[b][t + 1]);
          if (rkl_meta)
            sp.rkl.push_back((*rkl_meta)[b][t + 1]);
          if (rl_meta)
            sp.rl.push_back((*rl_meta)[b][t + 1]);
        }
        sp.offsets.push_back(sp.offsets.back() + T);
      }
      sp.rows = sp.offsets.back();
    }
    return w.execute_windowed_backward(m, specs, initial, temperature, options,
                                       *this, false, rl_stats);
  }

  // 1D Virtual-Stream LPT Bin-Packing with doc_start state/shift resets:
  // - Eliminates ragged tail starvation by concatenating shorter samples onto
  //   nearly equal-length virtual streams.
  // - Selects virtual stream count S <= w.B that minimizes hardware SM waves +
  //   boundary overhead while keeping GEMMs saturated.
  // - Sorts virtual streams longest-first so each chunk j launches ONLY the
  //   active non-empty prefix B_act(j) <= S!
  std::vector<int> valid_idx;
  valid_idx.reserve(active_samples);
  for (int b = 0; b < n; ++b)
    if (sample_len[b] > 0)
      valid_idx.push_back(b);
  std::stable_sort(valid_idx.begin(), valid_idx.end(), [&](int a, int b) {
    return sample_len[a] > sample_len[b];
  });

  const int max_streams = std::min(int(valid_idx.size()), w.B);
  const DeviceHwInfo hw = query_device_hw(w.H);

  auto pack_onto = [&](int S, std::vector<std::vector<int>> &bins,
                       std::vector<int> &bin_lens) {
    bins.assign(S, {});
    bin_lens.assign(S, 0);
    for (int idx : valid_idx) {
      int best = 0;
      for (int s = 1; s < S; ++s)
        if (bin_lens[s] < bin_lens[best])
          best = s;
      bins[best].push_back(idx);
      bin_lens[best] += sample_len[idx];
    }
    std::vector<int> perm(S);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(),
                     [&](int a, int b) { return bin_lens[a] > bin_lens[b]; });
    std::vector<std::vector<int>> sorted_bins(S);
    std::vector<int> sorted_lens(S);
    for (int s = 0; s < S; ++s) {
      sorted_bins[s] = std::move(bins[perm[s]]);
      sorted_lens[s] = bin_lens[perm[s]];
    }
    bins = std::move(sorted_bins);
    bin_lens = std::move(sorted_lens);
  };

  int best_S = max_streams;
  if (!consistent_forward_enabled() && max_streams > 1) {
    double best_cost = 1e30;
    std::vector<std::vector<int>> cand_bins;
    std::vector<int> cand_lens;
    for (int S = 1; S <= max_streams; ++S) {
      pack_onto(S, cand_bins, cand_lens);
      const int c_steps = (cand_lens[0] + w.chunk - 1) / w.chunk;
      double cost = 0.0;
      for (int j = 0; j < c_steps; ++j) {
        const int off = j * w.chunk;
        int b_act = 0;
        int rows_j = 0;
        int max_t = 0;
        for (int s = 0; s < S; ++s) {
          const int t = std::clamp(cand_lens[s] - off, 0, w.chunk);
          if (t > 0) {
            ++b_act;
            rows_j += t;
            max_t = std::max(max_t, t);
          }
        }
        // Each chunk sweeps all 14.4 GB of model weights once (memory-bound
        // below ~4096 rows, compute-bound above ~4096 rows), so merging short
        // samples without increasing chunk count is pure profit while doubling
        // stream length for 1-2 lonely tail streams is properly penalized.
        const double gemm_cost = std::max(double(rows_j), 4096.0);
        const double wkv_cost =
            double(wkv_sm_waves(b_act, w.H, hw)) * double(max_t) * 42.0;
        const double bound_cost = double(b_act) * 180.0 + 600.0;
        cost += gemm_cost + wkv_cost + bound_cost;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best_S = S;
      }
    }
  }

  std::vector<std::vector<int>> stream_samples;
  std::vector<int> stream_lens;
  pack_onto(best_S, stream_samples, stream_lens);

  struct FlatStream {
    std::vector<int> inputs;
    std::vector<int> targets;
    std::vector<float> weights;
    std::vector<TokenRklMeta> rkl;
    std::vector<TokenRlMeta> rl;
    std::vector<uint8_t> doc_start;
  };
  std::vector<FlatStream> streams(best_S);
  const bool need_doc_start = (int(valid_idx.size()) > best_S);
  for (int s = 0; s < best_S; ++s) {
    auto &fs = streams[s];
    fs.inputs.reserve(stream_lens[s]);
    fs.targets.reserve(stream_lens[s]);
    fs.weights.reserve(stream_lens[s]);
    if (rkl_meta)
      fs.rkl.reserve(stream_lens[s]);
    if (rl_meta)
      fs.rl.reserve(stream_lens[s]);
    if (need_doc_start)
      fs.doc_start.reserve(stream_lens[s]);
    for (int idx : stream_samples[s]) {
      const int len = sample_len[idx];
      for (int t = 0; t < len; ++t) {
        fs.inputs.push_back(tokens[idx][t]);
        fs.targets.push_back(label_ids ? (*label_ids)[idx][t + 1]
                                       : tokens[idx][t + 1]);
        fs.weights.push_back(weights[idx][t + 1]);
        if (rkl_meta)
          fs.rkl.push_back((*rkl_meta)[idx][t + 1]);
        if (rl_meta)
          fs.rl.push_back((*rl_meta)[idx][t + 1]);
        if (need_doc_start)
          fs.doc_start.push_back(t == 0 ? 1 : 0);
      }
    }
  }

  const int steps = (stream_lens[0] + w.chunk - 1) / w.chunk;
  std::vector<Impl::ChunkSpec> specs(steps);
  for (int j = 0; j < steps; ++j) {
    const int off = j * w.chunk;
    int b_act = 0;
    while (b_act < best_S && stream_lens[b_act] > off)
      ++b_act;
    auto &sp = specs[j];
    sp.inv_normalizer = inv_norm;
    sp.packed = true;
    sp.active_lanes = b_act;
    sp.has_doc_start = need_doc_start;
    sp.offsets.assign(1, 0);
    for (int s = 0; s < b_act; ++s) {
      const int T = std::clamp(stream_lens[s] - off, 0, w.chunk);
      sp.inputs.insert(sp.inputs.end(), streams[s].inputs.begin() + off,
                       streams[s].inputs.begin() + off + T);
      sp.targets.insert(sp.targets.end(), streams[s].targets.begin() + off,
                        streams[s].targets.begin() + off + T);
      sp.weights.insert(sp.weights.end(), streams[s].weights.begin() + off,
                        streams[s].weights.begin() + off + T);
      if (rkl_meta) {
        sp.rkl.insert(sp.rkl.end(), streams[s].rkl.begin() + off,
                      streams[s].rkl.begin() + off + T);
      }
      if (rl_meta) {
        sp.rl.insert(sp.rl.end(), streams[s].rl.begin() + off,
                     streams[s].rl.begin() + off + T);
      }
      if (need_doc_start) {
        sp.doc_start.insert(sp.doc_start.end(),
                            streams[s].doc_start.begin() + off,
                            streams[s].doc_start.begin() + off + T);
      }
      sp.offsets.push_back(sp.offsets.back() + T);
    }
    sp.rows = sp.offsets.back();
  }
  return w.execute_windowed_backward(m, specs, initial, temperature, options,
                                     *this, need_doc_start, rl_stats);
}
std::vector<float> Executor::score(const FrozenModelView &m,
                                   const std::vector<int> &tokens,
                                   const float *initial, float temperature) {
  auto &w = *impl_;
  w.single_lane();
  if (tokens.size() < 2)
    throw std::invalid_argument("score needs at least two tokens");
  const int length = int(tokens.size()) - 1;
  std::vector<float> result(length);
  DeviceBuffer<float> out;
  out.resize(w.chunk, "teacher-forced log probabilities");
  reset(initial);
  for (int off = 0; off < length; off += w.chunk) {
    const int T = std::min(w.chunk, length - off);
    w.forward(m, tokens.data() + off, T, LogitsMode::All, true, false);
    gpu_check(cudaMemcpyAsync(w.targets.p, tokens.data() + off + 1,
                              T * sizeof(int), cudaMemcpyHostToDevice,
                              w.stream),
              "upload score targets");
    target_logprobs_bf16(w.stream, T, w.V, w.logits.p, w.targets.p, out.p,
                         temperature);
    gpu_check(cudaMemcpyAsync(result.data() + off, out.p, T * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream),
              "download log probabilities");
    w.sync();
  }
  return result;
}

struct BatchDecoder::Impl {
  struct GraphKey {
    int B;
    bool with_sample;
    bool consistent;
    const void *carried_p;
    const void *shifts_p;
    const void *head_p;
    const void *b0_r;
    const void *b0_a0;
    const void *b0_d0;
    const void *blast_d5;
    bool operator==(const GraphKey &o) const {
      return B == o.B && with_sample == o.with_sample &&
             consistent == o.consistent &&
             carried_p == o.carried_p && shifts_p == o.shifts_p &&
             head_p == o.head_p && b0_r == o.b0_r && b0_a0 == o.b0_a0 &&
             b0_d0 == o.b0_d0 && blast_d5 == o.blast_d5;
    }
  };
  struct GraphKeyHash {
    size_t operator()(const GraphKey &k) const {
      size_t h = std::hash<int>{}(k.B);
      auto mix = [&](size_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      };
      mix(size_t(k.with_sample) | (size_t(k.consistent) << 1));
      mix(reinterpret_cast<size_t>(k.carried_p));
      mix(reinterpret_cast<size_t>(k.shifts_p));
      mix(reinterpret_cast<size_t>(k.head_p));
      mix(reinterpret_cast<size_t>(k.b0_r));
      mix(reinterpret_cast<size_t>(k.b0_a0));
      mix(reinterpret_cast<size_t>(k.b0_d0));
      mix(reinterpret_cast<size_t>(k.blast_d5));
      return h;
    }
  };
  struct GraphEntry {
    bool warmed = false;
    bool failed = false;
    cudaGraphExec_t exec = nullptr;
  };

  int L, C, H, V, B, cap_B;
  size_t lane;
  cudaStream_t stream;
  DeviceBuffer<bf16> input, ping, pong, norm, logits, shifts, shifts_tmp, first, workspace;
  DeviceBuffer<float> carried, carried_tmp, state_batch, state_final;
  DeviceBuffer<float> d_inv_temp, d_u01, d_out_lp;
  DeviceBuffer<int> d_out_tok, d_bad_flag;
  std::vector<OwnedTape> owned;
  std::vector<BlockTapeView> tapes;
  uint16_t *pinned_input = nullptr;
  bf16 *pinned_logits = nullptr;
  float *pinned_sample_f32 = nullptr; // [0]=inv_temp, [1..cap_B]=u01, [1+cap_B..2*cap_B]=out_lp
  int *pinned_sample_i32 = nullptr;   // [0..cap_B-1]=out_tok, [cap_B]=bad_flag
  bool use_graphs = true;
  std::unordered_map<GraphKey, GraphEntry, GraphKeyHash> graphs;
  bool ready = false;
  Impl(const FrozenModelView &m, int rows, cudaStream_t s)
      : L(m.layers), C(m.channels), H(m.heads), V(m.vocab), B(rows), cap_B(rows),
        lane(size_t(H) * 4096), stream(s) {
    if (rows <= 0 || L <= 0 || H <= 0 || C != H * 64 || V <= 0)
      throw std::invalid_argument("invalid BF16 batch decoder dimensions");
#ifdef RWKV_USE_HIP
    use_graphs = false;
#else
    if (const char *env = std::getenv("RWKV_RL_CUDA_GRAPH"); env && *env) {
      const std::string v(env);
      if (v == "0" || v == "off" || v == "false")
        use_graphs = false;
    }
    if (!stream)
      use_graphs = false;
#endif
    const size_t activations = size_t(cap_B) * C;
    for (auto *b : {&input, &ping, &pong, &norm, &first})
      b->resize(activations, "decoder activations");
    logits.resize(size_t(cap_B) * V, "decoder logits");
    shifts.resize(size_t(L) * 2 * cap_B * C, "decoder shifts");
    carried.resize(size_t(L) * cap_B * lane, "decoder states");
    for (auto *b : {&state_batch, &state_final})
      b->resize(size_t(cap_B) * lane, "decoder state scratch");
    d_inv_temp.resize(1, "decoder sample inv_temp");
    d_u01.resize(cap_B, "decoder sample u01");
    d_out_lp.resize(cap_B, "decoder sample lp");
    d_out_tok.resize(cap_B, "decoder sample tok");
    d_bad_flag.resize(1, "decoder sample bad");
    carried.zero("zero decoder states");
    shifts.zero("zero decoder shifts");
    owned.resize(L);
    tapes.resize(L);
    size_t scratch = 0;
    for (int l = 0; l < L; ++l) {
      owned[l].allocate(cap_B, m.blocks[l], first.p, nullptr, 0, false);
      tapes[l] = owned[l].view;
      scratch = std::max(
          scratch, block_forward_workspace_bf16_elements(cap_B, 1, m.blocks[l]));
    }
    workspace.resize(scratch, "decoder block workspace");
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_input),
                            size_t(cap_B) * C * sizeof(uint16_t),
                            cudaHostAllocDefault),
              "alloc pinned decoder input");
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_logits),
                            size_t(cap_B) * V * sizeof(bf16),
                            cudaHostAllocDefault),
              "alloc pinned decoder logits");
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_sample_f32),
                            (size_t(2) * cap_B + 1) * sizeof(float),
                            cudaHostAllocDefault),
              "alloc pinned decoder sample f32");
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_sample_i32),
                            (size_t(cap_B) + 1) * sizeof(int),
                            cudaHostAllocDefault),
              "alloc pinned decoder sample i32");
  }
  void clear_graphs() {
#ifndef RWKV_USE_HIP
    for (auto &kv : graphs) {
      if (kv.second.exec)
        rwkv_gpu::check_cleanup(cudaGraphExecDestroy(kv.second.exec),
                                "cudaGraphExecDestroy");
    }
#endif
    graphs.clear();
  }
  ~Impl() {
    clear_graphs();
    if (pinned_input)
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_input), "cudaFreeHost");
    if (pinned_logits)
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_logits), "cudaFreeHost");
    if (pinned_sample_f32)
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_sample_f32), "cudaFreeHost");
    if (pinned_sample_i32)
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_sample_i32), "cudaFreeHost");
  }
  GraphKey make_key(const FrozenModelView &m, bool with_sample) const {
    const auto &b0 = m.blocks[0];
    const auto &bl = m.blocks[L - 1];
    return GraphKey{B,
                    with_sample,
                    consistent_forward_enabled(),
                    carried.p,
                    shifts.p,
                    m.head_weight_orig,
                    b0.receptance,
                    b0.miss[0].a,
                    b0.miss[0].d,
                    bl.miss[rwkv_bf16_miss::TargetCount - 1].d};
  }
  void run_body(const FrozenModelView &m, bool with_sample) {
    model_forward_state_tuning_bf16(
        stream, L, B, 1, m.blocks.data(), tapes.data(), input.p, carried.p,
        shifts.p, m.ln_out_weight, m.ln_out_bias, m.head_weight_orig, V, ping.p,
        pong.p, state_batch.p, state_final.p, workspace.p, workspace.n, norm.p,
        logits.p, carried.p, true, nullptr, false);
    if (with_sample) {
      sample_logits_bf16(stream, B, V, logits.p, d_inv_temp.p, d_u01.p,
                         d_out_tok.p, d_out_lp.p, d_bad_flag.p);
    }
  }
  void launch_body(const FrozenModelView &m, bool with_sample) {
#ifndef RWKV_USE_HIP
    if (use_graphs) {
      if (graphs.size() >= 32)
        clear_graphs();
      const GraphKey key = make_key(m, with_sample);
      auto &entry = graphs[key];
      if (entry.exec) {
        gpu_check(cudaGraphLaunch(entry.exec, stream),
                  "launch decoder CUDA graph");
        return;
      }
      if (!entry.warmed) {
        run_body(m, with_sample);
        entry.warmed = true;
        return;
      }
      if (!entry.failed) {
        // Ensure prior work on this stream completed cleanly before capture.
        gpu_check(cudaStreamSynchronize(stream), "pre-capture decoder sync");
        cudaGraph_t graph = nullptr;
        const cudaError_t beg =
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (beg == cudaSuccess) {
          bool ok = true;
          try {
            run_body(m, with_sample);
          } catch (...) {
            ok = false;
          }
          const cudaError_t end = cudaStreamEndCapture(stream, &graph);
          if (ok && end == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            const cudaError_t inst =
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            if (inst == cudaSuccess && exec != nullptr) {
              entry.exec = exec;
              gpu_check(cudaGraphLaunch(entry.exec, stream),
                        "launch captured decoder CUDA graph");
              return;
            }
          } else if (graph) {
            cudaGraphDestroy(graph);
          }
        }
        (void)cudaGetLastError();
        entry.failed = true;
      }
    }
#endif
    run_body(m, with_sample);
  }
  void sync() const {
    gpu_check(cudaStreamSynchronize(stream), "BF16 batch decode");
  }
};
BatchDecoder::BatchDecoder(const FrozenModelView &m, int rows, cudaStream_t s)
    : impl_(std::make_unique<Impl>(m, rows, s)) {}
BatchDecoder::~BatchDecoder() = default;
int BatchDecoder::rows() const { return impl_->B; }
int BatchDecoder::capacity() const { return impl_->cap_B; }
void BatchDecoder::reset_rows(int rows) {
  auto &w = *impl_;
  if (rows <= 0 || rows > w.cap_B)
    throw std::invalid_argument("decoder reset_rows out of range");
  w.B = rows;
  w.ready = false;
}
void BatchDecoder::compact(const std::vector<int> &keep_rows, int target_rows) {
  auto &w = *impl_;
  const int kept = static_cast<int>(keep_rows.size());
  const int new_B = target_rows > 0 ? target_rows : kept;
  if (new_B <= 0 || new_B > w.cap_B || kept > new_B)
    throw std::invalid_argument("decoder compact keep_rows/target_rows out of range");
  if (kept == 0) {
    w.B = new_B;
    w.ready = false;
    return;
  }
  if (new_B == w.B && kept == w.B) {
    bool identity = true;
    for (int i = 0; i < kept; ++i)
      if (keep_rows[i] != i) {
        identity = false;
        break;
      }
    if (identity)
      return;
  }
  w.carried_tmp.resize(size_t(w.L) * w.cap_B * w.lane, "decoder compact states");
  w.shifts_tmp.resize(size_t(w.L) * 2 * w.cap_B * w.C, "decoder compact shifts");
  for (int dst = 0; dst < kept; ++dst) {
    const int src = keep_rows[dst];
    if (src < 0 || src >= w.B)
      throw std::invalid_argument("decoder compact row index");
    gpu_check(cudaMemcpy2DAsync(w.carried_tmp.p + size_t(dst) * w.lane,
                                size_t(new_B) * w.lane * sizeof(float),
                                w.carried.p + size_t(src) * w.lane,
                                size_t(w.B) * w.lane * sizeof(float),
                                w.lane * sizeof(float), w.L,
                                cudaMemcpyDeviceToDevice, w.stream),
              "compact decoder state");
    gpu_check(cudaMemcpy2DAsync(w.shifts_tmp.p + size_t(dst) * w.C,
                                size_t(new_B) * w.C * sizeof(bf16),
                                w.shifts.p + size_t(src) * w.C,
                                size_t(w.B) * w.C * sizeof(bf16),
                                size_t(w.C) * sizeof(bf16), size_t(w.L) * 2,
                                cudaMemcpyDeviceToDevice, w.stream),
              "compact decoder shifts");
  }
  std::swap(w.carried, w.carried_tmp);
  std::swap(w.shifts, w.shifts_tmp);
  w.B = new_B;
  w.ready = false;
}
void BatchDecoder::load(int row, const float *state, const bf16 *shifts) {
  auto &w = *impl_;
  if (row < 0 || row >= w.B || !state || !shifts)
    throw std::invalid_argument("decoder row");
  gpu_check(cudaMemcpy2DAsync(w.carried.p + size_t(row) * w.lane,
                              size_t(w.B) * w.lane * 4, state, w.lane * 4,
                              w.lane * 4, w.L, cudaMemcpyDeviceToDevice,
                              w.stream),
            "load decoder state");
  gpu_check(cudaMemcpy2DAsync(w.shifts.p + size_t(row) * w.C,
                              size_t(w.B) * w.C * 2, shifts, size_t(w.C) * 2,
                              size_t(w.C) * 2, size_t(w.L) * 2,
                              cudaMemcpyDeviceToDevice, w.stream),
            "load decoder shifts");
}
void BatchDecoder::download(int row, std::vector<float> &state,
                            std::vector<bf16> &shifts) const {
  auto &w = *impl_;
  if (row < 0 || row >= w.B)
    throw std::invalid_argument("decoder row");
  state.resize(size_t(w.L) * w.lane);
  shifts.resize(size_t(w.L) * 2 * w.C);
  copy_snapshot_row(row, state.data(), shifts.data(), false);
}
void BatchDecoder::copy_snapshot_row(int row, void* state, void* shifts, bool device) const {
  auto &w = *impl_;
  if (row < 0 || row >= w.B) throw std::invalid_argument("decoder row");
  auto kind = device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  gpu_check(cudaMemcpy2DAsync(state, w.lane * 4,
                              w.carried.p + size_t(row) * w.lane,
                              size_t(w.B) * w.lane * 4, w.lane * 4, w.L,
                              kind, w.stream),
            "download decoder state");
  gpu_check(cudaMemcpy2DAsync(
                shifts, size_t(w.C) * 2, w.shifts.p + size_t(row) * w.C,
                size_t(w.B) * w.C * 2, size_t(w.C) * 2, size_t(w.L) * 2,
                kind, w.stream),
            "download decoder shifts");
  w.sync();
}
void BatchDecoder::forward(const FrozenModelView &m, const int *tokens) {
  auto &w = *impl_;
  for (int b = 0; b < w.B; ++b) {
    if (tokens[b] < 0 || tokens[b] >= w.V)
      throw std::invalid_argument("token out of range");
    std::copy_n(m.cpu_emb_ln0_bf16 + size_t(tokens[b]) * w.C, w.C,
                w.pinned_input + size_t(b) * w.C);
  }
  gpu_check(cudaMemcpyAsync(w.input.p, w.pinned_input,
                            size_t(w.B) * w.C * 2, cudaMemcpyHostToDevice,
                            w.stream),
            "upload decoder embeddings");
  w.launch_body(m, false);
  w.ready = true;
  w.sync();
}
void BatchDecoder::forward_and_sample(const FrozenModelView &m,
                                      const int *tokens, float temperature,
                                      const float *u01, int *out_tokens,
                                      float *out_logprobs, bool sample_now) {
  auto &w = *impl_;
  for (int b = 0; b < w.B; ++b) {
    if (tokens[b] < 0 || tokens[b] >= w.V)
      throw std::invalid_argument("token out of range");
    std::copy_n(m.cpu_emb_ln0_bf16 + size_t(tokens[b]) * w.C, w.C,
                w.pinned_input + size_t(b) * w.C);
  }
  gpu_check(cudaMemcpyAsync(w.input.p, w.pinned_input,
                            size_t(w.B) * w.C * 2, cudaMemcpyHostToDevice,
                            w.stream),
            "upload decoder embeddings");
  if (sample_now) {
    w.pinned_sample_f32[0] = 1.0f / temperature;
    std::copy_n(u01, w.B, w.pinned_sample_f32 + 1);
    gpu_check(cudaMemcpyAsync(w.d_inv_temp.p, w.pinned_sample_f32,
                              sizeof(float), cudaMemcpyHostToDevice, w.stream),
              "upload decoder inv_temp");
    gpu_check(cudaMemcpyAsync(w.d_u01.p, w.pinned_sample_f32 + 1,
                              size_t(w.B) * sizeof(float),
                              cudaMemcpyHostToDevice, w.stream),
              "upload decoder u01");
  }
  w.launch_body(m, sample_now);
  if (sample_now) {
    gpu_check(cudaMemcpyAsync(w.pinned_sample_i32, w.d_out_tok.p,
                              size_t(w.B) * sizeof(int),
                              cudaMemcpyDeviceToHost, w.stream),
              "download sampled tokens");
    gpu_check(cudaMemcpyAsync(w.pinned_sample_i32 + w.cap_B, w.d_bad_flag.p,
                              sizeof(int), cudaMemcpyDeviceToHost, w.stream),
              "download sample bad_flag");
    gpu_check(cudaMemcpyAsync(w.pinned_sample_f32 + 1 + w.cap_B, w.d_out_lp.p,
                              size_t(w.B) * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream),
              "download sampled logprobs");
  }
  w.ready = true;
  w.sync();
  if (sample_now) {
    if (w.pinned_sample_i32[w.cap_B] != 0)
      throw std::runtime_error("nonfinite rollout logits");
    std::copy_n(w.pinned_sample_i32, w.B, out_tokens);
    std::copy_n(w.pinned_sample_f32 + 1 + w.cap_B, w.B, out_logprobs);
  }
}
void BatchDecoder::row_logits_f32(int row, std::vector<float> &out) const {
  auto &w = *impl_;
  if (!w.ready || row < 0 || row >= w.B)
    throw std::invalid_argument("invalid decoder row_logits_f32");
  gpu_check(cudaMemcpyAsync(w.pinned_logits,
                            w.logits.p + size_t(row) * w.V,
                            size_t(w.V) * sizeof(bf16),
                            cudaMemcpyDeviceToHost, w.stream),
            "download single row logits");
  w.sync();
  out.resize(w.V);
  for (int v = 0; v < w.V; ++v)
    out[v] = to_float(w.pinned_logits[v]);
}
void BatchDecoder::invalidate_graphs() { impl_->clear_graphs(); }
const bf16 *BatchDecoder::logits_bf16() const {
  auto &w = *impl_;
  if (!w.ready)
    throw std::logic_error("no decoder logits");
  gpu_check(cudaMemcpyAsync(w.pinned_logits, w.logits.p,
                            size_t(w.B) * w.V * sizeof(bf16),
                            cudaMemcpyDeviceToHost, w.stream),
            "download decoder logits");
  w.sync();
  return w.pinned_logits;
}
std::vector<float> BatchDecoder::logits() const {
  auto &w = *impl_;
  const bf16 *bits = logits_bf16();
  const size_t total = size_t(w.B) * w.V;
  std::vector<float> result(total);
  for (size_t i = 0; i < total; ++i)
    result[i] = to_float(bits[i]);
  return result;
}
} // namespace rwkv_bf16_training
