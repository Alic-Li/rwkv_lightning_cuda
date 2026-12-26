#include "executor_impl.hpp"
#include <algorithm>

namespace rwkv_bf16_training {

Executor::Impl::Impl(const FrozenModelView &m, int time, cudaStream_t s,
                     int lanes)
    : L(m.layers), C(m.channels), H(m.heads), V(m.vocab), chunk(time), B(lanes),
      capacity(time * lanes), lane(size_t(H) * 4096),
      states(size_t(L) * lanes * lane), shift_count(size_t(L) * 2 * lanes * C),
      stream(s) {
  if (time <= 0 || lanes <= 0 || L <= 0 || H <= 0 || C != H * 64 || V <= 0 ||
      size_t(time) * lanes > 65535)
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
  input_tokens_dev.resize(capacity, "executor input tokens");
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
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&slot.tokens_in),
                            capacity * sizeof(int), cudaHostAllocDefault),
              "alloc pinned input tokens");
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
            size_t(capacity) * m.blocks[l].miss[i].rank, "frozen MiSS reduced");
        tapes[l].miss_reduced[i] = frozen_miss_scratch[l].miss_reduced[i].p;
      }
    }
    scratch = std::max(
        {scratch,
         block_forward_workspace_bf16_elements(1, capacity, m.blocks[l]),
         block_backward_workspace_bf16_elements(1, capacity, m.blocks[l])});
    const size_t state_at = size_t(l) * B * lane,
                 shift_at = size_t(l) * 2 * B * C;
    const bool keep_l0_att = (m.full_grad != nullptr);
    gradients[l] = {state_gradient.p + state_at,
                    per_batch_gradient.p + state_at,
                    (l == 0 && !keep_l0_att) ? nullptr : shift_grad.p + shift_at,
                    shift_grad.p + shift_at + size_t(B) * C,
                    (L > 1) ? first_grad.p : nullptr,
                    (l == 0 && !keep_l0_att) ? nullptr
                                             : terminal_shift.p + shift_at,
                    terminal_shift.p + shift_at + size_t(B) * C,
                    nullptr};
  }
  size_t nora_in = 0, nora_rank = 0;
  for (const auto &b : m.blocks) {
    if (b.full_grad || b.gate_w || b.gate_a || b.gate_g || b.gate_v) {
      nora_in = std::max(nora_in, size_t(capacity) * std::max(b.channels, b.ffn));
    }
    for (const auto &a : b.miss)
      if (a.a) {
        nora_in = std::max(nora_in, size_t(capacity) * a.in);
        nora_rank = std::max(nora_rank, size_t(capacity) * a.rank);
      }
  }
  if (nora_in) {
    nora_input.resize(nora_in, "NoRA/full shared input replay");
    if (nora_rank)
      nora_ds.resize(nora_rank, "NoRA shared latent adjoint");
    for (auto &t : tapes) {
      t.nora_input = nora_input.p;
      t.nora_ds = nora_rank ? nora_ds.p : nullptr;
    }
  }
  workspace.resize(scratch, "executor block workspace");
  reserve_coarse_checkpoints(2);
}

Executor::Impl::~Impl() {
  for (auto &slot : staging) {
    if (slot.in_flight && slot.copied)
      rwkv_gpu::check_cleanup(cudaEventSynchronize(slot.copied),
                              "cudaEventSynchronize");
    if (slot.copied)
      rwkv_gpu::check_cleanup(cudaEventDestroy(slot.copied),
                              "cudaEventDestroy");
    if (slot.input)
      rwkv_gpu::check_cleanup(cudaFreeHost(slot.input), "cudaFreeHost");
    if (slot.tokens_in)
      rwkv_gpu::check_cleanup(cudaFreeHost(slot.tokens_in), "cudaFreeHost");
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

Executor::Impl::PinnedSlot &Executor::Impl::acquire_slot() {
  PinnedSlot &s = staging[next_slot++ & 1];
  if (s.in_flight) {
    gpu_check(cudaEventSynchronize(s.copied), "wait staging slot");
    s.in_flight = false;
  }
  return s;
}

void Executor::Impl::record_slot(PinnedSlot &s) {
  gpu_check(cudaEventRecord(s.copied, stream), "record staging slot");
  s.in_flight = true;
}

void Executor::Impl::copy(void *to, const void *from, size_t n) {
  gpu_check(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, stream),
            "copy boundary");
}

void Executor::Impl::zero(void *to, size_t n) {
  gpu_check(cudaMemsetAsync(to, 0, n, stream), "clear adjoint");
}

void Executor::Impl::sync() {
  gpu_check(cudaStreamSynchronize(stream), "BF16 execution");
  for (auto &slot : staging)
    slot.in_flight = false;
}

void Executor::Impl::single_lane() const {
  if (B != 1)
    throw std::logic_error("single-sequence executor call needs lanes=1");
}

void Executor::Impl::upload_input_tokens(const int *toks, int rows) {
  PinnedSlot &slot = acquire_slot();
  for (int t = 0; t < rows; ++t) {
    if (toks[t] < 0 || toks[t] >= V)
      throw std::invalid_argument("token out of range");
    slot.tokens_in[t] = toks[t];
  }
  gpu_check(cudaMemcpyAsync(input_tokens_dev.p, slot.tokens_in,
                            size_t(rows) * sizeof(int), cudaMemcpyHostToDevice,
                            stream),
            "upload input tokens");
  record_slot(slot);
}

void Executor::Impl::upload_embeddings_and_offsets(
    const FrozenModelView &m, const int *toks, int rows, const int *host_offs,
    int offs_count, int *dev_offs_dst, const uint8_t *host_doc,
    uint8_t *dev_doc_dst) {
  PinnedSlot &slot = acquire_slot();
  if (m.gpu_emb_weight && m.gpu_ln0_weight && m.gpu_ln0_bias) {
#ifdef RWKV_USE_HIP
    throw std::runtime_error(
        "full-parameter GPU embedding gather requires CUDA backend");
#else
    for (int t = 0; t < rows; ++t) {
      if (toks[t] < 0 || toks[t] >= V)
        throw std::invalid_argument("token out of range");
      slot.tokens_in[t] = toks[t];
    }
    gpu_check(cudaMemcpyAsync(input_tokens_dev.p, slot.tokens_in,
                              size_t(rows) * sizeof(int),
                              cudaMemcpyHostToDevice, stream),
              "upload input token ids");
    full_gather_emb_ln0_bf16(stream, rows, C, V, input_tokens_dev.p,
                             m.gpu_emb_weight, m.gpu_ln0_weight, m.gpu_ln0_bias,
                             input.p);
#endif
  } else {
    for (int t = 0; t < rows; ++t) {
      if (toks[t] < 0 || toks[t] >= V)
        throw std::invalid_argument("token out of range");
      std::copy_n(m.cpu_emb_ln0_bf16 + size_t(toks[t]) * C, C,
                  slot.input + size_t(t) * C);
    }
    gpu_check(cudaMemcpyAsync(input.p, slot.input, size_t(rows) * C * 2,
                              cudaMemcpyHostToDevice, stream),
              "upload embeddings");
  }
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

void Executor::Impl::reset(const float *initial) {
  for (int b = 0; b < B; ++b)
    gpu_check(cudaMemcpy2DAsync(carried.p + size_t(b) * lane,
                                size_t(B) * lane * 4, initial, lane * 4,
                                lane * 4, L, cudaMemcpyDeviceToDevice, stream),
              "broadcast initial state");
  zero(shifts.p, shift_count * 2);
}

} // namespace rwkv_bf16_training
