#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "tape.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

namespace rwkv_bf16_training {

struct BatchDecoder::Impl {
  struct GraphKey {
    int B;
    bool with_sample;
    bool consistent;
    bool nora_fast_bf16;
    const void *carried_p;
    const void *shifts_p;
    const void *head_p;
    const void *b0_r;
    uint64_t adapter_sig_lo;
    uint64_t adapter_sig_hi;
    bool operator==(const GraphKey &o) const {
      return B == o.B && with_sample == o.with_sample &&
             consistent == o.consistent &&
             nora_fast_bf16 == o.nora_fast_bf16 &&
             carried_p == o.carried_p && shifts_p == o.shifts_p &&
             head_p == o.head_p && b0_r == o.b0_r &&
             adapter_sig_lo == o.adapter_sig_lo &&
             adapter_sig_hi == o.adapter_sig_hi;
    }
  };
  struct GraphKeyHash {
    size_t operator()(const GraphKey &k) const {
      size_t h = std::hash<int>{}(k.B);
      auto mix = [&](size_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      };
      mix(size_t(k.with_sample) | (size_t(k.consistent) << 1) |
          (size_t(k.nora_fast_bf16) << 2));
      mix(reinterpret_cast<size_t>(k.carried_p));
      mix(reinterpret_cast<size_t>(k.shifts_p));
      mix(reinterpret_cast<size_t>(k.head_p));
      mix(reinterpret_cast<size_t>(k.b0_r));
      mix(size_t(k.adapter_sig_lo));
      mix(size_t(k.adapter_sig_hi));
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
  DeviceBuffer<bf16> input, ping, pong, norm, logits, shifts, shifts_tmp, first,
      workspace;
  DeviceBuffer<float> carried, carried_tmp, state_batch, state_final;
  DeviceBuffer<float> d_inv_temp, d_u01, d_out_lp;
  DeviceBuffer<int> d_out_tok, d_bad_flag;
  std::vector<executor_detail::OwnedTape> owned;
  std::vector<BlockTapeView> tapes;
  uint16_t *pinned_input = nullptr;
  bf16 *pinned_logits = nullptr;
  float *pinned_sample_f32 =
      nullptr; // [0]=inv_temp, [1..cap_B]=u01, [1+cap_B..2*cap_B]=out_lp
  int *pinned_sample_i32 = nullptr; // [0..cap_B-1]=out_tok, [cap_B]=bad_flag
  bool use_graphs = true;
  uint64_t graph_scratch_gen = 0;
  std::unordered_map<GraphKey, GraphEntry, GraphKeyHash> graphs;
  bool ready = false;
  Impl(const FrozenModelView &m, int rows, cudaStream_t s)
      : L(m.layers), C(m.channels), H(m.heads), V(m.vocab), B(rows),
        cap_B(rows), lane(size_t(H) * 4096), stream(s) {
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
      scratch = std::max(scratch, block_forward_workspace_bf16_elements(
                                      cap_B, 1, m.blocks[l]));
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
    uint64_t sig_lo = 0xcbf29ce484222325ULL;
    uint64_t sig_hi = 0x9e3779b97f4a7c15ULL;
    auto mix64 = [&](uint64_t v) {
      v ^= v >> 30;
      v *= 0xbf58476d1ce4e5b9ULL;
      v ^= v >> 27;
      v *= 0x94d049bb133111ebULL;
      v ^= v >> 31;
      sig_lo ^= v + 0x9e3779b97f4a7c15ULL + (sig_lo << 6) + (sig_lo >> 2);
      sig_hi = (sig_hi * 0x100000001b3ULL) ^ (v + 0x517cc1b727220a95ULL);
    };
    for (int l = 0; l < L; ++l) {
      const auto &blk = m.blocks[l];
      for (int t = 0; t < rwkv_bf16_miss::TargetCount; ++t) {
        const auto &lin = blk.miss[t];
        if (!lin.d && !lin.a)
          continue;
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &lin.scale, sizeof(scale_bits));
        mix64((uint64_t(l) << 32) | (uint64_t(t) << 16) |
              uint64_t(lin.rank & 0xffff));
        mix64(reinterpret_cast<uintptr_t>(lin.d));
        mix64(reinterpret_cast<uintptr_t>(lin.a));
        mix64(reinterpret_cast<uintptr_t>(lin.d_twice));
        mix64(uint64_t(scale_bits));
      }
    }
    return GraphKey{B,
                    with_sample,
                    consistent_forward_enabled(),
                    rwkv_bf16_nora::fast_bf16_enabled(),
                    carried.p,
                    shifts.p,
                    m.head_weight_orig,
                    b0.receptance,
                    sig_lo,
                    sig_hi};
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
      const uint64_t cur_scratch_gen = rwkv_bf16_nora::scratch_generation();
      if (cur_scratch_gen != graph_scratch_gen) {
        clear_graphs();
        graph_scratch_gen = cur_scratch_gen;
      }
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
        const uint64_t after_gen = rwkv_bf16_nora::scratch_generation();
        if (after_gen != graph_scratch_gen) {
          // Growing thread-local NoRA scratch freed pointers baked into older
          // graphs; drop them before marking this shape warmed.
          clear_graphs();
          graph_scratch_gen = after_gen;
          graphs[key].warmed = true;
        } else {
          entry.warmed = true;
        }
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
    throw std::invalid_argument(
        "decoder compact keep_rows/target_rows out of range");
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
  w.carried_tmp.resize(size_t(w.L) * w.cap_B * w.lane,
                       "decoder compact states");
  w.shifts_tmp.resize(size_t(w.L) * 2 * w.cap_B * w.C,
                      "decoder compact shifts");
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
void BatchDecoder::copy_snapshot_row(int row, void *state, void *shifts,
                                     bool device) const {
  auto &w = *impl_;
  if (row < 0 || row >= w.B)
    throw std::invalid_argument("decoder row");
  auto kind = device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  gpu_check(cudaMemcpy2DAsync(
                state, w.lane * 4, w.carried.p + size_t(row) * w.lane,
                size_t(w.B) * w.lane * 4, w.lane * 4, w.L, kind, w.stream),
            "download decoder state");
  gpu_check(cudaMemcpy2DAsync(shifts, size_t(w.C) * 2,
                              w.shifts.p + size_t(row) * w.C,
                              size_t(w.B) * w.C * 2, size_t(w.C) * 2,
                              size_t(w.L) * 2, kind, w.stream),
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
  gpu_check(cudaMemcpyAsync(w.input.p, w.pinned_input, size_t(w.B) * w.C * 2,
                            cudaMemcpyHostToDevice, w.stream),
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
  gpu_check(cudaMemcpyAsync(w.input.p, w.pinned_input, size_t(w.B) * w.C * 2,
                            cudaMemcpyHostToDevice, w.stream),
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
                              size_t(w.B) * sizeof(int), cudaMemcpyDeviceToHost,
                              w.stream),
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
  gpu_check(cudaMemcpyAsync(w.pinned_logits, w.logits.p + size_t(row) * w.V,
                            size_t(w.V) * sizeof(bf16), cudaMemcpyDeviceToHost,
                            w.stream),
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
