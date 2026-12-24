#include "executor_impl.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>

namespace rwkv_bf16_training {

void Executor::Impl::forward(const FrozenModelView &m, const int *tokens, int T,
                             LogitsMode mode, bool record_tape,
                             const ForwardFeatures *features,
                             const int *lane_offsets, int skip_logits) {
  if (!lane_offsets)
    single_lane();
  if (T <= 0 || T > (lane_offsets ? capacity : chunk) ||
      skip_logits < 0 || skip_logits >= T ||
      (skip_logits && mode != LogitsMode::All))
    throw std::invalid_argument("forward chunk length");
  upload_embeddings_and_offsets(m, tokens, T, lane_offsets, B + 1, offsets.p);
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
  const int head_rows = mode == LogitsMode::None ? 0 :
                        mode == LogitsMode::Last ? 1 : T - skip_logits;
  if (logits.n < size_t(head_rows) * V)
    logits.resize(size_t(head_rows) * V, "executor forward logits");
  const bf16 *final_block = model_forward_state_tuning_bf16(
      stream, L, B, T, m.blocks.data(), tapes.data(), input.p, carried.p,
      shifts.p, m.ln_out_weight, m.ln_out_bias, m.head_weight_orig, V, ping.p,
      pong.p, state_batch.p, state_final.p, workspace.p, workspace.n, norm.p,
      logits.p, carried.p, mode == LogitsMode::All && !skip_logits,
      lane_offsets ? offsets.p : nullptr, record_tape, nullptr, features);
  if (mode == LogitsMode::Last || skip_logits) {
    // Keep the recurrent path at its original shape. Compact only the head.
    const int rows = head_rows;
    rwkv7_v3a_layer_norm_bf16_launch(
        stream, rows, C, final_block + size_t(T - rows) * C, m.ln_out_weight,
        m.ln_out_bias, norm.p, 1.0e-5f);
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, V, norm.p,
                                      m.head_weight_orig, logits.p);
  }
  last_time = head_rows;
  sync();
}

std::vector<float> Executor::Impl::last_logits() {
  if (!last_time)
    throw std::logic_error("no forward logits");
  std::vector<bf16> bits(V);
  gpu_check(cudaMemcpyAsync(bits.data(), logits.p + size_t(last_time - 1) * V,
                            size_t(V) * 2, cudaMemcpyDeviceToHost, stream),
            "download logits");
  sync();
  std::vector<float> result(V);
  for (int i = 0; i < V; ++i)
    result[i] = to_float(bits[i]);
  return result;
}

std::vector<float> Executor::Impl::score(const FrozenModelView &m,
                                         const std::vector<int> &tokens,
                                         const float *initial,
                                         float temperature,
                                         const std::vector<int> *label_ids) {
  if (tokens.size() < 2)
    throw std::invalid_argument("score needs at least two tokens");
  if (label_ids) {
    if (label_ids->size() != tokens.size())
      throw std::invalid_argument("score label_ids length must match tokens");
    for (std::size_t i = 1; i < label_ids->size(); ++i) {
      const int id = (*label_ids)[i];
      if (id < 0 || id >= V)
        throw std::out_of_range("score label_ids entry out of vocab range");
    }
  }
  const int *target_src = label_ids ? label_ids->data() : tokens.data();
  const int length = int(tokens.size()) - 1;
  const int step_chunk = std::min(chunk, Executor::kOutputTileRows);
  std::vector<float> result(length);
  DeviceBuffer<float> out;
  out.resize(step_chunk, "teacher-forced log probabilities");
  reset(initial);
  std::vector<int> lane_offsets;
  if (B > 1)
    lane_offsets.resize(static_cast<std::size_t>(B) + 1, 0);
  for (int off = 0; off < length; off += step_chunk) {
    const int T = std::min(step_chunk, length - off);
    const int *lo_ptr = nullptr;
    if (B > 1) {
      lane_offsets[0] = 0;
      for (int b = 1; b <= B; ++b)
        lane_offsets[static_cast<std::size_t>(b)] = T;
      lo_ptr = lane_offsets.data();
    }
    forward(m, tokens.data() + off, T, LogitsMode::All, /*record_tape=*/false,
            nullptr, lo_ptr);
    gpu_check(cudaMemcpyAsync(targets.p, target_src + off + 1,
                              T * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload score targets");
    target_logprobs_bf16(stream, T, V, logits.p, targets.p, out.p, temperature);
    gpu_check(cudaMemcpyAsync(result.data() + off, out.p, T * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              "download log probabilities");
    sync();
  }
  return result;
}

} // namespace rwkv_bf16_training
