#pragma once

#include "chunk_plan.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "tape.hpp"
#include <array>

namespace rwkv_bf16_training {

// Private to the training library. Public callers only see Executor's PImpl.
struct Executor::Impl {
  struct FrozenMissLayerScratch {
    std::array<DeviceBuffer<float>, rwkv_bf16_miss::TargetCount> miss_reduced;
  };

  using OwnedTape = executor_detail::OwnedTape;
  int L, C, H, V, chunk, B, capacity, last_time = 0;
  size_t lane, states, shift_count;
  cudaStream_t stream;
  DeviceBuffer<bf16> input, ping, pong, norm, logits, gping, gpong, shifts,
      shift_grad, first, first_grad, workspace, terminal_shift, nora_input,
      replay_shifts;
  DeviceBuffer<float> nora_ds;
  DeviceBuffer<int> targets, offsets, active_rows_dev, span_start_dev,
      span_len_dev, input_tokens_dev;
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
  int selective_wkv_layers = 0;
  int selective_row_cap = 0;
  size_t selective_wkv_elems = 0;
  uint64_t selective_adapter_sig = 0;
  bool selective_initialized = false;
  bool selective_budget_capped = false;
  std::function<void(int)> layer_bwd_hook;
  std::vector<FrozenMissLayerScratch> frozen_miss_scratch;
  std::vector<BlockTapeView> tapes;
  std::vector<BlockBackwardState> gradients;
  std::vector<DeviceBuffer<float>> checkpoints;
  std::vector<DeviceBuffer<bf16>> shift_checkpoints;
  // Windowed 1-pass layer-input cache: stores layers 1..L-1 (layer 0 uses
  // uploaded embeddings directly) and skips dead ffn_value GEMMs on recompute.
  // win_wkv_init and win_shift_init are compactly indexed by active lane-chunks
  // (sum of per-chunk active_lanes), avoiding wasted slots on partial-lane
  // packed chunks and eliminating unnecessary multi-window double-forward.
  DeviceBuffer<bf16> x_window, d_out_window, win_shift_init;
  DeviceBuffer<float> win_wkv_init;
  DeviceBuffer<int> win_offsets;
  int win_chunk_cap = 0;
  size_t win_lane_cap = 0;
  size_t win_slot_rows = 0; // total (layer_slot * row) capacity in x_window
  size_t win_dout_cap = 0; // total row capacity in d_out_window / win_doc_start
  bool win_pool_capped = false;
  std::vector<float> host_losses;
  struct PinnedSlot {
    uint16_t *input = nullptr;
    int *tokens_in = nullptr;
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

  // Allocation, stream operations and double-buffered host staging.
  Impl(const FrozenModelView &m, int time, cudaStream_t s, int lanes);
  ~Impl();
  PinnedSlot &acquire_slot();
  void record_slot(PinnedSlot &s);
  void copy(void *to, const void *from, size_t n);
  void zero(void *to, size_t n);
  void sync();
  void single_lane() const;
  void upload_embeddings_and_offsets(const FrozenModelView &m, const int *toks,
                                     int rows, const int *host_offs,
                                     int offs_count, int *dev_offs_dst,
                                     const uint8_t *host_doc = nullptr,
                                     uint8_t *dev_doc_dst = nullptr);

  void reset(const float *initial);

  // Window pools, checkpoints and activation lifetime.
  void reserve_sequence(int tokens);
  size_t stride1_row_capacity() const;
  void reserve_coarse_checkpoints(int count);
  void reset_window_pool();
  void ensure_window_pool(int needed_chunks, size_t needed_rows,
                          size_t needed_lanes = 0);
  void clear_selective_cache();
  static void assign_tape_activations(BlockTapeView &dst,
                                      const BlockTapeView &src);
  void ensure_aux_tape();
  void bind_window_tapes(int x_stride);
  void ensure_full_tapes(const FrozenModelView &m);

  bf16 *win_x_ptr(int stride, size_t eff_cap, int l, size_t row_off) {
    const size_t slot = (stride == 1) ? size_t(l - 1) : size_t(l / 2 - 1);
    return x_window.p + (slot * eff_cap + row_off) * C;
  }
  bf16 *win_dout_ptr(size_t row_off) { return d_out_window.p + row_off * C; }
  uint8_t *win_doc_ptr(size_t row_off) { return win_doc_start.p + row_off; }
  float *win_wkv_ptr(size_t lane_off, int active_lanes, int l) {
    return win_wkv_init.p +
           (lane_off * size_t(L) + size_t(l) * size_t(active_lanes)) * lane;
  }
  bf16 *win_att_shift_ptr(size_t lane_off, int active_lanes, int l) {
    return win_shift_init.p +
           (lane_off * size_t(L) + size_t(l) * size_t(active_lanes)) *
               size_t(2) * C;
  }
  bf16 *win_ffn_shift_ptr(size_t lane_off, int active_lanes, int l) {
    return win_att_shift_ptr(lane_off, active_lanes, l) +
           size_t(active_lanes) * C;
  }
  int *win_offsets_ptr(int slot) {
    return win_offsets.p + size_t(slot) * (B + 1);
  }

  // Forward, single/packed prefill and scoring.
  void forward(const FrozenModelView &m, const int *tokens, int T,
               LogitsMode mode, bool record_tape,
               const ForwardFeatures *features = nullptr,
               const int *lane_offsets = nullptr, int skip_logits = 0);

  std::vector<float> last_logits();
  std::vector<float> score(const FrozenModelView &m,
                           const std::vector<int> &tokens, const float *initial,
                           float temperature,
                           const std::vector<int> *label_ids = nullptr);

  // Tiled output projection, loss and gradient.
  void ensure_rkl_buffers();
  void ensure_rl_buffers();
  void reserve_loss_slots(int steps);
  void compute_output_head_grad(
      const FrozenModelView &m, int rows, const bf16 *final_act,
      const int *chunk_targets, const float *row_weights,
      const TokenRklMeta *chunk_rkl_meta, const TokenRlMeta *chunk_rl_meta,
      const int *chunk_offsets, int active_lanes,
      const uint8_t *chunk_doc_start, float inv_normalizer, float temperature,
      const BackwardOptions &options, float *chunk_loss_out, bf16 *d_out_dst,
      float *rl_metrics_ptr);

  // Windowed backward and replay.
  void upload_input_tokens(const int *toks, int rows);
  void carry_shift_gradient(bool carry_layer0_att = false);
  void compute_layer0_v_first(const FrozenBlockWeights &w0, int B_arg,
                              int T_arg, int rows, const bf16 *x0,
                              const bf16 *att_shift0, const int *dev_offs,
                              const uint8_t *dev_doc);

  using ChunkSpec = executor_detail::ChunkSpec;
  executor_detail::ChunkPlanner planner() const { return {V, chunk, B, H}; }

  struct Window {
    int begin, end;
  };
  struct WindowPlan {
    std::vector<Window> windows;
    int stride;
    size_t row_capacity;
    int first_cached;
  };
  void ensure_selective_cache(const FrozenModelView &m,
                              const std::vector<ChunkSpec> &chunks_vec,
                              const std::vector<Window> &windows);
  WindowPlan plan_windows(const FrozenModelView &m,
                          const std::vector<ChunkSpec> &chunks_vec);
  void checkpoint_windows(const FrozenModelView &m,
                          const std::vector<ChunkSpec> &chunks_vec,
                          const std::vector<Window> &windows,
                          bool advance_last = false);
  void replay_window(
      const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
      const WindowPlan &plan, int g, std::vector<size_t> &slot_row_off,
      const std::vector<std::array<float *, rwkv_bf16_miss::TargetCount>>
          &base_miss_reduced,
      float temperature, const BackwardOptions &options,
      float *rl_metrics_ptr);
  float finish_backward(int steps, bool any_doc_start, float *rl_metrics_ptr,
                        RlBackwardStats *rl_stats,
                        bool allow_nonfinite_loss = false);
  float execute_windowed_backward(const FrozenModelView &m,
                                  const std::vector<ChunkSpec> &chunks_vec,
                                  const float *initial, float temperature,
                                  const BackwardOptions &options,
                                  RlBackwardStats *rl_stats,
                                  bool continuation = false);
};

} // namespace rwkv_bf16_training
