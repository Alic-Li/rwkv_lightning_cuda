#include "executor_impl.hpp"
#include "profile.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace rwkv_bf16_training {

void Executor::Impl::carry_shift_gradient() {
  const size_t first_off = size_t(B) * C;
  copy(terminal_shift.p + first_off, shift_grad.p + first_off,
       (shift_count - first_off) * sizeof(bf16));
}

void Executor::Impl::compute_layer0_v_first(const FrozenBlockWeights &w0,
                                            int B_arg, int T_arg, int rows,
                                            const bf16 *x0,
                                            const bf16 *att_shift0,
                                            const int *dev_offs,
                                            const uint8_t *dev_doc) {
  rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, x0, w0.ln1_weight,
                                   w0.ln1_bias, shared_owned.ln1.p, 1.0e-5f);
  copy(replay_shifts.p, att_shift0, size_t(B_arg) * C * sizeof(bf16));
  rwkv7_cmix_mix_launch(stream, B_arg, T_arg, C, shared_owned.ln1.p,
                        replay_shifts.p, w0.mix_v, shared_owned.xv.p, dev_offs,
                        dev_doc);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, shared_owned.xv.p,
                                    w0.value, first.p);
  rwkv_bf16_miss::forward(stream, rows, w0.miss[2], shared_owned.xv.p, first.p,
                          nullptr);
}

Executor::Impl::WindowPlan
Executor::Impl::plan_windows(const std::vector<ChunkSpec> &chunks_vec) {
  const int steps = int(chunks_vec.size());
  size_t total_rows = 0;
  for (const auto &c : chunks_vec)
    total_rows += size_t(c.rows);
  reserve_loss_slots(steps);
  ensure_window_pool(steps, total_rows);

  size_t cap_s1 = stride1_row_capacity();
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
    cap_s1 = stride1_row_capacity();
  }
  const size_t cap_s2 =
      (L <= 2) ? win_dout_cap
               : std::min(win_dout_cap, win_slot_rows / size_t((L - 1) / 2));
  const size_t eff_row_cap = (x_stride == 1) ? cap_s1 : cap_s2;
  executor_detail::profile_window(x_stride, steps, total_rows);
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
  return {std::move(windows), x_stride, eff_row_cap, first_cached};
}

void Executor::Impl::checkpoint_windows(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const std::vector<Window> &windows, bool advance_last) {
  const int num_win = int(windows.size());
  // Save the start of every window. Only advance through earlier windows.
  for (int g = 0; g < num_win; ++g) {
    copy(checkpoints[g].p, carried.p, states * sizeof(float));
    copy(shift_checkpoints[g].p, shifts.p, shift_count * sizeof(bf16));
    if (advance_last || g + 1 < num_win) {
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
}

void Executor::Impl::replay_window(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const WindowPlan &plan, int g, std::vector<size_t> &slot_row_off,
    float temperature, const BackwardOptions &options, float *rl_metrics_ptr) {
  const auto &windows = plan.windows;
  const int x_stride = plan.stride;
  const size_t eff_row_cap = plan.row_capacity;
  const int c_begin = windows[g].begin;
  const int c_end = windows[g].end;
  const int win_len = c_end - c_begin;
  // Only the single-lane, stride-1 RL path can reuse these activations.
  // Packed, partial-layer and paired-layer replay keep the original plan.
  const bool eligible = tail_chunks && rl_metrics_ptr && x_stride == 1 &&
                        chunks_vec.size() > 1 &&
                        std::none_of(chunks_vec.begin() + c_begin,
                                     chunks_vec.begin() + c_end,
                                     [](const ChunkSpec &c) {
                                       return c.packed || c.has_doc_start;
                                     });
  if (eligible)
    ensure_selective_cache(chunk);
  const bool tail = eligible && selective_layers == L &&
                    selective_row_cap >= chunk;
  if (tail && tail_chunks == 2 && win_len >= 2)
    ensure_previous_cache(m);
  const int previous = tail && !previous_tapes.empty() && win_len >= 2
                           ? c_end - 2 : -1;
  const int cached_begin = previous >= 0 ? previous : c_end - 1;
  auto first_cached_layer = [&](int j) {
    return tail && j >= cached_begin ? 0 : plan.first_cached;
  };
  slot_row_off.assign(win_len, 0);
  copy(carried.p, checkpoints[g].p, states * sizeof(float));
  copy(shifts.p, shift_checkpoints[g].p, shift_count * sizeof(bf16));

  size_t cur_off = 0;
  for (int j = c_begin; j < c_end; ++j) {
    const int first_cached = first_cached_layer(j);
    const int slot = j - c_begin;
    const auto &ch = chunks_vec[j];
    slot_row_off[slot] = cur_off;
    const int B_arg = ch.packed ? ch.active_lanes : 1;
    int *dev_offs = ch.packed ? win_offsets_ptr(slot) : nullptr;
    uint8_t *dev_doc = ch.has_doc_start ? win_doc_ptr(cur_off) : nullptr;
    upload_embeddings_and_offsets(
        m, ch.inputs.data(), ch.rows, ch.packed ? ch.offsets.data() : nullptr,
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
        copy(win_shift_ptr(slot, l), att_s, size_t(B_arg) * C * sizeof(bf16));
        copy(win_shift_ptr(slot, l) + size_t(B) * C, ffn_s,
             size_t(B_arg) * C * sizeof(bf16));
        tapes[l].x = shared_owned.x.p;
      } else if (j != previous) {
        assign_tape_activations(tapes[l],
                                selective_tapes[l - first_cached].view);
      }
      auto &tape = j == previous ? previous_tapes[l].view : tapes[l];
      block_forward_state_tuning_bf16(
          stream, B_arg, ch.rows, cur_act, att_s, ffn_s, wkv_state, wkv_state,
          j == previous ? previous_first.p : first.p, nxt_act, m.blocks[l],
          tape, workspace.p, workspace.n,
          l == 0, dev_offs, cached_layer, dev_doc);
      cur_act = nxt_act;
      nxt_act = (nxt_act == ping.p) ? pong.p : ping.p;
    }
    compute_output_head_grad(
        m, ch.rows, cur_act, ch.targets.data(), ch.weights.data(),
        ch.rkl.empty() ? nullptr : ch.rkl.data(),
        ch.rl.empty() ? nullptr : ch.rl.data(), ch.inv_normalizer, temperature,
        options, chunk_losses.p + j, win_dout_ptr(cur_off), rl_metrics_ptr);
    cur_off += size_t(ch.rows);
  }

  // Reverse chunk & layer backward over window g (stride=1 or stride=2):
  for (int j = c_end - 1; j >= c_begin; --j) {
    const int first_cached = first_cached_layer(j);
    const int slot = j - c_begin;
    const auto &ch = chunks_vec[j];
    const size_t r_off = slot_row_off[slot];
    const int B_arg = ch.packed ? ch.active_lanes : 1;
    const int *dev_offs = ch.packed ? win_offsets_ptr(slot) : nullptr;
    const uint8_t *dev_doc = ch.has_doc_start ? win_doc_ptr(r_off) : nullptr;

    // The last input is resident. A cached penultimate chunk owns its
    // inputs and v_first, so neither needs another embedding upload.
    if (j != c_end - 1 && j != previous) {
      upload_embeddings_and_offsets(m, ch.inputs.data(), ch.rows, nullptr, 0,
                                    nullptr);
    }
    if (L > 1) {
      zero(first_grad.p, size_t(ch.rows) * C * sizeof(bf16));
      if (j != c_end - 1 && j != previous) {
        compute_layer0_v_first(m.blocks[0], B_arg, ch.rows, ch.rows, input.p,
                               win_shift_ptr(slot, 0), dev_offs, dev_doc);
      }
    }
    auto recompute_layer = [&](int l, bf16 *x_in, bf16 *y_out) {
      const size_t sh_off = ((x_stride == 2) && (L > 1) && ((l & 1) != 0))
                                ? size_t(6) * B * C
                                : size_t(4) * B * C;
      bf16 *att_rep = replay_shifts.p + sh_off;
      bf16 *ffn_rep = att_rep + size_t(B) * C;
      copy(att_rep, win_shift_ptr(slot, l), size_t(B_arg) * C * sizeof(bf16));
      copy(ffn_rep, win_shift_ptr(slot, l) + size_t(B) * C,
           size_t(B_arg) * C * sizeof(bf16));
      tapes[l].x = x_in;
      block_forward_state_tuning_bf16(
          stream, B_arg, ch.rows, x_in, att_rep, ffn_rep, win_wkv_ptr(slot, l),
          shared_final.p, first.p, y_out, m.blocks[l], tapes[l], workspace.p,
          workspace.n, l == 0, dev_offs, true, dev_doc);
    };
    const bf16 *cur_grad = win_dout_ptr(r_off);
    bf16 *nxt_grad = gpong.p;
    if (x_stride == 1) {
      for (int l = L - 1; l >= 0; --l) {
        if (l < first_cached) {
          bf16 *x_l = (l == 0) ? input.p : win_x_ptr(1, eff_row_cap, l, r_off);
          recompute_layer(l, x_l, nullptr);
        }
        bf16 *grad_in = (l == 0) ? nullptr : nxt_grad;
        if (L > 1)
          gradients[l].v_first_grad = first_grad.p;
        auto &tape = j == previous ? previous_tapes[l].view : tapes[l];
        block_backward_state_only(stream, cur_grad, grad_in, gradients[l],
                                  tape, m.blocks[l], workspace.p,
                                  workspace.n, l == 0);
        if (g == 0 && j == 0 && layer_bwd_hook)
          layer_bwd_hook(l);
        cur_grad = grad_in;
        nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
      }
    } else {
      int l_top = L - 1;
      if ((L & 1) != 0) {
        bf16 *x_l =
            (l_top == 0) ? input.p : win_x_ptr(2, eff_row_cap, l_top, r_off);
        recompute_layer(l_top, x_l, nullptr);
        bf16 *grad_in = (l_top == 0) ? nullptr : nxt_grad;
        if (L > 1)
          gradients[l_top].v_first_grad = first_grad.p;
        block_backward_state_only(stream, cur_grad, grad_in, gradients[l_top],
                                  tapes[l_top], m.blocks[l_top], workspace.p,
                                  workspace.n, l_top == 0);
        if (g == 0 && j == 0 && layer_bwd_hook)
          layer_bwd_hook(l_top);
        cur_grad = grad_in;
        nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
        --l_top;
      }
      for (int l0 = l_top - 1; l0 >= 0; l0 -= 2) {
        const int l1 = l0 + 1;
        bf16 *x_l0 = (l0 == 0) ? input.p : win_x_ptr(2, eff_row_cap, l0, r_off);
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
    // Restore shared replay buffers before an earlier chunk or window.
    if (tail && j == cached_begin)
      bind_window_tapes(x_stride);
    copy(state_gradient.p, per_batch_gradient.p, states * sizeof(float));
    if (j > 0)
      carry_shift_gradient();
  }
}

float Executor::Impl::finish_backward(int steps, bool any_doc_start,
                                      float *rl_metrics_ptr,
                                      RlBackwardStats *rl_stats) {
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

float Executor::Impl::execute_windowed_backward(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const float *initial, float temperature, const BackwardOptions &options,
    RlBackwardStats *rl_stats, bool continuation) {
  if (!continuation) {
    zero(state_gradient.p, states * sizeof(float));
    zero(terminal_shift.p, shift_count * sizeof(bf16));
  }
  if (chunks_vec.empty()) {
    if (B > 1)
      zero(reduced_gradient.p, size_t(L) * lane * sizeof(float));
    sync();
    return 0;
  }
  const auto plan = plan_windows(chunks_vec);
  if (!continuation)
    reset(initial);
  const bool any_doc_start =
      std::any_of(chunks_vec.begin(), chunks_vec.end(),
                  [](const ChunkSpec &ch) { return ch.has_doc_start; });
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
  checkpoint_windows(m, chunks_vec, plan.windows);
  std::vector<size_t> slot_row_off;
  for (int g = int(plan.windows.size()) - 1; g >= 0; --g)
    replay_window(m, chunks_vec, plan, g, slot_row_off, temperature, options,
                  rl_metrics_ptr);
  return finish_backward(int(chunks_vec.size()), any_doc_start, rl_metrics_ptr,
                         rl_stats);
}

} // namespace rwkv_bf16_training
