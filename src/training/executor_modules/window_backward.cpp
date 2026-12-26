#include "executor_impl.hpp"
#include "profile.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace rwkv_bf16_training {

void Executor::Impl::carry_shift_gradient(bool carry_layer0_att) {
  const size_t first_off = carry_layer0_att ? 0 : size_t(B) * C;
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
Executor::Impl::plan_windows(const FrozenModelView &m,
                             const std::vector<ChunkSpec> &chunks_vec) {
  const int steps = int(chunks_vec.size());
  size_t total_rows = 0;
  size_t total_lanes = 0;
  for (const auto &c : chunks_vec) {
    total_rows += size_t(c.rows);
    total_lanes += size_t(c.packed ? c.active_lanes : 1);
  }
  reserve_loss_slots(steps);
  ensure_window_pool(steps, total_rows, total_lanes);

  size_t cap_s1 = stride1_row_capacity();
  int x_stride = (L <= 1 || total_rows <= cap_s1) ? 1 : 2;
  if (x_stride == 2 && !aux_allocated && L > 1) {
    reset_window_pool();
    ensure_aux_tape();
    ensure_window_pool(steps, total_rows, total_lanes);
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
    size_t lsum = 0;
    while (k < steps && (k - j) < win_chunk_cap &&
           rsum + size_t(chunks_vec[k].rows) <= eff_row_cap &&
           lsum + size_t(chunks_vec[k].packed ? chunks_vec[k].active_lanes : 1) <=
               win_lane_cap) {
      rsum += size_t(chunks_vec[k].rows);
      lsum += size_t(chunks_vec[k].packed ? chunks_vec[k].active_lanes : 1);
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
  if (x_stride == 1 && !windows.empty()) {
    ensure_selective_cache(m, chunks_vec, windows);
  }
  const int first_cached =
      (x_stride == 1 && selective_layers > 0) ? (L - selective_layers) : L;
  return {std::move(windows), x_stride, eff_row_cap, first_cached};
}

void Executor::Impl::checkpoint_windows(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const std::vector<Window> &windows, bool advance_last) {
  const int num_win = int(windows.size());
  // Ordinary replay only needs window starts. A prefix fork also needs
  // the state after the last window to initialize each child.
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
    const std::vector<std::array<float *, rwkv_bf16_miss::TargetCount>>
        &base_miss_reduced,
    float temperature, const BackwardOptions &options, float *rl_metrics_ptr) {
  const auto &windows = plan.windows;
  const int x_stride = plan.stride;
  const size_t eff_row_cap = plan.row_capacity;
  const int first_cached = plan.first_cached;
  const int wkv_first_layer =
      (first_cached < L && selective_wkv_layers > 0 && selective_wkv_elems > 0)
          ? (L - selective_wkv_layers)
          : L;
  const int c_begin = windows[g].begin;
  const int c_end = windows[g].end;
  const int win_len = c_end - c_begin;
  slot_row_off.assign(win_len, 0);
  std::vector<size_t> slot_lane_off(win_len, 0);
  {
    size_t cur_r = 0, cur_l = 0;
    for (int slot = 0; slot < win_len; ++slot) {
      const auto &ch = chunks_vec[c_begin + slot];
      slot_row_off[slot] = cur_r;
      slot_lane_off[slot] = cur_l;
      cur_r += size_t(ch.rows);
      cur_l += size_t(ch.packed ? ch.active_lanes : 1);
    }
  }

  // Greedily pack trailing chunks (which have the smallest row counts under
  // LPT stream sorting, hence highest weight-read savings per GiB) into the
  // contiguous multi-chunk selective activation pool (and owned WKV pool).
  std::vector<int> slot_cache_off(win_len, -1);
  std::vector<size_t> slot_wkv_off(win_len, size_t(-1));
  if (x_stride == 1 && first_cached < L && selective_row_cap > 0) {
    int used_rows = 0;
    size_t used_wkv = 0;
    const int dummy_offs = 0;
    for (int slot = win_len - 1; slot >= 0; --slot) {
      const auto &ch = chunks_vec[c_begin + slot];
      if (used_rows + ch.rows > selective_row_cap)
        break;
      slot_cache_off[slot] = used_rows;
      used_rows += ch.rows;
      if (wkv_first_layer < L) {
        const int B_arg = ch.packed ? ch.active_lanes : 1;
        const size_t req_wkv = wkv_tape_elements(
            {B_arg, ch.rows, H, 64, ch.packed ? &dummy_offs : nullptr});
        if (used_wkv + req_wkv <= selective_wkv_elems) {
          slot_wkv_off[slot] = used_wkv;
          used_wkv += req_wkv;
        }
      }
    }
  }

  auto bind_selective_slot = [&](int l, int slot, int B_arg, int rows,
                                 bf16 *x_ptr, bf16 *v_first_ptr,
                                 bool for_backward) {
    const int k = l - first_cached;
    const int c_off = slot_cache_off[slot];
    const size_t l_off = slot_lane_off[slot];
    const size_t wkv_off = slot_wkv_off[slot];
    const bool has_own_wkv =
        (l >= wkv_first_layer) && (wkv_off != size_t(-1));
    float *wkv_p = nullptr;
    size_t wkv_n = 0;
    float *wkv_rep_init = nullptr;
    float *wkv_rep_fin = nullptr;
    if (has_own_wkv) {
      wkv_p = selective_tapes[k].owned_wkv_tape.p + wkv_off;
      wkv_n = selective_tapes[k].owned_wkv_tape.n - wkv_off;
    } else if (for_backward) {
      wkv_p = shared_tape.p;
      wkv_n = shared_tape.n;
      wkv_rep_init = win_wkv_ptr(l_off, B_arg, l);
      wkv_rep_fin = shared_final.p;
    }
    bf16 *att_sh = for_backward ? win_att_shift_ptr(l_off, B_arg, l) : nullptr;
    bf16 *ffn_sh = for_backward ? win_ffn_shift_ptr(l_off, B_arg, l) : nullptr;
    bf16 *const saved_nora_in = tapes[l].nora_input;
    float *const saved_nora_ds = tapes[l].nora_ds;
    const float *const saved_doc_init = tapes[l].doc_initial_state;
    tapes[l] = selective_tapes[k].slice_selective(
        c_off, rows, m.blocks[l], x_ptr, v_first_ptr, wkv_p, wkv_n,
        wkv_rep_init, wkv_rep_fin, att_sh, ffn_sh);
    tapes[l].nora_input = saved_nora_in;
    tapes[l].nora_ds = saved_nora_ds;
    tapes[l].doc_initial_state = saved_doc_init;
  };

  auto restore_shared_layer = [&](int l) {
    const bool use_aux = (x_stride == 2) && (L > 1) && ((l & 1) != 0);
    assign_tape_activations(tapes[l],
                            use_aux ? aux_owned.view : shared_owned.view);
    tapes[l].miss_reduced = base_miss_reduced[l];
    tapes[l].nora_att_shift =
        replay_shifts.p + (use_aux ? size_t(2) * B * C : 0);
    tapes[l].nora_ffn_shift =
        replay_shifts.p + (use_aux ? size_t(3) * B * C : size_t(B) * C);
  };

  bool tapes_need_shared_restore = (first_cached < L);
  struct RestoreGuard {
    bool &active;
    int layers;
    decltype(restore_shared_layer) &restore;
    ~RestoreGuard() {
      if (active) {
        for (int l = 0; l < layers; ++l)
          restore(l);
        active = false;
      }
    }
  } restore_guard{tapes_need_shared_restore, L, restore_shared_layer};

  if (first_cached < L) {
    bind_window_tapes(x_stride);
    for (int l = 0; l < L; ++l)
      tapes[l].miss_reduced = base_miss_reduced[l];
  }
  copy(carried.p, checkpoints[g].p, states * sizeof(float));
  copy(shifts.p, shift_checkpoints[g].p, shift_count * sizeof(bf16));

  for (int j = c_begin; j < c_end; ++j) {
    const int slot = j - c_begin;
    const auto &ch = chunks_vec[j];
    const size_t cur_off = slot_row_off[slot];
    const size_t l_off = slot_lane_off[slot];
    const int B_arg = ch.packed ? ch.active_lanes : 1;
    const bool chunk_cached = (slot_cache_off[slot] >= 0);
    const size_t wkv_off = slot_wkv_off[slot];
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
      const bool cached_layer = chunk_cached && (l >= first_cached);
      const bool has_own_wkv =
          cached_layer && (l >= wkv_first_layer) && (wkv_off != size_t(-1));
      if (!has_own_wkv) {
        copy(win_wkv_ptr(l_off, B_arg, l), wkv_state,
             size_t(B_arg) * lane * sizeof(float));
      }
      copy(win_att_shift_ptr(l_off, B_arg, l), att_s,
           size_t(B_arg) * C * sizeof(bf16));
      copy(win_ffn_shift_ptr(l_off, B_arg, l), ffn_s,
           size_t(B_arg) * C * sizeof(bf16));
      if (!cached_layer) {
        if (l > 0 && (x_stride == 1 || (l & 1) == 0)) {
          copy(win_x_ptr(x_stride, eff_row_cap, l, cur_off), cur_act,
               size_t(ch.rows) * C * sizeof(bf16));
        }
        tapes[l].x = shared_owned.x.p;
      } else {
        bf16 *x_dst =
            (l == 0) ? input.p : win_x_ptr(1, eff_row_cap, l, cur_off);
        bind_selective_slot(l, slot, B_arg, ch.rows, x_dst, first.p,
                            /*for_backward=*/false);
      }
      block_forward_state_tuning_bf16(
          stream, B_arg, ch.rows, cur_act, att_s, ffn_s, wkv_state, wkv_state,
          first.p, nxt_act, m.blocks[l], tapes[l], workspace.p, workspace.n,
          l == 0, dev_offs, cached_layer, dev_doc);
      cur_act = nxt_act;
      nxt_act = (nxt_act == ping.p) ? pong.p : ping.p;
    }
    compute_output_head_grad(
        m, ch.rows, cur_act, ch.targets.data(), ch.weights.data(),
        ch.rkl.empty() ? nullptr : ch.rkl.data(),
        ch.rl.empty() ? nullptr : ch.rl.data(),
        ch.packed ? ch.offsets.data() : nullptr, ch.packed ? B_arg : 1,
        ch.has_doc_start ? ch.doc_start.data() : nullptr, ch.inv_normalizer,
        temperature, options, chunk_losses.p + j, win_dout_ptr(cur_off),
        rl_metrics_ptr);
  }

  // Reverse chunk & layer backward over window g (stride=1 or stride=2):
  for (int j = c_end - 1; j >= c_begin; --j) {
    const int slot = j - c_begin;
    const auto &ch = chunks_vec[j];
    const size_t r_off = slot_row_off[slot];
    const size_t l_off = slot_lane_off[slot];
    const int B_arg = ch.packed ? ch.active_lanes : 1;
    const int *dev_offs = ch.packed ? win_offsets_ptr(slot) : nullptr;
    const uint8_t *dev_doc = ch.has_doc_start ? win_doc_ptr(r_off) : nullptr;
    const bool chunk_cached = (slot_cache_off[slot] >= 0);
    const bool layer0_cached = chunk_cached && (first_cached == 0);

    // For j == c_end - 1, input.p and first.p are already resident from
    // forward. When layer 0 is cached in selective_tapes, v_first is directly
    // available in selective_tapes[0].v_base and layer 0 backward never reads
    // frozen input embeddings, skipping both H2D upload and v_first replay.
    if (j != c_end - 1 && (!layer0_cached || m.full_grad)) {
      upload_embeddings_and_offsets(m, ch.inputs.data(), ch.rows, nullptr, 0,
                                    nullptr);
    }
    if (L > 1) {
      zero(first_grad.p, size_t(ch.rows) * C * sizeof(bf16));
      if (j != c_end - 1 && !layer0_cached) {
        compute_layer0_v_first(m.blocks[0], B_arg, ch.rows, ch.rows, input.p,
                               win_att_shift_ptr(l_off, B_arg, 0), dev_offs,
                               dev_doc);
      }
    }
    bf16 *const cached_v_first =
        layer0_cached
            ? (selective_tapes[0].v_base.p +
               size_t(slot_cache_off[slot]) * C)
            : first.p;

    auto recompute_layer = [&](int l, bf16 *x_in, bf16 *y_out) {
      const size_t sh_off = ((x_stride == 2) && (L > 1) && ((l & 1) != 0))
                                ? size_t(6) * B * C
                                : size_t(4) * B * C;
      bf16 *att_rep = replay_shifts.p + sh_off;
      bf16 *ffn_rep = att_rep + size_t(B) * C;
      copy(att_rep, win_att_shift_ptr(l_off, B_arg, l),
           size_t(B_arg) * C * sizeof(bf16));
      copy(ffn_rep, win_ffn_shift_ptr(l_off, B_arg, l),
           size_t(B_arg) * C * sizeof(bf16));
      tapes[l].x = x_in;
      block_forward_state_tuning_bf16(
          stream, B_arg, ch.rows, x_in, att_rep, ffn_rep,
          win_wkv_ptr(l_off, B_arg, l), shared_final.p, first.p, y_out,
          m.blocks[l], tapes[l], workspace.p, workspace.n, l == 0, dev_offs,
          true, dev_doc);
    };
    const bf16 *cur_grad = win_dout_ptr(r_off);
    bf16 *nxt_grad = gpong.p;
    if (!chunk_cached && tapes_need_shared_restore) {
      for (int l = 0; l < L; ++l)
        restore_shared_layer(l);
      tapes_need_shared_restore = false;
    }
    const bool want_emb_grad =
        (m.full_grad != nullptr && m.gpu_emb_weight != nullptr &&
         m.gpu_ln0_weight != nullptr);
    auto finish_layer0_emb_backward = [&](const bf16 *d_x0) {
      if (!want_emb_grad || !d_x0)
        return;
#ifdef RWKV_USE_HIP
      throw std::runtime_error(
          "full-parameter embedding backward requires CUDA backend");
#else
      full_emb_ln0_backward_bf16(stream, ch.rows, C, V, input_tokens_dev.p,
                                 m.gpu_emb_weight, m.gpu_ln0_weight, d_x0,
                                 m.full_grad->ln0_weight, m.full_grad->ln0_bias,
                                 m.full_grad->emb_weight, ping.p, pong.p);
      if (g == 0 && j == 0 && layer_bwd_hook)
        layer_bwd_hook(-1);
#endif
    };
    if (x_stride == 1) {
      const int eff_first_cached = chunk_cached ? first_cached : L;
      for (int l = L - 1; l >= 0; --l) {
        if (l < eff_first_cached) {
          if (chunk_cached && tapes_need_shared_restore)
            restore_shared_layer(l);
          bf16 *x_l = (l == 0) ? input.p : win_x_ptr(1, eff_row_cap, l, r_off);
          recompute_layer(l, x_l, nullptr);
        } else {
          bf16 *x_l = (l == 0) ? input.p : win_x_ptr(1, eff_row_cap, l, r_off);
          bind_selective_slot(l, slot, B_arg, ch.rows, x_l, cached_v_first,
                              /*for_backward=*/true);
          tapes[l].batch = B_arg;
          tapes[l].time = ch.rows;
          tapes[l].offsets = dev_offs;
          tapes[l].doc_start = dev_doc;
          tapes_need_shared_restore = true;
        }
        bf16 *grad_in = (l == 0 && !want_emb_grad) ? nullptr : nxt_grad;
        gradients[l].v_first_grad = (L > 1) ? first_grad.p : nullptr;
        block_backward_state_only(stream, cur_grad, grad_in, gradients[l],
                                  tapes[l], m.blocks[l], workspace.p,
                                  workspace.n, l == 0);
        if (g == 0 && j == 0 && layer_bwd_hook)
          layer_bwd_hook(l);
        if (l == 0)
          finish_layer0_emb_backward(grad_in);
        cur_grad = grad_in;
        nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
      }
    } else {
      int l_top = L - 1;
      if ((L & 1) != 0) {
        bf16 *x_l =
            (l_top == 0) ? input.p : win_x_ptr(2, eff_row_cap, l_top, r_off);
        recompute_layer(l_top, x_l, nullptr);
        bf16 *grad_in = (l_top == 0 && !want_emb_grad) ? nullptr : nxt_grad;
        gradients[l_top].v_first_grad = (L > 1) ? first_grad.p : nullptr;
        block_backward_state_only(stream, cur_grad, grad_in, gradients[l_top],
                                  tapes[l_top], m.blocks[l_top], workspace.p,
                                  workspace.n, l_top == 0);
        if (g == 0 && j == 0 && layer_bwd_hook)
          layer_bwd_hook(l_top);
        if (l_top == 0)
          finish_layer0_emb_backward(grad_in);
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
        bf16 *grad_in0 = (l0 == 0 && !want_emb_grad) ? nullptr : nxt_grad;
        block_backward_state_only(stream, cur_grad, grad_in0, gradients[l0],
                                  tapes[l0], m.blocks[l0], workspace.p,
                                  workspace.n, l0 == 0);
        if (g == 0 && j == 0 && layer_bwd_hook)
          layer_bwd_hook(l0);
        if (l0 == 0)
          finish_layer0_emb_backward(grad_in0);
        cur_grad = grad_in0;
        nxt_grad = (nxt_grad == gping.p) ? gpong.p : gping.p;
      }
    }
    copy(state_gradient.p, per_batch_gradient.p, states * sizeof(float));
    if (j > 0)
      carry_shift_gradient(m.full_grad != nullptr);
  }
}

float Executor::Impl::finish_backward(int steps, bool any_doc_start,
                                      float *rl_metrics_ptr,
                                      RlBackwardStats *rl_stats,
                                      bool allow_nonfinite_loss) {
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
    if (!std::isfinite(lval)) {
      if (allow_nonfinite_loss)
        return std::numeric_limits<float>::quiet_NaN();
      throw std::runtime_error("nonfinite loss; optimizer not executed");
    }
    total += lval;
  }
  return total;
}

float Executor::Impl::execute_windowed_backward(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const float *initial, float temperature, const BackwardOptions &options,
    RlBackwardStats *rl_stats, bool continuation) {
  // Prefix nodes already have their initial state and both terminal adjoints.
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
  // Snapshot caller/Trainer-bound miss_reduced pointers before selective
  // multi-chunk caching temporarily overrides them on cached layers.
  std::vector<std::array<float *, rwkv_bf16_miss::TargetCount>>
      base_miss_reduced(L);
  for (int l = 0; l < L; ++l)
    base_miss_reduced[l] = tapes[l].miss_reduced;

  const auto plan = plan_windows(m, chunks_vec);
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
    replay_window(m, chunks_vec, plan, g, slot_row_off, base_miss_reduced,
                  temperature, options, rl_metrics_ptr);
  return finish_backward(int(chunks_vec.size()), any_doc_start, rl_metrics_ptr,
                         rl_stats, options.allow_nonfinite_loss);
}

} // namespace rwkv_bf16_training
