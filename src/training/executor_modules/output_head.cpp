#include "executor_impl.hpp"
#include "profile.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <algorithm>
#include <cmath>

namespace rwkv_bf16_training {

void Executor::Impl::ensure_rkl_buffers() {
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

void Executor::Impl::ensure_rl_buffers() {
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

void Executor::Impl::reserve_loss_slots(int steps) {
  if (chunk_losses.n < size_t(steps))
    chunk_losses.resize(steps, "chunk losses");
  if (host_losses.size() < size_t(steps))
    host_losses.resize(steps);
}

void Executor::Impl::compute_output_head_grad(
    const FrozenModelView &m, int rows, const bf16 *final_act,
    const int *chunk_targets, const float *row_weights,
    const TokenRklMeta *chunk_rkl_meta, const TokenRlMeta *chunk_rl_meta,
    const int *chunk_offsets, int active_lanes, const uint8_t *chunk_doc_start,
    float inv_normalizer, float temperature, const BackwardOptions &options,
    float *chunk_loss_out, bf16 *d_out_dst, float *rl_metrics_ptr) {
  PinnedSlot &slot = acquire_slot();
  int active = 0;
  bool has_beh = false;
  bool has_ref = false;
  std::vector<TokenRklMeta> active_rkl;
  std::vector<uint8_t> row_is_boundary;
  std::vector<uint8_t> active_boundary;
  if (chunk_rkl_meta) {
    active_rkl.reserve(rows);
    row_is_boundary.assign(rows, 0);
    if (chunk_offsets && active_lanes > 0) {
      for (int b = 0; b < active_lanes; ++b) {
        const int start = chunk_offsets[b];
        const int end = chunk_offsets[b + 1];
        if (end > start && start >= 0 && start < rows)
          row_is_boundary[start] = 1;
      }
    }
    if (chunk_doc_start) {
      for (int r = 0; r < rows; ++r)
        row_is_boundary[r] |= chunk_doc_start[r];
    }
    active_boundary.reserve(rows);
  }
  if (chunk_rl_meta)
    ensure_rl_buffers();
  for (int r = 0; r < rows; ++r) {
    const bool row_has_kl = chunk_rl_meta && options.kl_beta > 0.0f &&
                            std::isfinite(chunk_rl_meta[r].ref_logp);
    if (row_weights[r] != 0.0f || row_has_kl) {
      slot.active_rows[active] = r;
      slot.targets[active] = chunk_targets[r];
      slot.weights[active] = row_weights[r];
      if (chunk_rkl_meta) {
        active_rkl.push_back(chunk_rkl_meta[r]);
        active_boundary.push_back(row_is_boundary[r]);
      }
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
    gpu_check(cudaMemcpyAsync(ref_lp_dev.p, slot.ref_lp, active * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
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
          slot.span_start + off, slot.span_len + off, slot.active_rows + off,
          active_boundary.data() + off);
      any_tile_rkl |= tile_summaries[t].has_rkl;
      any_tile_multi_rkl |= tile_summaries[t].has_multi_token_spans;
      executor_detail::profile_rkl_tile(tile_summaries[t]);
    }
    if (any_tile_rkl) {
      gpu_check(cudaMemcpyAsync(teacher_lp_dev.p, slot.teacher_lp,
                                active * sizeof(float), cudaMemcpyHostToDevice,
                                stream),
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
    ce_opts.ppo_dual_clip = options.ppo_dual_clip;
    ce_opts.tis_cap = options.tis_cap;
    ce_opts.kl_beta = options.kl_beta;
    ce_opts.kl_exp_cap = options.kl_exp_cap;
    ce_opts.rl_metrics_out = rl_metrics_ptr;
    ce_opts.l2wrap_factor = m.full_grad ? m.full_grad->l2wrap_factor : 0.0f;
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
      rwkv7_v3a_layer_norm_bf16_launch(stream, cnt, C, x_tile, m.ln_out_weight,
                                       m.ln_out_bias, norm.p, 1.0e-5f);
      rwkv7_v3a_linear_bf16_orig_launch(stream, cnt, C, V, norm.p,
                                        m.head_weight_orig, logits.p);
      cross_entropy_forward_backward_bf16(
          stream, cnt, V, logits.p, targets.p + off, -1, chunk_loss_out,
          logits.p, float(cnt) * inv_normalizer, weights.p + off, temperature,
          off > 0, make_ce_opts(tile_idx, off));
      if (m.full_grad && m.full_grad->head_weight) {
#ifdef RWKV_USE_HIP
        throw std::runtime_error(
            "full-parameter head gradient requires CUDA backend");
#else
        full_gemm_grad_w_bf16_to_f32(stream, V, C, cnt, logits.p, norm.p,
                                     m.full_grad->head_weight);
#endif
      }
      linear_orig_backward_input_bf16(stream, cnt, C, V, logits.p,
                                      m.head_weight_orig, gping.p);
      if (m.full_grad &&
          (m.full_grad->ln_out_weight || m.full_grad->ln_out_bias)) {
#ifdef RWKV_USE_HIP
        throw std::runtime_error(
            "full-parameter ln_out gradient requires CUDA backend");
#else
        full_layer_norm_param_grad_bf16(stream, cnt, C, x_tile, gping.p,
                                        m.full_grad->ln_out_weight,
                                        m.full_grad->ln_out_bias, 1.0e-5f);
#endif
      }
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
  rwkv7_gather_rows_bf16_launch(stream, active, C, final_act, active_rows_dev.p,
                                gping.p);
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
        stream, cnt, V, logits.p, targets.p + off, -1, chunk_loss_out, logits.p,
        float(cnt) * inv_normalizer, weights.p + off, temperature, off > 0,
        make_ce_opts(tile_idx, off));
    if (m.full_grad && m.full_grad->head_weight) {
#ifdef RWKV_USE_HIP
      throw std::runtime_error(
          "full-parameter head gradient requires CUDA backend");
#else
      full_gemm_grad_w_bf16_to_f32(stream, V, C, cnt, logits.p, norm_tile,
                                   m.full_grad->head_weight);
#endif
    }
    linear_orig_backward_input_bf16(stream, cnt, C, V, logits.p,
                                    m.head_weight_orig, gpong.p);
    if (m.full_grad &&
        (m.full_grad->ln_out_weight || m.full_grad->ln_out_bias)) {
#ifdef RWKV_USE_HIP
      throw std::runtime_error(
          "full-parameter ln_out gradient requires CUDA backend");
#else
      full_layer_norm_param_grad_bf16(stream, cnt, C, x_tile, gpong.p,
                                      m.full_grad->ln_out_weight,
                                      m.full_grad->ln_out_bias, 1.0e-5f);
#endif
    }
    layer_norm_backward_input_bf16(stream, cnt, C, x_tile, m.ln_out_weight,
                                   gpong.p, norm_tile, 1.0e-5f);
  }
  rwkv7_scatter_rows_bf16_launch(stream, rows, active, C, norm.p,
                                 active_rows_dev.p, d_out_dst);
}

} // namespace rwkv_bf16_training
