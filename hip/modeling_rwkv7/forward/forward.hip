#include "adapter_table.hpp"
#include "forward.hpp"
#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"

namespace rwkv7_server::modeling {

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const HipWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in) {
  const auto& dims = weights.dims;
  // Normal callers prepared the lease on their request thread; this fallback
  // keeps direct backend users working.
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  int B = 0;
  int T = 0;
  if (embed_in != nullptr) {
    if (embed_in->d_embeds == nullptr) {
      throw std::runtime_error("d_embeds must not be null");
    }
    if (embed_in->B <= 0 || embed_in->T <= 0) {
      throw std::runtime_error("embedding batch_size and seq_len must be positive");
    }
    B = embed_in->B;
    T = embed_in->T;
  } else {
    B = static_cast<int>(token_batches.size());
    if (B <= 0) {
      throw std::runtime_error("token_batches must not be empty");
    }
    T = static_cast<int>(token_batches.front().size());
    if (T <= 0) {
      throw std::runtime_error("token batch length must be positive");
    }
    for (const auto& batch : token_batches) {
      if (static_cast<int>(batch.size()) != T) {
        throw std::runtime_error("all token batches must share the same length");
      }
    }
  }
  if (state.batch_size != B) {
    throw std::runtime_error("state batch size mismatch");
  }
  // Rows per layer block: a packed decode group keeps spare slot capacity.
  const int S = state_row_stride(state);
  if (S < B) {
    throw std::runtime_error("state row capacity is smaller than the batch");
  }
  if (state.wkv32 != use_wkv32) {
    throw std::runtime_error("state wkv precision mismatch");
  }

  const int C = dims.channels;
  const int rows = B * T;
  const bool sparse_ffn = rows == 1 && cmix_sparse != "off";
  const int output_rows = B;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  std::shared_ptr<ForwardWorkspace> prefill_ws;
  std::unique_ptr<ForwardWorkspace> decode_ws;
  ForwardWorkspace* workspace = nullptr;
  if (T == 1) {
    decode_ws = cache.acquire();
    if (!decode_ws) decode_ws = std::make_unique<ForwardWorkspace>();
    workspace = decode_ws.get();
  } else {
    prefill_ws = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
    if (!prefill_ws) {
      prefill_ws = std::make_shared<ForwardWorkspace>();
      out.backend_workspace = prefill_ws;
    }
    workspace = prefill_ws.get();
  }
  auto& arena = workspace->arena;
  arena.allocate(static_cast<std::size_t>(rows) * C * 31 + static_cast<std::size_t>(output_rows) * C +
                 static_cast<std::size_t>(rows) * F +
                 static_cast<std::size_t>(rows) * kLowrankMax * 4 + static_cast<std::size_t>(output_rows) * V);

  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<rwkv7_miss::Linear> uniform_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  auto& lt_workspace = workspace->lt;
  const auto stream = (embed_in != nullptr && embed_in->stream != nullptr)
                          ? embed_in->stream
                          : workspace->stream;

  std::vector<std::uint16_t> host_x;
  if (embed_in == nullptr) {
    if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
      throw std::runtime_error("cpu emb+ln0 table is not ready");
    }

    host_x.resize(static_cast<std::size_t>(rows) * C);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        const std::size_t row = static_cast<std::size_t>(b) * T + t;
        const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_id) * C;
        std::copy(src, src + C, host_x.data() + row * C);
      }
    }
  }

  RowAdapters* row_adapters =
      T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter) {
    // Single-adapter forward (prefill): every row uses slot 0.
    std::vector<rwkv7_miss::Linear> table;
    build_adapter_table({{uniform_adapter, state.adapter->scale}}, dims, table,
                        uniform_present, uniform_max_rank);
    uniform_table.resize(table.size(), "uniform adapter table");
    check_hip(hipMemcpyAsync(uniform_table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                             hipMemcpyHostToDevice, stream), "upload uniform adapter table");
    check_hip(hipStreamSynchronize(stream), "sync uniform adapter table");
  }
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  half* x0 = arena.take(row_elems, "x0");
  half* x1 = arena.take(row_elems, "x1");
  half* xx0 = arena.take(row_elems, "xx0");
  half* xx1 = arena.take(row_elems, "xx1");
  half* xr = arena.take(row_elems, "xr");
  half* xw = arena.take(row_elems, "xw");
  half* xk = arena.take(row_elems, "xk");
  half* xv = arena.take(row_elems, "xv");
  half* xa = arena.take(row_elems, "xa");
  half* xg = arena.take(row_elems, "xg");
  half* r = arena.take(row_elems, "r");
  half* k = arena.take(row_elems, "k");
  half* v_base = arena.take(row_elems, "v_base");
  half* v_first = arena.take(row_elems, "v_first");
  half* v_out = arena.take(row_elems, "v_out");
  half* w1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "w1");
  half* a1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "a1");
  half* g1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "g1");
  half* v1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "v1");
  half* w12 = arena.take(row_elems, "w12");
  half* a12 = arena.take(row_elems, "a12");
  half* g = arena.take(row_elems, "g");
  half* k2 = arena.take(row_elems, "k2");
  half* neg_kk = arena.take(row_elems, "neg_kk");
  half* kka = arena.take(row_elems, "kka");
  half* w_raw = arena.take(row_elems, "w_raw");
  half* y = arena.take(row_elems, "wkv_y");
  half* y2 = arena.take(row_elems, "tmix_out");
  half* att_out = arena.take(row_elems, "att_out");
  half* x_after_att = arena.take(row_elems, "x_after_att");
  half* ln2_out = arena.take(row_elems, "ln2_out");
  half* mixed = arena.take(row_elems, "cmix_mixed");
  half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  half* cmix_out = arena.take(row_elems, "cmix_out");
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      }
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), x0, kLnEps);
    } else {
      check_hip(
          hipMemcpyAsync(x0, embed_in->d_embeds, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else {
    check_hip(hipMemcpyAsync(x0, host_x.data(), host_x.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice, stream),
              "copy backend emb rows");
  }

  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps);
  half* x_cur = x0;
  half* xx_cur = xx0;
  half* x_next = x1;
  half* xx_next = xx1;
  bool pre_mix_ready = false;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    // relu2_input: `input` is the raw FFN pre-activation (sparse kernels).
    const auto miss_add = [&](int target, const half *input, half *output, bool relu2_input = false) {
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      const int* row_slot = nullptr;
      const rwkv7_miss::Linear* table = nullptr;
      int max_rank = 0;
      if (packed_adapters) {
        if (!row_adapters->present[index]) return;
        row_slot = row_adapters->row_slot.p;
        table = row_adapters->table.p + index * row_adapters->slots;
        max_rank = row_adapters->max_rank;
      } else if (uniform_adapter) {
        if (!uniform_present[index]) return;
        table = uniform_table.p + index;
        max_rank = uniform_max_rank;
      } else {
        return;
      }
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank), "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                               input, output, adapter_latent.p, relu2_input);
    };

    const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
    const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
    const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
    const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);
    if (Rw > kLowrankMax || Ra > kLowrankMax || Rg > kLowrankMax || Rv > kLowrankMax) {
      throw std::runtime_error("lowrank exceeds arena max");
    }

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = nullptr;
    float* layer_state32 = nullptr;
    if (use_wkv32) {
      layer_state32 = state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N;
    } else {
      layer_state16 = state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
    }

    if (!pre_mix_ready) {
      rwkv7_tmix_mix6_launch(
          stream,
          B,
          T,
          C,
          xx_cur,
          shift0,
          hp(w.att_x_r),
          hp(w.att_x_w),
          hp(w.att_x_k),
          hp(w.att_x_v),
          hp(w.att_x_a),
          hp(w.att_x_g),
          xr,
          xw,
          xk,
          xv,
          xa,
          xg);
    } else {
      pre_mix_ready = false;
    }

    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
    miss_add(0, xr, r);
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
    miss_add(1, xk, k);
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
    miss_add(2, xv, v_base);
    half* v_use = v_base;
    bool v_done = false;

    if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT && rows <= kLowrankOutRowsT && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1);
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1);
    } else {
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT && layer != 0 && rows <= kLowrankInRowsT) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out);
      v_use = v_out;
      v_done = true;
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g);
    } else {
      linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, weights.gfx90a, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer == 0) {
      check_hip(hipMemcpyAsync(v_first, v_base, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream), "copy v_first");
    } else if (!v_done) {
      if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
        if (rows > kLowrankInRowsT) {
          linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        }
        rwkv7_v3a_linear_t_vres_f16_launch(stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        linear_rank_out_launch(stream, weights.gfx90a, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }

    rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);
    if (use_wkv32) {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk, kka, y);
    } else if (T <= 16) {
      rwkv7_wkv_fp16_seq_w0_launch(stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
    } else {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp16_seq_launch(stream, B, T, C, H, layer_state16, r, w_raw, k2, v_use, neg_kk, kka, y, state.elapsed.p);
    }

    rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace, att_out);
    miss_add(3, y2, att_out);
    if (T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);
    } else {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps);
      rwkv7_cmix_mix_launch(stream, B, T, C, ln2_out, shift1, hp(w.ffn_x_k), mixed);
    }

    linear_weight_launch(stream, weights.gfx90a, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace, hid);
    miss_add(4, mixed, hid);
    if (w.ffn_value_w->is_quantized()) {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, F, C, hid,
                           w.ffn_value_w, lt_workspace, cmix_out);
    } else if (sparse_ffn) {
      rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out, weights.gfx90a);
    } else {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      if (weights.gfx90a && F == 16384 && C == 4096 &&
          (rows == 2 || rows == 4 || rows == 8 || rows == 16 || rows == 32)) {
        // Measured with the 64-candidate production heuristic and zero workspace.
        const int algo = rows == 32 ? 5 : 0;
        rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, rows, F, C, hid, hp(w.ffn_value_w),
                                                nullptr, 0, algo, cmix_out, false);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
      }
    }

    // Quantized/dense branches squared `hid` in place; sparse ones did not.
    miss_add(5, hid, cmix_out,
             !w.ffn_value_w->is_quantized() &&
                 sparse_ffn);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (B == 1 && T == 1) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, x_after_att, cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, xr, xw, xk, xv, xa, xg, kLnEps);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else {
      rwkv7_v3a_add_last_layer_norm_f16_launch(
          stream, B, T, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
    }
    check_hip(hipGetLastError(), "launch backend layer");
  }

  rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  if (embed_in != nullptr && embed_in->d_hidden_out != nullptr) {
    check_hip(
        hipMemcpyAsync(
            embed_in->d_hidden_out,
            final_x,
            static_cast<std::size_t>(output_rows) * C * sizeof(half),
            hipMemcpyDeviceToDevice,
            stream),
        "copy backend hidden out");
  }
  linear_weight_launch(
      stream,
      weights.gfx90a,
      LinearGroup::Head,
      output_rows,
      C,
      V,
      final_x,
      weights.head_w,
      lt_workspace,
      logits_f16);
  check_hip(hipGetLastError(), "launch backend head");
  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_rows) * V, "alloc backend logits f32");
  rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out.values.p,
                             static_cast<std::size_t>(output_rows) * V);
  check_hip(hipGetLastError(), "launch backend logits f16->f32");
  check_hip(hipStreamSynchronize(stream), "sync backend stream");
  if (T == 1) cache.release(std::move(decode_ws));
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto resources = std::static_pointer_cast<ForwardWorkspace>(workspace);
  return {resources->arena.storage.n * sizeof(half), resources->lt.n};
}

}  // namespace rwkv7_server::modeling
