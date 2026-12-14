#include "rwkv/runtime/adapter_options.hpp"
#include <cstdio>

#include "adapter_merge.hpp"
#include "adapter_table.hpp"
#include "forward.hpp"
#include "mtp_config.hpp"
#include "linear.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#include <algorithm>
#include <cstdlib>

namespace rwkv7_server::modeling {

namespace {

void project_weight(hipStream_t stream, const HipWeights& weights, LinearGroup group,
                    int M, int K, int N, const half* x, const GpuTensor* w,
                    DeviceBuffer<unsigned char>& workspace, half* y,
                    const ProjectionAdapter* adapter = nullptr) {
  if (weights.strict_batch_parity) {
    rwkv7_dense_linear_launch(stream, M, K, N, x, hp(w), false, workspace.p, workspace.n, y);
    return;
  }
  linear_weight_launch(stream, weights.gfx90a, group, M, K, N, x, w, workspace, y, adapter);
}

void project_value(hipStream_t stream, const HipWeights& weights, int rows, int F, int C,
                   const half* hid, const half* value, DeviceBuffer<unsigned char>& workspace, half* out) {
  if (weights.strict_batch_parity) {
    rwkv7_dense_linear_launch(stream, rows, F, C, hid, value, true, workspace.p, workspace.n, out);
  } else if (weights.gfx90a && F == 16384 && C == 4096 &&
             (rows == 2 || rows == 4 || rows == 8 || rows == 16 || rows == 32)) {
    // Measured with the 64-candidate production heuristic and zero workspace.
    const int algo = rows == 32 ? 5 : 0;
    rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, rows, F, C, hid, value, nullptr, 0, algo, out, false);
  } else {
    rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, value, out);
  }
}

// Preserve eager decoding unless graph capture is explicitly enabled.
bool hip_decode_graphs_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_DECODE_GRAPH");
  return enabled;
}

// Indexed decode uses bucketed HIPGraph by default (matching CUDA); set
// RWKV_HIP_DECODE_GRAPH=0 to force eager execution.
bool hip_indexed_decode_graphs_enabled() {
  const char* value = std::getenv("RWKV_HIP_DECODE_GRAPH");
  if (value == nullptr) return true;
  return !(value[0] == '0' || std::strcmp(value, "off") == 0 ||
           std::strcmp(value, "false") == 0);
}

// Two writers to one physical row would race in the shift, WKV or logits kernels.
void validate_slots(const std::vector<int32_t>& slots, int capacity) {
  std::vector<bool> used(static_cast<std::size_t>(capacity));
  for (int slot : slots) {
    if (slot < 0 || slot >= capacity) throw std::runtime_error("slot out of range");
    if (used[slot]) throw std::runtime_error("duplicate destination slot");
    used[slot] = true;
  }
}

// Use the shared FP16 row limits on physical rows, including graph padding.
// Keep the adapter-specific multi-row path dense (it may already square hid).
bool use_sparse_ffn(const std::string& mode, int rows, int C, int F, bool adapter) {
  return mode != "off" && (rows == 1 || (!adapter && rows <= default_cmix_nofc_max_rows(C) &&
                                        C % 256 == 0 && F % 128 == 0));
}

half* sparse_scratch(ForwardWorkspace& workspace, const HipWeights& weights, int rows, bool enabled) {
  if (!enabled || !weights.gfx90a || weights.dims.channels != 4096 || weights.dims.ffn != 16384)
    return nullptr;
  workspace.sparse_partials.resize(64 * rows * 4096, "allocate sparse reduction partials");
  return workspace.sparse_partials.p;
}

int select_decode_bucket(int active_B) {
  static constexpr int kBuckets[] = {
      1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
  for (int b : kBuckets) {
    if (b >= active_B) return b;
  }
  return ((active_B + 63) / 64) * 64;
}

// Successful captures are logged only on request: production changes batch
// sizes often and would otherwise print one line per (B, S) graph.
bool hip_graph_log_enabled() {
  const char* value = std::getenv("RWKV_HIP_GRAPH_LOG");
  if (value == nullptr) return false;
  return !(value[0] == '0' || std::strcmp(value, "off") == 0 ||
           std::strcmp(value, "false") == 0);
}

bool adapter_fused_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_ADAPTER_FUSED");
  return enabled;
}

bool hip_adapter_graphs_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_ADAPTER_GRAPH");
  return enabled;
}

// A captured graph references the adapter table buffers it was recorded with.
// Rebuilding any device table bumps the global epoch, and a workspace drops its
// graphs before the first step that could replay one against a replaced mirror.
void evict_stale_adapter_graphs(ForwardWorkspace& workspace) {
  const std::uint64_t epoch = adapter_graph_epoch();
  if (workspace.adapter_epoch == epoch) return;
  // The previous step may still be executing asynchronously; wait before the
  // executables that launched it are destroyed.
  if (!workspace.decode_graphs.empty() || !workspace.indexed_decode_graphs.empty())
    check_hip(hipStreamSynchronize(workspace.stream), "sync before adapter graph eviction");
  for (auto& item : workspace.decode_graphs) {
    if (item.second != nullptr) (void)hipGraphExecDestroy(item.second);
  }
  workspace.decode_graphs.clear();
  for (auto& item : workspace.indexed_decode_graphs) {
    if (item.second != nullptr) (void)hipGraphExecDestroy(item.second);
  }
  workspace.indexed_decode_graphs.clear();
  workspace.has_last_eager = false;
  workspace.has_last_indexed_eager = false;
  workspace.adapter_epoch = epoch;
}

}  // namespace

bool backend_async_decode_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_ASYNC_DECODE");
  return enabled;
}

bool backend_adapter_graphs_enabled() { return hip_adapter_graphs_enabled(); }

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const HipWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in, bool sync_stream,
    const VerifyOutputs* verify) {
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
  if (verify && (B > mtp::MaxBatch || S != B || T > mtp::MaxVerifyRows || use_wkv32 || embed_in))
    throw std::invalid_argument("invalid MTP verification shape");
  const int output_rows = verify ? rows : B;
  const bool graph_verify = verify && weights.gfx90a && T == 4 && C == mtp::C &&
                       dims.ffn == 4 * mtp::C && dims.vocab == mtp::V && !weights.head_w->is_quantized();
  const bool verify4 = graph_verify && B == 1 && !weights.strict_batch_parity;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  // Decode keeps its workspace across steps so an asynchronous decode still
  // owns the buffers when forward_decode_async returns. The caller carries the
  // shared_ptr in DeviceLogits::backend_workspace and hands it back on the next
  // step; only fully synchronous calls give the workspace back to the cache.
  std::shared_ptr<ForwardWorkspace> prefill_ws;
  std::shared_ptr<ForwardWorkspace> decode_ws;
  bool decode_ws_cached = false;
  ForwardWorkspace* workspace = nullptr;
  if (T == 1) {
    if (out.backend_workspace) {
      decode_ws = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
    } else {
      decode_ws = cache.acquire();
      if (!decode_ws) decode_ws = std::make_shared<ForwardWorkspace>();
      decode_ws_cached = true;
    }
    workspace = decode_ws.get();
    if (!sync_stream) out.backend_workspace = decode_ws;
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

  // Adapter scratch lives in the workspace, not in this call frame: a captured
  // graph keeps the pointer it recorded, so the buffer must survive the call.
  auto& adapter_latent = workspace->adapter_latent;
  auto& uniform_table = workspace->uniform_adapter_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  auto& lt_workspace = workspace->lt;
  if (weights.strict_batch_parity)
    lt_workspace.resize(sizeof(half) * kStrictTileRows * (C + std::max(F, V)), "strict GEMM tile");
  const bool use_rank_in = weights.strict_batch_parity || rows <= kLowrankInRowsT;
  const bool use_rank_out = weights.strict_batch_parity || rows <= kLowrankOutRowsT;
  const auto stream = (embed_in != nullptr && embed_in->stream != nullptr)
                          ? embed_in->stream
                          : workspace->stream;

  const bool use_gpu_emb = (embed_in == nullptr) &&
                           (weights.gpu_emb_ln0_f16.p != nullptr) &&
                           (weights.gpu_emb_ln0_f16.n == static_cast<std::size_t>(V) * C);
  const auto host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
  std::uint16_t* host_x_ptr = nullptr;
  std::vector<std::uint16_t> host_x;
  std::int32_t* host_ids_ptr = nullptr;
  if (embed_in == nullptr) {
    if (use_gpu_emb) {
      const std::size_t id_bytes = static_cast<std::size_t>(rows) * sizeof(std::int32_t);
      workspace->host_token_ids.resize(id_bytes);
      workspace->dev_token_ids.resize(static_cast<std::size_t>(rows), "alloc backend token ids");
      host_ids_ptr = reinterpret_cast<std::int32_t*>(workspace->host_token_ids.p);
      for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
          const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
          if (token_id < 0 || token_id >= V) {
            throw std::runtime_error("token id out of range");
          }
          host_ids_ptr[static_cast<std::size_t>(b) * T + t] = token_id;
        }
      }
    } else {
      if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
        throw std::runtime_error("cpu emb+ln0 table is not ready");
      }

      if (T == 1 && !sync_stream) {
        workspace->host_x.resize(host_x_bytes);
        host_x_ptr = reinterpret_cast<std::uint16_t*>(workspace->host_x.p);
      } else {
        host_x.resize(static_cast<std::size_t>(rows) * C);
        host_x_ptr = host_x.data();
      }
      for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
          const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
          if (token_id < 0 || token_id >= V) {
            throw std::runtime_error("token id out of range");
          }
          const std::size_t row = static_cast<std::size_t>(b) * T + t;
          const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_id) * C;
          std::copy(src, src + C, host_x_ptr + row * C);
        }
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
    // Single-adapter forward (prefill, or a decode batch without row tables):
    // every row uses slot 0. The table lives in the workspace so a captured
    // launch keeps a valid pointer; it is only re-uploaded when its contents
    // change, which is what lets one graph serve several adapters/scales.
    std::vector<rwkv7_miss::Linear> table;
    build_adapter_table({{uniform_adapter, state.adapter->scale}}, dims, table,
                        uniform_present, uniform_max_rank);
    const std::uint64_t table_hash = adapter_table_content_signature(table);
    if (!workspace->uniform_adapter_valid || workspace->uniform_adapter_hash != table_hash ||
        uniform_table.n < table.size()) {
      const void* previous = uniform_table.p;
      uniform_table.resize(table.size(), "uniform adapter table");
      check_hip(hipMemcpyAsync(uniform_table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                               hipMemcpyHostToDevice, stream), "upload uniform adapter table");
      check_hip(hipStreamSynchronize(stream), "sync uniform adapter table");
      // A moved buffer retires the graphs that still point at the old one.
      if (previous != static_cast<const void*>(uniform_table.p)) {
        (void)bump_adapter_graph_epoch();
      }
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }
  // The fused path serves one decode step (T == 1) only: it queues each GEMV's
  // adapter correction and flushes one dependency point at a time, replacing
  // two launches per target with two launches per point. Prefill batches and
  // RWKV_ADAPTER_FUSED=0 keep the per-target reference path.
  const bool adapter_fused =
      !weights.strict_batch_parity && weights.gfx90a && adapter_fused_enabled() && T == 1 && (packed_adapters || uniform_adapter);
  const bool adapter_present = packed_adapters || uniform_adapter != nullptr;
  const int adapter_max_rank = packed_adapters
      ? row_adapters->max_rank
      : (uniform_adapter != nullptr ? uniform_max_rank : 0);
  // A captured graph bakes in the adapter latent pointer, so the worst-case
  // scratch has to exist before the first capture and must not move afterwards.
  // Eager calls still grow it on demand; the bound covers both adapter launchers.
  if (T == 1 && adapter_present && adapter_max_rank > 0 &&
      !workspace->graph_capture_failed && hip_decode_graphs_enabled() &&
      hip_adapter_graphs_enabled()) {
    adapter_latent.resize(rwkv7_miss::adapter_latent_scratch_bound(
                              rows, adapter_max_rank, std::max(C, F)),
                          "adapter latent");
  }
  const int* adapter_row_slot = packed_adapters ? row_adapters->row_slot.p : nullptr;
  rwkv7_miss::MergeJob pending_jobs[rwkv7_miss::kMergeJobMax];
  int pending_count = 0;
  int pending_max_rank = 0;
  bool pending_relu2 = false;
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

  // The logits buffer is persistent per decode group, so it must not be
  // reallocated inside a capture.
  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_rows) * V, "alloc backend logits f32");

  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      }
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), x0, kLnEps, weights.strict_batch_parity);
    } else {
      check_hip(
          hipMemcpyAsync(x0, embed_in->d_embeds, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else if (use_gpu_emb) {
    check_hip(hipMemcpyAsync(workspace->dev_token_ids.p, host_ids_ptr,
                             static_cast<std::size_t>(rows) * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream),
              "copy backend token ids");
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, workspace->dev_token_ids.p, weights.gpu_emb_ln0_f16.p, x0);
    check_hip(hipGetLastError(), "gather backend emb rows");
  } else {
    check_hip(hipMemcpyAsync(x0, host_x_ptr, host_x_bytes, hipMemcpyHostToDevice, stream),
              "copy backend emb rows");
  }

  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, rows, C, F, adapter_present);
  static const bool ordered_enabled = rwkv_adapter::enabled("RWKV_HIP_ORDERED_FFN");
  const bool ordered = ordered_enabled && adapter_present && weights.gfx90a && rows == 1 &&
                       sparse_ffn && C == 4096 && F == 16384;
  half* partials = sparse_scratch(*workspace, weights, rows, ordered || (sparse_ffn && rows > 1));
  // One forward body, shared by the eager path and by graph capture. Capturing
  // turns launch errors into deferred ones, so they are only checked eagerly.
  auto enqueue_forward_body = [&](bool capturing) {
    hipGraphNode_t before_base = nullptr;
    auto mark_input_ready = [&] {
      static const bool overlap = rwkv_adapter::enabled("RWKV_HIP_FORK_LATENT");
      if (!capturing || !adapter_fused || rows < 8 || rows > 64 || !overlap)
        return;
      hipStreamCaptureStatus status;
      const hipGraphNode_t *deps = nullptr;
      size_t count = 0;
      const auto rc = hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count);
      before_base = (rc == hipSuccess && count == 1) ? deps[0] : nullptr;
    };
    auto check_launch = [&](const char *what) {
      if (!capturing)
        check_hip(hipGetLastError(), what);
    };
    // Eager calls grow the adapter scratch on demand; a capture only starts after
    // the bound above pre-sized it, so the recorded pointer can never move.
    auto adapter_latent_for = [&](std::size_t elems) -> float * {
      if (elems > adapter_latent.n) {
        if (capturing) {
          throw std::runtime_error("adapter latent scratch not pre-sized for capture");
        }
        adapter_latent.resize(elems, "adapter latent");
      }
      return adapter_latent.p;
    };
    ProjectionAdapter cells[rwkv7_miss::TargetCount]{};
    // Multi-token verification publishes prefix rows, never the temporary
    // work state. Write both normalized shifts straight into their final slots.
    const bool save_prefixes = verify && T > 1;
    half* xx_cur = save_prefixes ? verify->shifts : xx0;
    rwkv7_v3a_layer_norm_f16_launch(
        stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx_cur, kLnEps, weights.strict_batch_parity);
    half* x_cur = x0;
    half* x_next = x1;
    half* xx_next = xx1;
    bool pre_mix_ready = false;

    for (int layer = 0; layer < dims.layers; ++layer) {
      const LayerWeights &w = weights.layers[layer];
      // relu2_input: `input` is the raw FFN pre-activation (sparse kernels).
      const auto adapter_legacy_add = [&](int target, const half *input, half *output,
                                          bool relu2_input) {
        const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
        const int *row_slot = nullptr;
        const rwkv7_miss::Linear *table = nullptr;
        int max_rank = 0;
        if (packed_adapters) {
          if (!row_adapters->present[index])
            return;
          row_slot = row_adapters->row_slot.p;
          table = row_adapters->table.p + index * row_adapters->slots;
          max_rank = row_adapters->max_rank;
        } else if (uniform_adapter) {
          if (!uniform_present[index])
            return;
          table = uniform_table.p + index;
          max_rank = uniform_max_rank;
        } else {
          return;
        }
        const int in = target == rwkv7_miss::FfnValue ? F : C;
        const int out_features = target == rwkv7_miss::FfnKey ? F : C;
        rwkv7_miss::forward_rows(
            stream, rows, in, out_features, max_rank, row_slot, table, input, output,
            adapter_latent_for(rwkv7_miss::forward_rows_scratch(rows, in, max_rank)), relu2_input);
      };
      // Apply every target queued for the current dependency point in one launch
      // pair. The queued corrections are only read by kernels after the flush.
      int produced = 0;
      int compact_chunks = 1;
      const auto producer = [&](int target, const GpuTensor *weight) -> const ProjectionAdapter * {
        static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_PRODUCER");
        if (!enabled || !adapter_fused || !weights.gfx90a || rows != 1 || C != 4096 ||
            F != 16384 || adapter_max_rank != 64 || weight->is_quantized())
          return nullptr;
        size_t index = size_t(layer) * rwkv7_miss::TargetCount + target;
        if (packed_adapters ? !row_adapters->present[index] : !uniform_present[index])
          return nullptr;
        auto &cell = cells[target];
        cell.table = packed_adapters ? row_adapters->table.p + index * row_adapters->slots
                                     : uniform_table.p + index;
        cell.row_slot = adapter_row_slot;
        cell.max_rank = adapter_max_rank;
        cell.latent = adapter_latent_for(rwkv7_miss::adapter_latent_scratch_bound(
                            rows, adapter_max_rank, std::max(C, F))) +
                        pending_count * 64;
        ++produced;
        return &cell;
      };
      const auto flush_adapter = [&]() {
        if (!adapter_fused || pending_count == 0)
          return;
        rwkv7_miss::forward_rows_merged(stream, rows, pending_jobs, pending_count, pending_max_rank,
                                        adapter_row_slot,
                                        adapter_latent_for(rwkv7_miss::forward_rows_merged_scratch(
                                            rows, pending_jobs, pending_count, pending_max_rank)),
                                        pending_relu2, produced == pending_count ? compact_chunks : 0,
                                        before_base, weights.gfx90a);
        produced = 0;
        compact_chunks = 1;
        pending_count = 0;
        pending_max_rank = 0;
        pending_relu2 = false;
      };
      bool key_squared = false;
      const auto adapter_queue = [&](int target, const half *input, half *output, bool relu2_input) {
        if (pending_count && pending_relu2 != relu2_input)
          flush_adapter();
        const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
        rwkv7_miss::MergeJob job;
        job.x = input;
        job.y = output;
        int max_rank = 0;
        if (packed_adapters) {
          if (!row_adapters->present[index])
            return;
          job.table = row_adapters->table.p + index * row_adapters->slots;
          if (!row_adapters->direct_table.empty())
            job.direct = &row_adapters->direct_table[index];
          max_rank = row_adapters->max_rank;
        } else if (uniform_adapter) {
          if (!uniform_present[index])
            return;
          job.table = uniform_table.p + index;
          max_rank = uniform_max_rank;
        } else {
          return;
        }
        if (target == rwkv7_miss::FfnKey && rwkv_adapter::enabled("RWKV_KEY_SQUARE") &&
            rwkv_adapter::enabled("RWKV_HIP_PACK64") && adapter_max_rank == 64 && rows == 32 &&
            C == 4096 && F == 16384 && job.direct && job.direct->rank == 64 && job.direct->packed_a &&
            job.direct->packed_d) {
          job.relu_out = true;
          key_squared = true;
        }
        job.in = target == rwkv7_miss::FfnValue ? F : C;
        job.out = target == rwkv7_miss::FfnKey ? F : C;
        pending_relu2 = relu2_input;
        if (max_rank > pending_max_rank)
          pending_max_rank = max_rank;
        pending_jobs[pending_count++] = job;
      };
      const auto miss_add = [&](int target, const half *input, half *output,
                                bool relu2_input = false) {
        if (adapter_fused)
          adapter_queue(target, input, output, relu2_input);
        else
          adapter_legacy_add(target, input, output, relu2_input);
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
            xg, !save_prefixes);
      } else {
        pre_mix_ready = false;
      }

      mark_input_ready();
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xr,
                           w.att_receptance_w, lt_workspace, r, producer(0, w.att_receptance_w));
      miss_add(0, xr, r);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w,
                           lt_workspace, k, producer(1, w.att_key_w));
      miss_add(1, xk, k);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w,
                           lt_workspace, v_base, producer(2, w.att_value_w));
      miss_add(2, xv, v_base);
      // Point 1: all six targets' inputs are not live at once; the att key/value/
      // receptance corrections share one launch pair before their consumers run.
      auto capture_tail = [&]() -> hipGraphNode_t {
        hipStreamCaptureStatus status;
        const hipGraphNode_t *deps = nullptr;
        size_t count = 0;
        if (hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count) ==
                hipSuccess &&
            count == 1)
          return deps[0];
        return nullptr;
      };
      const bool fork_wag = capturing && pending_count && rows > kLowrankOutRowsT &&
                            rwkv_adapter::enabled("RWKV_WAG_FORK");
      hipGraphNode_t wag_start = fork_wag ? capture_tail() : nullptr, correction_end = nullptr;
      PointCorrections corrections{};
      const bool fuse_first = produced && produced == pending_count && C >= kLowrankFusedMinC;
      if (fuse_first) {
        for (int t = 0; t < 3; ++t) {
          const size_t idx = size_t(layer) * rwkv7_miss::TargetCount + t;
          if (packed_adapters ? !row_adapters->present[idx] : !uniform_present[idx])
            continue;
          corrections.cells[t] = cells[t];
        }
        corrections.output[0] = r;
        corrections.output[1] = k;
        corrections.output[2] = v_base;
        pending_count = 0;
        pending_max_rank = 0;
        pending_relu2 = false;
        produced = 0;
      } else
        flush_adapter();
      if (wag_start) {
        correction_end = capture_tail();
        if (correction_end &&
            hipStreamUpdateCaptureDependencies(stream, &wag_start, 1,
                                               hipStreamSetCaptureDependencies) != hipSuccess)
          throw std::runtime_error("failed to start WAG branch");
      }
      half *v_use = v_base;
      bool v_done = false;

      if (C >= kLowrankFusedMinC && use_rank_in && use_rank_out &&
          layer != 0) {
        rwkv7_v3a_linear_wagv_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv, hp(w.att_w1_t), hp(w.att_a1_t),
            hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1, fuse_first ? &corrections : nullptr, verify4);
      } else if (C >= kLowrankFusedMinC && use_rank_in) {
        rwkv7_v3a_linear_wag_rank_in_f16_launch(stream, rows, C, Rw, Ra, Rg, xw, xa, xg,
                                                hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1,
                                                g1, fuse_first ? &corrections : nullptr);
      } else {
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t),
                              w1);
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t),
                              a1);
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t),
                              g1);
      }

      if (C >= kLowrankFusedMinC && use_rank_out && layer != 0 &&
          use_rank_in) {
        rwkv7_v3a_linear_wagv_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1, hp(w.att_w2_t), hp(w.att_a2_t),
            hp(w.att_g2_t), hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, verify4);
        v_use = v_out;
        v_done = true;
      } else if (C >= kLowrankFusedMinC && use_rank_out) {
        rwkv7_v3a_linear_wag_rank_out_f16_launch(stream, rows, C, Rw, Ra, Rg, w1, a1, g1,
                                                 hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12,
                                                 a12, g);
      } else {
        linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rw, C, w1, hp(w.att_w2),
                                   hp(w.att_w2_t), 1, w_raw, w12);
        linear_rank_out_launch(stream, weights.gfx90a, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t),
                               a12);
        linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rg, C, g1, hp(w.att_g2),
                                   hp(w.att_g2_t), 2, w_raw, g);
      }

      if (correction_end &&
          hipStreamUpdateCaptureDependencies(stream, &correction_end, 1,
                                             hipStreamAddCaptureDependencies) != hipSuccess)
        throw std::runtime_error("failed to join WAG branch");
      if (layer == 0) {
        // D2D copies are capturable, but a failed capture must fall back instead
        // of exiting from check_hip inside the capture window.
        if (capturing) {
          (void)hipMemcpyAsync(v_first, v_base, row_elems * sizeof(half), hipMemcpyDeviceToDevice,
                               stream);
        } else {
          check_hip(hipMemcpyAsync(v_first, v_base, row_elems * sizeof(half), hipMemcpyDeviceToDevice,
                                   stream),
                    "copy v_first");
        }
      } else if (!v_done) {
        if (C >= kLowrankFusedMinC && use_rank_out) {
          if (!use_rank_in) {
            linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1),
                                  hp(w.att_v1_t), v1);
          }
          rwkv7_v3a_linear_t_vres_f16_launch(stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first,
                                             hp(w.att_v0), v_out);
        } else {
          linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
          linear_rank_out_launch(stream, weights.gfx90a, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
          rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
        }
        v_use = v_out;
      }

      rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12,
                                  hp(w.att_k_a), k2, neg_kk, kka);
      if (use_wkv32) {
        rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
        rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk,
                                  kka, y, weights.strict_batch_parity);
      } else if (weights.strict_batch_parity || T <= 16) {
        rwkv7_wkv_fp16_seq_w0_launch(stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0), k2,
                                     v_use, neg_kk, kka, y, state.elapsed.p,
                                     verify && T > 1 ? verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr);
      } else {
        rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
        rwkv7_wkv_fp16_seq_launch(stream, B, T, C, H, layer_state16, r, w_raw, k2, v_use, neg_kk, kka, y, state.elapsed.p);
      }

      rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k),
                                      hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
      mark_input_ready();
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w,
                           lt_workspace, att_out, producer(3, w.att_output_w));
      miss_add(3, y2, att_out);
      // Point 2: att output correction, consumed by the following LN2/cmix.
      flush_adapter();
      if (!weights.strict_batch_parity && T == 1) {
        rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(stream, rows, C, x_cur, att_out, shift1,
                                                     hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k),
                                                     x_after_att, mixed, kLnEps);
      } else {
        half* norm = save_prefixes ? verify->shifts + (layer * 2 + 1) * row_elems : ln2_out;
        rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b),
                                            x_after_att, norm, kLnEps, weights.strict_batch_parity);
        rwkv7_cmix_mix_launch(stream, B, T, C, norm, shift1, hp(w.ffn_x_k), mixed, !save_prefixes);
      }

      mark_input_ready();
      if (verify4 && !w.ffn_key_w->is_quantized())
        rwkv7_mtp_linear4_launch(stream, F, mixed, hp(w.ffn_key_w), hid);
      else
        project_weight(stream, weights, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w,
                             lt_workspace, hid, producer(4, w.ffn_key_w));
      miss_add(4, mixed, hid);
      // Point 3: ffn key correction, consumed by relu^2 + ffn value GEMV.
      flush_adapter();
      bool value_applied = false;
      if (w.ffn_value_w->is_quantized()) {
        if (!key_squared)
          rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        mark_input_ready();
        project_weight(stream, weights, LinearGroup::AttC2C, rows, F, C, hid,
                             w.ffn_value_w, lt_workspace, cmix_out);
      } else if (sparse_ffn && rows > 1) {
        rwkv7_cmix_sparse_multi_launch(stream, rows, C, F, hid, hp(w.ffn_value_w), cmix_out, partials);
      } else if (sparse_ffn) {
        mark_input_ready();
        compact_chunks = F / 256;
        const auto *value_cell = producer(5, w.ffn_value_w);
        value_applied = ordered && value_cell && value_cell->latent;
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out,
                                               weights.gfx90a, value_cell,
                                               partials);
      } else {
        if (!key_squared)
          rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        mark_input_ready();
        project_value(stream, weights, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace, cmix_out);
      }

      // Quantized/dense branches squared `hid` in place; sparse ones did not.
      if (!value_applied)
        miss_add(5, hid, cmix_out, !w.ffn_value_w->is_quantized() && sparse_ffn);
      // Point 4: ffn value correction, consumed by the next layer's LN/mix.
      flush_adapter();

      if (layer + 1 < dims.layers) {
        const LayerWeights &next = weights.layers[layer + 1];
        if (!weights.strict_batch_parity && B == 1 && T == 1) {
          half *next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
          rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
              stream, rows, C, x_after_att, cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
              hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a),
              hp(next.att_x_g), x_next, xr, xw, xk, xv, xa, xg, kLnEps);
          xx_next = x_next;
          pre_mix_ready = true;
        } else {
          if (save_prefixes) xx_next = verify->shifts + (layer + 1) * 2 * row_elems;
          rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w),
                                              hp(next.ln1_b), x_next, xx_next, kLnEps, weights.strict_batch_parity);
        }
        if (verify && (layer == mtp::FirstTap || layer == mtp::SecondTap))
          check_hip(hipMemcpyAsync(verify->features + (layer == mtp::FirstTap ? 1 : 2) * rows * C, x_next,
                                   rows * C * sizeof(half), hipMemcpyDeviceToDevice, stream), "save MTP tap");
        std::swap(x_cur, x_next);
        std::swap(xx_cur, xx_next);
      } else if (verify) {
        // Treat each verified token as a one-token sequence so the output
        // normalization uses the same arithmetic as ordinary decoding.
        if (weights.strict_batch_parity) {
          rwkv7_v3a_add_last_layer_norm_f16_launch(stream, rows, 1, C, x_after_att, cmix_out,
              hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps, true);
        } else {
          rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out,
              hp(weights.ln_out_w), hp(weights.ln_out_b), x_next, final_x, kLnEps);
        }
        check_hip(hipMemcpyAsync(verify->features, final_x, rows * C * sizeof(half),
                                 hipMemcpyDeviceToDevice, stream), "save MTP hidden");
      } else {
        rwkv7_v3a_add_last_layer_norm_f16_launch(stream, B, T, C, x_after_att, cmix_out,
                                                 hp(weights.ln_out_w), hp(weights.ln_out_b), final_x,
                                                 kLnEps, weights.strict_batch_parity);
      }
      check_launch("launch backend layer");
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
    if (verify4)
      rwkv7_mtp_linear4_launch(stream, V, final_x, hp(weights.head_w), logits_f16);
    else
      project_weight(stream, weights, LinearGroup::Head, output_rows, C, V, final_x,
                           weights.head_w, lt_workspace, logits_f16);
    check_launch("launch backend head");
    rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out.values.p,
                               static_cast<std::size_t>(output_rows) * V);
    check_launch("launch backend logits f16->f32");
  };

  // Adapter corrections stay eager unless RWKV_HIP_ADAPTER_GRAPH=1: their table
  // contents change between requests, and only the workspace-owned/pre-sized
  // buffers above make them capture-safe. A failed capture latches the workspace
  // back to eager so later steps never retry it.
  const bool graph_eligible =
      embed_in == nullptr && ((!verify && T == 1) || graph_verify) && (!adapter_present || hip_adapter_graphs_enabled()) &&
      !workspace->graph_capture_failed &&
      (graph_verify ? hip_indexed_decode_graphs_enabled() : hip_decode_graphs_enabled());
  bool graph_launched = false;
  if (graph_eligible) {
    evict_stale_adapter_graphs(*workspace);
    const void* head_data = weights.head_w->is_int8()
        ? static_cast<const void*>(weights.head_w->i8.p)
        : (weights.head_w->is_asym()
               ? static_cast<const void*>(weights.head_w->planes.p)
               : static_cast<const void*>(weights.head_w->f16.p));
    // Adapter launches bake in the table pointer, the row-slot map pointer and
    // the host-side branches taken from the presence bitmap and ranks, so those
    // are part of the key. Table contents are not: they are re-uploaded before
    // every call, which lets one graph serve adapters of the same shape.
    int adapter_mode = 0;
    const void* adapter_table_p = nullptr;
    const void* adapter_row_slot_p = nullptr;
    std::uint64_t adapter_signature = 0;
    if (adapter_present) {
      adapter_mode = packed_adapters ? (adapter_fused ? 1 : 2)
                                     : (adapter_fused ? 3 : 4);
      if (packed_adapters) {
        adapter_table_p = row_adapters->table.p;
        adapter_row_slot_p = row_adapters->row_slot.p;
        adapter_signature = adapter_mix(packed_adapter_signature(*row_adapters),row_adapters->direct_signature);
      } else {
        adapter_table_p = uniform_table.p;
        adapter_signature = uniform_adapter_signature(uniform_present, uniform_max_rank);
      }
    }
    DecodeGraphKey key{
        head_data,
        B,
        S,
        use_wkv32,
        cmix_sparse,
        x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        lt_workspace.p,
        out.values.p,
        adapter_mode,
        adapter_table_p,
        adapter_row_slot_p,
        adapter_latent.p,
        adapter_signature};
    if (verify) {
      key.verify_rows = T;
      key.features = verify->features;
      key.shifts = verify->shifts;
      key.prefixes = verify->wkv;
    }
    key.partials = partials;

    auto fall_back_to_eager = [&](const char* reason) {
      (void)hipGetLastError();
      if (!workspace->graph_capture_failed) {
        std::fprintf(stderr, "[hip] decode graph disabled on this workspace: %s\n", reason);
      }
      workspace->graph_capture_failed = true;
    };
    auto git = workspace->decode_graphs.find(key);
    if (git != workspace->decode_graphs.end() && git->second != nullptr) {
      check_hip(hipGraphLaunch(git->second, stream), "launch decode graph");
      graph_launched = true;
    } else {
      const std::thread::id cur_tid = std::this_thread::get_id();
      if (workspace->has_last_eager &&
          workspace->last_eager_thread == cur_tid &&
          workspace->last_eager_key == key) {
        // Legacy-stream state creation must not run between the sync and the
        // end of capture. Hold the process-wide guard for the whole window.
        [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
        check_hip(hipStreamSynchronize(stream), "pre-capture decode sync");
        const hipError_t cap_err =
            hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (cap_err == hipSuccess) {
          hipGraph_t graph = nullptr;
          try {
            enqueue_forward_body(true);
          } catch (...) {
            (void)hipStreamEndCapture(stream, &graph);
            if (graph != nullptr) (void)hipGraphDestroy(graph);
            throw;
          }
          const hipError_t end_err = hipStreamEndCapture(stream, &graph);
          if (end_err == hipSuccess && graph != nullptr) {
            std::size_t graph_nodes = 0;
            (void)hipGraphGetNodes(graph, nullptr, &graph_nodes);
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err =
                hipGraphInstantiateWithFlags(&exec, graph, 0);
            (void)hipGraphDestroy(graph);
            graph = nullptr;
            if (inst_err == hipSuccess && exec != nullptr) {
              if (workspace->decode_graphs.size() >= 256) {
                for (auto& item : workspace->decode_graphs) {
                  if (item.second != nullptr) (void)hipGraphExecDestroy(item.second);
                }
                workspace->decode_graphs.clear();
              }
              workspace->decode_graphs.emplace(key, exec);
              if (hip_graph_log_enabled()) {
                std::fprintf(stderr, "[hip] captured decode graph B=%d S=%d adapter=%d nodes=%zu verify_rows=%d\n",
                             B, S, adapter_mode, graph_nodes, key.verify_rows);
              }
              check_hip(hipGraphLaunch(exec, stream), "launch captured decode graph");
              graph_launched = true;
            }
          }
          if (graph != nullptr) (void)hipGraphDestroy(graph);
        } else {
          // Capture cannot even start (e.g. a profiler already owns the stream).
          fall_back_to_eager("stream capture rejected");
        }
        if (!graph_launched) {
          // Capture failed (unsupported node, OOM, ...): keep the eager path for
          // this and every following call on this workspace.
          fall_back_to_eager("capture or instantiate failed");
        }
      } else {
        workspace->last_eager_key = key;
        workspace->last_eager_thread = cur_tid;
        workspace->has_last_eager = true;
      }
    }
  }

  if (!graph_launched) {
    enqueue_forward_body(false);
  }
  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync backend stream");
    if (T == 1 && decode_ws_cached) cache.release(std::move(decode_ws));
  }
}

void run_backend_forward_indexed_decode(
    const HipWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  const int active_B = static_cast<int>(token_batch.size());
  if (active_B <= 0 || static_cast<int>(slot_indices.size()) != active_B) {
    throw std::runtime_error("indexed decode batch/slot size mismatch");
  }
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32) {
    throw std::runtime_error("indexed decode state invalid or precision mismatch");
  }
  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  for (int i = 0; i < active_B; ++i) {
    if (token_batch[static_cast<std::size_t>(i)] < 0 ||
        token_batch[static_cast<std::size_t>(i)] >= V) {
      throw std::runtime_error("token id out of range");
    }
  }
  validate_slots(slot_indices, S);

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardWorkspace>();
  }
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const hipStream_t stream = workspace->stream;

  RowAdapters* row_adapters = state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, active_B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  if (uniform_adapter) {
    std::vector<rwkv7_miss::Linear> table;
    build_adapter_table({{uniform_adapter, state.adapter->scale}}, dims, table,
                        uniform_present, uniform_max_rank);
    const std::uint64_t table_hash = adapter_table_content_signature(table);
    if (!workspace->uniform_adapter_valid || workspace->uniform_adapter_hash != table_hash ||
        workspace->uniform_adapter_table.n < table.size()) {
      const void* previous = workspace->uniform_adapter_table.p;
      workspace->uniform_adapter_table.resize(table.size(), "uniform adapter table");
      check_hip(hipMemcpyAsync(workspace->uniform_adapter_table.p, table.data(),
                               table.size() * sizeof(rwkv7_miss::Linear),
                               hipMemcpyHostToDevice, stream),
                "upload uniform adapter table");
      check_hip(hipStreamSynchronize(stream), "sync uniform adapter table");
      if (previous != static_cast<const void*>(workspace->uniform_adapter_table.p)) {
        (void)bump_adapter_graph_epoch();
      }
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }

  const bool graph_eligible =
      !packed_adapters && !uniform_adapter &&
      !workspace->indexed_graph_capture_failed && hip_indexed_decode_graphs_enabled();
  const int B = graph_eligible ? select_decode_bucket(active_B) : active_B;
  const int rows = B;
  const int output_rows = B;
  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, rows, C, F, packed_adapters || uniform_adapter);
  half* partials = sparse_scratch(*workspace, weights, rows, sparse_ffn && rows > 1);

  auto& arena = workspace->arena;
  arena.allocate(static_cast<std::size_t>(rows) * C * 21 +
                 static_cast<std::size_t>(output_rows) * C +
                 static_cast<std::size_t>(rows) * F +
                 static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                 static_cast<std::size_t>(output_rows) * V);
  auto& lt_workspace = workspace->lt;
  if (weights.strict_batch_parity)
    lt_workspace.resize(sizeof(half) * kStrictTileRows * (C + std::max(F, V)), "strict GEMM tile");
  const bool use_rank_in = weights.strict_batch_parity || rows <= kLowrankInRowsT;
  const bool use_rank_out = weights.strict_batch_parity || rows <= kLowrankOutRowsT;

  const std::size_t meta_cap = std::max<std::size_t>(static_cast<std::size_t>(B), 256);
  workspace->d_tokens.resize(meta_cap, "alloc indexed decode d_tokens");
  workspace->d_slot_indices.resize(meta_cap, "alloc indexed decode d_slot_indices");

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (!use_gpu_emb && weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  auto& hmeta = workspace->host_meta[workspace->meta_slot++ & 1];
  hmeta.resize(static_cast<std::size_t>(B) * 2 * sizeof(int32_t));
  auto* h_tokens = reinterpret_cast<int32_t*>(hmeta.p);
  auto* h_slots = h_tokens + B;
  for (int i = 0; i < active_B; ++i) {
    h_tokens[i] = static_cast<int32_t>(token_batch[static_cast<std::size_t>(i)]);
    h_slots[i] = slot_indices[static_cast<std::size_t>(i)];
  }
  for (int i = active_B; i < B; ++i) {
    h_tokens[i] = 0;
    h_slots[i] = -1;
  }
  check_hip(hipMemcpyAsync(workspace->d_tokens.p, h_tokens,
                           static_cast<std::size_t>(B) * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream),
            "upload indexed decode tokens");
  check_hip(hipMemcpyAsync(workspace->d_slot_indices.p, h_slots,
                           static_cast<std::size_t>(B) * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream),
            "upload indexed decode slots");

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
  half* w_raw = arena.take(row_elems, "w_raw");
  half* k2 = xr;
  half* neg_kk = xw;
  half* kka = xk;
  half* y = xv;
  half* y2 = xa;
  half* att_out = xg;
  half* x_after_att = w12;
  half* mixed = k;
  half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  half* cmix_out = v_base;
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  out.rows = S;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(S) * V, "alloc indexed decode logits pool");

  if (!use_gpu_emb) {
    const std::size_t host_x_bytes = static_cast<std::size_t>(B) * C * sizeof(std::uint16_t);
    workspace->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(workspace->host_x.p);
    for (int i = 0; i < B; ++i) {
      const std::uint16_t* src =
          weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
      std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
    }
    check_hip(hipMemcpyAsync(x0, host_x_ptr, host_x_bytes, hipMemcpyHostToDevice, stream),
              "copy indexed decode emb rows");
  }

  auto enqueue_body = [&](bool capturing) {
    auto check_launch = [&](const char* what) {
      if (!capturing) check_hip(hipGetLastError(), what);
    };
    if (use_gpu_emb) {
      rwkv7_v4_gather_emb_f16_launch(
          stream, B, C, workspace->d_tokens.p,
          weights.gpu_emb_ln0_f16.p, x0);
      check_launch("launch indexed emb gather");
    }
    rwkv7_v3a_layer_norm_f16_launch(
        stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps, weights.strict_batch_parity);
    half* x_cur = x0;
    half* xx_cur = xx0;
    half* x_next = x1;
    half* xx_next = xx1;
    bool pre_mix_ready = false;

    for (int layer = 0; layer < dims.layers; ++layer) {
      const LayerWeights& w = weights.layers[layer];
      const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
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
          table = workspace->uniform_adapter_table.p + index;
          max_rank = uniform_max_rank;
        } else {
          return;
        }
        const int in = target == rwkv7_miss::FfnValue ? F : C;
        const int out_features = target == rwkv7_miss::FfnKey ? F : C;
        workspace->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                         "adapter latent");
        rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                                 input, output, workspace->adapter_latent.p, relu2_input);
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
      half* layer_state16 = use_wkv32 ? nullptr : (state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N);
      float* layer_state32 = use_wkv32 ? (state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N) : nullptr;

      if (!pre_mix_ready) {
        rwkv7_tmix_mix6_indexed_launch(
            stream, B, C, xx_cur, shift0, workspace->d_slot_indices.p,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            xr, xw, xk, xv, xa, xg);
      } else {
        pre_mix_ready = false;
      }

      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
      miss_add(0, xr, r);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
      miss_add(1, xk, k);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
      miss_add(2, xv, v_base);
      half* v_use = v_base;
      bool v_done = false;

      if (C >= kLowrankFusedMinC && use_rank_in && layer != 0) {
        rwkv7_v3a_linear_wagv_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
            hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1);
      } else if (C >= kLowrankFusedMinC && use_rank_in) {
        rwkv7_v3a_linear_wag_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1);
      } else {
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
      }

      if (C >= kLowrankFusedMinC && use_rank_out && layer != 0 && use_rank_in) {
        rwkv7_v3a_linear_wagv_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
            hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
            v_base, v_first, hp(w.att_v0), w12, a12, g, v_out);
        v_use = v_out;
        v_done = true;
      } else if (C >= kLowrankFusedMinC && use_rank_out) {
        rwkv7_v3a_linear_wag_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g);
      } else {
        linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
        linear_rank_out_launch(stream, weights.gfx90a, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
        linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
      }

      if (layer == 0) {
        if (capturing) {
          (void)hipMemcpyAsync(v_first, v_base, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream);
        } else {
          check_hip(hipMemcpyAsync(v_first, v_base, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream), "copy v_first");
        }
      } else if (!v_done) {
        if (C >= kLowrankFusedMinC && use_rank_out) {
          if (!use_rank_in) {
            linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
          }
          rwkv7_v3a_linear_t_vres_f16_launch(
              stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
        } else {
          linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
          linear_rank_out_launch(stream, weights.gfx90a, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
          rwkv7_tmix_vres_gate_launch(stream, B, 1, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
        }
        v_use = v_out;
      }

      rwkv7_tmix_kk_a_gate_launch(stream, B, 1, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);

      if (use_wkv32) {
        rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
        rwkv7_wkv_fp32io16_indexed_launch(
            stream, B, C, H, layer_state32, workspace->d_slot_indices.p,
            r, w_raw, k2, v_use, neg_kk, kka, y, weights.strict_batch_parity);
      } else {
        rwkv7_wkv_fp16_one_w0_indexed_launch(
            stream, B, C, H, layer_state16, workspace->d_slot_indices.p,
            r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
      }

      rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, 1, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace, att_out);
      miss_add(3, y2, att_out);

      rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
          stream, rows, C, x_cur, att_out, shift1, workspace->d_slot_indices.p,
          hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);

      project_weight(stream, weights, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace, hid);
      miss_add(4, mixed, hid);

      if (w.ffn_value_w->is_quantized()) {
        rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        project_weight(stream, weights, LinearGroup::AttC2C, rows, F, C, hid,
                             w.ffn_value_w, lt_workspace, cmix_out);
      } else if (sparse_ffn && rows > 1) {
        rwkv7_cmix_sparse_multi_launch(stream, rows, C, F, hid, hp(w.ffn_value_w), cmix_out, partials);
      } else if (sparse_ffn) {
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out,
                                               weights.gfx90a);
      } else {
        rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        project_value(stream, weights, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace, cmix_out);
      }
      miss_add(5, hid, cmix_out, !w.ffn_value_w->is_quantized() && sparse_ffn);

      if (layer + 1 < dims.layers) {
        const LayerWeights& next = weights.layers[layer + 1];
        if (C != 4096 || B < 512) {
          half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
          rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
              stream, rows, C, x_after_att, cmix_out, next_shift0, workspace->d_slot_indices.p,
              hp(next.ln1_w), hp(next.ln1_b),
              hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
              hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
              x_next, xr, xw, xk, xv, xa, xg, kLnEps);
          xx_next = x_next;
          pre_mix_ready = true;
        } else {
          rwkv7_v3a_add_layer_norm_f16_launch(
              stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps, weights.strict_batch_parity);
        }
        std::swap(x_cur, x_next);
        std::swap(xx_cur, xx_next);
      } else {
        rwkv7_v3a_add_last_layer_norm_f16_launch(
            stream, B, 1, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps, weights.strict_batch_parity);
      }
      check_launch("launch indexed decode layer");
    }

    rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, workspace->d_slot_indices.p, 1, B);
    project_weight(stream, weights, LinearGroup::Head, output_rows, C, V, final_x,
                         weights.head_w, lt_workspace, logits_f16);
    check_launch("launch indexed decode head");
    rwkv7_v4_f16_to_f32_indexed_launch(
        stream, output_rows, V, logits_f16, out.values.p, workspace->d_slot_indices.p);
    check_launch("launch indexed decode logits f16->f32");
  };

  bool graph_launched = false;
  if (graph_eligible) {
    evict_stale_adapter_graphs(*workspace);
    const void* head_data = weights.head_w->is_int8()
        ? static_cast<const void*>(weights.head_w->i8.p)
        : (weights.head_w->is_asym()
               ? static_cast<const void*>(weights.head_w->planes.p)
               : static_cast<const void*>(weights.head_w->f16.p));
    DecodeGraphKey key{};
    key.head_data_ptr = head_data;
    key.B = B;
    key.S = S;
    key.use_wkv32 = use_wkv32;
    key.cmix_sparse = cmix_sparse;
    key.x0_p = x0;
    key.shift_p = state.shift.p;
    key.wkv_p = use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                          : static_cast<const void*>(state.wkv_state.p);
    key.elapsed_p = state.elapsed.p;
    key.lt_ws_p = lt_workspace.p;
    key.out_p = out.values.p;
    key.partials = partials;
    key.d_tokens_p = workspace->d_tokens.p;
    key.d_slot_indices_p = workspace->d_slot_indices.p;
    key.gpu_emb_p = use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr;

    auto fall_back_to_eager = [&](const char* reason) {
      (void)hipGetLastError();
      if (!workspace->indexed_graph_capture_failed) {
        std::fprintf(stderr, "[hip] indexed decode graph disabled on this workspace: %s\n", reason);
      }
      workspace->indexed_graph_capture_failed = true;
    };

    auto git = workspace->indexed_decode_graphs.find(key);
    if (git != workspace->indexed_decode_graphs.end() && git->second != nullptr) {
      check_hip(hipGraphLaunch(git->second, stream), "launch indexed decode graph");
      graph_launched = true;
    } else {
      const std::thread::id cur_tid = std::this_thread::get_id();
      if (workspace->has_last_indexed_eager &&
          workspace->last_indexed_eager_thread == cur_tid &&
          workspace->last_indexed_eager_key == key) {
        [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
        check_hip(hipStreamSynchronize(stream), "pre-capture indexed decode sync");
        const hipError_t cap_err =
            hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (cap_err == hipSuccess) {
          hipGraph_t graph = nullptr;
          try {
            enqueue_body(true);
          } catch (...) {
            (void)hipStreamEndCapture(stream, &graph);
            if (graph != nullptr) (void)hipGraphDestroy(graph);
            throw;
          }
          const hipError_t end_err = hipStreamEndCapture(stream, &graph);
          if (end_err == hipSuccess && graph != nullptr) {
            std::size_t graph_nodes = 0;
            (void)hipGraphGetNodes(graph, nullptr, &graph_nodes);
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiateWithFlags(&exec, graph, 0);
            (void)hipGraphDestroy(graph);
            graph = nullptr;
            if (inst_err == hipSuccess && exec != nullptr) {
              if (workspace->indexed_decode_graphs.size() >= 64) {
                for (auto& kv : workspace->indexed_decode_graphs) {
                  if (kv.second != nullptr) (void)hipGraphExecDestroy(kv.second);
                }
                workspace->indexed_decode_graphs.clear();
              }
              workspace->indexed_decode_graphs.emplace(key, exec);
              if (hip_graph_log_enabled()) {
                std::fprintf(stderr, "[hip] captured indexed decode graph B=%d S=%d nodes=%zu\n",
                             B, S, graph_nodes);
              }
              check_hip(hipGraphLaunch(exec, stream), "launch captured indexed decode graph");
              graph_launched = true;
            }
          }
          if (graph != nullptr) (void)hipGraphDestroy(graph);
        } else {
          fall_back_to_eager("stream capture rejected");
        }
        if (!graph_launched) {
          fall_back_to_eager("capture or instantiate failed");
        }
      } else {
        workspace->last_indexed_eager_key = key;
        workspace->last_indexed_eager_thread = cur_tid;
        workspace->has_last_indexed_eager = true;
      }
    }
  }

  if (!graph_launched) {
    enqueue_body(false);
  }
  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync indexed decode stream");
  }
}

void run_backend_forward_varlen(
    const HipWeights& weights,
    const VarlenForwardBatch& batch,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  const int total_tokens = static_cast<int>(batch.tokens.size());
  const int num_seqs = static_cast<int>(batch.slot_indices.size());
  if (total_tokens <= 0 || num_seqs <= 0 ||
      static_cast<int>(batch.cu_seqlens.size()) != num_seqs + 1 ||
      batch.cu_seqlens.front() != 0 || batch.cu_seqlens.back() != total_tokens) {
    throw std::runtime_error("invalid varlen batch metadata");
  }
  if (batch.num_decode_seqs < 0 || batch.num_decode_seqs > num_seqs) {
    throw std::runtime_error("invalid varlen num_decode_seqs");
  }
  const int num_outputs = static_cast<int>(batch.output_seqs.size());
  const bool scattered_outputs = !batch.output_slots.empty();
  if (scattered_outputs && static_cast<int>(batch.output_slots.size()) != num_outputs) {
    throw std::runtime_error("varlen output_seqs/output_slots mismatch");
  }
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32) {
    throw std::runtime_error("varlen state invalid or precision mismatch");
  }

  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  for (int i = 0; i < total_tokens; ++i) {
    if (batch.tokens[static_cast<std::size_t>(i)] < 0 ||
        batch.tokens[static_cast<std::size_t>(i)] >= V) {
      throw std::runtime_error("varlen token id out of range");
    }
  }
  validate_slots(batch.slot_indices, S);
  if (scattered_outputs) validate_slots(batch.output_slots, S);
  int max_prefill_len = 0;
  for (int s = 0; s < num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    if (end <= start || end > total_tokens)
      throw std::runtime_error("invalid varlen sequence boundary");
    const int len = end - start;
    if (s < batch.num_decode_seqs) {
      if (len != 1 || start != s) throw std::runtime_error("varlen decode prefix must have length 1");
    } else if (len > max_prefill_len) {
      max_prefill_len = len;
    }
  }

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardWorkspace>();
  }
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const hipStream_t stream = workspace->stream;

  const rwkv7_miss::GpuLease* uniform_adapter =
      state.row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  if (uniform_adapter) {
    std::vector<rwkv7_miss::Linear> table;
    build_adapter_table({{uniform_adapter, state.adapter->scale}}, dims, table,
                        uniform_present, uniform_max_rank);
    const std::uint64_t table_hash = adapter_table_content_signature(table);
    if (!workspace->uniform_adapter_valid || workspace->uniform_adapter_hash != table_hash ||
        workspace->uniform_adapter_table.n < table.size()) {
      const void* previous = workspace->uniform_adapter_table.p;
      workspace->uniform_adapter_table.resize(table.size(), "uniform adapter table");
      check_hip(hipMemcpyAsync(workspace->uniform_adapter_table.p, table.data(),
                               table.size() * sizeof(rwkv7_miss::Linear),
                               hipMemcpyHostToDevice, stream),
                "upload uniform adapter table");
      check_hip(hipStreamSynchronize(stream), "sync uniform adapter table");
      if (previous != static_cast<const void*>(workspace->uniform_adapter_table.p)) {
        (void)bump_adapter_graph_epoch();
      }
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }

  const int align = 16;
  const int rows = (total_tokens <= 8) ? total_tokens : ((total_tokens + align - 1) & ~(align - 1));
  const int output_rows = std::max(1, num_outputs);
  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, rows, C, F, uniform_adapter != nullptr);
  half* partials = sparse_scratch(*workspace, weights, rows, sparse_ffn && rows > 1);

  workspace->varlen_arena.allocate(static_cast<std::size_t>(rows) * C * 21 +
                                   static_cast<std::size_t>(output_rows) * C +
                                   static_cast<std::size_t>(rows) * F +
                                   static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                                   static_cast<std::size_t>(output_rows) * V);
  HalfArena& arena = workspace->varlen_arena;
  auto& lt_workspace = workspace->lt;
  if (weights.strict_batch_parity)
    lt_workspace.resize(sizeof(half) * kStrictTileRows * (C + std::max(F, V)), "strict GEMM tile");
  const bool use_rank_in = weights.strict_batch_parity || rows <= kLowrankInRowsT;
  const bool use_rank_out = weights.strict_batch_parity || rows <= kLowrankOutRowsT;

  const std::size_t n_tok = static_cast<std::size_t>(rows);
  const std::size_t n_cu = static_cast<std::size_t>(num_seqs + 1);
  const std::size_t n_seq = static_cast<std::size_t>(num_seqs);
  const std::size_t n_out = static_cast<std::size_t>(std::max(1, num_outputs));
  workspace->v_tokens.resize(std::max<std::size_t>(n_tok, 256), "alloc varlen v_tokens");
  workspace->d_cu_seqlens.resize(std::max<std::size_t>(n_cu, 256), "alloc varlen d_cu_seqlens");
  workspace->v_slot_indices.resize(std::max<std::size_t>(n_seq, 256), "alloc varlen v_slot_indices");
  workspace->d_token_prev_slot.resize(std::max<std::size_t>(n_tok, 256), "alloc varlen d_token_prev_slot");
  workspace->d_seq_last_tok.resize(std::max<std::size_t>(n_seq, 256), "alloc varlen d_seq_last_tok");
  workspace->d_output_tok_indices.resize(std::max<std::size_t>(n_out, 256), "alloc varlen d_output_tok_indices");
  workspace->d_output_slots.resize(std::max<std::size_t>(n_out, 256), "alloc varlen d_output_slots");

  auto& hmeta = workspace->host_meta[workspace->meta_slot++ & 1];
  const std::size_t total_meta_ints = n_tok + n_cu + n_seq + n_tok + n_seq + n_out + n_out;
  hmeta.resize(total_meta_ints * sizeof(int32_t));
  auto* h_tokens = reinterpret_cast<int32_t*>(hmeta.p);
  auto* h_cu = h_tokens + n_tok;
  auto* h_slots = h_cu + n_cu;
  auto* h_prev_slot = h_slots + n_seq;
  auto* h_last_tok = h_prev_slot + n_tok;
  auto* h_out_tok = h_last_tok + n_seq;
  auto* h_out_slots = h_out_tok + n_out;

  for (int i = 0; i < total_tokens; ++i) {
    h_tokens[i] = static_cast<int32_t>(batch.tokens[static_cast<std::size_t>(i)]);
  }
  for (int i = total_tokens; i < rows; ++i) {
    h_tokens[i] = 0;
    h_prev_slot[i] = -1;
  }
  for (int s = 0; s <= num_seqs; ++s) {
    h_cu[s] = batch.cu_seqlens[static_cast<std::size_t>(s)];
  }
  for (int s = 0; s < num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    const int slot = batch.slot_indices[static_cast<std::size_t>(s)];
    h_slots[s] = slot;
    h_last_tok[s] = end - 1;
    h_prev_slot[start] = slot;
    for (int t = start + 1; t < end; ++t) {
      h_prev_slot[t] = -1;
    }
  }
  for (int i = 0; i < num_outputs; ++i) {
    const int seq = batch.output_seqs[static_cast<std::size_t>(i)];
    if (seq < 0 || seq >= num_seqs) throw std::runtime_error("varlen output_seq out of range");
    h_out_tok[i] = batch.cu_seqlens[static_cast<std::size_t>(seq + 1)] - 1;
    h_out_slots[i] = scattered_outputs ? batch.output_slots[static_cast<std::size_t>(i)] : i;
  }

  check_hip(hipMemcpyAsync(workspace->v_tokens.p, h_tokens, n_tok * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen tokens");
  check_hip(hipMemcpyAsync(workspace->d_cu_seqlens.p, h_cu, n_cu * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen cu_seqlens");
  check_hip(hipMemcpyAsync(workspace->v_slot_indices.p, h_slots, n_seq * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen slots");
  check_hip(hipMemcpyAsync(workspace->d_token_prev_slot.p, h_prev_slot, n_tok * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen prev_slot");
  check_hip(hipMemcpyAsync(workspace->d_seq_last_tok.p, h_last_tok, n_seq * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen last_tok");
  if (num_outputs > 0) {
    check_hip(hipMemcpyAsync(workspace->d_output_tok_indices.p, h_out_tok, static_cast<std::size_t>(num_outputs) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen out_tok");
    check_hip(hipMemcpyAsync(workspace->d_output_slots.p, h_out_slots, static_cast<std::size_t>(num_outputs) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "upload varlen out_slots");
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
  half* w_raw = arena.take(row_elems, "w_raw");
  half* k2 = xr;
  half* neg_kk = xw;
  half* kka = xk;
  half* y = xv;
  half* y2 = xa;
  half* att_out = xg;
  half* x_after_att = w12;
  half* ln2_out = r;
  half* mixed = k;
  half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  half* cmix_out = v_base;
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  out.vocab_size = V;
  if (scattered_outputs) {
    out.rows = S;
    out.values.resize(static_cast<std::size_t>(S) * V, "alloc varlen scattered logits pool");
  } else {
    out.rows = num_outputs;
    out.values.resize(static_cast<std::size_t>(num_outputs) * V, "alloc varlen dense logits");
  }

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (use_gpu_emb) {
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, workspace->v_tokens.p,
        weights.gpu_emb_ln0_f16.p, x0);
  } else {
    if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
      throw std::runtime_error("cpu emb+ln0 table is not ready");
    }
    const std::size_t host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    workspace->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(workspace->host_x.p);
    for (int i = 0; i < rows; ++i) {
      const std::uint16_t* src =
          weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
      std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
    }
    check_hip(hipMemcpyAsync(x0, host_x_ptr, host_x_bytes, hipMemcpyHostToDevice, stream),
              "copy varlen emb rows");
  }

  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps, weights.strict_batch_parity);
  half* x_cur = x0;
  half* xx_cur = xx0;
  half* x_next = x1;
  half* xx_next = xx1;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
      if (!uniform_adapter) return;
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      if (!uniform_present[index]) return;
      const rwkv7_miss::Linear* table = workspace->uniform_adapter_table.p + index;
      const int max_rank = uniform_max_rank;
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      workspace->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                       "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, nullptr, table,
                               input, output, workspace->adapter_latent.p, relu2_input);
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
    half* layer_state16 = use_wkv32 ? nullptr : (state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N);
    float* layer_state32 = use_wkv32 ? (state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N) : nullptr;

    rwkv7_tmix_mix6_varlen_launch(
        stream, rows, num_seqs, C, xx_cur, shift0,
        workspace->d_token_prev_slot.p, workspace->d_seq_last_tok.p, workspace->v_slot_indices.p,
        hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
        hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
        xr, xw, xk, xv, xa, xg);

    project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
    miss_add(0, xr, r);
    project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
    miss_add(1, xk, k);
    project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
    miss_add(2, xv, v_base);
    half* v_use = v_base;
    bool v_done = false;

    if (C >= kLowrankFusedMinC && use_rank_in && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1);
    } else if (C >= kLowrankFusedMinC && use_rank_in) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1);
    } else {
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if (C >= kLowrankFusedMinC && use_rank_out && layer != 0 && use_rank_in) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out);
      v_use = v_out;
      v_done = true;
    } else if (C >= kLowrankFusedMinC && use_rank_out) {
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
      if (C >= kLowrankFusedMinC && use_rank_out) {
        if (!use_rank_in) {
          linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        }
        rwkv7_v3a_linear_t_vres_f16_launch(
            stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        linear_rank_out_launch(stream, weights.gfx90a, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, 1, rows, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }

    rwkv7_tmix_kk_a_gate_launch(stream, 1, rows, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);

    if (use_wkv32) {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp32io16_varlen_launch(
          stream, num_seqs, batch.num_decode_seqs, C, H, layer_state32,
          workspace->d_cu_seqlens.p, workspace->v_slot_indices.p,
          r, w_raw, k2, v_use, neg_kk, kka, y);
    } else {
      rwkv7_wkv_fp16_varlen_w0_launch(
          stream, num_seqs, batch.num_decode_seqs, max_prefill_len, C, H, layer_state16,
          workspace->d_cu_seqlens.p, workspace->v_slot_indices.p,
          r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
    }

    rwkv7_tmix_lnx_rkvres_xg_launch(stream, 1, rows, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    project_weight(stream, weights, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace, att_out);
    miss_add(3, y2, att_out);

    rwkv7_v3a_add_layer_norm_f16_launch(
        stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps, weights.strict_batch_parity);
    rwkv7_cmix_mix_varlen_launch(
        stream, rows, num_seqs, C, ln2_out, shift1,
        workspace->d_token_prev_slot.p, workspace->d_seq_last_tok.p, workspace->v_slot_indices.p,
        hp(w.ffn_x_k), mixed);

    project_weight(stream, weights, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace, hid);
    miss_add(4, mixed, hid);

    if (w.ffn_value_w->is_quantized()) {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      project_weight(stream, weights, LinearGroup::AttC2C, rows, F, C, hid,
                           w.ffn_value_w, lt_workspace, cmix_out);
    } else if (sparse_ffn && rows > 1) {
      rwkv7_cmix_sparse_multi_launch(stream, rows, C, F, hid, hp(w.ffn_value_w), cmix_out, partials);
    } else if (sparse_ffn) {
      rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out,
                                             weights.gfx90a);
    } else {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      project_value(stream, weights, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace, cmix_out);
    }
    miss_add(5, hid, cmix_out, !w.ffn_value_w->is_quantized() && sparse_ffn);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps, weights.strict_batch_parity);
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else if (num_outputs > 0) {
      rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
          stream, num_outputs, C, x_after_att, cmix_out, workspace->d_output_tok_indices.p,
          hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
    }
    check_hip(hipGetLastError(), "launch varlen layer");
  }

  rwkv7_v3a_advance_i32_varlen_launch(
      stream, state.elapsed.p, workspace->v_slot_indices.p, workspace->d_cu_seqlens.p, num_seqs);

  if (num_outputs > 0) {
    project_weight(stream, weights, LinearGroup::Head, num_outputs, C, V, final_x,
                         weights.head_w, lt_workspace, logits_f16);
    check_hip(hipGetLastError(), "launch varlen head");
    rwkv7_v4_f16_to_f32_indexed_launch(
        stream, num_outputs, V, logits_f16, out.values.p, workspace->d_output_slots.p);
    check_hip(hipGetLastError(), "launch varlen logits f16->f32");
  }

  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync varlen stream");
  }
}

void sync_backend_workspace(const DeviceLogits& out) {
  if (!out.backend_workspace) return;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  if (workspace && workspace->stream != nullptr) {
    check_hip(hipStreamSynchronize(workspace->stream), "sync backend stream");
  }
}

cudaStream_t backend_workspace_stream(const DeviceLogits& out) {
  if (!out.backend_workspace) return nullptr;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  return workspace ? workspace->stream : nullptr;
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto resources = std::static_pointer_cast<ForwardWorkspace>(workspace);
  const auto scratch = resources->adapter_latent.n * sizeof(float) +
                       resources->sparse_partials.n * sizeof(half) +
                       resources->uniform_adapter_table.n * sizeof(rwkv7_miss::Linear);
  const auto metadata = resources->dev_token_ids.n + resources->d_tokens.n +
      resources->d_slot_indices.n + resources->v_tokens.n + resources->d_cu_seqlens.n +
      resources->v_slot_indices.n + resources->d_token_prev_slot.n +
      resources->d_seq_last_tok.n + resources->d_output_tok_indices.n + resources->d_output_slots.n;
  return {(resources->arena.storage.n + resources->varlen_arena.storage.n) * sizeof(half) +
              metadata * sizeof(int32_t) + scratch,
          resources->lt.n};
}

}  // namespace rwkv7_server::modeling
