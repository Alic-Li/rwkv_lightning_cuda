#include "adapter_table.hpp"
#include "pinned_host_buffer.hpp"
#include "rwkv_asym_a16.cuh"
#include "forward.hpp"
#include "mtp_config.hpp"
#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include <thread>
#include <array>

namespace rwkv7_server::modeling {

namespace {

struct BackendProfile {
  struct Event {
    std::string name;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
  };

  explicit BackendProfile(bool enabled_) : enabled(enabled_) {}

  int begin(cudaStream_t stream, const char* name) {
    if (!enabled) return -1;
    Event event;
    event.name = name;
    check_cuda(cudaEventCreate(&event.start), "create profile start event");
    check_cuda(cudaEventCreate(&event.stop), "create profile stop event");
    check_cuda(cudaEventRecord(event.start, stream), "record profile start event");
    events.push_back(std::move(event));
    return static_cast<int>(events.size() - 1);
  }

  void end(cudaStream_t stream, int index) {
    if (index < 0) return;
    check_cuda(cudaEventRecord(events[static_cast<std::size_t>(index)].stop, stream), "record profile stop event");
  }

  void report() {
    if (!enabled) return;
    std::unordered_map<std::string, double> totals;
    for (auto& event : events) {
      float elapsed = 0.0f;
      check_cuda(cudaEventElapsedTime(&elapsed, event.start, event.stop), "profile event elapsed");
      totals[event.name] += elapsed;
      cudaEventDestroy(event.start);
      cudaEventDestroy(event.stop);
    }
    for (const auto& item : totals) {
      std::cout << "profile kernel=" << item.first << " ms=" << item.second << "\n";
    }
    events.clear();
  }

  bool enabled = false;
  std::vector<Event> events;
};

struct DecodeGraphKey {
  std::uint64_t generation = 0;
  const void* head_data_ptr = nullptr;
  int B = 0;
  int T = 0;
  int S = 0;
  bool use_wkv32 = false;
  std::string cmix_sparse;
  const void* x0_p = nullptr;
  const void* shift_p = nullptr;
  const void* wkv_p = nullptr;
  const void* elapsed_p = nullptr;
  const void* lt_ws_p = nullptr;
  const void* out_p = nullptr;
  const void* tokens_p = nullptr;
  const void* slots_p = nullptr;
  const void* gpu_emb_p = nullptr;
  // Graph replay writes directly into these buffers, including on rejected drafts.
  VerifyOutputs verify{};

  bool operator==(const DecodeGraphKey& o) const {
    return generation == o.generation &&
           head_data_ptr == o.head_data_ptr &&
           B == o.B && T == o.T && S == o.S && use_wkv32 == o.use_wkv32 &&
           x0_p == o.x0_p && shift_p == o.shift_p && wkv_p == o.wkv_p &&
           elapsed_p == o.elapsed_p && lt_ws_p == o.lt_ws_p &&
           out_p == o.out_p && tokens_p == o.tokens_p &&
           slots_p == o.slots_p && gpu_emb_p == o.gpu_emb_p &&
           verify.features == o.verify.features && verify.shifts == o.verify.shifts &&
           verify.wkv == o.verify.wkv && cmix_sparse == o.cmix_sparse;
  }
};

struct DecodeGraphKeyHash {
  std::size_t operator()(const DecodeGraphKey& k) const {
    std::size_t h = std::hash<std::uint64_t>{}(k.generation);
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(reinterpret_cast<std::size_t>(k.head_data_ptr));
    mix(static_cast<std::size_t>(k.B) | (static_cast<std::size_t>(k.S) << 16) |
        (static_cast<std::size_t>(k.use_wkv32) << 32));
    mix(std::hash<std::string>{}(k.cmix_sparse));
    mix(reinterpret_cast<std::size_t>(k.x0_p));
    mix(reinterpret_cast<std::size_t>(k.shift_p));
    mix(reinterpret_cast<std::size_t>(k.wkv_p));
    mix(reinterpret_cast<std::size_t>(k.elapsed_p));
    mix(reinterpret_cast<std::size_t>(k.lt_ws_p));
    mix(reinterpret_cast<std::size_t>(k.out_p));
    mix(reinterpret_cast<std::size_t>(k.tokens_p));
    mix(reinterpret_cast<std::size_t>(k.slots_p));
    mix(reinterpret_cast<std::size_t>(k.gpu_emb_p));
    if (k.verify.features) {
      mix(reinterpret_cast<std::size_t>(k.verify.features));
      mix(reinterpret_cast<std::size_t>(k.verify.shifts));
      mix(reinterpret_cast<std::size_t>(k.verify.wkv));
    }
    return h;
  }
};

// Use the same policy for ordinary, indexed, varlen and verification calls.
// A sparse request may happen to select dense FFN at a large batch size.
PathConfig forward_path(const Case& run, const CudaWeights& weights) {
  PathConfig path = select_path(run, weights.dims.channels);
  path.stable_dense = weights.strict_batch_parity;
  return path;
}

int select_decode_bucket(int active_B) {
  static constexpr int kBuckets[] = {
      1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
  for (int b : kBuckets) {
    if (b >= active_B) return b;
  }
  return ((active_B + 63) / 64) * 64;
}

bool cuda_graphs_enabled() {
  const char* v = std::getenv("RWKV_CUDA_GRAPH");
  if (v == nullptr) return true;
  return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool prefill_graphs_enabled() {
  const char* v = std::getenv("RWKV_PREFILL_GRAPH");
  if (v == nullptr) return true;
  return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

struct ForwardResources {
  HalfArena arena;
  // Separate scratch arena + metadata buffers for varlen hybrid passes so
  // varlen high-water allocations NEVER relocate decode_arena / d_tokens /
  // d_slot_indices pointers and invalidate captured Bucketed Decode CUDA Graphs!
  HalfArena varlen_arena;
  PinnedHostBuffer host_x;
  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<rwkv7_miss::Linear> uniform_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  const rwkv7_miss::GpuLease* uniform_lease = nullptr;
  const half* uniform_data = nullptr;
  float uniform_scale = 0.0f;
  std::string uniform_version;
  DeviceBuffer<unsigned char> lt_workspace;
  DeviceBuffer<int32_t> d_tokens;
  DeviceBuffer<int32_t> d_slot_indices;
  DeviceBuffer<int32_t> v_tokens;
  DeviceBuffer<int32_t> v_slot_indices;
  DeviceBuffer<int32_t> d_cu_seqlens;
  DeviceBuffer<int32_t> d_token_prev_slot;
  DeviceBuffer<int32_t> d_seq_last_tok;
  DeviceBuffer<int32_t> d_output_tok_indices;
  DeviceBuffer<int32_t> d_output_slots;
  PinnedHostBuffer host_meta[2];
  int meta_slot = 0;
  cudaStream_t stream = nullptr;
  std::unordered_map<DecodeGraphKey, cudaGraphExec_t, DecodeGraphKeyHash> decode_graphs;
  DecodeGraphKey last_eager_key;
  std::thread::id last_eager_thread{};
  bool has_last_eager = false;
  std::unordered_map<DecodeGraphKey, cudaGraphExec_t, DecodeGraphKeyHash> indexed_decode_graphs;
  DecodeGraphKey last_indexed_eager_key;
  std::thread::id last_indexed_eager_thread{};
  bool has_last_indexed_eager = false;
  bool graph_capture_failed = false;

  ~ForwardResources() {
    for (auto& g : decode_graphs) {
      if (g.second != nullptr) {
        cudaGraphExecDestroy(g.second);
      }
    }
    decode_graphs.clear();
    for (auto& g : indexed_decode_graphs) {
      if (g.second != nullptr) {
        cudaGraphExecDestroy(g.second);
      }
    }
    indexed_decode_graphs.clear();
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }

  void ensure_stream() {
    if (stream == nullptr) {
      check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create backend stream");
    }
  }
};

// Single-adapter forwards (prefill) use the same kernels with every row on
// slot 0. The device table is cached in the workspace and keyed by the lease
// identity, never by an owning pointer, so it does not pin GPU residency.
void refresh_uniform_table(ForwardResources& res, const rwkv7_miss::GpuLease& lease, float scale,
                           const ModelDims& dims, cudaStream_t stream) {
  if (res.uniform_lease == &lease && res.uniform_data == lease.data.p &&
      res.uniform_scale == scale && res.uniform_version == lease.version)
    return;
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table({{&lease, scale}}, dims, table, res.uniform_present, res.uniform_max_rank);
  res.uniform_table.resize(table.size(), "uniform adapter table");
  check_cuda(cudaMemcpyAsync(res.uniform_table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                             cudaMemcpyHostToDevice, stream), "upload uniform adapter table");
  check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
  res.uniform_lease = &lease;
  res.uniform_data = lease.data.p;
  res.uniform_scale = scale;
  res.uniform_version = lease.version;
}

}  // namespace

void run_backend_forward(
    const CudaWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream,
    const ForwardEmbedInput* embed_in, const VerifyOutputs* verify) {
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

  Case run;
  run.B = B;
  run.T = T;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  const int C = dims.channels;
  const PathConfig path = forward_path(run, weights);
  const int rows = B * T;
  if (verify && (B > mtp::MaxBatch || S != B || T > mtp::MaxVerifyRows || use_wkv32 || embed_in))
    throw std::invalid_argument("invalid MTP verification shape");
  const int output_rows = verify ? rows : B;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->arena.allocate(static_cast<std::size_t>(rows) * C * 21 + static_cast<std::size_t>(output_rows) * C +
                            static_cast<std::size_t>(rows) * F +
                            static_cast<std::size_t>(rows) * kLowrankMax * 4 + static_cast<std::size_t>(output_rows) * V);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  cudaStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr) ? embed_in->stream : nullptr;
  if (stream == nullptr) {
    resources->ensure_stream();
    stream = resources->stream;
  }
  HalfArena& arena = resources->arena;
  DeviceBuffer<unsigned char>& lt_workspace = resources->lt_workspace;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  const bool use_gpu_emb =
      embed_in == nullptr && weights.gpu_emb_ln0_f16.p != nullptr;
  if (embed_in == nullptr && !use_gpu_emb &&
      weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  std::uint16_t* host_x_ptr = nullptr;
  std::size_t host_x_bytes = 0;
  if (use_gpu_emb) {
    const std::size_t tok_cap = std::max<std::size_t>(static_cast<std::size_t>(rows), 256);
    resources->d_tokens.resize(tok_cap, "alloc backend d_tokens");
    auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
    hmeta.resize(static_cast<std::size_t>(rows) * sizeof(int32_t));
    auto* h_tok = reinterpret_cast<int32_t*>(hmeta.p);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        h_tok[static_cast<std::size_t>(b) * T + t] = token_id;
      }
    }
    check_cuda(
        cudaMemcpyAsync(resources->d_tokens.p, h_tok, static_cast<std::size_t>(rows) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream),
        "copy backend token ids");
  } else if (embed_in == nullptr) {
    host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    resources->host_x.resize(host_x_bytes);
    host_x_ptr = reinterpret_cast<std::uint16_t*>(resources->host_x.p);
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

  // Packed decode batches carry per-row adapters; single requests (prefill,
  // direct decode) carry one adapter for every row.
  RowAdapters* row_adapters =
      T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);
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
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), x0, kLnEps);
    } else {
      check_cuda(
          cudaMemcpyAsync(x0, embed_in->d_embeds, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else if (!use_gpu_emb) {
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy backend emb rows");
  }

  auto enqueue_forward_body = [&](bool capturing) {
    auto check_launch = [&](const char* what) {
      if (!capturing) check_cuda(cudaGetLastError(), what);
    };
    if (use_gpu_emb) {
      const int profile_emb = profiler.begin(stream, "emb_gather");
      rwkv7_v4_gather_emb_f16_launch(
          stream, rows, C, resources->d_tokens.p,
          reinterpret_cast<const half*>(weights.gpu_emb_ln0_f16.p), x0);
      profiler.end(stream, profile_emb);
      check_launch("launch backend emb gather");
    }
    const int profile_ln1 = profiler.begin(stream, "layer_norm_ln1");
    rwkv7_v3a_layer_norm_f16_launch(
        stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps);
    profiler.end(stream, profile_ln1);
    half* x_cur = x0;
    half* xx_cur = xx0;
    half* x_next = x1;
    half* xx_next = xx1;
    bool pre_mix_ready = false;

    for (int layer = 0; layer < dims.layers; ++layer) {
      const LayerWeights& w = weights.layers[layer];
      // relu2_input: `input` is the FFN pre-activation (sparse value kernels
      // square it internally), so the adapter must apply relu(x)^2 itself.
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
          if (!resources->uniform_present[index]) return;
          table = resources->uniform_table.p + index;  // one slot, all rows
          max_rank = resources->uniform_max_rank;
        } else {
          return;
        }
        const int in = target == rwkv7_miss::FfnValue ? F : C;
        const int out_features = target == rwkv7_miss::FfnKey ? F : C;
        resources->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                         "adapter latent");
        rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                                 input, output, resources->adapter_latent.p, relu2_input);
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

      if (verify && T > 1)
        check_cuda(cudaMemcpyAsync(verify->shifts + layer * 2 * rows * C, xx_cur,
                                   rows * C * sizeof(half), cudaMemcpyDeviceToDevice, stream), "save MTP shift0");
      if (!pre_mix_ready) {
        const int profile_tmix = profiler.begin(stream, "tmix_mix6");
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
        profiler.end(stream, profile_tmix);
      } else {
        pre_mix_ready = false;
      }

      static const bool allow_3way_rkv = []() {
        const char* env = std::getenv("RWKV_W8A16_3WAY_M1");
        if (env && env[0] == '0' && env[1] == '\0') return false;
        const char* env2 = std::getenv("RWKV_W8A16_3WAY");
        if (env2 && env2[0] == '0' && env2[1] == '\0') return false;
        return true;
      }();
      const bool use_3way_rkv =
          allow_3way_rkv && !packed_adapters && !uniform_adapter &&
          w.att_receptance_w->is_int8() && w.att_receptance_w->i8_packed &&
          w.att_key_w->is_int8() && w.att_key_w->i8_packed &&
          w.att_value_w->is_int8() && w.att_value_w->i8_packed;
      if (use_3way_rkv) {
        const int profile_att_rkv = profiler.begin(stream, "att_rkv_3way");
        rwkv7_w8a16_linear_3way_launch(
            stream, rows, C, C,
            xr, xk, xv,
            w.att_receptance_w->i8.p, w.att_key_w->i8.p, w.att_value_w->i8.p,
            reinterpret_cast<const half*>(w.att_receptance_w->scale.p),
            reinterpret_cast<const half*>(w.att_key_w->scale.p),
            reinterpret_cast<const half*>(w.att_value_w->scale.p),
            r, k, v_base, lt_workspace.p, lt_workspace.n);
        profiler.end(stream, profile_att_rkv);
      } else {
        const int profile_att_receptance = profiler.begin(stream, "att_receptance");
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, r);
        miss_add(0, xr, r);
        profiler.end(stream, profile_att_receptance);
        const int profile_att_key = profiler.begin(stream, "att_key");
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace.p, lt_workspace.n, k);
        miss_add(1, xk, k);
        profiler.end(stream, profile_att_key);
        const int profile_att_value = profiler.begin(stream, "att_value");
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace.p, lt_workspace.n, v_base);
        miss_add(2, xv, v_base);
        profiler.end(stream, profile_att_value);
      }
      half* v_use = v_base;
      bool v_done = false;

      const int lr_limit = path.stable_dense ? rows : lowrank_rows_limit(C);
      const bool use_lr_mma =
          rows >= 5 && C >= kLowrankFusedMinC && (C % 64 == 0) &&
          (Rw % 32 == 0) && (Ra % 32 == 0) && (Rg % 32 == 0) &&
          (layer == 0 || (Rv % 32 == 0)) &&
          rwkv7_v3a_lowrank_mma_supported();
      const int profile_att_lowrank = profiler.begin(stream, "att_lowrank");
      const bool use_lr_lt =
          !path.stable_dense && rows > 8 && rows <= 96 && rwkv7_v3a_lt_autotune_enabled() &&
          (use_lr_mma || (C >= kLowrankFusedMinC && rows > lr_limit));
      if (use_lr_lt) {
        rwkv7_v3a_linear_f16_orig_lt_best_launch(
            stream, rows, C, Rw, xw, hp(w.att_w1_t), lt_workspace.p, lt_workspace.n, w1);
        rwkv7_v3a_linear_f16_orig_lt_best_launch(
            stream, rows, C, Ra, xa, hp(w.att_a1_t), lt_workspace.p, lt_workspace.n, a1);
        rwkv7_v3a_linear_f16_orig_lt_best_launch(
            stream, rows, C, Rg, xg, hp(w.att_g1_t), lt_workspace.p, lt_workspace.n, g1);
        if (layer != 0) {
          rwkv7_v3a_linear_f16_orig_lt_best_launch(
              stream, rows, C, Rv, xv, hp(w.att_v1_t), lt_workspace.p, lt_workspace.n, v1);
        }
      } else if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
        rwkv7_v3a_linear_wagv_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
            hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1, path.stable_dense);
      } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
        rwkv7_v3a_linear_wag_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1, path.stable_dense);
      } else {
        linear_rank_in_launch(stream, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
        linear_rank_in_launch(stream, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
        linear_rank_in_launch(stream, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
      }
      profiler.end(stream, profile_att_lowrank);

      const int profile_att_lowrank_out = profiler.begin(stream, "att_lowrank_out");
      if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
        rwkv7_v3a_linear_wagv_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
            hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
            v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, path.stable_dense);
        v_use = v_out;
        v_done = true;
      } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
        rwkv7_v3a_linear_wag_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g, path.stable_dense);
      } else {
        linear_rank_out_act_launch(stream, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
        linear_rank_out_launch(stream, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
        linear_rank_out_act_launch(stream, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
      }

      if (layer == 0) {
        check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream), "copy v_first");
      } else if (!v_done) {
        if (!use_lr_lt) {
          linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        }
        linear_rank_out_launch(stream, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
        v_use = v_out;
      }
      profiler.end(stream, profile_att_lowrank_out);

      static const bool allow_wkv_fused_one = []() {
        const char* env = std::getenv("RWKV_WKV_FUSED_ONE");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      static const bool allow_wkv_fused_seq = []() {
        const char* env = std::getenv("RWKV_WKV_FUSED_SEQ");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      if (!path.stable_dense && allow_wkv_fused_one && T == 1 && !use_wkv32) {
        const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
        rwkv7_wkv_fp16_one_fused_launch(
            stream, B, C, H, layer_state16,
            r, w12, hp(w.att_w0),
            k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a),
            v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g,
            y2, state.elapsed.p);
        profiler.end(stream, profile_wkv_fused);
      } else if (!path.stable_dense && T > 1 && (verify || (allow_wkv_fused_seq && !use_wkv32 && !rwkv7_wkv_fp16_uses_chunk_dplr(B, T, H)))) {
        const int profile_wkv_fused = profiler.begin(stream, "wkv_fused_seq");
        rwkv7_wkv_fp16_seq_fused_launch(
            stream, B, T, C, H, layer_state16,
            r, w12, hp(w.att_w0),
            k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a),
            v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g,
            y2, state.elapsed.p, verify ? verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr);
        profiler.end(stream, profile_wkv_fused);
      } else {
        const int profile_kk_gate = profiler.begin(stream, "tmix_kk_a_gate");
        rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);
        profiler.end(stream, profile_kk_gate);
        const int profile_wkv = profiler.begin(stream, "wkv");
        if (use_wkv32) {
          rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
          rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk, kka, y, weights.strict_batch_parity);
        } else if (path.stable_dense || T <= 16 || allow_wkv_fused_seq) {
          half* prefixes = verify && T > 1
              ? verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr;
          rwkv7_wkv_fp16_seq_w0_launch(stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0),
              k2, v_use, neg_kk, kka, y, state.elapsed.p, prefixes, path.stable_dense);
        } else {
          rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
          rwkv7_wkv_fp16_seq_launch(stream, B, T, C, H, layer_state16, r, w_raw, k2, v_use, neg_kk, kka, y, state.elapsed.p);
        }
        profiler.end(stream, profile_wkv);

        const int profile_att_post = profiler.begin(stream, "tmix_lnx_rkvres_xg");
        rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
        profiler.end(stream, profile_att_post);
      }
      const int profile_att_output = profiler.begin(stream, "att_output");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace.p, lt_workspace.n, att_out);
      miss_add(3, y2, att_out);
      profiler.end(stream, profile_att_output);
      const int profile_ffn_mix = profiler.begin(stream, "ffn_mix");
      if (T == 1) {
        rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
            stream, rows, C, x_cur, att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);
      } else {
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps);
        if (verify)
          check_cuda(cudaMemcpyAsync(verify->shifts + (layer * 2 + 1) * rows * C, ln2_out,
                                     rows * C * sizeof(half), cudaMemcpyDeviceToDevice, stream), "save MTP shift1");
        rwkv7_cmix_mix_launch(stream, B, T, C, ln2_out, shift1, hp(w.ffn_x_k), mixed);
      }
      profiler.end(stream, profile_ffn_mix);

      const int layer_sparse_max_rows =
          layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
              ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
              : weights.cmix_sparse_max_rows;
      CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
      static const bool allow_sparse_2560 = []() {
        const char* env = std::getenv("RWKV_CMIX_SPARSE_2560");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      const int sparse_min_c = allow_sparse_2560 ? 2560 : 4096;
      if (run.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
          w.ffn_value_w->is_int8() && C >= sparse_min_c && rows <= layer_sparse_max_rows) {
        cmix_mode = CmixMode::NoFcRows2;
      }

      static const bool allow_fuse_relu2 = []() {
        const char* env = std::getenv("RWKV_W8A16_FUSE_RELU2");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      const bool fuse_ffn_key_relu2 =
          allow_fuse_relu2 && cmix_mode == CmixMode::Dense &&
          !weights.cmix_stats.enabled && !packed_adapters && !uniform_adapter &&
          w.ffn_key_w->is_int8();
      const int profile_ffn_key = profiler.begin(stream, "ffn_key");
      if (fuse_ffn_key_relu2) {
        rwkv7_w8a16_linear_relu2_launch(
            stream, rows, C, F, mixed, w.ffn_key_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_key_w->scale.p),
            w.ffn_key_w->i8_packed ? W8BLayout::PackedNK
                                   : (w.ffn_key_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
            hid, lt_workspace.p, lt_workspace.n);
      } else {
        linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, hid);
        miss_add(4, mixed, hid);
      }
      profiler.end(stream, profile_ffn_key);
      if (weights.cmix_stats.enabled && T == 1) {
        rwkv7_cmix_stats_relu2_launch(
            stream, rows, F, hid, weights.cmix_stats.nonzero.p + layer,
            weights.cmix_stats.total.p + layer, weights.cmix_stats.max_bits.p + layer);
      }
      const int profile_ffn_value = profiler.begin(stream, "ffn_value");
      if (cmix_mode == CmixMode::NoFcOne) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_one_i8_launch(
              stream, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      } else if (cmix_mode == CmixMode::NoFcRows2) {
        if (rows >= 8) {
          if (w.ffn_value_w->is_int8()) {
            rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
                stream, B, T, C, F, hid, w.ffn_value_w->i8.p,
                reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
          } else {
            rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, T, C, F, hid, hp(w.ffn_value_w), cmix_out);
          }
        } else {
          if (w.ffn_value_w->is_int8()) {
            rwkv7_cmix_sparse_down_relu_rows_i8_launch(
                stream, B, T, C, F, hid, w.ffn_value_w->i8.p,
                reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
          } else {
            rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, hid, hp(w.ffn_value_w), cmix_out);
          }
        }
      } else {
        if (!fuse_ffn_key_relu2) {
          rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        }
        if (w.ffn_value_w->is_int8()) {
          rwkv7_w8a16_linear_launch(
              stream, rows, F, C, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
              w.ffn_value_w->i8_packed ? W8BLayout::PackedNK
                                       : (w.ffn_value_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
              cmix_out, lt_workspace.p, lt_workspace.n);
        } else if (w.ffn_value_w->is_asym()) {
          rwkv7_asym_linear_launch(stream, rows, F, C, hid, w.ffn_value_w->planes.p,
              reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), cmix_out,
              w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
        } else if (path.stable_dense) {
          rwkv7_dense_linear_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), true,
                                    lt_workspace.p, lt_workspace.n, cmix_out);
        } else if (rows >= 48 && rwkv7_v3a_lt_autotune_enabled()) {
          rwkv7_v3a_linear_f16_lt_best_launch(
              stream, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace.p, lt_workspace.n, cmix_out);
        } else {
          rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
        }
      }
      // Dense mode squared `hid` in place above; sparse modes left it raw.
      miss_add(5, hid, cmix_out, cmix_mode != CmixMode::Dense);
      profiler.end(stream, profile_ffn_value);

      if (layer + 1 < dims.layers) {
        const LayerWeights& next = weights.layers[layer + 1];
        if (T == 1 && (C != 4096 || B < 512)) {
          half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
          const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
          rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
              stream, rows, C, x_after_att, cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
              hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
              x_next, xr, xw, xk, xv, xa, xg, kLnEps);
          profiler.end(stream, profile_next_mix);
          xx_next = x_next;
          pre_mix_ready = true;
        } else {
          const int profile_next_ln = profiler.begin(stream, "layer_norm_next");
          rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
          profiler.end(stream, profile_next_ln);
        }
        if (verify && (layer == mtp::FirstTap || layer == mtp::SecondTap))
          check_cuda(cudaMemcpyAsync(verify->features + (layer == mtp::FirstTap ? 1 : 2) * rows * C, x_next,
                                     rows * C * sizeof(half), cudaMemcpyDeviceToDevice, stream), "save MTP tap");
        std::swap(x_cur, x_next);
        std::swap(xx_cur, xx_next);
      } else {
        const int profile_last_ln = profiler.begin(stream, "layer_norm_last");
        if (verify) {
          rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_after_att, cmix_out,
              hp(weights.ln_out_w), hp(weights.ln_out_b), x_next, final_x, kLnEps);
          check_cuda(cudaMemcpyAsync(verify->features, final_x, rows * C * sizeof(half),
                                     cudaMemcpyDeviceToDevice, stream), "save MTP hidden");
        } else {
          rwkv7_v3a_add_last_layer_norm_f16_launch(
              stream, B, T, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
        }
        profiler.end(stream, profile_last_ln);
      }
      check_launch("launch backend layer");
    }

    const int profile_advance = profiler.begin(stream, "advance_elapsed");
    rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
    profiler.end(stream, profile_advance);
    if (embed_in != nullptr && embed_in->d_hidden_out != nullptr) {
      check_cuda(
          cudaMemcpyAsync(
              embed_in->d_hidden_out,
              final_x,
              static_cast<std::size_t>(output_rows) * C * sizeof(half),
              cudaMemcpyDeviceToDevice,
              stream),
          "copy backend hidden out");
    }
    PathConfig head_path;
    head_path.stable_dense = path.stable_dense;
    head_path.rows = output_rows;
    head_path.use_batched_rkv = false;
    head_path.cmix = CmixMode::Dense;
    const int profile_head = profiler.begin(stream, "head");
    linear_orig_layout_launch(
        stream,
        head_path,
        LinearGroup::Head,
        output_rows,
        C,
        V,
        final_x,
        weights.head_w,
        lt_workspace.p,
        lt_workspace.n,
        logits_f16);
    profiler.end(stream, profile_head);
    check_launch("launch backend head");
    const int profile_logits = profiler.begin(stream, "f16_to_f32_logits");
    rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out.values.p,
                               static_cast<std::size_t>(output_rows) * V);
    profiler.end(stream, profile_logits);
    check_launch("launch backend logits f16->f32");
  };

  const bool graph_eligible =
      embed_in == nullptr &&
      (verify || T == 1 || (prefill_graphs_enabled() && T <= 512)) &&
      !profiler.enabled && !weights.cmix_stats.enabled &&
      !packed_adapters && !uniform_adapter &&
      !resources->graph_capture_failed && cuda_graphs_enabled();
  if (graph_eligible) {
    const void* head_data = weights.head_w->is_int8()
        ? static_cast<const void*>(weights.head_w->i8.p)
        : (weights.head_w->is_asym()
               ? static_cast<const void*>(weights.head_w->planes.p)
               : static_cast<const void*>(weights.head_w->f16.p));
    const DecodeGraphKey key{
        weights.generation,
        head_data,
        B,
        T,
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
        use_gpu_emb ? static_cast<const void*>(resources->d_tokens.p) : nullptr,
        nullptr,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr,
        verify ? *verify : VerifyOutputs{}};

    auto git = resources->decode_graphs.find(key);
    if (git != resources->decode_graphs.end() && git->second != nullptr) {
      check_cuda(cudaGraphLaunch(git->second, stream), "launch decode graph");
      if (sync_stream)
        check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
      return;
    }

    const std::thread::id cur_tid = std::this_thread::get_id();
    if (resources->has_last_eager &&
        resources->last_eager_thread == cur_tid &&
        resources->last_eager_key == key) {
      check_cuda(cudaStreamSynchronize(stream), "pre-capture decode sync");
      const cudaError_t cap_err =
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      if (cap_err == cudaSuccess) {
        cudaGraph_t graph = nullptr;
        try {
          enqueue_forward_body(true);
        } catch (...) {
          cudaStreamEndCapture(stream, &graph);
          if (graph) cudaGraphDestroy(graph);
          throw;
        }
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (end_err == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          const cudaError_t inst_err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
          cudaGraphDestroy(graph);
          graph = nullptr;
          if (inst_err == cudaSuccess && exec != nullptr) {
            if (resources->decode_graphs.size() >= 256) {
              for (auto& kv : resources->decode_graphs) {
                if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);
              }
              resources->decode_graphs.clear();
            }
            resources->decode_graphs.emplace(key, exec);
            check_cuda(cudaGraphLaunch(exec, stream), "launch captured decode graph");
            if (sync_stream)
              check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
            return;
          }
        }
        if (graph != nullptr) cudaGraphDestroy(graph);
      }
      // Capture failed (e.g. external profiler mode): clear error and fall back cleanly.
      (void)cudaGetLastError();
      resources->graph_capture_failed = true;
    } else {
      resources->last_eager_key = key;
      resources->last_eager_thread = cur_tid;
      resources->has_last_eager = true;
    }
  }

  enqueue_forward_body(false);
  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
  profiler.report();
}

void run_backend_forward_indexed_decode(
    const CudaWeights& weights,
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
    if (slot_indices[static_cast<std::size_t>(i)] < 0 ||
        slot_indices[static_cast<std::size_t>(i)] >= S) {
      throw std::runtime_error("indexed decode slot out of range");
    }
  }

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->ensure_stream();
  cudaStream_t stream = resources->stream;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  RowAdapters* row_adapters = state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, active_B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);

  const bool graph_eligible =
      !profiler.enabled && !weights.cmix_stats.enabled &&
      !packed_adapters && !uniform_adapter &&
      !resources->graph_capture_failed && cuda_graphs_enabled();
  const int B = graph_eligible ? select_decode_bucket(active_B) : active_B;

  Case run;
  run.B = B;
  run.T = 1;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  const PathConfig path = forward_path(run, weights);
  const int rows = B;
  const int output_rows = B;

  resources->arena.allocate(static_cast<std::size_t>(rows) * C * 21 +
                            static_cast<std::size_t>(output_rows) * C +
                            static_cast<std::size_t>(rows) * F +
                            static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                            static_cast<std::size_t>(output_rows) * V);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  HalfArena& arena = resources->arena;
  DeviceBuffer<unsigned char>& lt_workspace = resources->lt_workspace;

  const std::size_t meta_cap = std::max<std::size_t>(static_cast<std::size_t>(B), 256);
  resources->d_tokens.resize(meta_cap, "alloc indexed decode d_tokens");
  resources->d_slot_indices.resize(meta_cap, "alloc indexed decode d_slot_indices");

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (!use_gpu_emb && weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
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
  check_cuda(
      cudaMemcpyAsync(resources->d_tokens.p, h_tokens,
                      static_cast<std::size_t>(B) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream),
      "upload indexed decode tokens");
  check_cuda(
      cudaMemcpyAsync(resources->d_slot_indices.p, h_slots,
                      static_cast<std::size_t>(B) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream),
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
    resources->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(resources->host_x.p);
    for (int i = 0; i < B; ++i) {
      const std::uint16_t* src =
          weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
      std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
    }
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy indexed decode emb rows");
  }

  auto enqueue_body = [&](bool capturing) {
    auto check_launch = [&](const char* what) {
      if (!capturing) check_cuda(cudaGetLastError(), what);
    };
    if (use_gpu_emb) {
      const int profile_emb = profiler.begin(stream, "emb_gather");
      rwkv7_v4_gather_emb_f16_launch(
          stream, B, C, resources->d_tokens.p,
          reinterpret_cast<const half*>(weights.gpu_emb_ln0_f16.p), x0);
      profiler.end(stream, profile_emb);
      check_launch("launch indexed emb gather");
    }
    const int profile_ln1 = profiler.begin(stream, "layer_norm_ln1");
    rwkv7_v3a_layer_norm_f16_launch(
        stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps);
    profiler.end(stream, profile_ln1);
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
          if (!resources->uniform_present[index]) return;
          table = resources->uniform_table.p + index;
          max_rank = resources->uniform_max_rank;
        } else {
          return;
        }
        const int in = target == rwkv7_miss::FfnValue ? F : C;
        const int out_features = target == rwkv7_miss::FfnKey ? F : C;
        resources->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                         "adapter latent");
        rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                                 input, output, resources->adapter_latent.p, relu2_input);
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
        const int profile_tmix = profiler.begin(stream, "tmix_mix6");
        rwkv7_tmix_mix6_indexed_launch(
            stream, B, C, xx_cur, shift0, resources->d_slot_indices.p,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            xr, xw, xk, xv, xa, xg);
        profiler.end(stream, profile_tmix);
      } else {
        pre_mix_ready = false;
      }

      const int profile_att_receptance = profiler.begin(stream, "att_receptance");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, r);
      miss_add(0, xr, r);
      profiler.end(stream, profile_att_receptance);
      const int profile_att_key = profiler.begin(stream, "att_key");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace.p, lt_workspace.n, k);
      miss_add(1, xk, k);
      profiler.end(stream, profile_att_key);
      const int profile_att_value = profiler.begin(stream, "att_value");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace.p, lt_workspace.n, v_base);
      miss_add(2, xv, v_base);
      profiler.end(stream, profile_att_value);
      half* v_use = v_base;
      bool v_done = false;

      const int lr_limit = path.stable_dense ? rows : lowrank_rows_limit(C);
      const bool use_lr_mma =
          rows > 8 && C >= kLowrankFusedMinC && (C % 64 == 0) &&
          (Rw % 32 == 0) && (Ra % 32 == 0) && (Rg % 32 == 0) &&
          (layer == 0 || (Rv % 32 == 0)) &&
          rwkv7_v3a_lowrank_mma_supported();
      const bool use_lr_lt =
          !path.stable_dense && rows > 8 && rows <= 96 && rwkv7_v3a_lt_autotune_enabled() &&
          (use_lr_mma || (C >= kLowrankFusedMinC && rows > lr_limit));
      const int profile_att_lowrank = profiler.begin(stream, "att_lowrank");
      if (use_lr_lt) {
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rw, xw, hp(w.att_w1_t), lt_workspace.p, lt_workspace.n, w1);
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Ra, xa, hp(w.att_a1_t), lt_workspace.p, lt_workspace.n, a1);
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rg, xg, hp(w.att_g1_t), lt_workspace.p, lt_workspace.n, g1);
        if (layer != 0) {
          rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rv, xv, hp(w.att_v1_t), lt_workspace.p, lt_workspace.n, v1);
        }
      } else if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
        rwkv7_v3a_linear_wagv_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
            hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1, path.stable_dense);
      } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
        rwkv7_v3a_linear_wag_rank_in_f16_launch(
            stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1, path.stable_dense);
      } else {
        linear_rank_in_launch(stream, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
        linear_rank_in_launch(stream, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
        linear_rank_in_launch(stream, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
      }
      profiler.end(stream, profile_att_lowrank);

      const int profile_att_lowrank_out = profiler.begin(stream, "att_lowrank_out");
      if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
        rwkv7_v3a_linear_wagv_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
            hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
            v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, path.stable_dense);
        v_use = v_out;
        v_done = true;
      } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
        rwkv7_v3a_linear_wag_rank_out_f16_launch(
            stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g, path.stable_dense);
      } else {
        linear_rank_out_act_launch(stream, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
        linear_rank_out_launch(stream, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
        linear_rank_out_act_launch(stream, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
      }
      if (layer == 0) {
        check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream), "copy v_first");
      } else if (!v_done) {
        if (!use_lr_lt) {
          linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
        }
        linear_rank_out_launch(stream, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, 1, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
        v_use = v_out;
      }
      profiler.end(stream, profile_att_lowrank_out);

      const int profile_kk_gate = profiler.begin(stream, "tmix_kk_a_gate");
      rwkv7_tmix_kk_a_gate_launch(stream, B, 1, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);
      profiler.end(stream, profile_kk_gate);

      const int profile_wkv = profiler.begin(stream, "wkv");
      if (use_wkv32) {
        rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
        rwkv7_wkv_fp32io16_indexed_launch(
            stream, B, C, H, layer_state32, resources->d_slot_indices.p,
            r, w_raw, k2, v_use, neg_kk, kka, y, weights.strict_batch_parity);
      } else {
        rwkv7_wkv_fp16_one_w0_indexed_launch(
            stream, B, C, H, layer_state16, resources->d_slot_indices.p,
            r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
      }
      profiler.end(stream, profile_wkv);

      const int profile_att_post = profiler.begin(stream, "tmix_lnx_rkvres_xg");
      rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, 1, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
      profiler.end(stream, profile_att_post);

      const int profile_att_output = profiler.begin(stream, "att_output");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace.p, lt_workspace.n, att_out);
      miss_add(3, y2, att_out);
      profiler.end(stream, profile_att_output);

      const int profile_ffn_mix = profiler.begin(stream, "ffn_mix");
      rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
          stream, rows, C, x_cur, att_out, shift1, resources->d_slot_indices.p,
          hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);
      profiler.end(stream, profile_ffn_mix);

      const int profile_ffn_key = profiler.begin(stream, "ffn_key");
      linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, hid);
      miss_add(4, mixed, hid);
      profiler.end(stream, profile_ffn_key);

      const int layer_sparse_max_rows =
          layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
              ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
              : weights.cmix_sparse_max_rows;
      CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
      static const bool allow_sparse_2560 = []() {
        const char* env = std::getenv("RWKV_CMIX_SPARSE_2560");
        return !(env && env[0] == '0' && env[1] == '\0');
      }();
      const int sparse_min_c = allow_sparse_2560 ? 2560 : 4096;
      if (run.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
          w.ffn_value_w->is_int8() && C >= sparse_min_c && rows <= layer_sparse_max_rows) {
        cmix_mode = CmixMode::NoFcRows2;
      }
      const int profile_ffn_value = profiler.begin(stream, "ffn_value");
      if (cmix_mode == CmixMode::NoFcOne) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_one_i8_launch(
              stream, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      } else if (cmix_mode == CmixMode::NoFcRows2) {
        if (rows >= 8) {
          if (w.ffn_value_w->is_int8()) {
            rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
                stream, B, 1, C, F, hid, w.ffn_value_w->i8.p,
                reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
          } else {
            rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, 1, C, F, hid, hp(w.ffn_value_w), cmix_out);
          }
        } else {
          if (w.ffn_value_w->is_int8()) {
            rwkv7_cmix_sparse_down_relu_rows_i8_launch(
                stream, B, 1, C, F, hid, w.ffn_value_w->i8.p,
                reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
          } else {
            rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, 1, C, F, hid, hp(w.ffn_value_w), cmix_out);
          }
        }
      } else {
        rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
        if (w.ffn_value_w->is_int8()) {
          rwkv7_w8a16_linear_launch(
              stream, rows, F, C, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
              w.ffn_value_w->i8_packed ? W8BLayout::PackedNK
                                       : (w.ffn_value_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
              cmix_out, lt_workspace.p, lt_workspace.n);
        } else if (w.ffn_value_w->is_asym()) {
          rwkv7_asym_linear_launch(stream, rows, F, C, hid, w.ffn_value_w->planes.p,
              reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), cmix_out,
              w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
        } else if (path.stable_dense) {
          rwkv7_dense_linear_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), true,
                                    lt_workspace.p, lt_workspace.n, cmix_out);
        } else if (rows >= 48 && rwkv7_v3a_lt_autotune_enabled()) {
          rwkv7_v3a_linear_f16_lt_best_launch(
              stream, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace.p, lt_workspace.n, cmix_out);
        } else {
          rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
        }
      }
      miss_add(5, hid, cmix_out, cmix_mode != CmixMode::Dense);
      profiler.end(stream, profile_ffn_value);

      if (layer + 1 < dims.layers) {
        const LayerWeights& next = weights.layers[layer + 1];
        if (C != 4096 || B < 512) {
          half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
          const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
          rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
              stream, rows, C, x_after_att, cmix_out, next_shift0, resources->d_slot_indices.p,
              hp(next.ln1_w), hp(next.ln1_b),
              hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
              hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
              x_next, xr, xw, xk, xv, xa, xg, kLnEps);
          profiler.end(stream, profile_next_mix);
          xx_next = x_next;
          pre_mix_ready = true;
        } else {
          rwkv7_v3a_add_layer_norm_f16_launch(
              stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
        }
        std::swap(x_cur, x_next);
        std::swap(xx_cur, xx_next);
      } else {
        const int profile_last_ln = profiler.begin(stream, "layer_norm_last");
        rwkv7_v3a_add_last_layer_norm_f16_launch(
            stream, B, 1, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
        profiler.end(stream, profile_last_ln);
      }
      check_launch("launch indexed decode layer");
    }

    const int profile_advance = profiler.begin(stream, "advance_elapsed");
    rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, resources->d_slot_indices.p, 1, B);
    profiler.end(stream, profile_advance);

    PathConfig head_path;
    head_path.stable_dense = path.stable_dense;
    head_path.rows = output_rows;
    head_path.use_batched_rkv = false;
    head_path.cmix = CmixMode::Dense;
    const int profile_head = profiler.begin(stream, "head");
    linear_orig_layout_launch(
        stream, head_path, LinearGroup::Head, output_rows, C, V, final_x,
        weights.head_w, lt_workspace.p, lt_workspace.n, logits_f16);
    profiler.end(stream, profile_head);
    check_launch("launch indexed decode head");

    const int profile_logits = profiler.begin(stream, "f16_to_f32_logits");
    rwkv7_v4_f16_to_f32_indexed_launch(
        stream, output_rows, V, logits_f16, out.values.p, resources->d_slot_indices.p);
    profiler.end(stream, profile_logits);
    check_launch("launch indexed decode logits f16->f32");
  };

  if (graph_eligible) {
    const void* head_data = weights.head_w->is_int8()
        ? static_cast<const void*>(weights.head_w->i8.p)
        : (weights.head_w->is_asym()
               ? static_cast<const void*>(weights.head_w->planes.p)
               : static_cast<const void*>(weights.head_w->f16.p));
    const DecodeGraphKey key{
        weights.generation,
        head_data,
        B,
        1,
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
        resources->d_tokens.p,
        resources->d_slot_indices.p,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr};

    auto git = resources->indexed_decode_graphs.find(key);
    if (git != resources->indexed_decode_graphs.end() && git->second != nullptr) {
      check_cuda(cudaGraphLaunch(git->second, stream), "launch indexed decode graph");
      if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
      return;
    }

    const std::thread::id cur_tid = std::this_thread::get_id();
    if (resources->has_last_indexed_eager &&
        resources->last_indexed_eager_thread == cur_tid &&
        resources->last_indexed_eager_key == key) {
      check_cuda(cudaStreamSynchronize(stream), "pre-capture indexed decode sync");
      const cudaError_t cap_err =
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      if (cap_err == cudaSuccess) {
        cudaGraph_t graph = nullptr;
        try {
          enqueue_body(true);
        } catch (...) {
          cudaStreamEndCapture(stream, &graph);
          if (graph) cudaGraphDestroy(graph);
          throw;
        }
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (end_err == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
          const cudaError_t inst_err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
          cudaGraphDestroy(graph);
          graph = nullptr;
          if (inst_err == cudaSuccess && exec != nullptr) {
            if (resources->indexed_decode_graphs.size() >= 64) {
              for (auto& kv : resources->indexed_decode_graphs) {
                if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);
              }
              resources->indexed_decode_graphs.clear();
            }
            resources->indexed_decode_graphs.emplace(key, exec);
            check_cuda(cudaGraphLaunch(exec, stream), "launch captured indexed decode graph");
            if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
            return;
          }
        }
        if (graph != nullptr) cudaGraphDestroy(graph);
      }
      (void)cudaGetLastError();
      resources->graph_capture_failed = true;
    } else {
      resources->last_indexed_eager_key = key;
      resources->last_indexed_eager_thread = cur_tid;
      resources->has_last_indexed_eager = true;
    }
  }

  enqueue_body(false);
  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
  profiler.report();
}

void run_backend_forward_varlen(
    const CudaWeights& weights,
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
  int max_prefill_len = 0;
  for (int s = 0; s < num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    const int len = end - start;
    if (len <= 0) throw std::runtime_error("varlen sequence length must be positive");
    const int slot = batch.slot_indices[static_cast<std::size_t>(s)];
    if (slot < 0 || slot >= S) throw std::runtime_error("varlen slot out of range");
    if (s < batch.num_decode_seqs) {
      if (len != 1 || start != s) throw std::runtime_error("varlen decode prefix must have length 1");
    } else if (len > max_prefill_len) {
      max_prefill_len = len;
    }
  }

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->ensure_stream();
  cudaStream_t stream = resources->stream;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  const rwkv7_miss::GpuLease* uniform_adapter =
      state.row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);

  const int align = 16;
  const int rows = (total_tokens <= 8) ? total_tokens : ((total_tokens + align - 1) & ~(align - 1));
  const int output_rows = std::max(1, num_outputs);

  Case run;
  run.B = 1;
  run.T = rows;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  const PathConfig path = forward_path(run, weights);

  resources->varlen_arena.allocate(static_cast<std::size_t>(rows) * C * 21 +
                                   static_cast<std::size_t>(output_rows) * C +
                                   static_cast<std::size_t>(rows) * F +
                                   static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                                   static_cast<std::size_t>(output_rows) * V);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  HalfArena& arena = resources->varlen_arena;
  DeviceBuffer<unsigned char>& lt_workspace = resources->lt_workspace;

  // Stage all integer metadata into one pinned host buffer and upload asynchronously.
  // Pad [total_tokens, rows) with dummy token 0 and prev_slot = -1 so all GEMMs run on
  // 16/64-aligned M without touching any real sequence's shift or WKV state.
  const std::size_t n_tok = static_cast<std::size_t>(rows);
  const std::size_t n_cu = static_cast<std::size_t>(num_seqs + 1);
  const std::size_t n_seq = static_cast<std::size_t>(num_seqs);
  const std::size_t n_out = static_cast<std::size_t>(std::max(1, num_outputs));
  resources->v_tokens.resize(std::max<std::size_t>(n_tok, 256), "alloc varlen v_tokens");
  resources->d_cu_seqlens.resize(std::max<std::size_t>(n_cu, 256), "alloc varlen d_cu_seqlens");
  resources->v_slot_indices.resize(std::max<std::size_t>(n_seq, 256), "alloc varlen v_slot_indices");
  resources->d_token_prev_slot.resize(std::max<std::size_t>(n_tok, 256), "alloc varlen d_token_prev_slot");
  resources->d_seq_last_tok.resize(std::max<std::size_t>(n_seq, 256), "alloc varlen d_seq_last_tok");
  resources->d_output_tok_indices.resize(std::max<std::size_t>(n_out, 256), "alloc varlen d_output_tok_indices");
  resources->d_output_slots.resize(std::max<std::size_t>(n_out, 256), "alloc varlen d_output_slots");

  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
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

  check_cuda(cudaMemcpyAsync(resources->v_tokens.p, h_tokens, n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen tokens");
  check_cuda(cudaMemcpyAsync(resources->d_cu_seqlens.p, h_cu, n_cu * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen cu_seqlens");
  check_cuda(cudaMemcpyAsync(resources->v_slot_indices.p, h_slots, n_seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen slots");
  check_cuda(cudaMemcpyAsync(resources->d_token_prev_slot.p, h_prev_slot, n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen prev_slot");
  check_cuda(cudaMemcpyAsync(resources->d_seq_last_tok.p, h_last_tok, n_seq * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen last_tok");
  if (num_outputs > 0) {
    check_cuda(cudaMemcpyAsync(resources->d_output_tok_indices.p, h_out_tok, static_cast<std::size_t>(num_outputs) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen out_tok");
    check_cuda(cudaMemcpyAsync(resources->d_output_slots.p, h_out_slots, static_cast<std::size_t>(num_outputs) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "upload varlen out_slots");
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
  } else if (num_outputs > 0) {
    out.rows = num_outputs;
    out.values.resize(static_cast<std::size_t>(num_outputs) * V, "alloc varlen dense logits");
  }

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (use_gpu_emb) {
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, resources->v_tokens.p,
        reinterpret_cast<const half*>(weights.gpu_emb_ln0_f16.p), x0);
  } else {
    if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
      throw std::runtime_error("cpu emb+ln0 table is not ready");
    }
    const std::size_t host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    resources->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(resources->host_x.p);
    for (int i = 0; i < rows; ++i) {
      const std::uint16_t* src =
          weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
      std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
    }
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy varlen emb rows");
  }

  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps);
  half* x_cur = x0;
  half* xx_cur = xx0;
  half* x_next = x1;
  half* xx_next = xx1;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
      if (!uniform_adapter) return;
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      if (!resources->uniform_present[index]) return;
      const rwkv7_miss::Linear* table = resources->uniform_table.p + index;
      const int max_rank = resources->uniform_max_rank;
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      resources->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank),
                                       "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, nullptr, table,
                               input, output, resources->adapter_latent.p, relu2_input);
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

    const int profile_tmix = profiler.begin(stream, "varlen_tmix_mix6");
    rwkv7_tmix_mix6_varlen_launch(
        stream, rows, num_seqs, C, xx_cur, shift0,
        resources->d_token_prev_slot.p, resources->d_seq_last_tok.p, resources->v_slot_indices.p,
        hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
        hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
        xr, xw, xk, xv, xa, xg);
    profiler.end(stream, profile_tmix);

    const int profile_rkv = profiler.begin(stream, "varlen_att_rkv");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, r);
    miss_add(0, xr, r);
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace.p, lt_workspace.n, k);
    miss_add(1, xk, k);
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace.p, lt_workspace.n, v_base);
    miss_add(2, xv, v_base);
    profiler.end(stream, profile_rkv);
    half* v_use = v_base;
    bool v_done = false;

    const int lr_limit = path.stable_dense ? rows : lowrank_rows_limit(C);
    const bool use_lr_mma =
        rows > 8 && C >= kLowrankFusedMinC && (C % 64 == 0) &&
        (Rw % 32 == 0) && (Ra % 32 == 0) && (Rg % 32 == 0) &&
        (layer == 0 || (Rv % 32 == 0)) &&
        rwkv7_v3a_lowrank_mma_supported();
    const bool use_lr_lt =
        !path.stable_dense && rows > 8 && rows <= 96 && rwkv7_v3a_lt_autotune_enabled() &&
        (use_lr_mma || (C >= kLowrankFusedMinC && rows > lr_limit));
    if (use_lr_lt) {
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rw, xw, hp(w.att_w1_t), lt_workspace.p, lt_workspace.n, w1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Ra, xa, hp(w.att_a1_t), lt_workspace.p, lt_workspace.n, a1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rg, xg, hp(w.att_g1_t), lt_workspace.p, lt_workspace.n, g1);
      if (layer != 0) {
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rv, xv, hp(w.att_v1_t), lt_workspace.p, lt_workspace.n, v1);
      }
    } else if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1, path.stable_dense);
    } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg, hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1, path.stable_dense);
    } else {
      linear_rank_in_launch(stream, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if ((use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, path.stable_dense);
      v_use = v_out;
      v_done = true;
    } else if (use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit)) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1, hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g, path.stable_dense);
    } else {
      linear_rank_out_act_launch(stream, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream), "copy v_first");
    } else if (!v_done) {
      if (!use_lr_lt) {
        linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
      }
      linear_rank_out_launch(stream, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
      rwkv7_tmix_vres_gate_launch(stream, 1, rows, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      v_use = v_out;
    }

    rwkv7_tmix_kk_a_gate_launch(stream, 1, rows, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);

    const int profile_wkv = profiler.begin(stream, "varlen_wkv");
    if (use_wkv32) {
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp32io16_varlen_launch(
          stream, num_seqs, batch.num_decode_seqs, C, H, layer_state32,
          resources->d_cu_seqlens.p, resources->v_slot_indices.p,
          r, w_raw, k2, v_use, neg_kk, kka, y);
    } else {
      rwkv7_wkv_fp16_varlen_w0_launch(
          stream, num_seqs, batch.num_decode_seqs, max_prefill_len, C, H, layer_state16,
          resources->d_cu_seqlens.p, resources->v_slot_indices.p,
          r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p, path.stable_dense);
    }
    profiler.end(stream, profile_wkv);

    const int profile_att_out = profiler.begin(stream, "varlen_att_post_out");
    rwkv7_tmix_lnx_rkvres_xg_launch(stream, 1, rows, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace.p, lt_workspace.n, att_out);
    miss_add(3, y2, att_out);
    profiler.end(stream, profile_att_out);

    const int profile_cmix_pre = profiler.begin(stream, "varlen_cmix_ln_mix");
    rwkv7_v3a_add_layer_norm_f16_launch(
        stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps);
    rwkv7_cmix_mix_varlen_launch(
        stream, rows, num_seqs, C, ln2_out, shift1,
        resources->d_token_prev_slot.p, resources->d_seq_last_tok.p, resources->v_slot_indices.p,
        hp(w.ffn_x_k), mixed);
    profiler.end(stream, profile_cmix_pre);

    const int profile_ffn_key = profiler.begin(stream, "varlen_ffn_key");
    linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, hid);
    miss_add(4, mixed, hid);
    profiler.end(stream, profile_ffn_key);

    const int layer_sparse_max_rows =
        layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
            ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
            : weights.cmix_sparse_max_rows;
    CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
    static const bool allow_sparse_2560 = []() {
      const char* env = std::getenv("RWKV_CMIX_SPARSE_2560");
      return !(env && env[0] == '0' && env[1] == '\0');
    }();
    const int sparse_min_c = allow_sparse_2560 ? 2560 : 4096;
    if (run.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
        w.ffn_value_w->is_int8() && C >= sparse_min_c && rows <= layer_sparse_max_rows) {
      cmix_mode = CmixMode::NoFcRows2;
    }
    if (cmix_mode == CmixMode::NoFcOne) {
      if (w.ffn_value_w->is_int8()) {
        rwkv7_cmix_sparse_down_relu_one_i8_launch(
            stream, C, F, hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
      } else {
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out);
      }
    } else if (cmix_mode == CmixMode::NoFcRows2) {
      if (rows >= 8) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
              stream, 1, rows, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, 1, rows, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      } else {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_i8_launch(
              stream, 1, rows, C, F, hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_launch(stream, 1, rows, C, F, hid, hp(w.ffn_value_w), cmix_out);
        }
      }
    } else {
      rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
      if (w.ffn_value_w->is_int8()) {
        rwkv7_w8a16_linear_launch(
            stream, rows, F, C, hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
            w.ffn_value_w->i8_packed ? W8BLayout::PackedNK
                                     : (w.ffn_value_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
            cmix_out, lt_workspace.p, lt_workspace.n);
      } else if (w.ffn_value_w->is_asym()) {
        rwkv7_asym_linear_launch(stream, rows, F, C, hid, w.ffn_value_w->planes.p,
            reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), cmix_out,
            w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
      } else if (path.stable_dense) {
        rwkv7_dense_linear_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), true,
                                  lt_workspace.p, lt_workspace.n, cmix_out);
      } else if (rows >= 48 && rwkv7_v3a_lt_autotune_enabled()) {
        rwkv7_v3a_linear_f16_lt_best_launch(
            stream, rows, F, C, hid, hp(w.ffn_value_w), lt_workspace.p, lt_workspace.n, cmix_out);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
      }
    }
    miss_add(5, hid, cmix_out, cmix_mode != CmixMode::Dense);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else if (num_outputs > 0) {
      rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
          stream, num_outputs, C, x_after_att, cmix_out, resources->d_output_tok_indices.p,
          hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
    }
    check_cuda(cudaGetLastError(), "launch varlen layer");
  }

  rwkv7_v3a_advance_i32_varlen_launch(
      stream, state.elapsed.p, resources->v_slot_indices.p, resources->d_cu_seqlens.p, num_seqs);

  if (num_outputs > 0) {
    PathConfig head_path;
    head_path.stable_dense = path.stable_dense;
    head_path.rows = num_outputs;
    head_path.use_batched_rkv = false;
    head_path.cmix = CmixMode::Dense;
    linear_orig_layout_launch(
        stream, head_path, LinearGroup::Head, num_outputs, C, V, final_x,
        weights.head_w, lt_workspace.p, lt_workspace.n, logits_f16);
    check_cuda(cudaGetLastError(), "launch varlen head");
    rwkv7_v4_f16_to_f32_indexed_launch(
        stream, num_outputs, V, logits_f16, out.values.p, resources->d_output_slots.p);
    check_cuda(cudaGetLastError(), "launch varlen logits f16->f32");
  }

  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync varlen stream");
  profiler.report();
}

void sync_backend_workspace(const DeviceLogits& out) {
  if (!out.backend_workspace) return;
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  if (resources && resources->stream != nullptr) {
    check_cuda(cudaStreamSynchronize(resources->stream), "sync backend stream");
  }
}

cudaStream_t backend_workspace_stream(const DeviceLogits& out) {
  if (!out.backend_workspace) return nullptr;
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  return resources ? resources->stream : nullptr;
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto resources = std::static_pointer_cast<ForwardResources>(workspace);
  return {resources->arena.storage.n * sizeof(half), resources->lt_workspace.n};
}

}  // namespace rwkv7_server::modeling
