#include "adapter_table.hpp"
#include "pinned_host_buffer.hpp"
#include "rwkv_asym_a16.cuh"
#include "forward.hpp"
#include "mtp_config.hpp"
#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include <array>
#include <thread>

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
           verify.deltas == o.verify.deltas && cmix_sparse == o.cmix_sparse;
  }
};

struct DecodeGraphKeyHash {
  std::size_t operator()(const DecodeGraphKey& k) const {
    std::size_t h = std::hash<std::uint64_t>{}(k.generation);
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(reinterpret_cast<std::size_t>(k.head_data_ptr));
    mix(static_cast<std::size_t>(k.B));
    mix(static_cast<std::size_t>(k.T));
    mix(static_cast<std::size_t>(k.S));
    mix(static_cast<std::size_t>(k.use_wkv32));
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
      mix(reinterpret_cast<std::size_t>(k.verify.deltas));
    }
    return h;
  }
};

int select_decode_bucket(int active_B) {
  static constexpr int kBuckets[] = {
      1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
  for (int b : kBuckets) {
    if (b >= active_B) return b;
  }
  return ((active_B + 63) / 64) * 64;
}

bool env_flag_enabled(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return true;
  return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

bool cuda_graphs_enabled() {
  return env_flag_enabled("RWKV_CUDA_GRAPH");
}

bool prefill_graphs_enabled() {
  return env_flag_enabled("RWKV_PREFILL_GRAPH");
}

bool allow_3way_rkv() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_W8A16_3WAY_M1");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    const char* env2 = std::getenv("RWKV_W8A16_3WAY");
    if (env2 && env2[0] == '0' && env2[1] == '\0') return false;
    return true;
  }();
  return enabled;
}

bool allow_fp16_3way_rkv() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_FP16_3WAY");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_wkv_fused_one() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_WKV_FUSED_ONE");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_wkv_fused_seq() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_WKV_FUSED_SEQ");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_fuse_relu2() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_W8A16_FUSE_RELU2");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

const void* head_weight_data_ptr(const GpuTensor* head_w) {
  if (head_w->is_int8()) return static_cast<const void*>(head_w->i8.p);
  if (head_w->is_asym()) return static_cast<const void*>(head_w->planes.p);
  return static_cast<const void*>(head_w->f16.p);
}

W8BLayout tensor_w8_layout(const GpuTensor* tensor) {
  if (tensor->i8_packed) return W8BLayout::PackedNK;
  return tensor->i8_transposed ? W8BLayout::KN : W8BLayout::NK;
}

struct GraphCache {
  std::unordered_map<DecodeGraphKey, cudaGraphExec_t, DecodeGraphKeyHash> graphs;
  DecodeGraphKey last_eager_key{};
  // Verification alternates between a few lengths, so its keys are recorded the
  // second time they appear, not only when they appear twice in a row.
  std::unordered_map<DecodeGraphKey, int, DecodeGraphKeyHash> seen;
  std::thread::id last_eager_thread{};
  bool has_last_eager = false;
  bool capture_failed = false;

  ~GraphCache() {
    clear();
  }

  void clear() {
    for (auto& kv : graphs) {
      if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);
    }
    graphs.clear();
  }
};

template <class EnqueueFn>
bool try_run_cached_graph(
    GraphCache& cache,
    const DecodeGraphKey& key,
    std::size_t max_entries,
    cudaStream_t stream,
    bool sync_stream,
    EnqueueFn&& enqueue_body) {
  auto git = cache.graphs.find(key);
  if (git != cache.graphs.end() && git->second != nullptr) {
    check_cuda(cudaGraphLaunch(git->second, stream), "launch cached forward graph");
    if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
    return true;
  }

  const std::thread::id cur_tid = std::this_thread::get_id();
  if (cache.seen.size() > 1024) cache.seen.clear();
  if ((key.verify.features != nullptr && cache.seen[key]++ > 0) ||
      (cache.has_last_eager &&
       cache.last_eager_thread == cur_tid &&
       cache.last_eager_key == key)) {
    check_cuda(cudaStreamSynchronize(stream), "pre-capture forward sync");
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
          if (cache.graphs.size() >= max_entries) {
            cache.clear();
          }
          cache.graphs.emplace(key, exec);
          check_cuda(cudaGraphLaunch(exec, stream), "launch captured forward graph");
          if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
          return true;
        }
      }
      if (graph != nullptr) cudaGraphDestroy(graph);
    }
    // Capture failed (e.g. external profiler mode): clear error and fall back cleanly.
    (void)cudaGetLastError();
    cache.capture_failed = true;
  } else {
    cache.last_eager_key = key;
    cache.last_eager_thread = cur_tid;
    cache.has_last_eager = true;
  }
  return false;
}

struct ForwardResources {
  // Dedicated arenas + metadata buffers isolate T=1 decode (dense & indexed),
  // T>1 prefill/verify, and hybrid varlen so prefill/varlen high-water growth
  // never relocates decode pointers or invalidates captured decode CUDA Graphs.
  HalfArena decode_arena;
  HalfArena prefill_arena;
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
  DeviceBuffer<int32_t> d_decode_meta;    // [tokens(B), slots(B)] contiguous
  DeviceBuffer<int32_t> d_prefill_tokens; // [tokens(rows)] for T>1 prefill
  DeviceBuffer<int32_t> d_varlen_meta;    // single contiguous varlen int32 staging buffer
  PinnedHostBuffer host_meta[2];
  int meta_slot = 0;
  cudaStream_t stream = nullptr;
  GraphCache decode_graphs;
  GraphCache prefill_graphs;
  GraphCache indexed_decode_graphs;

  ~ForwardResources() {
    decode_graphs.clear();
    prefill_graphs.clear();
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

struct ArenaBuffers {
  half* x0;
  half* x1;
  half* xx0;
  half* xx1;
  half* xr;
  half* xw;
  half* xk;
  half* xv;
  half* xa;
  half* xg;
  half* r;
  half* k;
  half* v_base;
  half* v_first;
  half* v_out;
  half* w1;
  half* a1;
  half* g1;
  half* v1;
  half* w12;
  half* a12;
  half* g;
  half* w_raw;
  half* k2;
  half* neg_kk;
  half* kka;
  half* y;
  half* y2;
  half* att_out;
  half* x_after_att;
  half* ln2_out;
  half* mixed;
  half* hid;
  half* cmix_out;
  half* final_x;
  half* logits_f16;
};

ArenaBuffers allocate_arena_buffers(
    HalfArena& arena, int rows, int output_rows, const ModelDims& dims) {
  const int C = dims.channels;
  const int V = dims.vocab;
  const int F = dims.ffn;
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  arena.allocate(row_elems * 21 +
                 static_cast<std::size_t>(output_rows) * C +
                 static_cast<std::size_t>(rows) * F +
                 static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                 static_cast<std::size_t>(output_rows) * V);
  ArenaBuffers b{};
  b.x0 = arena.take(row_elems, "x0");
  b.x1 = arena.take(row_elems, "x1");
  b.xx0 = arena.take(row_elems, "xx0");
  b.xx1 = arena.take(row_elems, "xx1");
  b.xr = arena.take(row_elems, "xr");
  b.xw = arena.take(row_elems, "xw");
  b.xk = arena.take(row_elems, "xk");
  b.xv = arena.take(row_elems, "xv");
  b.xa = arena.take(row_elems, "xa");
  b.xg = arena.take(row_elems, "xg");
  b.r = arena.take(row_elems, "r");
  b.k = arena.take(row_elems, "k");
  b.v_base = arena.take(row_elems, "v_base");
  b.v_first = arena.take(row_elems, "v_first");
  b.v_out = arena.take(row_elems, "v_out");
  b.w1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "w1");
  b.a1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "a1");
  b.g1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "g1");
  b.v1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "v1");
  b.w12 = arena.take(row_elems, "w12");
  b.a12 = arena.take(row_elems, "a12");
  b.g = arena.take(row_elems, "g");
  b.w_raw = arena.take(row_elems, "w_raw");
  b.k2 = b.xr;
  b.neg_kk = b.xw;
  b.kka = b.xk;
  b.y = b.xv;
  b.y2 = b.xa;
  b.att_out = b.xg;
  b.x_after_att = b.w12;
  b.ln2_out = b.r;
  b.mixed = b.k;
  b.hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  b.cmix_out = b.v_base;
  b.final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  b.logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");
  return b;
}

void ensure_adapter_lease(GenerationState& state, const ModelDims& dims) {
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
}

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

std::shared_ptr<ForwardResources> ensure_workspace(DeviceLogits& out) {
  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  return resources;
}

enum class ForwardMode {
  Dense,
  IndexedDecode,
  Varlen,
};

struct ForwardBodyContext {
  ForwardMode mode = ForwardMode::Dense;
  const CudaWeights* weights = nullptr;
  const PathConfig* path = nullptr;
  ForwardResources* resources = nullptr;
  GenerationState* state = nullptr;
  DeviceLogits* out = nullptr;
  BackendProfile* profiler = nullptr;
  const ArenaBuffers* buf = nullptr;
  cudaStream_t stream = nullptr;
  int B = 0;
  int T = 0;
  int rows = 0;
  int output_rows = 0;
  int S = 0;
  bool use_wkv32 = false;
  const std::string* cmix_sparse = nullptr;
  bool use_gpu_emb = false;
  const int32_t* d_tokens = nullptr;
  const int32_t* d_slots = nullptr;
  const RowAdapters* row_adapters = nullptr;
  bool packed_adapters = false;
  const rwkv7_miss::GpuLease* uniform_adapter = nullptr;
  const ForwardEmbedInput* embed_in = nullptr;
  const VerifyOutputs* verify = nullptr;
  // Varlen metadata (only read when mode == ForwardMode::Varlen)
  int total_tokens = 0;
  int num_seqs = 0;
  int num_decode_seqs = 0;
  int max_prefill_len = 0;
  int num_outputs = 0;
  const int32_t* d_cu_seqlens = nullptr;
  const int32_t* d_token_prev_slot = nullptr;
  const int32_t* d_seq_last_tok = nullptr;
  const int32_t* d_output_tok_indices = nullptr;
  const int32_t* d_output_slots = nullptr;
};

void enqueue_forward_body_shared(const ForwardBodyContext& ctx, bool capturing) {
  const CudaWeights& weights = *ctx.weights;
  const auto& dims = weights.dims;
  const PathConfig& path = *ctx.path;
  ForwardResources& resources = *ctx.resources;
  GenerationState& state = *ctx.state;
  DeviceLogits& out = *ctx.out;
  BackendProfile& profiler = *ctx.profiler;
  const ArenaBuffers& buf = *ctx.buf;
  cudaStream_t stream = ctx.stream;
  DeviceBuffer<unsigned char>& lt_workspace = resources.lt_workspace;

  const int B = ctx.B;
  const int T = ctx.T;
  const int rows = ctx.rows;
  const int output_rows = ctx.output_rows;
  const int S = ctx.S;
  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;

  auto check_launch = [&](const char* what) {
    if (!capturing) check_cuda(cudaGetLastError(), what);
  };

  if (ctx.use_gpu_emb) {
    const int profile_emb = profiler.begin(stream, "emb_gather");
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, ctx.d_tokens,
        reinterpret_cast<const half*>(weights.gpu_emb_ln0_f16.p), buf.x0);
    profiler.end(stream, profile_emb);
    check_launch("launch backend emb gather");
  }

  const int profile_ln1 = profiler.begin(stream, "layer_norm_ln1");
  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, buf.x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), buf.xx0, kLnEps);
  profiler.end(stream, profile_ln1);

  half* x_cur = buf.x0;
  half* xx_cur = buf.xx0;
  half* x_next = buf.x1;
  half* xx_next = buf.xx1;
  bool pre_mix_ready = false;

  // Preserve the pre-refactor reduction order for indexed and varlen batches.
  // The fused single-token WKV path remains available by explicit opt-in.
  const bool dense = ctx.mode == ForwardMode::Dense;
  const bool use_3way_allowed = dense && allow_3way_rkv();
  const bool use_wkv_fused_one = allow_wkv_fused_one() &&
      (dense || std::getenv("RWKV_WKV_FUSED_ONE") != nullptr);
  const bool use_wkv_fused_seq = allow_wkv_fused_seq();
  const bool use_fuse_relu2 = dense && allow_fuse_relu2();
  const int lr_limit = lowrank_rows_limit(C);

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    // relu2_input: `input` is the FFN pre-activation (sparse value kernels
    // square it internally), so the adapter must apply relu(x)^2 itself.
    const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      const int* row_slot = nullptr;
      const rwkv7_miss::Linear* table = nullptr;
      int max_rank = 0;
      if (ctx.packed_adapters) {
        if (!ctx.row_adapters->present[index]) return;
        row_slot = ctx.row_adapters->row_slot.p;
        table = ctx.row_adapters->table.p + index * ctx.row_adapters->slots;
        max_rank = ctx.row_adapters->max_rank;
      } else if (ctx.uniform_adapter) {
        if (!resources.uniform_present[index]) return;
        table = resources.uniform_table.p + index;  // one slot, all rows
        max_rank = resources.uniform_max_rank;
      } else {
        return;
      }
      const int in_features = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      resources.adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in_features, max_rank),
                                      "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in_features, out_features, max_rank, row_slot, table,
                               input, output, resources.adapter_latent.p, relu2_input);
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
    half* layer_state16 = ctx.use_wkv32
        ? nullptr
        : (state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N);
    float* layer_state32 = ctx.use_wkv32
        ? (state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N)
        : nullptr;

    if (ctx.verify && T > 1) {
      check_cuda(cudaMemcpyAsync(
                     ctx.verify->shifts + static_cast<std::size_t>(layer) * 2 * rows * C,
                     xx_cur, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                 "save MTP shift0");
    }

    if (!pre_mix_ready) {
      const int profile_tmix = profiler.begin(stream, "tmix_mix6");
      if (ctx.mode == ForwardMode::Dense) {
        rwkv7_tmix_mix6_launch(
            stream, B, T, C, xx_cur, shift0,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      } else if (ctx.mode == ForwardMode::IndexedDecode) {
        rwkv7_tmix_mix6_indexed_launch(
            stream, B, C, xx_cur, shift0, ctx.d_slots,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      } else {
        rwkv7_tmix_mix6_varlen_launch(
            stream, rows, ctx.num_seqs, C, xx_cur, shift0,
            ctx.d_token_prev_slot, ctx.d_seq_last_tok, ctx.d_slots,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      }
      profiler.end(stream, profile_tmix);
    } else {
      pre_mix_ready = false;
    }

    const bool use_3way_rkv =
        use_3way_allowed && !ctx.packed_adapters && !ctx.uniform_adapter &&
        w.att_receptance_w->is_int8() && w.att_receptance_w->i8_packed &&
        w.att_key_w->is_int8() && w.att_key_w->i8_packed &&
        w.att_value_w->is_int8() && w.att_value_w->i8_packed;
    const bool use_fp16_3way_rkv =
        allow_fp16_3way_rkv() && !ctx.packed_adapters && !ctx.uniform_adapter &&
        rows <= 128 && C >= 1024 &&
        !w.att_receptance_w->is_quantized() &&
        !w.att_key_w->is_quantized() &&
        !w.att_value_w->is_quantized();
    if (use_3way_rkv) {
      const int profile_att_rkv = profiler.begin(stream, "att_rkv_3way");
      rwkv7_w8a16_linear_3way_launch(
          stream, rows, C, C,
          buf.xr, buf.xk, buf.xv,
          w.att_receptance_w->i8.p, w.att_key_w->i8.p, w.att_value_w->i8.p,
          reinterpret_cast<const half*>(w.att_receptance_w->scale.p),
          reinterpret_cast<const half*>(w.att_key_w->scale.p),
          reinterpret_cast<const half*>(w.att_value_w->scale.p),
          buf.r, buf.k, buf.v_base, lt_workspace.p, lt_workspace.n);
      profiler.end(stream, profile_att_rkv);
    } else if (use_fp16_3way_rkv) {
      const int profile_att_rkv = profiler.begin(stream, "att_rkv_3way");
      rwkv7_v3a_linear_orig_3way_f16_launch(
          stream, rows, C, C,
          buf.xr, buf.xk, buf.xv,
          hp(w.att_receptance_w), hp(w.att_key_w), hp(w.att_value_w),
          buf.r, buf.k, buf.v_base, lt_workspace.p, lt_workspace.n);
      profiler.end(stream, profile_att_rkv);
    } else {
      const int profile_att_receptance = profiler.begin(stream, "att_receptance");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, buf.r);
      miss_add(0, buf.xr, buf.r);
      profiler.end(stream, profile_att_receptance);
      const int profile_att_key = profiler.begin(stream, "att_key");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xk, w.att_key_w, lt_workspace.p, lt_workspace.n, buf.k);
      miss_add(1, buf.xk, buf.k);
      profiler.end(stream, profile_att_key);
      const int profile_att_value = profiler.begin(stream, "att_value");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xv, w.att_value_w, lt_workspace.p, lt_workspace.n, buf.v_base);
      miss_add(2, buf.xv, buf.v_base);
      profiler.end(stream, profile_att_value);
    }
    half* v_use = buf.v_base;
    bool v_done = false;

    const bool use_lr_mma =
        rows >= 3 && C >= kLowrankFusedMinC && (C % 64 == 0) &&
        (Rw % 32 == 0) && (Ra % 32 == 0) && (Rg % 32 == 0) &&
        (layer == 0 || (Rv % 32 == 0)) &&
        rwkv7_v3a_lowrank_mma_supported();
    const bool use_lr_fused = use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit);
    const bool use_lr_preact = use_lr_fused;
    const bool use_lr_lt =
        !use_lr_preact && rows > 8 && rows <= 96 && rwkv7_v3a_lt_autotune_enabled() &&
        (C >= kLowrankFusedMinC && rows > lr_limit);

    const int profile_att_lowrank = profiler.begin(stream, "att_lowrank");
    if (use_lr_lt) {
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rw, buf.xw, hp(w.att_w1_t), lt_workspace.p, lt_workspace.n, buf.w1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Ra, buf.xa, hp(w.att_a1_t), lt_workspace.p, lt_workspace.n, buf.a1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rg, buf.xg, hp(w.att_g1_t), lt_workspace.p, lt_workspace.n, buf.g1);
      if (layer != 0) {
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rv, buf.xv, hp(w.att_v1_t), lt_workspace.p, lt_workspace.n, buf.v1);
      }
    } else if (use_lr_preact && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_preact_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.xw, buf.xa, buf.xg, buf.xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          buf.w1, buf.a1, buf.g1, buf.v1, lt_workspace.p, lt_workspace.n);
    } else if (use_lr_preact) {
      rwkv7_v3a_linear_wag_rank_in_preact_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.xw, buf.xa, buf.xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          buf.w1, buf.a1, buf.g1, lt_workspace.p, lt_workspace.n);
    } else if (use_lr_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.xw, buf.xa, buf.xg, buf.xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          buf.w1, buf.a1, buf.g1, buf.v1);
    } else if (use_lr_fused) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.xw, buf.xa, buf.xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          buf.w1, buf.a1, buf.g1);
    } else {
      linear_rank_in_launch(stream, rows, C, Rw, buf.xw, hp(w.att_w1), hp(w.att_w1_t), buf.w1);
      linear_rank_in_launch(stream, rows, C, Ra, buf.xa, hp(w.att_a1), hp(w.att_a1_t), buf.a1);
      linear_rank_in_launch(stream, rows, C, Rg, buf.xg, hp(w.att_g1), hp(w.att_g1_t), buf.g1);
    }
    profiler.end(stream, profile_att_lowrank);

    const int profile_att_lowrank_out = profiler.begin(stream, "att_lowrank_out");
    if (use_lr_preact && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_out_preact_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.w1, buf.a1, buf.g1, buf.v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          buf.v_base, buf.v_first, hp(w.att_v0), buf.w12, buf.a12, buf.g, buf.v_out);
      v_use = buf.v_out;
      v_done = true;
    } else if (use_lr_preact) {
      rwkv7_v3a_linear_wag_rank_out_preact_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.w1, buf.a1, buf.g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), buf.w12, buf.a12, buf.g);
    } else if (use_lr_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.w1, buf.a1, buf.g1, buf.v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          buf.v_base, buf.v_first, hp(w.att_v0), buf.w12, buf.a12, buf.g, buf.v_out);
      v_use = buf.v_out;
      v_done = true;
    } else if (use_lr_fused) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.w1, buf.a1, buf.g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), buf.w12, buf.a12, buf.g);
    } else {
      linear_rank_out_act_launch(stream, rows, Rw, C, buf.w1, hp(w.att_w2), hp(w.att_w2_t), 1, buf.w_raw, buf.w12);
      linear_rank_out_launch(stream, rows, Ra, C, buf.a1, hp(w.att_a2), hp(w.att_a2_t), buf.a12);
      linear_rank_out_act_launch(stream, rows, Rg, C, buf.g1, hp(w.att_g2), hp(w.att_g2_t), 2, buf.w_raw, buf.g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(buf.v_first, buf.v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                 "copy v_first");
    } else if (!v_done) {
      if (!use_lr_lt) {
        linear_rank_in_launch(stream, rows, C, Rv, buf.xv, hp(w.att_v1), hp(w.att_v1_t), buf.v1);
      }
      linear_rank_out_launch(stream, rows, Rv, C, buf.v1, hp(w.att_v2), hp(w.att_v2_t), buf.w_raw);
      rwkv7_tmix_vres_gate_launch(stream, B, T, C, buf.v_base, buf.v_first, hp(w.att_v0), buf.w_raw, buf.v_out);
      v_use = buf.v_out;
    }
    profiler.end(stream, profile_att_lowrank_out);

    const bool varlen_pure_decode_fused =
        ctx.mode == ForwardMode::Varlen &&
        use_wkv_fused_one && !ctx.use_wkv32 &&
        ctx.num_decode_seqs == ctx.num_seqs && rows == ctx.total_tokens;
    const bool varlen_dplr_fused =
        ctx.mode == ForwardMode::Varlen &&
        use_wkv_fused_one && use_wkv_fused_seq && !ctx.use_wkv32 &&
        ctx.num_seqs > ctx.num_decode_seqs && ctx.max_prefill_len >= 32 &&
        rwkv7_wkv_fp16_uses_chunk_dplr(ctx.num_seqs - ctx.num_decode_seqs, ctx.max_prefill_len, H);
    if (ctx.mode == ForwardMode::Dense && use_wkv_fused_one && T == 1 && !ctx.use_wkv32) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, nullptr);
      profiler.end(stream, profile_wkv_fused);
    } else if (ctx.mode == ForwardMode::IndexedDecode && use_wkv_fused_one && !ctx.use_wkv32) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, ctx.d_slots);
      profiler.end(stream, profile_wkv_fused);
    } else if (varlen_pure_decode_fused) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, ctx.num_decode_seqs, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, ctx.d_slots);
      profiler.end(stream, profile_wkv_fused);
    } else if (varlen_dplr_fused) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused_varlen");
      rwkv7_wkv_fp16_varlen_fused_launch(
          stream, ctx.num_seqs, ctx.num_decode_seqs, ctx.max_prefill_len, C, H, layer_state16,
          ctx.d_cu_seqlens, ctx.d_slots,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p);
      profiler.end(stream, profile_wkv_fused);
    } else if (ctx.mode == ForwardMode::Dense && T > 1 &&
               (ctx.verify || (use_wkv_fused_seq && !ctx.use_wkv32))) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused_seq");
      rwkv7_wkv_fp16_seq_fused_launch(
          stream, B, T, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p,
          ctx.verify ? ctx.verify->deltas + static_cast<std::size_t>(layer) * rows * H : nullptr);
      profiler.end(stream, profile_wkv_fused);
    } else {
      const int profile_kk_gate = profiler.begin(stream, "tmix_kk_a_gate");
      rwkv7_tmix_kk_a_gate_launch(
          stream, B, T, C, H, buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          buf.k2, buf.neg_kk, buf.kka);
      profiler.end(stream, profile_kk_gate);

      const int profile_wkv = profiler.begin(stream, "wkv");
      if (ctx.mode == ForwardMode::Dense) {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_launch(
              stream, B, T, C, H, 0, layer_state32, buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else if (T <= 16 || use_wkv_fused_seq) {
          rwkv7_wkv_fp16_seq_w0_launch(
              stream, B, T, C, H, layer_state16, buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        } else {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp16_seq_launch(
              stream, B, T, C, H, layer_state16, buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      } else if (ctx.mode == ForwardMode::IndexedDecode) {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_indexed_launch(
              stream, B, C, H, layer_state32, ctx.d_slots,
              buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else {
          rwkv7_wkv_fp16_one_w0_indexed_launch(
              stream, B, C, H, layer_state16, ctx.d_slots,
              buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      } else {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_varlen_launch(
              stream, ctx.num_seqs, ctx.num_decode_seqs, C, H, layer_state32,
              ctx.d_cu_seqlens, ctx.d_slots,
              buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else {
          rwkv7_wkv_fp16_varlen_w0_launch(
              stream, ctx.num_seqs, ctx.num_decode_seqs, ctx.max_prefill_len, C, H, layer_state16,
              ctx.d_cu_seqlens, ctx.d_slots,
              buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      }
      profiler.end(stream, profile_wkv);

      const int profile_att_post = profiler.begin(stream, "tmix_lnx_rkvres_xg");
      rwkv7_tmix_lnx_rkvres_xg_launch(
          stream, B, T, C, H, buf.y, buf.r, buf.k2, v_use,
          hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g, buf.y2);
      profiler.end(stream, profile_att_post);
    }

    const int profile_att_output = profiler.begin(stream, "att_output");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.y2, w.att_output_w, lt_workspace.p, lt_workspace.n, buf.att_out);
    miss_add(3, buf.y2, buf.att_out);
    profiler.end(stream, profile_att_output);

    const int profile_ffn_mix = profiler.begin(stream, "ffn_mix");
    if (ctx.mode == ForwardMode::Dense && T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k),
          buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::IndexedDecode) {
      rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, ctx.d_slots,
          hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::Dense) {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w), hp(w.ln2_b), buf.x_after_att, buf.ln2_out, kLnEps);
      if (ctx.verify) {
        check_cuda(cudaMemcpyAsync(
                       ctx.verify->shifts + (static_cast<std::size_t>(layer) * 2 + 1) * rows * C,
                       buf.ln2_out, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                   "save MTP shift1");
      }
      rwkv7_cmix_mix_launch(stream, B, T, C, buf.ln2_out, shift1, hp(w.ffn_x_k), buf.mixed);
    } else {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w), hp(w.ln2_b), buf.x_after_att, buf.ln2_out, kLnEps);
      rwkv7_cmix_mix_varlen_launch(
          stream, rows, ctx.num_seqs, C, buf.ln2_out, shift1,
          ctx.d_token_prev_slot, ctx.d_seq_last_tok, ctx.d_slots, hp(w.ffn_x_k), buf.mixed);
    }
    profiler.end(stream, profile_ffn_mix);

    const int layer_sparse_max_rows =
        layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
            ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
            : weights.cmix_sparse_max_rows;
    const CmixMode cmix_mode = select_layer_cmix(
        *ctx.cmix_sparse != "off", rows, C, F, w.ffn_value_w->dtype,
        layer_sparse_max_rows, weights.cmix_sparse_max_rows);

    const bool fuse_ffn_key_relu2_i8 =
        use_fuse_relu2 && cmix_mode == CmixMode::Dense &&
        !weights.cmix_stats.enabled && !ctx.packed_adapters && !ctx.uniform_adapter &&
        w.ffn_key_w->is_int8();
    const bool fuse_ffn_key_relu2_f16 =
        use_fuse_relu2 && cmix_mode == CmixMode::Dense &&
        !weights.cmix_stats.enabled && !ctx.packed_adapters && !ctx.uniform_adapter &&
        !w.ffn_key_w->is_quantized();
    const bool fuse_ffn_key_relu2 = fuse_ffn_key_relu2_i8 || fuse_ffn_key_relu2_f16;
    const int profile_ffn_key = profiler.begin(stream, "ffn_key");
    if (fuse_ffn_key_relu2_i8) {
      rwkv7_w8a16_linear_relu2_launch(
          stream, rows, C, F, buf.mixed, w.ffn_key_w->i8.p,
          reinterpret_cast<const half*>(w.ffn_key_w->scale.p),
          tensor_w8_layout(w.ffn_key_w),
          buf.hid, lt_workspace.p, lt_workspace.n);
    } else if (fuse_ffn_key_relu2_f16) {
      rwkv7_v3a_linear_f16_orig_relu2_launch(
          stream, rows, C, F, buf.mixed, hp(w.ffn_key_w),
          lt_workspace.p, lt_workspace.n, buf.hid);
    } else {
      linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, buf.mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, buf.hid);
      miss_add(4, buf.mixed, buf.hid);
    }
    profiler.end(stream, profile_ffn_key);

    if (ctx.mode == ForwardMode::Dense && weights.cmix_stats.enabled && T == 1) {
      rwkv7_cmix_stats_relu2_launch(
          stream, rows, F, buf.hid, weights.cmix_stats.nonzero.p + layer,
          weights.cmix_stats.total.p + layer, weights.cmix_stats.max_bits.p + layer);
    }

    const int profile_ffn_value = profiler.begin(stream, "ffn_value");
    if (cmix_mode == CmixMode::NoFcOne) {
      if (w.ffn_value_w->is_int8()) {
        rwkv7_cmix_sparse_down_relu_one_i8_launch(
            stream, C, F, buf.hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
      } else {
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
      }
    } else if (cmix_mode == CmixMode::NoFcRows2) {
      if (rows >= 8) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
              stream, B, T, C, F, buf.hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
        } else if (rows > 12) {
          rwkv7_cmix_sparse_down_relu_rows_fp32ws_launch(
              stream, B, T, C, F, buf.hid, hp(w.ffn_value_w),
              lt_workspace.p, lt_workspace.n, buf.cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, T, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
        }
      } else {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_i8_launch(
              stream, B, T, C, F, buf.hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
        }
      }
    } else {
      if (!fuse_ffn_key_relu2) {
        rwkv7_relu_square_launch(stream, buf.hid, buf.hid, static_cast<long long>(rows) * F);
      }
      if (w.ffn_value_w->is_int8()) {
        rwkv7_w8a16_linear_launch(
            stream, rows, F, C, buf.hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
            tensor_w8_layout(w.ffn_value_w),
            buf.cmix_out, lt_workspace.p, lt_workspace.n);
      } else if (w.ffn_value_w->is_asym()) {
        rwkv7_asym_linear_launch(
            stream, rows, F, C, buf.hid, w.ffn_value_w->planes.p,
            reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), buf.cmix_out,
            w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
      } else if (rwkv7_v3a_lt_autotune_enabled()) {
        rwkv7_v3a_linear_f16_lt_best_launch(
            stream, rows, F, C, buf.hid, hp(w.ffn_value_w), lt_workspace.p, lt_workspace.n, buf.cmix_out);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
      }
    }
    // Dense mode squared `hid` in place above; sparse modes left it raw.
    miss_add(5, buf.hid, buf.cmix_out, cmix_mode != CmixMode::Dense);
    profiler.end(stream, profile_ffn_value);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (ctx.mode == ForwardMode::Dense && T == 1 && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        profiler.end(stream, profile_next_mix);
        xx_next = x_next;
        pre_mix_ready = true;
      } else if (ctx.mode == ForwardMode::IndexedDecode && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
        rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, ctx.d_slots,
            hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
            hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        profiler.end(stream, profile_next_mix);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        const int profile_next_ln = profiler.begin(stream, "layer_norm_next");
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
        profiler.end(stream, profile_next_ln);
      }
      if (ctx.verify && (layer == mtp::FirstTap || layer == mtp::SecondTap)) {
        check_cuda(cudaMemcpyAsync(
                       ctx.verify->features + static_cast<std::size_t>(layer == mtp::FirstTap ? 1 : 2) * rows * C,
                       x_next, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                   "save MTP tap");
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else {
      const int profile_last_ln = profiler.begin(stream, "layer_norm_last");
      if (ctx.mode == ForwardMode::Varlen) {
        if (ctx.num_outputs > 0) {
          rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
              stream, ctx.num_outputs, C, buf.x_after_att, buf.cmix_out, ctx.d_output_tok_indices,
              hp(weights.ln_out_w), hp(weights.ln_out_b), buf.final_x, kLnEps);
        }
      } else if (ctx.verify) {
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out,
            hp(weights.ln_out_w), hp(weights.ln_out_b), x_next, buf.final_x, kLnEps);
        check_cuda(cudaMemcpyAsync(ctx.verify->features, buf.final_x, row_elems * sizeof(half),
                                   cudaMemcpyDeviceToDevice, stream),
                   "save MTP hidden");
      } else {
        rwkv7_v3a_add_last_layer_norm_f16_launch(
            stream, B, T, C, buf.x_after_att, buf.cmix_out,
            hp(weights.ln_out_w), hp(weights.ln_out_b), buf.final_x, kLnEps);
      }
      profiler.end(stream, profile_last_ln);
    }
    check_launch("launch backend layer");
  }

  const int profile_advance = profiler.begin(stream, "advance_elapsed");
  if (ctx.mode == ForwardMode::Dense) {
    rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  } else if (ctx.mode == ForwardMode::IndexedDecode) {
    rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, ctx.d_slots, 1, B);
  } else {
    rwkv7_v3a_advance_i32_varlen_launch(stream, state.elapsed.p, ctx.d_slots, ctx.d_cu_seqlens, ctx.num_seqs);
  }
  profiler.end(stream, profile_advance);

  if (ctx.embed_in != nullptr && ctx.embed_in->d_hidden_out != nullptr) {
    check_cuda(
        cudaMemcpyAsync(
            ctx.embed_in->d_hidden_out,
            buf.final_x,
            static_cast<std::size_t>(output_rows) * C * sizeof(half),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy backend hidden out");
  }

  const int head_rows = (ctx.mode == ForwardMode::Varlen) ? ctx.num_outputs : output_rows;
  if (head_rows > 0) {
    bool direct_w8_f32_head = false;
    if (ctx.mode == ForwardMode::Dense && weights.head_w->is_int8() && weights.head_w->i8_packed) {
      const int profile_head = profiler.begin(stream, "head");
      direct_w8_f32_head = rwkv7_w8a16_linear_f32_launch(
          stream, head_rows, C, V, buf.final_x, weights.head_w->i8.p,
          reinterpret_cast<const half*>(weights.head_w->scale.p),
          W8BLayout::PackedNK, out.values.p, lt_workspace.p, lt_workspace.n);
      profiler.end(stream, profile_head);
    }
    if (direct_w8_f32_head) {
      check_launch("launch backend direct f32 head");
    } else {
      PathConfig head_path;
      head_path.rows = head_rows;
      head_path.use_batched_rkv = false;
      head_path.cmix = CmixMode::Dense;
      const int profile_head = profiler.begin(stream, "head");
      linear_orig_layout_launch(
          stream, head_path, LinearGroup::Head, head_rows, C, V, buf.final_x,
          weights.head_w, lt_workspace.p, lt_workspace.n, buf.logits_f16);
      profiler.end(stream, profile_head);
      check_launch("launch backend head");

      const int profile_logits = profiler.begin(stream, "f16_to_f32_logits");
      if (ctx.mode == ForwardMode::Dense) {
        rwkv7_v4_f16_to_f32_launch(
            stream, buf.logits_f16, out.values.p, static_cast<std::size_t>(head_rows) * V);
      } else {
        const int32_t* out_slots =
            (ctx.mode == ForwardMode::IndexedDecode) ? ctx.d_slots : ctx.d_output_slots;
        rwkv7_v4_f16_to_f32_indexed_launch(stream, head_rows, V, buf.logits_f16, out.values.p, out_slots);
      }
      profiler.end(stream, profile_logits);
      check_launch("launch backend logits f16->f32");
    }
  }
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
    const ForwardEmbedInput* embed_in,
    const VerifyOutputs* verify) {
  const auto& dims = weights.dims;
  ensure_adapter_lease(state, dims);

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
  const int V = dims.vocab;
  PathConfig path = select_path(run, C);
  const int rows = B * T;
  if (verify && (B > mtp::MaxBatch || S != B || T > verify->max_width ||
                 verify->max_width > mtp::MaxVerifyRows || use_wkv32 || embed_in))
    throw std::invalid_argument("invalid MTP verification shape");
  const int output_rows = verify ? rows : B;

  auto resources = ensure_workspace(out);
  // The verifier owns its workspace. Share the full sweep allocation between
  // its T=1 warmup and K+1 verification, keeping the actual shape in ctx.
  const bool use_decode_storage = T == 1 && !verify;
  const int row_capacity = verify ? B * verify->max_width : rows;
  const int output_capacity = verify ? row_capacity : output_rows;
  HalfArena& active_arena = use_decode_storage ? resources->decode_arena : resources->prefill_arena;
  const ArenaBuffers buf = allocate_arena_buffers(active_arena, row_capacity, output_capacity, dims);

  cudaStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr) ? embed_in->stream : nullptr;
  if (stream == nullptr) {
    resources->ensure_stream();
    stream = resources->stream;
  }
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  const bool use_gpu_emb =
      embed_in == nullptr && weights.gpu_emb_ln0_f16.p != nullptr;
  if (embed_in == nullptr && !use_gpu_emb &&
      weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  int32_t* d_tokens_ptr = nullptr;
  std::uint16_t* host_x_ptr = nullptr;
  std::size_t host_x_bytes = 0;
  if (use_gpu_emb) {
    DeviceBuffer<int32_t>& tok_buf = use_decode_storage ? resources->d_decode_meta : resources->d_prefill_tokens;
    const std::size_t tok_cap = use_decode_storage
        ? std::max<std::size_t>(static_cast<std::size_t>(rows) * 2, 512)
        : std::max<std::size_t>(row_capacity, 256);
    tok_buf.resize(tok_cap, "alloc backend d_tokens");
    d_tokens_ptr = tok_buf.p;
    auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
    hmeta.resize(static_cast<std::size_t>(row_capacity) * sizeof(int32_t));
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
        cudaMemcpyAsync(d_tokens_ptr, h_tok, static_cast<std::size_t>(rows) * sizeof(int32_t),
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

  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_capacity) * V, "alloc backend logits f32");

  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      }
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), buf.x0, kLnEps);
    } else {
      check_cuda(
          cudaMemcpyAsync(buf.x0, embed_in->d_embeds, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else if (!use_gpu_emb) {
    check_cuda(cudaMemcpyAsync(buf.x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy backend emb rows");
  }

  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Dense;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = T;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = d_tokens_ptr;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;
  ctx.embed_in = embed_in;
  ctx.verify = verify;

  GraphCache& graph_cache = (T == 1) ? resources->decode_graphs : resources->prefill_graphs;
  const bool graph_eligible =
      embed_in == nullptr &&
      (verify || T == 1 || (prefill_graphs_enabled() && T <= 512)) &&
      !profiler.enabled && !weights.cmix_stats.enabled &&
      !packed_adapters && !uniform_adapter &&
      !graph_cache.capture_failed && cuda_graphs_enabled();
  if (graph_eligible) {
    const DecodeGraphKey key{
        weights.generation,
        head_weight_data_ptr(weights.head_w),
        B,
        T,
        S,
        use_wkv32,
        cmix_sparse,
        buf.x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        resources->lt_workspace.p,
        out.values.p,
        use_gpu_emb ? static_cast<const void*>(d_tokens_ptr) : nullptr,
        nullptr,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr,
        verify ? *verify : VerifyOutputs{}};
    if (try_run_cached_graph(graph_cache, key, (T == 1) ? 256 : 128, stream, sync_stream,
                             [&](bool capturing) { enqueue_forward_body_shared(ctx, capturing); })) {
      return;
    }
  }

  enqueue_forward_body_shared(ctx, false);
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
  ensure_adapter_lease(state, dims);

  const int active_B = static_cast<int>(token_batch.size());
  if (active_B <= 0 || static_cast<int>(slot_indices.size()) != active_B) {
    throw std::runtime_error("indexed decode batch/slot size mismatch");
  }
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32) {
    throw std::runtime_error("indexed decode state invalid or precision mismatch");
  }
  const int C = dims.channels;
  const int V = dims.vocab;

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

  auto resources = ensure_workspace(out);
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
      !resources->indexed_decode_graphs.capture_failed && cuda_graphs_enabled();
  const int B = graph_eligible ? select_decode_bucket(active_B) : active_B;

  Case run;
  run.B = B;
  run.T = 1;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  PathConfig path = select_path(run, C);
  const int rows = B;
  const int output_rows = B;

  const ArenaBuffers buf = allocate_arena_buffers(resources->decode_arena, rows, output_rows, dims);

  const std::size_t meta_ints = static_cast<std::size_t>(B) * 2;
  resources->d_decode_meta.resize(std::max<std::size_t>(meta_ints, 512), "alloc indexed decode meta");
  int32_t* d_tokens_ptr = resources->d_decode_meta.p;
  int32_t* d_slots_ptr = resources->d_decode_meta.p + B;

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (!use_gpu_emb && weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  // Coalesce tokens + slot_indices into a single pinned H2D upload (2 -> 1 DMA).
  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
  hmeta.resize(meta_ints * sizeof(int32_t));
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
      cudaMemcpyAsync(resources->d_decode_meta.p, hmeta.p,
                      meta_ints * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
      "upload indexed decode metadata");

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
    check_cuda(cudaMemcpyAsync(buf.x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy indexed decode emb rows");
  }

  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::IndexedDecode;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = 1;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = d_tokens_ptr;
  ctx.d_slots = d_slots_ptr;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;

  if (graph_eligible) {
    const DecodeGraphKey key{
        weights.generation,
        head_weight_data_ptr(weights.head_w),
        B,
        1,
        S,
        use_wkv32,
        cmix_sparse,
        buf.x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        resources->lt_workspace.p,
        out.values.p,
        d_tokens_ptr,
        d_slots_ptr,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr,
        VerifyOutputs{}};
    if (try_run_cached_graph(resources->indexed_decode_graphs, key, 64, stream, sync_stream,
                             [&](bool capturing) { enqueue_forward_body_shared(ctx, capturing); })) {
      return;
    }
  }

  enqueue_forward_body_shared(ctx, false);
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
  ensure_adapter_lease(state, dims);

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
  const int V = dims.vocab;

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

  auto resources = ensure_workspace(out);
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
  PathConfig path = select_path(run, C);

  const ArenaBuffers buf = allocate_arena_buffers(resources->varlen_arena, rows, output_rows, dims);

  // Stage all integer metadata into one pinned host buffer and upload in a single H2D DMA (7 -> 1).
  // Pad [total_tokens, rows) with dummy token 0 and prev_slot = -1 so all GEMMs run on
  // 16/64-aligned M without touching any real sequence's shift or WKV state.
  const std::size_t n_tok = static_cast<std::size_t>(rows);
  const std::size_t n_cu = static_cast<std::size_t>(num_seqs + 1);
  const std::size_t n_seq = static_cast<std::size_t>(num_seqs);
  const std::size_t n_out = static_cast<std::size_t>(output_rows);
  const std::size_t off_tok = 0;
  const std::size_t off_cu = off_tok + n_tok;
  const std::size_t off_slots = off_cu + n_cu;
  const std::size_t off_prev_slot = off_slots + n_seq;
  const std::size_t off_last_tok = off_prev_slot + n_tok;
  const std::size_t off_out_tok = off_last_tok + n_seq;
  const std::size_t off_out_slots = off_out_tok + n_out;
  const std::size_t total_meta_ints = off_out_slots + n_out;

  resources->d_varlen_meta.resize(std::max<std::size_t>(total_meta_ints, 2048), "alloc varlen metadata");
  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
  hmeta.resize(total_meta_ints * sizeof(int32_t));
  auto* h_base = reinterpret_cast<int32_t*>(hmeta.p);
  int32_t* h_tokens = h_base + off_tok;
  int32_t* h_cu = h_base + off_cu;
  int32_t* h_slots = h_base + off_slots;
  int32_t* h_prev_slot = h_base + off_prev_slot;
  int32_t* h_last_tok = h_base + off_last_tok;
  int32_t* h_out_tok = h_base + off_out_tok;
  int32_t* h_out_slots = h_base + off_out_slots;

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
  if (num_outputs > 0) {
    for (int i = 0; i < num_outputs; ++i) {
      const int seq = batch.output_seqs[static_cast<std::size_t>(i)];
      if (seq < 0 || seq >= num_seqs) throw std::runtime_error("varlen output_seq out of range");
      h_out_tok[i] = batch.cu_seqlens[static_cast<std::size_t>(seq + 1)] - 1;
      h_out_slots[i] = scattered_outputs ? batch.output_slots[static_cast<std::size_t>(i)] : i;
    }
  } else {
    h_out_tok[0] = 0;
    h_out_slots[0] = -1;
  }

  check_cuda(
      cudaMemcpyAsync(resources->d_varlen_meta.p, hmeta.p,
                      total_meta_ints * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
      "upload varlen metadata");

  out.vocab_size = V;
  if (scattered_outputs) {
    out.rows = S;
    out.values.resize(static_cast<std::size_t>(S) * V, "alloc varlen scattered logits pool");
  } else if (num_outputs > 0) {
    out.rows = num_outputs;
    out.values.resize(static_cast<std::size_t>(num_outputs) * V, "alloc varlen dense logits");
  } else {
    out.rows = 0;
  }

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (!use_gpu_emb) {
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
    check_cuda(cudaMemcpyAsync(buf.x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy varlen emb rows");
  }

  const int32_t* d_base = resources->d_varlen_meta.p;
  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Varlen;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = 1;
  ctx.T = rows;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = d_base + off_tok;
  ctx.d_slots = d_base + off_slots;
  ctx.uniform_adapter = uniform_adapter;
  ctx.total_tokens = total_tokens;
  ctx.num_seqs = num_seqs;
  ctx.num_decode_seqs = batch.num_decode_seqs;
  ctx.max_prefill_len = max_prefill_len;
  ctx.num_outputs = num_outputs;
  ctx.d_cu_seqlens = d_base + off_cu;
  ctx.d_token_prev_slot = d_base + off_prev_slot;
  ctx.d_seq_last_tok = d_base + off_last_tok;
  ctx.d_output_tok_indices = d_base + off_out_tok;
  ctx.d_output_slots = d_base + off_out_slots;

  enqueue_forward_body_shared(ctx, false);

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
  const std::size_t arena_elems =
      resources->decode_arena.storage.n +
      resources->prefill_arena.storage.n +
      resources->varlen_arena.storage.n;
  return {arena_elems * sizeof(half), resources->lt_workspace.n};
}

}  // namespace rwkv7_server::modeling
