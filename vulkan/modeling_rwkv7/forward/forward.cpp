#include "rwkv/vulkan/metal_matmul.hpp"
#include "adapter_merge.hpp"
#include "adapter_table.hpp"
#include "forward.hpp"
#include "linear.hpp"
#include "mtp_config.hpp"
#include "rwkv/runtime/adapter_options.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"
#include "rwkv7_fast_v4_kernels.vk.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace rwkv7_server::modeling {

namespace {

constexpr int kVkLowrankInRowsMax = 32;
constexpr int kVkLowrankOutRowsMax = 32;

#ifdef __APPLE__
// Metal executes eagerly. A caller already capturing must record every
// projection as Vulkan, even for shapes normally routed to Metal.
bool metal_forward(const VulkanWeights& weights, int rows) {
  if (!rwkv::vk::caps().use_metal(rows)) return false;
  if (weights.head_w->is_int8()) return true;
  return std::any_of(weights.layers.begin(), weights.layers.end(), [](const LayerWeights& w) {
    return w.att_receptance_w->is_int8() || w.att_key_w->is_int8() || w.att_value_w->is_int8() ||
           w.att_output_w->is_int8() || w.ffn_key_w->is_int8() || w.ffn_value_w->is_int8();
  });
}
#endif

bool tiled_lowrank(int rows, int channels, int rw, int ra, int rg, int rv) {
  const auto& caps = rwkv::vk::caps();
  return caps.tiled_tier3() &&
         rows > kVkLowrankInRowsMax && rows <= 65535 * 32 &&
         channels >= kLowrankFusedMinC && channels <= 65535 * 32 &&
         std::uint64_t(rows) * channels <= UINT32_MAX && ((channels | rw | ra | rg | rv) & 7) == 0;
}

void validate_slots(const std::vector<std::int32_t>& slots, int capacity) {
  std::vector<bool> used(static_cast<std::size_t>(capacity));
  for (int slot : slots) {
    if (slot < 0 || slot >= capacity) throw std::runtime_error("slot out of range");
    if (used[slot]) throw std::runtime_error("duplicate destination slot");
    used[slot] = true;
  }
}

// At 4096 channels the FP16 RKV multiply uses a single K partition.
// Submit it before rank-in so both can share the latter's barrier.
bool direct_rkv_first(const LayerWeights& w, int rows, int channels) {
  return channels == 4096 && rows <= 256 && rwkv::vk::caps().cm2_max_wg_size >= 256u &&
      !w.att_receptance_w->is_quantized() && !w.att_key_w->is_quantized() && !w.att_value_w->is_quantized();
}

// The FFN hidden buffer is idle here. Reserve room for four FP32 partial
// planes per rank and alignment padding for the four independent outputs.
bool rank_scratch_fits(int rows, int rank_sum, std::size_t hid_bytes) {
  return rank_sum > 0 && (rows < 16 || hid_bytes >= 4ull * rows * rank_sum * sizeof(float) + 4u * 256u);
}

// This optional cap can only narrow the shared per-layer policy.
bool sparse_enabled(const std::string& mode, int rows, int C, int F) {
  static const int cap = []() {
    const char* v = std::getenv("RWKV_VULKAN_SPARSE_MAX_ROWS");
    return v && *v ? std::max(0, std::atoi(v)) : INT_MAX;
  }();
  return mode != "off" && rows <= cap && C % 256 == 0 && F % 128 == 0 &&
         rwkv::vk::caps().subgroup_ballot;
}

bool sparse_partials_enabled(int rows) {
  static const int mode = []() {
    const char* v = std::getenv("RWKV_VULKAN_SPARSE_PARTIALS");
    if (v == nullptr || v[0] == '\0') return -1;  // auto
    if (v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) return 0;
    return 1;
  }();
  if (mode == 0) return false;
  if (mode == 1) return true;
  return rows <= 8;
}

half* sparse_partials_for(DeviceBuffer<half>& buf, int rows, int C, int F) {
  if (!sparse_partials_enabled(rows)) return nullptr;
  const bool ok = (rows == 1)
                      ? ((C % 256) == 0 && (F % 256) == 0)
                      : (rows > 1 && rows <= 8 && (C % 512) == 0 && (F % 256) == 0);
  if (!ok) return nullptr;
  const std::size_t need = static_cast<std::size_t>(rows) * (F / 256) * C;
  buf.resize(need, "sparse ffn partials");
  return buf.p;
}

// Both contiguous and indexed forwards use the same projections. Only the
// contiguous path can defer its final reduction to the next layer norm.
template <typename MissAdd>
void run_ffn(cudaStream_t stream, const VulkanWeights& weights, int layer, const PackedLayer* packed,
             int rows, int tokens_per_row, bool adapter_present, bool sparse_enabled,
             const half* mixed, half* hid, half* cmix_out, ForwardWorkspace& workspace,
             const MissAdd& miss_add, SplitKResidual* deferred) {
  const auto& w = weights.layers[layer];
  const int C = weights.dims.channels;
  const int F = weights.dims.ffn;
  const bool quantized = w.ffn_value_w->is_quantized();
  const int limit = weights.cmix_sparse_max_rows_by_layer.empty()
      ? kDefaultQuantizedCmixSparseMaxRows : weights.cmix_sparse_max_rows_by_layer[layer];
  const bool decode = tokens_per_row == 1 && !adapter_present;
  const bool non_coop = !weights.coop_f16 && !rwkv::vk::caps().coop_mat2;
  const auto route = select_ffn_route(sparse_enabled, rows, C, F, *w.ffn_value_w, limit,
                                      decode, weights.finite_ffn_value, non_coop);
  const bool sparse_value = route.sparse_preact;
  const bool fuse_relu = tokens_per_row > 0 && !adapter_present && !sparse_value;
#ifdef __APPLE__
  if (!packed && fuse_relu && w.ffn_key_w->is_int8() && w.ffn_value_w->is_int8() &&
      rwkv::vk::caps().use_metal(rows) && !rwkv::vk::graph_is_capturing(stream)) {
    const auto& key = *w.ffn_key_w;
    const auto& value = *w.ffn_value_w;
    if (key.shape.size() != 2 || key.shape[0] != F || key.shape[1] != C ||
        value.shape.size() != 2 || value.shape[0] != C || value.shape[1] != F)
      throw std::runtime_error("quantized FFN shape mismatch");
    const rwkv::vk::MetalProjection jobs[] = {
        {rows, C, F, mixed, key.i8.p, key.scale.p, hid, key.i8_transposed, true},
        {rows, F, C, hid, value.i8.p, value.scale.p, cmix_out, value.i8_transposed}};
    if (rwkv::vk::metal_matmul(stream, jobs, 2)) {
      if (deferred) deferred->address = 0;
      return;
    }
  }
#endif
  if (packed) {
    packed_projection_launch(stream, rows, mixed, packed->key, hid,
                             fuse_relu ? PackedOutput::ReluSquare : PackedOutput::Half);
  } else if (fuse_relu) {
    linear_weight_relu_sq_launch(stream, weights.coop_f16, LinearGroup::FfnKey, rows, C, F,
                                 mixed, w.ffn_key_w, workspace.lt, hid);
  } else {
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::FfnKey, rows, C, F,
                         mixed, w.ffn_key_w, workspace.lt, hid);
    miss_add(4, mixed, hid);
  }

  // Sparse kernels apply ReLU² themselves. The adapter needs the same
  // activation as the projection it augments.
  if (!sparse_value && !fuse_relu)
    rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);

  if (sparse_value && quantized) {
    const auto& shape = w.ffn_value_w->shape;
    if (shape.size() != 2 || shape[0] != C || shape[1] != F)
      throw std::runtime_error("quantized FFN value shape mismatch");
    rwkv7_cmix_sparse_w8_launch(stream, rows, C, F, hid, w.ffn_value_w->i8.p,
        reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out, workspace.lt);
  } else if (quantized) {
    // Keep the dense key epilogue for prefill. Visit nonzero KN rows
    // in increasing K order within each dense projection partition.
    const bool skip_zero = sparse_enabled && fuse_relu && rows >= 128 && C >= 2048 &&
        cmix_max_rows_override() < 0 &&
        w.ffn_value_w->is_int8() && w.ffn_value_w->i8_transposed &&
        rwkv7_cmix_sparse_w8_rows(stream, rows, C, F, hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out, true);
    if (!skip_zero) {
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, F, C,
                           hid, w.ffn_value_w, workspace.lt, cmix_out, nullptr, deferred);
    }
  } else if (sparse_value) {
    auto* partials = sparse_partials_for(workspace.sparse_partials, rows, C, F);
    if (rows > 1) {
      rwkv7_cmix_sparse_multi_launch(stream, rows, C, F, hid, hp(w.ffn_value_w), cmix_out, partials);
    } else {
      rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out,
                                            weights.coop_f16, nullptr, partials);
    }
  } else {
    const half* cached = decode && !weights.ffn_value_nk.empty() ? weights.ffn_value_nk[layer] : nullptr;
    linear_ffn_value_dense_launch(stream, weights.coop_f16, rows, F, C, hid, hp(w.ffn_value_w),
                                  workspace.lt, cmix_out, deferred, route.projection, cached);
  }
  miss_add(5, hid, cmix_out, sparse_value);
}

}  // namespace

struct VkGraphKey {
  const void* stream = nullptr;
  int kind = 0;  // 0 = run_backend_forward, 1 = indexed_decode
  const void* weights_ptr = nullptr;
  int B = 0;
  int T = 1;
  int S = 0;
  bool use_wkv32 = false;
  bool sparse_ffn = false;
  bool use_sparse_partials = false;
  bool use_f32_head = false;
  const void* d_tokens = nullptr;
  const void* d_slots = nullptr;
  const void* emb = nullptr;
  const void* x0 = nullptr;
  const void* shift = nullptr;
  const void* wkv = nullptr;
  const void* elapsed = nullptr;
  const void* out_values = nullptr;
  const void* sparse_partials = nullptr;
  const void* lt_p = nullptr;
  std::size_t lt_n = 0;

  bool operator==(const VkGraphKey& o) const {
    return stream == o.stream && kind == o.kind && weights_ptr == o.weights_ptr &&
           B == o.B && T == o.T && S == o.S && use_wkv32 == o.use_wkv32 &&
           sparse_ffn == o.sparse_ffn && use_sparse_partials == o.use_sparse_partials &&
           use_f32_head == o.use_f32_head && d_tokens == o.d_tokens && d_slots == o.d_slots &&
           emb == o.emb && x0 == o.x0 && shift == o.shift && wkv == o.wkv &&
           elapsed == o.elapsed && out_values == o.out_values &&
           sparse_partials == o.sparse_partials && lt_p == o.lt_p && lt_n == o.lt_n;
  }
};

// Only one synchronous prefill shape per workspace. Release its command
// buffers on shape change or workspace teardown, independently of decode.
struct PrefillGraph {
  VkGraphKey key;
  std::uint64_t id = 0;
  bool failed = false;
  ~PrefillGraph() { rwkv::vk::graph_destroy(id); }
};

namespace {

struct VkGraphKeyHash {
  std::size_t operator()(const VkGraphKey& k) const {
    std::size_t h = 0;
    auto mix = [&](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(reinterpret_cast<std::uintptr_t>(k.stream));
    mix(static_cast<std::size_t>(k.kind));
    mix(reinterpret_cast<std::uintptr_t>(k.weights_ptr));
    mix(static_cast<std::size_t>(k.B));
    mix(static_cast<std::size_t>(k.T));
    mix(static_cast<std::size_t>(k.S));
    mix((k.use_wkv32 ? 1u : 0u) | (k.sparse_ffn ? 2u : 0u) |
        (k.use_sparse_partials ? 4u : 0u) | (k.use_f32_head ? 8u : 0u));
    mix(reinterpret_cast<std::uintptr_t>(k.d_tokens));
    mix(reinterpret_cast<std::uintptr_t>(k.d_slots));
    mix(reinterpret_cast<std::uintptr_t>(k.emb));
    mix(reinterpret_cast<std::uintptr_t>(k.x0));
    mix(reinterpret_cast<std::uintptr_t>(k.shift));
    mix(reinterpret_cast<std::uintptr_t>(k.wkv));
    mix(reinterpret_cast<std::uintptr_t>(k.elapsed));
    mix(reinterpret_cast<std::uintptr_t>(k.out_values));
    mix(reinterpret_cast<std::uintptr_t>(k.sparse_partials));
    mix(reinterpret_cast<std::uintptr_t>(k.lt_p));
    mix(k.lt_n);
    return h;
  }
};

struct VkGraphCache {
  std::mutex mutex;
  std::unordered_map<VkGraphKey, std::uint64_t, VkGraphKeyHash> graphs;
  std::unordered_set<VkGraphKey, VkGraphKeyHash> warmed;
  std::unordered_set<VkGraphKey, VkGraphKeyHash> failed;
  std::vector<VkGraphKey> order;

  std::uint64_t lookup(const VkGraphKey& key) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = graphs.find(key);
    if (it == graphs.end()) return 0;
    // Keep frequently replayed batch sizes resident when the active
    // request count changes. The cache holds at most 16 entries.
    if (!order.empty() && !(order.back() == key)) {
      auto pos = std::find(order.begin(), order.end(), key);
      if (pos != order.end()) std::rotate(pos, pos + 1, order.end());
    }
    return it->second;
  }

  bool should_capture(const VkGraphKey& key) {
    std::lock_guard<std::mutex> lk(mutex);
    if (graphs.find(key) != graphs.end() || failed.find(key) != failed.end()) return false;
    auto [it, inserted] = warmed.insert(key);
    // Capture on the 2nd call so all workspaces (lt, sparse_partials, arena) are warm.
    return !inserted;
  }

  void mark_failed(const VkGraphKey& key) {
    std::lock_guard<std::mutex> lk(mutex);
    failed.insert(key);
  }

  void store(const VkGraphKey& key, std::uint64_t id) {
    std::uint64_t evict_id = 0;
    {
      std::lock_guard<std::mutex> lk(mutex);
      if (graphs.size() >= 16 && !order.empty()) {
        const VkGraphKey old = order.front();
        order.erase(order.begin());
        auto it = graphs.find(old);
        if (it != graphs.end()) {
          evict_id = it->second;
          graphs.erase(it);
        }
        warmed.erase(old);
      }
      graphs[key] = id;
      order.push_back(key);
    }
    if (evict_id != 0) rwkv::vk::graph_destroy(evict_id);
  }

  void erase(const VkGraphKey& key) {
    std::lock_guard<std::mutex> lk(mutex);
    graphs.erase(key);
    order.erase(std::remove(order.begin(), order.end(), key), order.end());
  }
};

VkGraphCache& vk_graph_cache() {
  static VkGraphCache c;
  return c;
}

}  // namespace

bool backend_async_decode_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_VULKAN_ASYNC_DECODE");
    if (v == nullptr) return true;
    return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
  }();
  return enabled;
}

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const VulkanWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in,
    bool sync_stream,
    const VerifyOutputs* verify) {
  const auto& dims = weights.dims;
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
    if (state.adapter_cold) state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  int B = 0;
  int T = 0;
  if (embed_in != nullptr) {
    if (embed_in->d_embeds == nullptr) throw std::runtime_error("d_embeds must not be null");
    if (embed_in->B <= 0 || embed_in->T <= 0)
      throw std::runtime_error("embedding batch_size and seq_len must be positive");
    B = embed_in->B;
    T = embed_in->T;
  } else {
    B = static_cast<int>(token_batches.size());
    if (B <= 0) throw std::runtime_error("token_batches must not be empty");
    T = static_cast<int>(token_batches.front().size());
    if (T <= 0) throw std::runtime_error("token batch length must be positive");
    for (const auto& batch : token_batches) {
      if (static_cast<int>(batch.size()) != T)
        throw std::runtime_error("all token batches must share the same length");
    }
  }
  if (state.batch_size != B) throw std::runtime_error("state batch size mismatch");
  const int S = state_row_stride(state);
  if (S < B) throw std::runtime_error("state row capacity is smaller than the batch");
  if (state.wkv32 != use_wkv32) throw std::runtime_error("state wkv precision mismatch");

  const int C = dims.channels;
  const int rows = B * T;
  if (verify && (B > mtp::MaxBatch || S != B || T > mtp::MaxVerifyRows || use_wkv32 || embed_in))
    throw std::invalid_argument("invalid MTP verification shape");
  const int output_rows = verify ? rows : B;
  const int row_capacity = verify ? B * std::max(verify->max_width, T) : rows;
  const int output_capacity = verify ? row_capacity : output_rows;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;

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
  auto& adapter_latent = workspace->adapter_latent;
  auto& uniform_table = workspace->uniform_adapter_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  auto& lt_workspace = workspace->lt;
  const cudaStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr)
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
      const std::size_t id_bytes = static_cast<std::size_t>(row_capacity) * sizeof(std::int32_t);
      workspace->host_token_ids.resize(id_bytes);
      workspace->dev_token_ids.resize(static_cast<std::size_t>(row_capacity), "alloc backend token ids");
      host_ids_ptr = reinterpret_cast<std::int32_t*>(workspace->host_token_ids.p);
      for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
          const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
          if (token_id < 0 || token_id >= V) throw std::runtime_error("token id out of range");
          host_ids_ptr[static_cast<std::size_t>(b) * T + t] = token_id;
        }
      }
    } else {
      if (weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C)
        throw std::runtime_error("cpu emb+ln0 table is not ready");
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
          if (token_id < 0 || token_id >= V) throw std::runtime_error("token id out of range");
          const std::size_t row = static_cast<std::size_t>(b) * T + t;
          const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_id) * C;
          std::copy(src, src + C, host_x_ptr + row * C);
        }
      }
    }
  }

  RowAdapters* row_adapters = T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter) {
    std::vector<rwkv7_miss::Linear> table;
    build_adapter_table({{uniform_adapter, state.adapter->scale}}, dims, table,
                        uniform_present, uniform_max_rank);
    const std::uint64_t table_hash = adapter_table_content_signature(table);
    if (!workspace->uniform_adapter_valid || workspace->uniform_adapter_hash != table_hash ||
        uniform_table.n < table.size()) {
      uniform_table.resize(table.size(), "uniform adapter table");
      check_cuda(cudaMemcpyAsync(uniform_table.p, table.data(),
                                 table.size() * sizeof(rwkv7_miss::Linear),
                                 cudaMemcpyHostToDevice, stream),
                 "upload uniform adapter table");
      check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }
  const bool adapter_present = packed_adapters || uniform_adapter != nullptr;

  const auto* projection_cache = T == 1 && !adapter_present && !verify ? weights.decode_cache(rows) : nullptr;
  // Fragment loads read a full 16-row input. Reserve private padding
  // for R, K, V, attention output, FFN mixed input and the vocabulary
  // input. Only real rows are stored. Other routes keep the original layout.
  const std::size_t pad = projection_cache && rows >= 8 ? std::size_t(16 - rows) * C : 0;
  auto& arena = workspace->arena;
  const bool w8_f32_head_ok =
      weights.head_w && weights.head_w->is_int8() &&
#ifdef __APPLE__
      !rwkv::vk::caps().use_metal(output_rows) &&
#endif
      !(rwkv::vk::caps().tiled_tier3() && output_rows >= 5);
  const bool use_f32_head = weights.head_w && (!weights.head_w->is_quantized() || w8_f32_head_ok);
  arena.allocate(6 * pad + static_cast<std::size_t>(row_capacity) * C * 20 +
                 static_cast<std::size_t>(output_capacity) * C +
                 static_cast<std::size_t>(row_capacity) * F +
                 static_cast<std::size_t>(row_capacity) * kLowrankMax * 4 +
                 (use_f32_head ? 0 : static_cast<std::size_t>(output_capacity) * V));

  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  half* x0 = arena.take(row_elems, "x0");
  half* x1 = arena.take(row_elems, "x1");
  half* xx0 = arena.take(row_elems, "xx0");
  half* xx1 = arena.take(row_elems, "xx1");
  half* xr = arena.take(row_elems + pad, "xr");
  half* xw = arena.take(row_elems, "xw");
  half* xk = arena.take(row_elems + pad, "xk");
  half* xv = arena.take(row_elems + pad, "xv");
  half* xa = arena.take(row_elems, "xa");
  half* xg = arena.take(row_elems, "xg");
  half* r = arena.take(row_elems, "r");
  half* k = arena.take(row_elems + pad, "k");
  half* v_scratch = arena.take(row_elems, "v_base");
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
  // Match indexed decode. The mix inputs are dead after rank-in
  // and RKV, and the CMix stage can reuse the attention intermediates.
  half* k2 = xr;
  half* neg_kk = xw;
  half* kka = xk;
  half* y = xv;
  half* y2 = arena.take(row_elems + pad, "tmix_out");
  half* att_out = xg;
  half* x_after_att = w12;
  half* ln2_out = r;
  half* mixed = k;
  half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
  half* cmix_out = v_scratch;
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C + pad, "final_x");
  half* logits_f16 = use_f32_head ? nullptr : arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_capacity) * V, "alloc backend logits f32");

  const bool sparse_ffn = sparse_enabled(cmix_sparse, rows, C, F);
  if (use_f32_head) {
    const std::size_t head_ws_need = weights.head_w->is_int8()
        ? kW8AutoPartialBytes
        : rwkv7_vk_linear_f16_splitk_bytes(output_rows, C, V, /*transpose_b=*/true);
    if (head_ws_need > lt_workspace.n) {
      lt_workspace.resize(head_ws_need, "alloc head f32out workspace");
    }
  }
  const bool prefill_chunk = B == 1 && T >= 32 && T <= 1024 && sync_stream;
  PrefillGraph* chunk = nullptr;
  const bool graph_eligible =
#ifdef __APPLE__
      !metal_forward(weights, rows) && !rwkv::vk::graph_is_capturing(stream) &&
#endif
      (T == 1 || prefill_chunk) && use_gpu_emb && !adapter_present && !verify && (embed_in == nullptr) &&
      rwkv::vk::graphs_enabled() && !rwkv::vk::profile_enabled();
  if (!prefill_chunk || !graph_eligible) workspace->prefill_graph.reset();
  std::uint64_t capturing_gid = 0;
  VkGraphKey graph_key;
  const unsigned char* pre_lt_p = lt_workspace.p;
  const std::size_t pre_lt_n = lt_workspace.n;
  if (graph_eligible) {
    graph_key.stream = stream;
    graph_key.kind = 0;
    graph_key.weights_ptr = &weights;
    graph_key.B = B;
    graph_key.T = T;
    graph_key.S = S;
    graph_key.use_wkv32 = use_wkv32;
    graph_key.sparse_ffn = sparse_ffn;
    graph_key.use_sparse_partials = sparse_partials_enabled(rows);
    graph_key.use_f32_head = use_f32_head;
    graph_key.d_tokens = workspace->dev_token_ids.p;
    graph_key.emb = weights.gpu_emb_ln0_f16.p;
    graph_key.x0 = x0;
    graph_key.shift = state.shift.p;
    graph_key.wkv = use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                              : static_cast<const void*>(state.wkv_state.p);
    graph_key.elapsed = state.elapsed.p;
    graph_key.out_values = out.values.p;
    graph_key.sparse_partials = workspace->sparse_partials.p;
    graph_key.lt_p = lt_workspace.p;
    graph_key.lt_n = lt_workspace.n;
    bool warm = false;
    if (prefill_chunk) {
      auto& slot = workspace->prefill_graph;
      warm = slot && slot->key == graph_key;
      if (!warm) {
        slot = std::make_shared<PrefillGraph>();
        slot->key = graph_key;
      }
      chunk = slot.get();
    }
    const std::uint64_t gid = chunk ? chunk->id : vk_graph_cache().lookup(graph_key);
    if (gid != 0) {
      rwkv::vk::graph_update_buffer(
          gid, workspace->dev_token_ids.p, host_ids_ptr,
          static_cast<std::size_t>(rows) * sizeof(std::int32_t));
      if (rwkv::vk::graph_replay(stream, gid)) {
        if (sync_stream) {
          check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
          if (T == 1 && decode_ws_cached) cache.release(std::move(decode_ws));
        }
        return;
      }
      if (chunk) {
        rwkv::vk::graph_destroy(chunk->id);
        chunk->id = 0;
        chunk->failed = true;
      } else {
        vk_graph_cache().erase(graph_key);
      }
    }
    if (chunk ? (warm && !chunk->failed) : vk_graph_cache().should_capture(graph_key)) {
      if (!rwkv::vk::graph_begin_capture(stream, &capturing_gid)) {
        capturing_gid = 0;
      }
    }
  }

  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b)
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), x0, kLnEps);
    } else {
      check_cuda(cudaMemcpyAsync(x0, embed_in->d_embeds, row_elems * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream),
                 "copy backend input embeds");
    }
  } else if (use_gpu_emb) {
    if (capturing_gid == 0) {
      check_cuda(cudaMemcpyAsync(workspace->dev_token_ids.p, host_ids_ptr,
                                 static_cast<std::size_t>(rows) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream),
                 "copy backend token ids");
    }
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, workspace->dev_token_ids.p, weights.gpu_emb_ln0_f16.p, x0);
  } else {
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy backend emb rows");
  }

  const bool save_prefixes = verify && T > 1;
  half* xx_cur = save_prefixes ? verify->shifts : xx0;
  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx_cur, kLnEps);
  half* x_cur = x0;
  half* x_next = x1;
  half* xx_next = xx1;
  bool pre_mix_ready = false;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    const auto* packed = projection_cache ? &projection_cache->layers[layer] : nullptr;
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
    if (Rw > kLowrankMax || Ra > kLowrankMax || Rg > kLowrankMax || Rv > kLowrankMax)
      throw std::runtime_error("lowrank exceeds arena max");

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = use_wkv32 ? nullptr : state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
    float* layer_state32 = use_wkv32 ? state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N : nullptr;

    if (!pre_mix_ready) {
      rwkv7_tmix_mix6_launch(
          stream, B, T, C, xx_cur, shift0,
          hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
          hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
          xr, xw, xk, xv, xa, xg, !save_prefixes);
    } else {
      pre_mix_ready = false;
    }

    // Write layer zero's value projection directly to its persistent slot.
    half* v_base = layer == 0 ? v_first : v_scratch;
    // RKV reduction reads lt_workspace. Rank-in uses independent inputs and
    // can borrow the idle FFN hidden buffer for up to four FP32 splits.
    // The two projections must finish before rank-out consumes V.
    const std::size_t hid_bytes = static_cast<std::size_t>(rows) * F * sizeof(half);
    const int rank_sum = Rw + Ra + Rg + Rv;
    const bool rkv_fp16 = !w.att_receptance_w->is_quantized() && !w.att_key_w->is_quantized() &&
                          !w.att_value_w->is_quantized();
    const bool rkv_w8 = w.att_receptance_w->is_int8() && w.att_key_w->is_int8() && w.att_value_w->is_int8();
    const auto& caps = rwkv::vk::caps();
    const bool rkv_first = direct_rkv_first(w, rows, C);
    const bool overlap_rkv = !adapter_present && weights.coop_f16 && caps.coop_mat2 &&
        (rows <= 128 || rkv_first) && C >= kLowrankFusedMinC && (rkv_fp16 || rkv_w8) &&
        rank_scratch_fits(rows, rank_sum, hid_bytes);
    // With independent scratch, record rank-in partials before the FP16
    // RKV multiply. Its barrier covers both sets of partials. The rank-in
    // reduction then supplies the barrier for both disjoint reductions.
    const bool group_splits = overlap_rkv && !rkv_first && rkv_fp16 && rows >= 16 &&
        caps.cm2_max_wg_size >= 256u;
    DeferredRankIn rank_reduce{};
    auto launch_rkv = [&](RkvBarrier barrier) {
      if (packed) {
        packed_rkv_launch(stream, rows, xr, xk, xv, packed->rkv, r, k, v_base, barrier == RkvBarrier::DeferOutput);
        return;
      }
      linear_rkv_weight_launch(stream, weights.coop_f16, rows, C, C, xr, xk, xv,
                               w.att_receptance_w, w.att_key_w, w.att_value_w,
                               lt_workspace, r, k, v_base, barrier);
    };
    bool rank_in_ready = false;
#ifdef __APPLE__
    // Rank-in uses the same inputs as RKV, so all seven independent
    // projections can share one Vulkan fence and one Metal command buffer.
    if (!adapter_present && !packed && caps.metal_rank_in && caps.use_metal(rows) &&
        rows >= 128 && rkv_w8 && tiled_lowrank(rows, C, Rw, Ra, Rg, Rv) &&
        !rwkv::vk::graph_is_capturing(stream)) {
      using rwkv::vk::RankActivation;
      const auto& wr = *w.att_receptance_w;
      const auto& wk = *w.att_key_w;
      const auto& wv = *w.att_value_w;
      const rwkv::vk::MetalProjection jobs[] = {
          {rows, C, C, xr, wr.i8.p, wr.scale.p, r},
          {rows, C, C, xk, wk.i8.p, wk.scale.p, k},
          {rows, C, C, xv, wv.i8.p, wv.scale.p, v_base},
          {rows, C, Rw, xw, hp(w.att_w1_t), nullptr, w1, false, false, RankActivation::Tanh},
          {rows, C, Ra, xa, hp(w.att_a1_t), nullptr, a1},
          {rows, C, Rg, xg, hp(w.att_g1_t), nullptr, g1, false, false, RankActivation::Sigmoid},
          {rows, C, Rv, xv, layer ? hp(w.att_v1_t) : nullptr, nullptr, v1}};
      rank_in_ready = rwkv::vk::metal_matmul(stream, jobs, layer ? 7 : 6);
    }
#endif
    if (!adapter_present) {
      if (!rank_in_ready && !group_splits) launch_rkv(overlap_rkv ? RkvBarrier::DeferOutput : RkvBarrier::Full);
    } else {
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
      miss_add(0, xr, r);
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
      miss_add(1, xk, k);
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
      miss_add(2, xv, v_base);
    }

    const bool use_coop_lowrank = weights.coop_f16 && rwkv::vk::caps().coop_f16;
    const auto projection = packed && rows >= 8 ? DecodeProjection::PackedGemm :
        w.att_output_w->is_int8() ? DecodeProjection::W8 : DecodeProjection::Standard;
    const bool tiled = tiled_lowrank(rows, C, Rw, Ra, Rg, Rv);
    const bool lowrank_in_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankInRowsMax);
    const bool lowrank_out_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankOutRowsMax);
    const int lr_coop_min_rows = rwkv::vk::caps().coop_mat2 ? 16 : 48;
    const bool use_lowrank_preact =
        tiled || (lowrank_in_fused && lowrank_out_fused && !adapter_present && use_coop_lowrank && rows >= lr_coop_min_rows);

    half* v_use = v_base;
    bool v_done = false;
    bool v1_ready = false;
    const bool lowrank_in_splitk = lowrank_in_fused && use_coop_lowrank && rows >= lr_coop_min_rows;
    if (lowrank_in_splitk && !overlap_rkv) {
      constexpr std::size_t kMinLowrankWsBytes = std::size_t(8) << 20;
      if (lt_workspace.n < kMinLowrankWsBytes) {
        lt_workspace.resize(kMinLowrankWsBytes, "alloc lowrank rank_in splitk workspace");
      }
    }
    void* rank_scratch = overlap_rkv ? static_cast<void*>(hid) : static_cast<void*>(lt_workspace.p);
    const std::size_t rank_bytes = overlap_rkv ? hid_bytes : lt_workspace.n;
    if (rank_in_ready) {
      v1_ready = layer != 0;
    } else if (lowrank_in_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          w1, a1, g1, v1, nullptr, false, weights.coop_f16, use_lowrank_preact,
          lowrank_in_splitk ? rank_scratch : nullptr,
          lowrank_in_splitk ? rank_bytes : 0, group_splits ? &rank_reduce : nullptr, projection);
      v1_ready = true;
    } else if (lowrank_in_fused) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          w1, a1, g1, nullptr, weights.coop_f16, use_lowrank_preact,
          lowrank_in_splitk ? rank_scratch : nullptr,
          lowrank_in_splitk ? rank_bytes : 0, group_splits ? &rank_reduce : nullptr, projection);
    } else {
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if (group_splits) {
      launch_rkv(rank_reduce.pending() ? RkvBarrier::DeferReduction : RkvBarrier::Full);
      rank_reduce.finish(stream);
    }

    if (lowrank_out_fused && layer != 0 && v1_ready) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, false, weights.coop_f16, use_lowrank_preact, projection);
      v_use = v_out;
      v_done = true;
    } else if (lowrank_out_fused) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t),
          w12, a12, g, weights.coop_f16, use_lowrank_preact, projection);
    } else {
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, weights.coop_f16, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer != 0 && !v_done) {
      if (!v1_ready)
        linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
      if (lowrank_out_fused) {
        rwkv7_v3a_linear_t_vres_f16_launch(
            stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_out_launch(stream, weights.coop_f16, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }

    if (T == 1 && !use_wkv32 && !verify) {
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16, r, w12, hp(w.att_w0),
          k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g,
          y2, state.elapsed.p, nullptr, projection);
    } else if (T >= 16 && !use_wkv32 && !verify && weights.coop_f16 &&
               rwkv7_wkv_fp16_chunk_dplr_supported(B, T, H)) {
      rwkv7_wkv_fp16_chunk_dplr_fused_launch(
          stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0),
          k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g,
          y2, /*round_w_sum=*/T > 16);
    } else {
      rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12,
                                  hp(w.att_k_a), k2, neg_kk, kka);
      if (use_wkv32) {
        rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
        rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk, kka, y);
      } else {
        rwkv7_wkv_fp16_seq_w0_launch(
            stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p,
            verify && T > 1 && T <= 16 ? verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr,
            /*round_w_sum=*/T > 16);
      }

      rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k),
                                      hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    }
    // Partials live in lt_workspace only until the next projection.
    const bool fold_split4 = !adapter_present && rows >= 8 && rwkv::vk::caps().coop_mat2 &&
        (rows <= 128 || (T == 1 && rows == 256 && !w.att_output_w->is_quantized() &&
                         !w.ffn_value_w->is_quantized()));
    const bool fold_split2 = T == 1 && !save_prefixes && !adapter_present &&
        rows >= 97 && rows <= 256 && C == 4096 && F == 16384 &&
        rwkv::vk::caps().coop_mat2 && rwkv::vk::caps().cm2_max_wg_size >= 256u &&
        !w.att_output_w->is_quantized() && !w.ffn_value_w->is_quantized();
    const bool defer = fold_split4 || fold_split2;
    SplitKResidual att_parts{}, ffn_parts{};
    if (fold_split2) att_parts.planes = ffn_parts.planes = 2;
    // Attention keeps four planes. Request the FFN's own split count
    // only when the next TimeMix can consume the partials directly.
    // Packed B16 was faster with the standalone reduction.
    if (fold_split4 && T == 1 && rows <= 64 && !(packed && rows == 16) && C == 4096 && F == 16384 &&
        !w.ffn_value_w->is_quantized() && rwkv::vk::caps().cm2_max_wg_size >= 256u)
      ffn_parts.planes = rows <= 32 ? 5 : 2;
    if (packed && fold_split4) {
      // Match the original four 1024-wide K partitions. Layer norm
      // consumes the workspace directly and preserves the pairwise sum.
      lt_workspace.resize(4 * row_elems * sizeof(float), "alloc packed attention partials");
      packed_projection_launch(stream, rows, y2, packed->output, lt_workspace.p, PackedOutput::Partial4);
      att_parts.address = rwkv::vk::bda(lt_workspace.p);
    } else if (packed) {
      packed_projection_launch(stream, rows, y2, packed->output, att_out);
    } else {
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w,
                           lt_workspace, att_out, nullptr, defer ? &att_parts : nullptr);
    }
    miss_add(3, y2, att_out);

    if (T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k),
          x_after_att, mixed, kLnEps, att_parts);
    } else {
      half* norm = save_prefixes ? verify->shifts + (layer * 2 + 1) * row_elems : ln2_out;
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, norm, kLnEps, att_parts.address);
      rwkv7_cmix_mix_launch(stream, B, T, C, norm, shift1, hp(w.ffn_x_k), mixed, !save_prefixes);
    }

    run_ffn(stream, weights, layer, packed, rows, T, adapter_present, sparse_ffn,
            mixed, hid, cmix_out, *workspace, miss_add,
            defer && layer + 1 < dims.layers ? &ffn_parts : nullptr);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (T == 1 && !save_prefixes && B <= 512) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, x_after_att, cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
            hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, xr, xw, xk, xv, xa, xg, kLnEps, ffn_parts);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        if (save_prefixes) xx_next = verify->shifts + (layer + 1) * 2 * row_elems;
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b),
            x_next, xx_next, kLnEps, ffn_parts.address);
      }
      if (verify && (layer == mtp::FirstTap || layer == mtp::SecondTap)) {
        check_cuda(cudaMemcpyAsync(
                       verify->features + (layer == mtp::FirstTap ? 1 : 2) * rows * C,
                       x_next, rows * C * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                   "save MTP tap");
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else if (verify) {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b),
          x_next, final_x, kLnEps);
      check_cuda(cudaMemcpyAsync(verify->features, final_x, rows * C * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream),
                 "save MTP hidden");
    } else {
      rwkv7_v3a_add_last_layer_norm_f16_launch(
          stream, B, T, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b),
          final_x, kLnEps);
    }
  }

  rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  if (embed_in != nullptr && embed_in->d_hidden_out != nullptr) {
    check_cuda(cudaMemcpyAsync(embed_in->d_hidden_out, final_x,
                               static_cast<std::size_t>(output_rows) * C * sizeof(half),
                               cudaMemcpyDeviceToDevice, stream),
               "copy backend hidden out");
  }
  if (projection_cache) {
    packed_projection_launch(stream, output_rows, final_x, projection_cache->head, out.values.p, PackedOutput::Float);
  } else if (use_f32_head && weights.head_w->is_int8()) {
    rwkv7_w8a16_linear_f32_launch(
        stream, output_rows, C, V, final_x, weights.head_w->i8.p,
        reinterpret_cast<const half*>(weights.head_w->scale.p),
        weights.head_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK,
        out.values.p, lt_workspace.p, lt_workspace.n);
  } else if (use_f32_head) {
    rwkv7_v3a_linear_f16_orig_f32out_launch(
        stream, output_rows, C, V, final_x, hp(weights.head_w),
        lt_workspace.p, lt_workspace.n, out.values.p);
  } else {
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::Head, output_rows, C, V, final_x,
                         weights.head_w, lt_workspace, logits_f16);
    rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out.values.p,
                               static_cast<std::size_t>(output_rows) * V);
  }
  // The first eager chunk may grow scratch buffers. Record their final
  // addresses so the very next identical chunk is ready for capture.
  if (chunk && !capturing_gid) {
    chunk->key.lt_p = lt_workspace.p;
    chunk->key.lt_n = lt_workspace.n;
    chunk->key.sparse_partials = workspace->sparse_partials.p;
  }
  if (capturing_gid != 0) {
    const bool ok = rwkv::vk::graph_end_capture(stream, capturing_gid);
    if (ok && lt_workspace.p == pre_lt_p && lt_workspace.n == pre_lt_n &&
        workspace->sparse_partials.p == graph_key.sparse_partials) {
      rwkv::vk::graph_update_buffer(
          capturing_gid, workspace->dev_token_ids.p, host_ids_ptr,
          static_cast<std::size_t>(rows) * sizeof(std::int32_t));
      if (rwkv::vk::graph_replay(stream, capturing_gid)) {
        if (chunk) chunk->id = capturing_gid;
        else vk_graph_cache().store(graph_key, capturing_gid);
        capturing_gid = 0;
      }
    }
    if (capturing_gid) {
      if (ok) rwkv::vk::graph_destroy(capturing_gid);
      if (chunk) chunk->failed = true;
      else vk_graph_cache().mark_failed(graph_key);
      // Re-run eagerly since capture was invalidated (marked failed to prevent recursion).
      run_backend_forward(cache, weights, token_batches, use_wkv32, cmix_sparse, state, out,
                          embed_in, sync_stream, verify);
      return;
    }
  }
  if (sync_stream) {
    check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
    if (T == 1 && decode_ws_cached) cache.release(std::move(decode_ws));
  }
}

void run_backend_forward_indexed_decode(
    const VulkanWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<std::int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
    if (state.adapter_cold) state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  const int B = static_cast<int>(token_batch.size());
  if (B <= 0 || static_cast<int>(slot_indices.size()) != B)
    throw std::runtime_error("indexed decode batch/slot size mismatch");
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32)
    throw std::runtime_error("indexed decode state invalid or precision mismatch");
  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;
  for (int i = 0; i < B; ++i) {
    if (token_batch[static_cast<std::size_t>(i)] < 0 || token_batch[static_cast<std::size_t>(i)] >= V)
      throw std::runtime_error("token id out of range");
  }
  validate_slots(slot_indices, S);

  if (!out.backend_workspace) out.backend_workspace = std::make_shared<ForwardWorkspace>();
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const cudaStream_t stream = workspace->stream;

  RowAdapters* row_adapters = state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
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
      workspace->uniform_adapter_table.resize(table.size(), "uniform adapter table");
      check_cuda(cudaMemcpyAsync(workspace->uniform_adapter_table.p, table.data(),
                                 table.size() * sizeof(rwkv7_miss::Linear),
                                 cudaMemcpyHostToDevice, stream),
                 "upload uniform adapter table");
      check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }

  const int rows = B;
  const int output_rows = B;
  const bool sparse_ffn = sparse_enabled(cmix_sparse, rows, C, F);

  const auto* projection_cache = !packed_adapters && !uniform_adapter ? weights.decode_cache(rows) : nullptr;
  // Fragment loads read a full 16-row input. Reserve private padding
  // for R, K, V, FFN mixed input and the vocabulary input. Only real
  // rows are stored. Other routes keep the original arena layout.
  const std::size_t pad = projection_cache && rows >= 8 ? std::size_t(16 - rows) * C : 0;
  auto& arena = workspace->arena;
  arena.allocate(5 * pad + static_cast<std::size_t>(rows) * C * 21 +
                 static_cast<std::size_t>(output_rows) * C +
                 static_cast<std::size_t>(rows) * F +
                 static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                 static_cast<std::size_t>(output_rows) * V);
  auto& lt_workspace = workspace->lt;

  const std::size_t meta_cap = std::max<std::size_t>(static_cast<std::size_t>(B), 256);
  workspace->d_tokens.resize(meta_cap, "alloc indexed decode d_tokens");
  workspace->d_slot_indices.resize(meta_cap, "alloc indexed decode d_slot_indices");

  auto& hmeta = workspace->host_meta[workspace->meta_slot++ & 1];
  hmeta.resize(static_cast<std::size_t>(B) * 2 * sizeof(std::int32_t));
  auto* h_tokens = reinterpret_cast<std::int32_t*>(hmeta.p);
  auto* h_slots = h_tokens + B;
  for (int i = 0; i < B; ++i) {
    h_tokens[i] = static_cast<std::int32_t>(token_batch[static_cast<std::size_t>(i)]);
    h_slots[i] = slot_indices[static_cast<std::size_t>(i)];
  }

  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  half* x0 = arena.take(row_elems, "x0");
  half* x1 = arena.take(row_elems, "x1");
  half* xx0 = arena.take(row_elems, "xx0");
  half* xx1 = arena.take(row_elems, "xx1");
  half* xr = arena.take(row_elems + pad, "xr");
  half* xw = arena.take(row_elems, "xw");
  half* xk = arena.take(row_elems + pad, "xk");
  half* xv = arena.take(row_elems + pad, "xv");
  half* xa = arena.take(row_elems, "xa");
  half* xg = arena.take(row_elems, "xg");
  half* r = arena.take(row_elems, "r");
  half* k = arena.take(row_elems + pad, "k");  // Also used as mixed.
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
  half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C + pad, "final_x");
  half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

  out.rows = S;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(S) * V, "alloc indexed decode logits pool");

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  const bool graph_eligible =
#ifdef __APPLE__
      !metal_forward(weights, rows) && !rwkv::vk::graph_is_capturing(stream) &&
#endif
      use_gpu_emb && !packed_adapters && !uniform_adapter &&
      rwkv::vk::graphs_enabled() && !rwkv::vk::profile_enabled();
  std::uint64_t capturing_gid = 0;
  VkGraphKey graph_key;
  const unsigned char* pre_lt_p = lt_workspace.p;
  const std::size_t pre_lt_n = lt_workspace.n;
  if (graph_eligible) {
    graph_key.stream = stream;
    graph_key.kind = 1;
    graph_key.weights_ptr = &weights;
    graph_key.B = B;
    graph_key.T = 1;
    graph_key.S = S;
    graph_key.use_wkv32 = use_wkv32;
    graph_key.sparse_ffn = sparse_ffn;
    graph_key.use_sparse_partials = sparse_partials_enabled(rows);
    graph_key.use_f32_head = false;
    graph_key.d_tokens = workspace->d_tokens.p;
    graph_key.d_slots = workspace->d_slot_indices.p;
    graph_key.emb = weights.gpu_emb_ln0_f16.p;
    graph_key.x0 = x0;
    graph_key.shift = state.shift.p;
    graph_key.wkv = use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                              : static_cast<const void*>(state.wkv_state.p);
    graph_key.elapsed = state.elapsed.p;
    graph_key.out_values = out.values.p;
    graph_key.sparse_partials = workspace->sparse_partials.p;
    graph_key.lt_p = lt_workspace.p;
    graph_key.lt_n = lt_workspace.n;
    const std::uint64_t gid = vk_graph_cache().lookup(graph_key);
    if (gid != 0) {
      rwkv::vk::graph_update_buffer(
          gid, workspace->d_tokens.p, h_tokens,
          static_cast<std::size_t>(B) * sizeof(std::int32_t));
      rwkv::vk::graph_update_buffer(
          gid, workspace->d_slot_indices.p, h_slots,
          static_cast<std::size_t>(B) * sizeof(std::int32_t));
      if (rwkv::vk::graph_replay(stream, gid)) {
        if (sync_stream) {
          check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
        }
        return;
      }
      vk_graph_cache().erase(graph_key);
    }
    if (vk_graph_cache().should_capture(graph_key)) {
      if (!rwkv::vk::graph_begin_capture(stream, &capturing_gid)) {
        capturing_gid = 0;
      }
    }
  }
  if (capturing_gid == 0) {
    check_cuda(cudaMemcpyAsync(workspace->d_tokens.p, h_tokens,
                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload indexed decode tokens");
    check_cuda(cudaMemcpyAsync(workspace->d_slot_indices.p, h_slots,
                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream),
               "upload indexed decode slots");
  }

  if (use_gpu_emb) {
    rwkv7_v4_gather_emb_f16_launch(stream, B, C, workspace->d_tokens.p, weights.gpu_emb_ln0_f16.p, x0);
  } else {
    const std::size_t host_x_bytes = static_cast<std::size_t>(B) * C * sizeof(std::uint16_t);
    workspace->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(workspace->host_x.p);
    for (int i = 0; i < B; ++i) {
      const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
      std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
    }
    check_cuda(cudaMemcpyAsync(x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy indexed decode emb rows");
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
    const auto* packed = projection_cache ? &projection_cache->layers[layer] : nullptr;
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
      workspace->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank), "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, row_slot, table,
                               input, output, workspace->adapter_latent.p, relu2_input);
    };

    const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
    const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
    const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
    const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = use_wkv32 ? nullptr : state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
    float* layer_state32 = use_wkv32 ? state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N : nullptr;

    if (!pre_mix_ready) {
      rwkv7_tmix_mix6_indexed_launch(
          stream, B, C, xx_cur, shift0, workspace->d_slot_indices.p,
          hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
          hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
          xr, xw, xk, xv, xa, xg);
    } else {
      pre_mix_ready = false;
    }

    const bool adapter_present = packed_adapters || uniform_adapter != nullptr;
    const std::size_t hid_bytes = static_cast<std::size_t>(rows) * F * sizeof(half);
    const bool overlap_rkv = !adapter_present && weights.coop_f16 && rwkv::vk::caps().coop_mat2 &&
        direct_rkv_first(w, rows, C) && rank_scratch_fits(rows, Rw + Ra + Rg + Rv, hid_bytes);
    if (packed) {
      packed_rkv_launch(stream, rows, xr, xk, xv, packed->rkv, r, k, v_base, overlap_rkv);
    } else if (!adapter_present) {
      linear_rkv_weight_launch(stream, weights.coop_f16, rows, C, C, xr, xk, xv,
                               w.att_receptance_w, w.att_key_w, w.att_value_w,
                               lt_workspace, r, k, v_base,
                               overlap_rkv ? RkvBarrier::DeferOutput : RkvBarrier::Full);
    } else {
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
      miss_add(0, xr, r);
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
      miss_add(1, xk, k);
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
      miss_add(2, xv, v_base);
    }

    const bool use_coop_lowrank = weights.coop_f16 && rwkv::vk::caps().coop_f16;
    const bool tiled = tiled_lowrank(rows, C, Rw, Ra, Rg, Rv);
    const bool lowrank_in_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankInRowsMax);
    const bool lowrank_out_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankOutRowsMax);
    const int lr_coop_min_rows = rwkv::vk::caps().coop_mat2 ? 16 : 48;
    const bool use_lowrank_preact =
        tiled || (lowrank_in_fused && lowrank_out_fused && !adapter_present && use_coop_lowrank && rows >= lr_coop_min_rows);

    half* v_use = v_base;
    bool v_done = false;
    bool v1_ready = false;
    const bool lowrank_in_splitk = lowrank_in_fused && use_coop_lowrank && rows >= lr_coop_min_rows;
    if (lowrank_in_splitk && !overlap_rkv) {
      constexpr std::size_t kMinLowrankWsBytes = std::size_t(8) << 20;
      if (lt_workspace.n < kMinLowrankWsBytes) {
        lt_workspace.resize(kMinLowrankWsBytes, "alloc lowrank rank_in splitk workspace");
      }
    }
    void* rank_scratch = overlap_rkv ? static_cast<void*>(hid) : static_cast<void*>(lt_workspace.p);
    const std::size_t rank_bytes = overlap_rkv ? hid_bytes : lt_workspace.n;
    if (lowrank_in_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          w1, a1, g1, v1, nullptr, false, weights.coop_f16, use_lowrank_preact,
          lowrank_in_splitk ? rank_scratch : nullptr,
          lowrank_in_splitk ? rank_bytes : 0);
      v1_ready = true;
    } else if (lowrank_in_fused) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          w1, a1, g1, nullptr, weights.coop_f16, use_lowrank_preact,
          lowrank_in_splitk ? rank_scratch : nullptr,
          lowrank_in_splitk ? rank_bytes : 0);
    } else {
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if (lowrank_out_fused && layer != 0 && v1_ready) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, false, weights.coop_f16, use_lowrank_preact);
      v_use = v_out;
      v_done = true;
    } else if (lowrank_out_fused) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t),
          w12, a12, g, weights.coop_f16, use_lowrank_preact);
    } else {
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, weights.coop_f16, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream), "copy v_first");
    } else if (!v_done) {
      if (!v1_ready)
        linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
      if (lowrank_out_fused) {
        rwkv7_v3a_linear_t_vres_f16_launch(
            stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_out_launch(stream, weights.coop_f16, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, 1, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }

    if (!use_wkv32) {
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16, r, w12, hp(w.att_w0),
          k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g,
          y2, state.elapsed.p, workspace->d_slot_indices.p,
          w.att_output_w->is_int8() ? DecodeProjection::W8 : DecodeProjection::Standard);
    } else {
      rwkv7_tmix_kk_a_gate_launch(stream, B, 1, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12,
                                  hp(w.att_k_a), k2, neg_kk, kka);
      rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
      rwkv7_wkv_fp32io16_indexed_launch(
          stream, B, C, H, layer_state32, workspace->d_slot_indices.p,
          r, w_raw, k2, v_use, neg_kk, kka, y);
      rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, 1, C, H, y, r, k2, v_use, hp(w.att_r_k),
                                      hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    }
    if (packed && rows <= 7) {
      packed_projection_launch(stream, rows, y2, packed->output, att_out);
    } else {
      linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace, att_out);
    }
    miss_add(3, y2, att_out);

    rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
        stream, rows, C, x_cur, att_out, shift1, workspace->d_slot_indices.p,
        hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps);

    run_ffn(stream, weights, layer, packed, rows, /*tokens_per_row=*/1, adapter_present, sparse_ffn,
            mixed, hid, cmix_out, *workspace, miss_add, nullptr);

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
            stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else {
      rwkv7_v3a_add_last_layer_norm_f16_launch(
          stream, B, 1, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
    }
  }

  rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, workspace->d_slot_indices.p, 1, B);
  if (projection_cache) {
    packed_projection_launch(stream, output_rows, final_x, projection_cache->head, logits_f16);
  } else {
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::Head, output_rows, C, V, final_x,
                         weights.head_w, lt_workspace, logits_f16);
  }
  rwkv7_v4_f16_to_f32_indexed_launch(stream, output_rows, V, logits_f16, out.values.p, workspace->d_slot_indices.p);
  if (capturing_gid != 0) {
    const bool ok = rwkv::vk::graph_end_capture(stream, capturing_gid);
    if (ok && lt_workspace.p == pre_lt_p && lt_workspace.n == pre_lt_n &&
        workspace->sparse_partials.p == graph_key.sparse_partials) {
      vk_graph_cache().store(graph_key, capturing_gid);
      rwkv::vk::graph_update_buffer(
          capturing_gid, workspace->d_tokens.p, h_tokens,
          static_cast<std::size_t>(B) * sizeof(std::int32_t));
      rwkv::vk::graph_update_buffer(
          capturing_gid, workspace->d_slot_indices.p, h_slots,
          static_cast<std::size_t>(B) * sizeof(std::int32_t));
      (void)rwkv::vk::graph_replay(stream, capturing_gid);
    } else {
      if (ok) rwkv::vk::graph_destroy(capturing_gid);
      vk_graph_cache().mark_failed(graph_key);
      run_backend_forward_indexed_decode(
          weights, token_batch, slot_indices, use_wkv32, cmix_sparse, state, out, sync_stream);
      return;
    }
  }
  if (sync_stream) {
    check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
  }
}

void run_backend_forward_varlen(
    const VulkanWeights& weights,
    const VarlenForwardBatch& batch,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
    if (state.adapter_cold) state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
  const int total_tokens = static_cast<int>(batch.tokens.size());
  const int num_seqs = static_cast<int>(batch.slot_indices.size());
  if (total_tokens <= 0 || num_seqs <= 0 ||
      static_cast<int>(batch.cu_seqlens.size()) != num_seqs + 1 ||
      batch.cu_seqlens.front() != 0 || batch.cu_seqlens.back() != total_tokens)
    throw std::runtime_error("invalid varlen batch metadata");
  if (batch.num_decode_seqs < 0 || batch.num_decode_seqs > num_seqs)
    throw std::runtime_error("invalid varlen num_decode_seqs");
  const int num_outputs = static_cast<int>(batch.output_seqs.size());
  const bool scattered_outputs = !batch.output_slots.empty();
  if (scattered_outputs && static_cast<int>(batch.output_slots.size()) != num_outputs)
    throw std::runtime_error("varlen output_seqs/output_slots mismatch");
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32)
    throw std::runtime_error("varlen state invalid or precision mismatch");

  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;
  for (int i = 0; i < total_tokens; ++i) {
    if (batch.tokens[static_cast<std::size_t>(i)] < 0 || batch.tokens[static_cast<std::size_t>(i)] >= V)
      throw std::runtime_error("varlen token id out of range");
  }
  validate_slots(batch.slot_indices, S);
  if (scattered_outputs) validate_slots(batch.output_slots, S);
  int max_prefill_len = 0;
  for (int s = 0; s < num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    if (end <= start || end > total_tokens) throw std::runtime_error("invalid varlen sequence boundary");
    const int len = end - start;
    if (s < batch.num_decode_seqs) {
      if (len != 1 || start != s) throw std::runtime_error("varlen decode prefix must have length 1");
    } else if (len > max_prefill_len) {
      max_prefill_len = len;
    }
  }

  if (!out.backend_workspace) out.backend_workspace = std::make_shared<ForwardWorkspace>();
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const cudaStream_t stream = workspace->stream;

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
      workspace->uniform_adapter_table.resize(table.size(), "uniform adapter table");
      check_cuda(cudaMemcpyAsync(workspace->uniform_adapter_table.p, table.data(),
                                 table.size() * sizeof(rwkv7_miss::Linear),
                                 cudaMemcpyHostToDevice, stream),
                 "upload uniform adapter table");
      check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
      workspace->uniform_adapter_hash = table_hash;
      workspace->uniform_adapter_valid = true;
    }
  }

  const int align = 16;
  const int rows = (total_tokens <= 8) ? total_tokens : ((total_tokens + align - 1) & ~(align - 1));
  const int output_rows = std::max(1, num_outputs);
  const bool sparse_ffn = sparse_enabled(cmix_sparse, rows, C, F);

  workspace->varlen_arena.allocate(static_cast<std::size_t>(rows) * C * 21 +
                                   static_cast<std::size_t>(output_rows) * C +
                                   static_cast<std::size_t>(rows) * F +
                                   static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                                   static_cast<std::size_t>(output_rows) * V);
  HalfArena& arena = workspace->varlen_arena;
  auto& lt_workspace = workspace->lt;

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
  hmeta.resize((n_tok + n_cu + n_seq + n_tok + n_seq + n_out + n_out) * sizeof(std::int32_t));
  auto* h_tokens = reinterpret_cast<std::int32_t*>(hmeta.p);
  auto* h_cu = h_tokens + n_tok;
  auto* h_slots = h_cu + n_cu;
  auto* h_prev_slot = h_slots + n_seq;
  auto* h_last_tok = h_prev_slot + n_tok;
  auto* h_out_tok = h_last_tok + n_seq;
  auto* h_out_slots = h_out_tok + n_out;

  for (int i = 0; i < total_tokens; ++i)
    h_tokens[i] = static_cast<std::int32_t>(batch.tokens[static_cast<std::size_t>(i)]);
  for (int i = total_tokens; i < rows; ++i) {
    h_tokens[i] = 0;
    h_prev_slot[i] = -1;
  }
  for (int s = 0; s <= num_seqs; ++s)
    h_cu[s] = batch.cu_seqlens[static_cast<std::size_t>(s)];
  for (int s = 0; s < num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    const int slot = batch.slot_indices[static_cast<std::size_t>(s)];
    h_slots[s] = slot;
    h_last_tok[s] = end - 1;
    h_prev_slot[start] = slot;
    for (int t = start + 1; t < end; ++t) h_prev_slot[t] = -1;
  }
  for (int i = 0; i < num_outputs; ++i) {
    const int seq = batch.output_seqs[static_cast<std::size_t>(i)];
    if (seq < 0 || seq >= num_seqs) throw std::runtime_error("varlen output_seq out of range");
    h_out_tok[i] = batch.cu_seqlens[static_cast<std::size_t>(seq + 1)] - 1;
    h_out_slots[i] = scattered_outputs ? batch.output_slots[static_cast<std::size_t>(i)] : i;
  }

  check_cuda(cudaMemcpyAsync(workspace->v_tokens.p, h_tokens, n_tok * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen tokens");
  check_cuda(cudaMemcpyAsync(workspace->d_cu_seqlens.p, h_cu, n_cu * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen cu_seqlens");
  check_cuda(cudaMemcpyAsync(workspace->v_slot_indices.p, h_slots, n_seq * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen slots");
  check_cuda(cudaMemcpyAsync(workspace->d_token_prev_slot.p, h_prev_slot, n_tok * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen prev_slot");
  check_cuda(cudaMemcpyAsync(workspace->d_seq_last_tok.p, h_last_tok, n_seq * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen last_tok");
  if (num_outputs > 0) {
    check_cuda(cudaMemcpyAsync(workspace->d_output_tok_indices.p, h_out_tok, static_cast<std::size_t>(num_outputs) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen out_tok");
    check_cuda(cudaMemcpyAsync(workspace->d_output_slots.p, h_out_slots, static_cast<std::size_t>(num_outputs) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "upload varlen out_slots");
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
    rwkv7_v4_gather_emb_f16_launch(stream, rows, C, workspace->v_tokens.p, weights.gpu_emb_ln0_f16.p, x0);
  } else {
    const std::size_t host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    workspace->host_x.resize(host_x_bytes);
    auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(workspace->host_x.p);
    for (int i = 0; i < rows; ++i) {
      const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(h_tokens[i]) * C;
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
      if (!uniform_present[index]) return;
      const rwkv7_miss::Linear* table = workspace->uniform_adapter_table.p + index;
      const int max_rank = uniform_max_rank;
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      workspace->adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in, max_rank), "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in, out_features, max_rank, nullptr, table,
                               input, output, workspace->adapter_latent.p, relu2_input);
    };

    const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
    const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
    const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
    const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = use_wkv32 ? nullptr : state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
    float* layer_state32 = use_wkv32 ? state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N : nullptr;

    rwkv7_tmix_mix6_varlen_launch(
        stream, rows, num_seqs, C, xx_cur, shift0,
        workspace->d_token_prev_slot.p, workspace->d_seq_last_tok.p, workspace->v_slot_indices.p,
        hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
        hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
        xr, xw, xk, xv, xa, xg);

    linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace, r);
    miss_add(0, xr, r);
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace, k);
    miss_add(1, xk, k);
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace, v_base);
    miss_add(2, xv, v_base);

    const bool use_coop_lowrank = weights.coop_f16 && rwkv::vk::caps().coop_f16;
    const bool tiled = tiled_lowrank(rows, C, Rw, Ra, Rg, Rv);
    const bool lowrank_in_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankInRowsMax);
    const bool lowrank_out_fused = (C >= kLowrankFusedMinC) && (tiled || use_coop_lowrank || rows <= kVkLowrankOutRowsMax);

    half* v_use = v_base;
    bool v_done = false;
    bool v1_ready = false;
    if (lowrank_in_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          w1, a1, g1, v1, nullptr, false, weights.coop_f16, tiled);
      v1_ready = true;
    } else if (lowrank_in_fused) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, xw, xa, xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          w1, a1, g1, nullptr, weights.coop_f16, tiled);
    } else {
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
      linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
    }

    if (lowrank_out_fused && layer != 0 && v1_ready) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          v_base, v_first, hp(w.att_v0), w12, a12, g, v_out, false, weights.coop_f16, tiled);
      v_use = v_out;
      v_done = true;
    } else if (lowrank_out_fused) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, w1, a1, g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t),
          w12, a12, g, weights.coop_f16, tiled);
    } else {
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
      linear_rank_out_launch(stream, weights.coop_f16, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
      linear_rank_out_act_launch(stream, weights.coop_f16, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half),
                                 cudaMemcpyDeviceToDevice, stream), "copy v_first");
    } else if (!v_done) {
      if (!v1_ready)
        linear_rank_in_launch(stream, weights.coop_f16, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
      if (lowrank_out_fused) {
        rwkv7_v3a_linear_t_vres_f16_launch(
            stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out);
      } else {
        linear_rank_out_launch(stream, weights.coop_f16, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
        rwkv7_tmix_vres_gate_launch(stream, 1, rows, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
      }
      v_use = v_out;
    }

    rwkv7_tmix_kk_a_gate_launch(stream, 1, rows, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12,
                                hp(w.att_k_a), k2, neg_kk, kka);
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

    rwkv7_tmix_lnx_rkvres_xg_launch(stream, 1, rows, C, H, y, r, k2, v_use, hp(w.att_r_k),
                                    hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace, att_out);
    miss_add(3, y2, att_out);

    rwkv7_v3a_add_layer_norm_f16_launch(
        stream, rows, C, x_cur, att_out, hp(w.ln2_w), hp(w.ln2_b), x_after_att, ln2_out, kLnEps);
    rwkv7_cmix_mix_varlen_launch(
        stream, rows, num_seqs, C, ln2_out, shift1,
        workspace->d_token_prev_slot.p, workspace->d_seq_last_tok.p, workspace->v_slot_indices.p,
        hp(w.ffn_x_k), mixed);

    // Varlen keeps its unfused key projection, using the same padded
    // row count as CUDA for the per-layer threshold.
    run_ffn(stream, weights, layer, nullptr, rows, /*tokens_per_row=*/0,
            uniform_adapter != nullptr, sparse_ffn, mixed, hid, cmix_out, *workspace, miss_add, nullptr);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else if (num_outputs > 0) {
      rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
          stream, num_outputs, C, x_after_att, cmix_out, workspace->d_output_tok_indices.p,
          hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps);
    }
  }

  rwkv7_v3a_advance_i32_varlen_launch(
      stream, state.elapsed.p, workspace->v_slot_indices.p, workspace->d_cu_seqlens.p, num_seqs);

  if (num_outputs > 0) {
    linear_weight_launch(stream, weights.coop_f16, LinearGroup::Head, num_outputs, C, V, final_x,
                         weights.head_w, lt_workspace, logits_f16);
    rwkv7_v4_f16_to_f32_indexed_launch(
        stream, num_outputs, V, logits_f16, out.values.p, workspace->d_output_slots.p);
  }
  if (sync_stream) {
    check_cuda(cudaStreamSynchronize(stream), "sync varlen stream");
  }
}

void sync_backend_workspace(const DeviceLogits& out) {
  if (!out.backend_workspace) return;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  if (workspace && workspace->stream != nullptr) {
    check_cuda(cudaStreamSynchronize(workspace->stream), "sync backend stream");
  }
}

cudaStream_t backend_workspace_stream(const DeviceLogits& out) {
  if (!out.backend_workspace) return nullptr;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  return workspace ? workspace->stream : nullptr;
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto ws = std::static_pointer_cast<ForwardWorkspace>(workspace);
  return {(ws->arena.storage.n + ws->varlen_arena.storage.n + ws->sparse_partials.n) * sizeof(half), ws->lt.n};
}

}  // namespace rwkv7_server::modeling
