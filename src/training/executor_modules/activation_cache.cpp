#include "executor_impl.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace rwkv_bf16_training {

void Executor::Impl::reserve_sequence(int tokens) {
  if (tokens < 1)
    throw std::invalid_argument("reserve_sequence needs positive tokens");
  const int typ_chunks =
      std::min(1 + (tokens - 1) / chunk, std::max(8, 18432 / chunk));
  const size_t est_rows = std::min<size_t>(size_t(tokens) * size_t(B), 262144);
  ensure_window_pool(typ_chunks, est_rows);
}
size_t Executor::Impl::stride1_row_capacity() const {
  const size_t slots_s1 = size_t(std::max(1, L - 1));
  return std::min(win_dout_cap, win_slot_rows / slots_s1);
}

void Executor::Impl::reserve_coarse_checkpoints(int count) {
  if (checkpoints.size() < size_t(count)) {
    checkpoints.resize(count);
    shift_checkpoints.resize(count);
  }
  for (int j = 0; j < count; ++j) {
    checkpoints[j].resize(states, "WKV coarse window checkpoint");
    shift_checkpoints[j].resize(shift_count, "shift coarse window checkpoint");
  }
}

void Executor::Impl::ensure_window_pool(int needed_chunks, size_t needed_rows) {
  needed_chunks = std::max(1, needed_chunks);
  needed_rows = std::max<size_t>(size_t(capacity), needed_rows);
  const size_t slots_s2 = size_t(std::max(1, (L - 1) / 2));
  const size_t cur_max_rows = std::min(win_dout_cap, win_slot_rows / slots_s2);
  if (needed_chunks <= win_chunk_cap && needed_rows <= cur_max_rows)
    return;

  const size_t dout_bytes_per_row = C * sizeof(bf16) + 1;
  const size_t bytes_per_chunk = states * sizeof(float) +
                                 shift_count * sizeof(bf16) +
                                 size_t(B + 1) * sizeof(int);

  const int old_chunk_cap = win_chunk_cap;
  const size_t old_dout_cap = win_dout_cap;
  win_chunk_cap = 0;
  win_dout_cap = win_slot_rows = 0;
  x_window = DeviceBuffer<bf16>{};
  d_out_window = DeviceBuffer<bf16>{};
  win_doc_start = DeviceBuffer<uint8_t>{};
  win_wkv_init = DeviceBuffer<float>{};
  win_shift_init = DeviceBuffer<bf16>{};
  win_offsets = DeviceBuffer<int>{};

  size_t free_b = 0, total_b = 0;
  gpu_check(cudaMemGetInfo(&free_b, &total_b), "query VRAM for window pool");
  size_t safety_reserve = std::max<size_t>(size_t(7) << 29, total_b / 28);
  if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB")) {
    if (*res_env)
      safety_reserve = std::max<size_t>(
          safety_reserve, static_cast<size_t>(std::stoull(res_env)) << 20);
  }
  const size_t budget_b =
      free_b > safety_reserve ? (free_b - safety_reserve) : 0;

  const int max_afford_chunks = std::max(
      1, int((budget_b * 2 / 5) / (bytes_per_chunk ? bytes_per_chunk : 1)));
#ifdef RWKV_USE_HIP
  constexpr int chunk_limit = 128;
#else
  constexpr int chunk_limit = 56;
#endif
  const int target_chunks =
      std::max(1, std::min(std::max(old_chunk_cap, needed_chunks),
                           std::min(max_afford_chunks, chunk_limit)));
  const size_t chunk_bytes = size_t(target_chunks) * bytes_per_chunk;
  const size_t rem_after_chunks =
      budget_b > chunk_bytes ? (budget_b - chunk_bytes) : 0;

  // Allocate d_out + doc_start up to 327,680 rows (~2.5 GiB) and dedicate all
  // remaining VRAM to x_window so stride=1 covers ~200k+ rows and stride=2
  // covers ~327k+ rows in a single 1-pass window (even on 80G H100!).
  const size_t max_dout_afford = std::max<size_t>(
      size_t(capacity),
      rem_after_chunks / (dout_bytes_per_row + slots_s2 * C * sizeof(bf16)));
  const size_t target_dout = std::max<size_t>(
      size_t(capacity),
      std::min(std::max(needed_rows, old_dout_cap), max_dout_afford));
  const size_t dout_bytes = target_dout * dout_bytes_per_row;
  const size_t x_budget =
      rem_after_chunks > dout_bytes ? (rem_after_chunks - dout_bytes) : 0;
  const size_t slots_s1 = size_t(std::max(1, L - 1));
  const size_t max_slot_afford = std::max<size_t>(
      slots_s1 * size_t(capacity), x_budget / (size_t(C) * sizeof(bf16)));
  const size_t target_slot_rows =
      std::min(max_slot_afford, slots_s1 * target_dout);

  DeviceBuffer<bf16> x, dout, shifts;
  DeviceBuffer<uint8_t> starts;
  DeviceBuffer<float> wkv;
  DeviceBuffer<int> offsets;
  x.resize(target_slot_rows * C, "window layer-input x pool");
  dout.resize(target_dout * C, "window head d_out pool");
  starts.resize(target_dout, "window doc_start pool");
  wkv.resize(size_t(target_chunks) * states, "window layer WKV initial states");
  shifts.resize(size_t(target_chunks) * shift_count,
                "window layer incoming shifts");
  offsets.resize(size_t(target_chunks) * (B + 1), "window packed offsets");

  x_window = std::move(x);
  d_out_window = std::move(dout);
  win_doc_start = std::move(starts);
  win_wkv_init = std::move(wkv);
  win_shift_init = std::move(shifts);
  win_offsets = std::move(offsets);
  win_chunk_cap = target_chunks;
  win_dout_cap = target_dout;
  win_slot_rows = target_slot_rows;
}

void Executor::Impl::assign_tape_activations(BlockTapeView &dst,
                                             const BlockTapeView &src) {
  const auto saved_miss = dst.miss_reduced;
  bf16 *const saved_nora_in = dst.nora_input;
  float *const saved_nora_ds = dst.nora_ds;
  const float *const saved_doc_init = dst.doc_initial_state;
  dst = src;
  dst.miss_reduced = saved_miss;
  dst.nora_input = saved_nora_in;
  dst.nora_ds = saved_nora_ds;
  dst.doc_initial_state = saved_doc_init;
}

void Executor::Impl::ensure_aux_tape() {
  if (aux_allocated || L <= 1)
    return;
  aux_wkv_tape.resize(wkv_tape_elements({B, chunk, H, 64}),
                      "aux WKV replay tape");
  aux_owned.allocate(capacity, proto_weights, first.p, aux_wkv_tape.p,
                     aux_wkv_tape.n, true);
  aux_allocated = true;
}

void Executor::Impl::bind_window_tapes(int x_stride) {
  for (int l = 0; l < L; ++l) {
    const bool use_aux = (x_stride == 2) && (L > 1) && ((l & 1) != 0);
    assign_tape_activations(tapes[l],
                            use_aux ? aux_owned.view : shared_owned.view);
    tapes[l].nora_att_shift =
        replay_shifts.p + (use_aux ? size_t(2) * B * C : 0);
    tapes[l].nora_ffn_shift =
        replay_shifts.p + (use_aux ? size_t(3) * B * C : size_t(B) * C);
  }
}

void Executor::Impl::ensure_selective_cache(int rows) {
  if (selective_initialized || L <= 0)
    return;
  selective_initialized = true;
  int req = -1; // -1 = auto
  if (const char *env = std::getenv("RWKV_SELECTIVE_CACHE_LAYERS");
      env && *env) {
    const std::string val(env);
    if (val == "0" || val == "off" || val == "false")
      return;
    if (val != "auto")
      req = std::max(0, std::atoi(env));
    if (req == 0)
      return;
  }
  bool allow_wkv_cache = true;
  if (const char *env = std::getenv("RWKV_SELECTIVE_WKV_CACHE");
      env && *env) {
    const std::string val(env);
    if (val == "0" || val == "off" || val == "false")
      allow_wkv_cache = false;
  }
  int row_cap = std::min(capacity, std::max(chunk, rows));
  if (row_cap <= 0)
    return;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
    return;
  // Keep generous VRAM headroom (>= 6 GiB or 10% total VRAM) for cuBLASLt /
  // hipBLASLt workspaces, NCCL/RCCL buffers, and dynamic peak allocations.
  size_t min_free = std::max<size_t>(6ULL << 30, total_b / 10);
  if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB");
      res_env && *res_env) {
    min_free = std::max<size_t>(
        min_free, static_cast<size_t>(std::stoull(res_env)) << 20);
  }
  auto per_layer_act_bytes = [&](int rcap) -> size_t {
    const size_t bf16_elems =
        size_t(rcap) *
            (size_t(24) * C + size_t(proto_weights.ffn) +
             size_t(proto_weights.rank_w) + size_t(proto_weights.rank_g)) +
        size_t(2) * B * C;
    return bf16_elems * sizeof(bf16) + size_t(B) * lane * sizeof(float);
  };
  if (const char *row_env = std::getenv("RWKV_SELECTIVE_CACHE_ROWS");
      row_env && *row_env) {
    const int custom_rows = std::atoi(row_env);
    if (custom_rows > 0)
      row_cap = std::min(capacity, custom_rows);
  } else if (B > 1 && capacity > row_cap && free_b > min_free) {
    // Size row_cap to full packed capacity when VRAM comfortably fits at least
    // 8 layers, avoiding cache misses when later packed batches exceed step 1.
    const size_t full_per_layer = per_layer_act_bytes(capacity);
    if (full_per_layer > 0 &&
        (free_b - min_free) >= size_t(std::min(L, 8)) * full_per_layer) {
      row_cap = capacity;
    }
  }
  const size_t per_layer_b = per_layer_act_bytes(row_cap);
  if (per_layer_b == 0 || free_b <= min_free + per_layer_b)
    return;
  const size_t budget_b = free_b - min_free;
  const int afford = int(budget_b / per_layer_b);
  const int target =
      (req > 0) ? std::min({req, afford, L}) : std::min(afford, L);
  if (target <= 0)
    return;

  // Compute per-layer dedicated WKV checkpoint tape size (upper bound over any
  // packed/dense chunk with <= row_cap rows and <= B lanes) so cached layers
  // can skip WKV forward replay in backward completely when VRAM permits.
  size_t wkv_elems = 0;
  int wkv_target = 0;
  size_t total_est_b = size_t(target) * per_layer_b;
  if (allow_wkv_cache) {
    const int dummy_offs = 0;
    wkv_elems = wkv_tape_elements({B, row_cap, H, 64, &dummy_offs});
    const size_t wkv_bytes = wkv_elems * sizeof(float);
    const size_t replay_init_bytes = size_t(B) * lane * sizeof(float);
    const size_t extra_per_wkv =
        wkv_bytes > replay_init_bytes ? (wkv_bytes - replay_init_bytes) : 0;
    const size_t rem_b =
        budget_b > total_est_b ? (budget_b - total_est_b) : 0;
    if (extra_per_wkv == 0) {
      wkv_target = target;
    } else if (rem_b >= extra_per_wkv) {
      wkv_target = std::min(target, int(rem_b / extra_per_wkv));
    }
    total_est_b += size_t(wkv_target) * extra_per_wkv;
  }
  try {
    std::vector<OwnedTape> pending(target);
    const int wkv_start = target - wkv_target;
    for (int k = 0; k < target; ++k) {
      const size_t own_wkv = (k >= wkv_start) ? wkv_elems : 0;
      pending[k].allocate(row_cap, proto_weights, first.p, shared_tape.p,
                          shared_tape.n, true, shared_final.p, B, own_wkv);
    }
    selective_tapes.swap(pending);
    selective_layers = target;
    selective_wkv_layers = wkv_target;
    selective_row_cap = row_cap;
    std::fprintf(
        stderr,
        "BF16 executor selective_cache_layers=%d/%d (wkv_cached=%d) "
        "row_cap=%d (~%.2f GiB)\n",
        selective_layers, L, selective_wkv_layers, selective_row_cap,
        double(total_est_b) / double(1024ULL * 1024ULL * 1024ULL));
  } catch (...) {
    selective_tapes.clear();
    selective_layers = 0;
    selective_wkv_layers = 0;
    selective_row_cap = 0;
  }
}

void Executor::Impl::ensure_full_tapes(const FrozenModelView &m) {
  if (full_owned.empty()) {
    std::vector<OwnedTape> pending(L);
    for (int l = 0; l < L; ++l)
      pending[l].allocate(capacity, m.blocks[l], first.p, shared_tape.p,
                          shared_tape.n, true, shared_final.p, B);
    full_owned.swap(pending);
  }
  for (int l = 0; l < L; ++l)
    assign_tape_activations(tapes[l], full_owned[l].view);
}

} // namespace rwkv_bf16_training
