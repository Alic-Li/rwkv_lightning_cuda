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
  const int row_cap = std::min(capacity, std::max(chunk, rows));
  if (row_cap <= 0)
    return;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
    return;
  // Keep generous VRAM headroom (>= 6 GiB or 10% total VRAM) for hipBLASLt
  // workspaces, RCCL buffers, and dynamic peak allocations.
  size_t min_free = std::max<size_t>(6ULL << 30, total_b / 10);
  if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB");
      res_env && *res_env) {
    min_free = std::max<size_t>(
        min_free, static_cast<size_t>(std::stoull(res_env)) << 20);
  }
  const size_t bf16_elems =
      size_t(row_cap) *
          (size_t(24) * C + size_t(proto_weights.ffn) +
           size_t(proto_weights.rank_w) + size_t(proto_weights.rank_g)) +
      size_t(2) * B * C;
  const size_t per_layer_b =
      bf16_elems * sizeof(bf16) + size_t(B) * lane * sizeof(float);
  if (per_layer_b == 0 || free_b <= min_free + per_layer_b)
    return;
  const int afford = int((free_b - min_free) / per_layer_b);
  const int target =
      (req > 0) ? std::min({req, afford, L}) : std::min(afford, L);
  if (target <= 0)
    return;
  try {
    std::vector<OwnedTape> pending(target);
    for (int k = 0; k < target; ++k) {
      pending[k].allocate(row_cap, proto_weights, first.p, shared_tape.p,
                          shared_tape.n, true, shared_final.p, B);
    }
    selective_tapes.swap(pending);
    selective_layers = target;
    selective_row_cap = row_cap;
    std::fprintf(
        stderr,
        "BF16 executor selective_cache_layers=%d/%d row_cap=%d (~%.2f GiB)\n",
        selective_layers, L, selective_row_cap,
        double(size_t(selective_layers) * per_layer_b) /
            double(1024ULL * 1024ULL * 1024ULL));
  } catch (...) {
    selective_tapes.clear();
    selective_layers = 0;
    selective_row_cap = 0;
  }
}

// Keep the penultimate chunk independent of the final chunk. The WKV
// replay workspace and NoRA backward scratch are consumed serially.
void Executor::Impl::ensure_previous_cache(const FrozenModelView &m) {
  if (previous_attempted)
    return;
  previous_attempted = true;
  size_t free_b = 0, total_b = 0;
  gpu_check(cudaMemGetInfo(&free_b, &total_b), "query RL tail cache headroom");
  size_t reserve = std::max<size_t>(6ULL << 30, total_b / 10);
  if (const char *v = std::getenv("RWKV_VRAM_RESERVE_MIB"); v && *v)
    reserve = std::max(reserve, size_t(std::stoull(v)) << 20);
  const size_t rows = size_t(selective_row_cap);
  size_t bytes = rows * C * sizeof(bf16);
  for (const auto &block : m.blocks) {
    bytes += ((24 * size_t(C) + block.ffn + block.rank_w + block.rank_g) *
                  rows + 2 * C) * sizeof(bf16) + lane * sizeof(float);
    for (const auto &a : block.miss)
      if (a.d)
        bytes += rows * a.rank * sizeof(float);
  }
  if (free_b < reserve || free_b - reserve < bytes) {
    std::fprintf(stderr, "RL penultimate cache skipped: VRAM reserve\n");
    return;
  }
  try {
    DeviceBuffer<bf16> v;
    v.resize(rows * C, "RL penultimate v_first");
    std::vector<OwnedTape> pending(L);
    for (int l = 0; l < L; ++l) {
      auto &t = pending[l];
      const auto &block = m.blocks[l];
      t.allocate(selective_row_cap, block, v.p, shared_tape.p, shared_tape.n,
                 true, shared_final.p, 1);
      t.view.nora_input = tapes[l].nora_input;
      t.view.nora_ds = tapes[l].nora_ds;
      for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i)
        if (block.miss[i].d) {
          t.miss_reduced[i].resize(rows * block.miss[i].rank,
                                   "RL penultimate adapter latent");
          t.view.miss_reduced[i] = t.miss_reduced[i].p;
        }
    }
    previous_first = std::move(v);
    previous_tapes.swap(pending);
    std::fprintf(stderr, "RL penultimate cache ready (~%.2f GiB)\n",
                 double(bytes) / (1ULL << 30));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "RL penultimate cache unavailable: %s\n", e.what());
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
