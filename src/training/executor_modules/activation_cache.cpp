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
  const size_t est_lanes = size_t(typ_chunks) * size_t(B);
  ensure_window_pool(typ_chunks, est_rows, est_lanes);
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

void Executor::Impl::reset_window_pool() {
  win_chunk_cap = 0;
  win_lane_cap = 0;
  win_dout_cap = win_slot_rows = 0;
  win_pool_capped = false;
  x_window = DeviceBuffer<bf16>{};
  d_out_window = DeviceBuffer<bf16>{};
  win_doc_start = DeviceBuffer<uint8_t>{};
  win_wkv_init = DeviceBuffer<float>{};
  win_shift_init = DeviceBuffer<bf16>{};
  win_offsets = DeviceBuffer<int>{};
}

void Executor::Impl::clear_selective_cache() {
  selective_tapes.clear();
  selective_layers = 0;
  selective_wkv_layers = 0;
  selective_row_cap = 0;
  selective_wkv_elems = 0;
  selective_adapter_sig = 0;
  selective_initialized = false;
  selective_budget_capped = false;
}

void Executor::Impl::ensure_window_pool(int needed_chunks, size_t needed_rows,
                                        size_t needed_lanes) {
  needed_chunks = std::max(1, needed_chunks);
  needed_rows = std::max<size_t>(size_t(capacity), needed_rows);
  if (needed_lanes == 0)
    needed_lanes = size_t(needed_chunks) * size_t(B);
  needed_lanes = std::max<size_t>(size_t(B), needed_lanes);

  const size_t slots_s2 = size_t(std::max(1, (L - 1) / 2));
  const size_t cur_max_rows = std::min(win_dout_cap, win_slot_rows / slots_s2);
  if (win_chunk_cap > 0 &&
      (win_pool_capped ||
       (needed_chunks <= win_chunk_cap && needed_lanes <= win_lane_cap &&
        needed_rows <= cur_max_rows)))
    return;

  // Release any cached selective activations before re-querying VRAM so window
  // pool growth (e.g. a larger step following a smaller step) is never starved.
  clear_selective_cache();

  const size_t dout_bytes_per_row = C * sizeof(bf16) + 1;
  const size_t slots_s1 = size_t(std::max(1, L - 1));
  const size_t bytes_per_row_s1 =
      dout_bytes_per_row + slots_s1 * size_t(C) * sizeof(bf16);
  const size_t bytes_per_row_s2 =
      dout_bytes_per_row + slots_s2 * size_t(C) * sizeof(bf16);
  const size_t bytes_per_lane =
      size_t(L) * (lane * sizeof(float) + size_t(2) * C * sizeof(bf16));
  const size_t bytes_per_chunk_meta = size_t(B + 1) * sizeof(int);

  const int old_chunk_cap = win_chunk_cap;
  const size_t old_lane_cap = win_lane_cap;
  const size_t old_dout_cap = win_dout_cap;
  reset_window_pool();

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

  constexpr int chunk_meta_limit = 4096;
  constexpr int min_chunk_meta = 256;
  const int req_chunks = std::max(
      min_chunk_meta,
      std::min(std::max(old_chunk_cap, needed_chunks), chunk_meta_limit));
  const size_t req_lanes = std::max<size_t>(
      size_t(B), std::max(old_lane_cap, needed_lanes));
  const size_t req_rows = std::max<size_t>(
      size_t(capacity), std::max(old_dout_cap, needed_rows));

  const size_t meta_bytes = size_t(req_chunks) * bytes_per_chunk_meta;
  const size_t rem_after_meta =
      budget_b > meta_bytes ? (budget_b - meta_bytes) : 0;

  const size_t s1_need_lanes_b = req_lanes * bytes_per_lane;
  const size_t s1_need_rows_b = req_rows * bytes_per_row_s1;
  const size_t s2_need_rows_b = req_rows * bytes_per_row_s2;

  size_t target_lanes = size_t(B);
  size_t target_dout = size_t(capacity);
  size_t target_slot_rows = slots_s1 * size_t(capacity);

  if (s1_need_lanes_b <= rem_after_meta &&
      s1_need_rows_b <= rem_after_meta - s1_need_lanes_b) {
    // Whole sequence fits in one stride=1 window with compact lane storage,
    // avoiding checkpoint_windows double-forward while keeping remaining VRAM
    // free for multi-chunk selective activation caching.
    target_lanes = req_lanes;
    target_dout = req_rows;
    target_slot_rows = slots_s1 * target_dout;
  } else if (s1_need_lanes_b <= rem_after_meta &&
             s2_need_rows_b <= rem_after_meta - s1_need_lanes_b) {
    // Fits in one window at stride=2; dedicate leftover budget to x_window.
    target_lanes = req_lanes;
    target_dout = req_rows;
    const size_t rem_after_lanes = rem_after_meta - s1_need_lanes_b;
    const size_t dout_bytes = target_dout * dout_bytes_per_row;
    const size_t x_budget =
        rem_after_lanes > dout_bytes ? (rem_after_lanes - dout_bytes) : 0;
    const size_t max_slot_afford = std::max<size_t>(
        slots_s2 * size_t(capacity), x_budget / (size_t(C) * sizeof(bf16)));
    target_slot_rows = std::min(max_slot_afford, slots_s1 * target_dout);
  } else {
    // Multi-window fallback: split budget proportionally between compact lane
    // states and layer-input rows, reserving 25%..55% for lane checkpoints.
    const size_t total_demand = s1_need_lanes_b + s1_need_rows_b;
    size_t lane_budget = rem_after_meta * 2 / 5;
    if (total_demand > 0) {
      const double frac = std::clamp(
          double(s1_need_lanes_b) / double(total_demand), 0.25, 0.55);
      lane_budget = static_cast<size_t>(double(rem_after_meta) * frac);
    }
    const size_t max_afford_lanes = std::max<size_t>(
        size_t(B), lane_budget / (bytes_per_lane ? bytes_per_lane : 1));
    target_lanes = std::max<size_t>(
        size_t(B), std::min(req_lanes, max_afford_lanes));
    const size_t lane_bytes = target_lanes * bytes_per_lane;
    const size_t rem_after_lanes =
        rem_after_meta > lane_bytes ? (rem_after_meta - lane_bytes) : 0;
    const size_t max_dout_afford = std::max<size_t>(
        size_t(capacity), rem_after_lanes / bytes_per_row_s2);
    target_dout = std::max<size_t>(
        size_t(capacity), std::min(req_rows, max_dout_afford));
    const size_t dout_bytes = target_dout * dout_bytes_per_row;
    const size_t x_budget =
        rem_after_lanes > dout_bytes ? (rem_after_lanes - dout_bytes) : 0;
    const size_t max_slot_afford = std::max<size_t>(
        slots_s2 * size_t(capacity), x_budget / (size_t(C) * sizeof(bf16)));
    target_slot_rows = std::min(max_slot_afford, slots_s1 * target_dout);
  }

  DeviceBuffer<bf16> x, dout, shifts;
  DeviceBuffer<uint8_t> starts;
  DeviceBuffer<float> wkv;
  DeviceBuffer<int> offsets;
  x.resize(target_slot_rows * C, "window layer-input x pool");
  dout.resize(target_dout * C, "window head d_out pool");
  starts.resize(target_dout, "window doc_start pool");
  wkv.resize(target_lanes * size_t(L) * lane,
             "window layer WKV initial states");
  shifts.resize(target_lanes * size_t(L) * size_t(2) * C,
                "window layer incoming shifts");
  offsets.resize(size_t(req_chunks) * (B + 1), "window packed offsets");

  x_window = std::move(x);
  d_out_window = std::move(dout);
  win_doc_start = std::move(starts);
  win_wkv_init = std::move(wkv);
  win_shift_init = std::move(shifts);
  win_offsets = std::move(offsets);
  win_chunk_cap = req_chunks;
  win_lane_cap = target_lanes;
  win_dout_cap = target_dout;
  win_slot_rows = target_slot_rows;
  const size_t new_max_rows = std::min(win_dout_cap, win_slot_rows / slots_s2);
  win_pool_capped = (win_chunk_cap < needed_chunks) ||
                    (win_lane_cap < needed_lanes) ||
                    (new_max_rows < needed_rows);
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

void Executor::Impl::ensure_selective_cache(
    const FrozenModelView &m, const std::vector<ChunkSpec> &chunks_vec,
    const std::vector<Window> &windows) {
  if (L <= 0 || windows.empty())
    return;

  uint64_t adapter_sig = 14695981039346656037ULL;
  for (int l = 0; l < L; ++l) {
    for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i) {
      const uint64_t tag =
          m.blocks[l].miss[i].d ? uint64_t(m.blocks[l].miss[i].rank + 1) : 0ULL;
      adapter_sig ^= tag;
      adapter_sig *= 1099511628211ULL;
    }
  }
  int req = -1; // -1 = auto
  if (const char *env = std::getenv("RWKV_SELECTIVE_CACHE_LAYERS");
      env && *env) {
    const std::string val(env);
    if (val == "0" || val == "off" || val == "false") {
      clear_selective_cache();
      selective_initialized = true;
      selective_budget_capped = true;
      selective_adapter_sig = adapter_sig;
      return;
    }
    if (val != "auto")
      req = std::max(0, std::atoi(env));
    if (req == 0) {
      clear_selective_cache();
      selective_initialized = true;
      selective_budget_capped = true;
      selective_adapter_sig = adapter_sig;
      return;
    }
  }
  bool allow_wkv_cache = true;
  if (const char *env = std::getenv("RWKV_SELECTIVE_WKV_CACHE");
      env && *env) {
    const std::string val(env);
    if (val == "0" || val == "off" || val == "false")
      allow_wkv_cache = false;
  }

  size_t max_win_rows = 0;
  int max_last_rows = 0;
  size_t max_win_wkv_elems = 0;
  const int dummy_offs = 0;
  for (const auto &w : windows) {
    size_t w_rows = 0;
    size_t w_wkv = 0;
    for (int j = w.begin; j < w.end; ++j) {
      const auto &ch = chunks_vec[j];
      w_rows += size_t(ch.rows);
      const int B_arg = ch.packed ? ch.active_lanes : 1;
      w_wkv += wkv_tape_elements(
          {B_arg, ch.rows, H, 64, ch.packed ? &dummy_offs : nullptr});
    }
    max_win_rows = std::max(max_win_rows, w_rows);
    max_last_rows = std::max(max_last_rows, chunks_vec[w.end - 1].rows);
    max_win_wkv_elems = std::max(max_win_wkv_elems, w_wkv);
  }

  const bool need_grow =
      selective_initialized && selective_adapter_sig == adapter_sig &&
      !selective_budget_capped &&
      (max_win_rows > size_t(selective_row_cap) ||
       (allow_wkv_cache && max_win_wkv_elems > selective_wkv_elems));
  if (selective_initialized && selective_adapter_sig == adapter_sig &&
      !need_grow)
    return;
  clear_selective_cache();
  selective_initialized = true;
  selective_adapter_sig = adapter_sig;

  const int min_single_rows = std::min(capacity, std::max(chunk, max_last_rows));
  if (min_single_rows <= 0) {
    selective_budget_capped = true;
    return;
  }

  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    selective_budget_capped = true;
    return;
  }
  // Keep generous VRAM headroom (>= 6 GiB or 10% total VRAM) for cuBLASLt /
  // hipBLASLt workspaces, NCCL/RCCL buffers, and dynamic peak allocations.
  size_t min_free = std::max<size_t>(6ULL << 30, total_b / 10);
  if (const char *res_env = std::getenv("RWKV_VRAM_RESERVE_MIB");
      res_env && *res_env) {
    min_free = std::max<size_t>(
        min_free, static_cast<size_t>(std::stoull(res_env)) << 20);
  }
  if (free_b <= min_free) {
    selective_budget_capped = true;
    return;
  }
  const size_t budget_b = free_b - min_free;

  auto layer_act_bytes_per_row = [&](int l) -> size_t {
    const auto &bw = m.blocks[l];
    const size_t bf16_cols = size_t(15) * C + size_t(bw.ffn) +
                             size_t(bw.rank_w) + size_t(bw.rank_g) +
                             (bw.rank_v > 0 ? size_t(C) : 0);
    size_t f32_cols = 0;
    for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i)
      if (bw.miss[i].d && bw.miss[i].rank > 0)
        f32_cols += size_t(bw.miss[i].rank);
    return bf16_cols * sizeof(bf16) + f32_cols * sizeof(float);
  };

  const int req_layers = (req > 0) ? std::min(req, L) : L;
  int custom_rows = 0;
  if (const char *row_env = std::getenv("RWKV_SELECTIVE_CACHE_ROWS");
      row_env && *row_env) {
    custom_rows = std::max(0, std::atoi(row_env));
  }

  size_t all_req_bpr = 0;
  for (int l = L - req_layers; l < L; ++l)
    all_req_bpr += layer_act_bytes_per_row(l);
  if (all_req_bpr == 0) {
    selective_budget_capped = true;
    return;
  }

  int target = 0;
  int row_cap = min_single_rows;
  size_t act_total_b = 0;
  bool capped = false;

  if (custom_rows > 0) {
    row_cap = custom_rows;
    capped = true;
    size_t used = 0;
    for (int k = 0; k < req_layers; ++k) {
      const size_t lb =
          size_t(row_cap) * layer_act_bytes_per_row(L - 1 - k);
      if (used + lb > budget_b)
        break;
      used += lb;
      ++target;
    }
    act_total_b = used;
  } else if (budget_b >= size_t(min_single_rows) * all_req_bpr) {
    // All requested layers fit at least one chunk: expand the contiguous row
    // pool across multiple trailing chunks (packing exact chunk row counts)
    // before spending VRAM on WKV tapes, yielding ~7x higher ROI per GiB.
    target = req_layers;
    const size_t want_rows =
        std::max<size_t>(size_t(capacity), max_win_rows);
    const size_t afford_rows = budget_b / all_req_bpr;
    row_cap = int(std::min<size_t>(want_rows, afford_rows));
    capped = (afford_rows < want_rows);
    act_total_b = size_t(row_cap) * all_req_bpr;
  } else {
    // Tight VRAM: fit as many top layers as possible for a single chunk.
    row_cap = min_single_rows;
    capped = true;
    size_t used = 0;
    for (int k = 0; k < req_layers; ++k) {
      const size_t lb =
          size_t(row_cap) * layer_act_bytes_per_row(L - 1 - k);
      if (used + lb > budget_b)
        break;
      used += lb;
      ++target;
    }
    act_total_b = used;
  }
  if (target <= 0 || row_cap <= 0) {
    selective_budget_capped = true;
    return;
  }

  // Priority 3: use leftover VRAM (after multi-chunk activation cache) for
  // per-layer owned WKV checkpoint tapes so cached chunks also skip WKV replay.
  size_t wkv_elems = 0;
  int wkv_target = 0;
  size_t total_est_b = act_total_b;
  if (allow_wkv_cache) {
    const size_t rem_b =
        budget_b > act_total_b ? (budget_b - act_total_b) : 0;
    const size_t one_chunk_wkv = wkv_tape_elements(
        {B, std::min(row_cap, capacity), H, 64, &dummy_offs});
    const size_t one_chunk_bytes = one_chunk_wkv * sizeof(float);
    if (one_chunk_bytes > 0 && rem_b >= one_chunk_bytes) {
      if (rem_b >= size_t(target) * one_chunk_bytes) {
        wkv_target = target;
        const size_t max_per_layer = rem_b / (size_t(target) * sizeof(float));
        const size_t desired_wkv =
            std::max(one_chunk_wkv, max_win_wkv_elems);
        wkv_elems = std::min(desired_wkv, max_per_layer);
        if (max_per_layer < desired_wkv)
          capped = true;
      } else {
        wkv_target = std::min(target, int(rem_b / one_chunk_bytes));
        wkv_elems = one_chunk_wkv;
        capped = true;
      }
      total_est_b += size_t(wkv_target) * wkv_elems * sizeof(float);
    } else if (one_chunk_bytes > 0) {
      capped = true;
    }
  }

  try {
    std::vector<OwnedTape> pending(target);
    const int first_layer = L - target;
    const int wkv_start = target - wkv_target;
    for (int k = 0; k < target; ++k) {
      const size_t own_wkv = (k >= wkv_start) ? wkv_elems : 0;
      pending[k].allocate_selective(row_cap, m.blocks[first_layer + k],
                                    own_wkv);
    }
    selective_tapes.swap(pending);
    selective_layers = target;
    selective_wkv_layers = wkv_target;
    selective_row_cap = row_cap;
    selective_wkv_elems = wkv_elems;
    selective_budget_capped = capped;
    std::fprintf(
        stderr,
        "BF16 executor selective_cache_layers=%d/%d (wkv_cached=%d) "
        "row_cap=%d (~%.2f GiB)\n",
        selective_layers, L, selective_wkv_layers, selective_row_cap,
        double(total_est_b) / double(1024ULL * 1024ULL * 1024ULL));
  } catch (...) {
    clear_selective_cache();
    selective_initialized = true;
    selective_budget_capped = true;
    selective_adapter_sig = adapter_sig;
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
