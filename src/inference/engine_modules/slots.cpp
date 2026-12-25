#include "scheduler.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include <algorithm>
#include <unordered_map>

namespace rwkv7_server {

// Moves one recurrent-state row without identity metadata. The default
// backend path goes through copy_state_slice, which rewrites the
// destination's identity, so restore it here.
void InferenceEngine::Scheduler::queue_state_row(const GenerationState& src, int from, GenerationState& dst,
                                                 int to, std::vector<DeviceCopy>& out) {
  auto adapter = dst.adapter;
  auto lease = dst.adapter_gpu;
  auto key = dst.effective_key;
  auto identity = dst.adapter_identity;
  auto initial = dst.initial_state_identity;
  const bool advanced = dst.advanced;
  const auto restore = [&] {
    dst.adapter = std::move(adapter);
    dst.adapter_gpu = std::move(lease);
    dst.effective_key = std::move(key);
    dst.adapter_identity = std::move(identity);
    dst.initial_state_identity = std::move(initial);
    dst.advanced = advanced;
  };
  dst.advanced = false;
  try {
    model->append_state_row_copies(src, from, dst, to, out);
  } catch (...) {
    restore();
    throw;
  }
  restore();
}

void InferenceEngine::Scheduler::queue_logits_row(const DeviceLogits& src, int from, DeviceLogits& dst,
                                                  int to, std::vector<DeviceCopy>& out) {
  const std::size_t vocab = static_cast<std::size_t>(src.vocab_size);
  if (src.vocab_size <= 0 || dst.vocab_size != src.vocab_size || from < 0 || to < 0 ||
      (from + 1) * vocab > src.values.n || (to + 1) * vocab > dst.values.n)
    throw std::runtime_error("logits row copy exceeds buffer");
  out.push_back({src.values.p + from * vocab, dst.values.p + to * vocab, vocab * sizeof(float)});
}

// Copies a row's slot back to its request (state + terminal logits).
void InferenceEngine::Scheduler::queue_export_row(Group& group, Row& row, int phys_slot,
                                                  std::vector<DeviceCopy>& out) {
  auto& dst = *row.request->state;
  const bool advanced = dst.advanced || group.state.advanced;
  queue_state_row(group.state, phys_slot, dst, row.index, out);
  dst.advanced = advanced;
  queue_logits_row(group.logits, phys_slot, *row.request->logits, row.index, out);
  if (dst.batch_size == 1) dst.text_stop_tail = row.stop_tail;
}

void InferenceEngine::Scheduler::queue_export(Group& group, int slot, std::vector<DeviceCopy>& out) {
  queue_export_row(group, *group.rows[static_cast<std::size_t>(slot)], slot, out);
}

// Moves slot `from` of the group into slot `to` of the given buffers.
void InferenceEngine::Scheduler::queue_slot(Group& group, int from, GenerationState& state,
                                            DeviceLogits& logits, SamplerPenaltyState& sampler, int to,
                                            std::vector<DeviceCopy>& out) {
  queue_state_row(group.state, from, state, to, out);
  queue_logits_row(group.logits, from, logits, to, out);
  append_sampler_row_copies(group.sampler, from, sampler, to, out);
}

void InferenceEngine::Scheduler::sync_group_if_inflight(Group& group) {
  if (group.decode_inflight) {
    group.logits.backend_workspace = decode_workspace;
    model->sync_decode(group.logits);
    group.decode_inflight = false;
  }
}

void InferenceEngine::Scheduler::release(Group& group) {
  sync_group_if_inflight(group);
  group.discard_draft();
  group.rows.clear();
  group.options.clear();
  group.free_slots.clear();
  group.active_slots.clear();
  group.pinned_prefill_slots = 0;
  group.state = {};
  group.logits = {};
  group.sampler = {};
  group.capacity = 0;
}

void InferenceEngine::Scheduler::ensure_group_capacity(Group& group, int extra_free_needed) {
  if (static_cast<int>(group.free_slots.size()) >= extra_free_needed) return;
  sync_group_if_inflight(group);
  const int vocab = model->vocab_size();
  const int used = group.capacity - static_cast<int>(group.free_slots.size());
  const int min_cap = used + extra_free_needed;
  const int target_cap = std::max(min_cap, std::min(max_rows, std::max(4, 2 * group.capacity)));
  GenerationState grown_state = model->create_state(target_cap);
  grown_state.row_capacity = target_cap;
  grown_state.batch_size = target_cap;
  DeviceLogits grown_logits;
  grown_logits.rows = target_cap;
  grown_logits.vocab_size = vocab;
  grown_logits.values.resize(static_cast<std::size_t>(target_cap) * vocab, "allocate slot pool logits");
  SamplerPenaltyState grown_sampler = make_sampler_penalties(vocab, target_cap);

  if (group.capacity > 0) {
    std::vector<char> is_free(static_cast<std::size_t>(group.capacity), 0);
    for (int s : group.free_slots) {
      if (s >= 0 && s < group.capacity) is_free[static_cast<std::size_t>(s)] = 1;
    }
    std::vector<DeviceCopy> moves;
    for (int s = 0; s < group.capacity; ++s) {
      if (is_free[static_cast<std::size_t>(s)]) continue;
      queue_slot(group, s, grown_state, grown_logits, grown_sampler, s, moves);
    }
    model->run_device_copies({moves});
  }
  grown_logits.backend_workspace = std::move(group.logits.backend_workspace);
  grown_state.row_adapters = std::move(group.state.row_adapters);
  grown_state.advanced = group.state.advanced;
  grown_state.effective_key = group.state.effective_key;
  for (int s = target_cap - 1; s >= group.capacity; --s) {
    group.free_slots.push_back(s);
  }
  group.state = std::move(grown_state);
  group.logits = std::move(grown_logits);
  group.sampler = std::move(grown_sampler);
  group.capacity = target_cap;
}

// Zero-compaction slot-pool rebuild: finished/paused rows export and return
// their slots to `free_slots`; arrivals claim free slots; surviving rows
// NEVER move (0 state/logits/sampler D2D copies, 100% bucketed CUDA Graph hits).
void InferenceEngine::Scheduler::rebuild_indexed(Group& group, bool allow_pause) {
  std::vector<std::shared_ptr<Row>> kept_rows, leaving, paused, arrivals;
  std::vector<int> freed_slots;
  std::vector<DeviceCopy> exports, appends;
  std::unordered_map<Request*, bool> bp_cache;
  auto is_paused = [&](Request& req) {
    auto it = bp_cache.find(&req);
    if (it != bp_cache.end()) return it->second;
    const bool bp = backpressured(req);
    bp_cache.emplace(&req, bp);
    return bp;
  };
  bool changed = false;
  kept_rows.reserve(group.rows.size() + group.incoming.size());
  for (auto& row_ptr : group.rows) {
    auto& row = *row_ptr;
    if (row.completed) {
      if (row.slot >= 0) {
        freed_slots.push_back(row.slot);
        row.slot = -1;
      }
      changed = true;
      continue;
    }
    if (row.request->cancelled) row.finished = true;
    if (row.finished) {
      queue_export_row(group, row, row.slot, exports);
      freed_slots.push_back(row.slot);
      row.slot = -1;
      leaving.push_back(row_ptr);
    } else if (allow_pause && is_paused(*row.request)) {
      queue_export_row(group, row, row.slot, exports);
      row.saved_sampler = std::make_unique<SamplerPenaltyState>(make_sampler_penalties(model->vocab_size()));
      append_sampler_row_copies(group.sampler, row.slot, *row.saved_sampler, 0, exports);
      freed_slots.push_back(row.slot);
      row.slot = -1;
      paused.push_back(row_ptr);
    } else {
      kept_rows.push_back(row_ptr);
    }
  }
  for (auto& row : group.incoming) {
    if (row->request->cancelled || row->request->options.max_tokens <= 0) {
      complete(*row);
    } else {
      arrivals.push_back(row);
    }
  }
  if (!changed && leaving.empty() && paused.empty() && arrivals.empty()) {
    group.incoming.clear();
    return;
  }

  // A changed row order invalidates private KV rings and verified prefixes.
  group.discard_draft();
  const int avail_after_free = static_cast<int>(group.free_slots.size() + freed_slots.size());
  const bool needs_grow = static_cast<int>(arrivals.size()) > avail_after_free;
  if (needs_grow || !exports.empty() || !appends.empty() || !arrivals.empty()) {
    sync_group_if_inflight(group);
  }
  if (needs_grow && !exports.empty()) {
    // Finish exports before growing/replacing group buffers.
    model->run_device_copies({exports});
    exports.clear();
  }
  for (int s : freed_slots) group.free_slots.push_back(s);
  if (!arrivals.empty()) {
    ensure_group_capacity(group, static_cast<int>(arrivals.size()));
    for (auto& row_ptr : arrivals) {
      const int slot = group.free_slots.back();
      group.free_slots.pop_back();
      row_ptr->slot = slot;
      auto& request = *row_ptr->request;
      queue_state_row(*request.state, row_ptr->index, group.state, slot, appends);
      queue_logits_row(*request.logits, row_ptr->index, group.logits, slot, appends);
      if (row_ptr->saved_sampler) {
        append_sampler_row_copies(*row_ptr->saved_sampler, 0, group.sampler, slot, appends);
      } else {
        append_sampler_row_reset(group.sampler, slot, appends);
      }
      kept_rows.push_back(row_ptr);
    }
  }
  if (!exports.empty() || !appends.empty()) {
    model->run_device_copies({exports, appends});
  }
  group.incoming.clear();
  for (auto& row : arrivals) row->saved_sampler.reset();
  for (auto& row : leaving) complete(*row);
  for (auto& row : paused) pending_rows.push_back(row);
  if (kept_rows.empty() && group.pinned_prefill_slots == 0) {
    group.rows.clear();
    group.active_slots.clear();
    group.options.clear();
    return;
  }

  group.rows = std::move(kept_rows);
  group.active_slots.clear();
  group.active_slots.reserve(group.rows.size());
  group.options.clear();
  group.options.reserve(group.rows.size());
  auto adapters = std::move(group.state.row_adapters);
  if (!adapters) adapters = std::make_shared<RowAdapters>();
  adapters->leases.clear();
  adapters->scales.clear();
  for (const auto& row : group.rows) {
    group.active_slots.push_back(row->slot);
    group.options.push_back(row->request->options);
    auto& owner = *row->request->state;
    if (owner.adapter && !owner.adapter_gpu) model->prepare_adapter(owner);
    adapters->leases.push_back(owner.adapter ? owner.adapter_gpu : nullptr);
    adapters->scales.push_back(owner.adapter ? owner.adapter->scale : 0.0f);
  }
  adapters->dirty = true;
  group.state.row_adapters = std::move(adapters);
  group.state.adapter.reset();
  group.state.adapter_gpu.reset();
  group.state.adapter_identity.clear();
  group.state.advanced = false;
}

// Applies membership changes with one batched copy: finished/paused rows
// are exported, surviving tail rows fill the holes, arrivals take the slots
// after them. Rows that stay keep their slot and sampler stream.
void InferenceEngine::Scheduler::rebuild(Group& group, bool allow_pause) {
  std::vector<std::shared_ptr<Row>> leaving, paused, arrivals;
  std::vector<char> keep(group.rows.size(), 0);
  std::vector<DeviceCopy> exports, moves, appends;
  std::unordered_map<Request*, bool> bp_cache;
  auto is_paused = [&](Request& req) {
    auto it = bp_cache.find(&req);
    if (it != bp_cache.end()) return it->second;
    const bool bp = backpressured(req);
    bp_cache.emplace(&req, bp);
    return bp;
  };
  bool changed = false;
  for (std::size_t i = 0; i < group.rows.size(); ++i) {
    auto& row = *group.rows[i];
    if (row.completed) {
      changed = true;
      continue;
    }
    if (row.request->cancelled) row.finished = true;
    if (row.finished) {
      queue_export(group, int(i), exports);
      leaving.push_back(group.rows[i]);
    } else if (allow_pause && is_paused(*row.request)) {
      queue_export(group, int(i), exports);
      row.saved_sampler = std::make_unique<SamplerPenaltyState>(make_sampler_penalties(model->vocab_size()));
      append_sampler_row_copies(group.sampler, int(i), *row.saved_sampler, 0, exports);
      paused.push_back(group.rows[i]);
    } else {
      keep[i] = 1;
    }
  }
  for (auto& row : group.incoming) {
    if (row->request->cancelled || row->request->options.max_tokens <= 0) {
      complete(*row);
    } else {
      arrivals.push_back(row);
    }
  }
  if (!changed && leaving.empty() && paused.empty() && arrivals.empty()) {
    group.incoming.clear();
    return;
  }
  const int kept = static_cast<int>(std::count(keep.begin(), keep.end(), 1));
  const int live = kept + static_cast<int>(arrivals.size());
  const int vocab = model->vocab_size();
  std::vector<std::shared_ptr<Row>> next(static_cast<std::size_t>(live));
  GenerationState grown_state;
  DeviceLogits grown_logits;
  SamplerPenaltyState grown_sampler;
  const bool grow = live > group.capacity;
  int capacity = group.capacity;
  if (live > 0 && grow) {
    capacity = std::max(live, std::min(max_rows, 2 * group.capacity));
    grown_state = model->create_state(capacity);
    grown_state.row_capacity = capacity;
    grown_logits.vocab_size = vocab;
    {
      [[maybe_unused]] rwkv7_server::HipCaptureGuard capture_guard;
      grown_logits.values.resize(static_cast<std::size_t>(capacity) * vocab, "allocate decode slot logits");
      grown_sampler = make_sampler_penalties(vocab, capacity);
    }
    int slot = 0;
    for (std::size_t i = 0; i < keep.size(); ++i) {
      if (!keep[i]) continue;
      queue_slot(group, int(i), grown_state, grown_logits, grown_sampler, slot, moves);
      next[static_cast<std::size_t>(slot++)] = group.rows[i];
    }
  } else if (live > 0) {
    int hole = 0;
    for (int i = 0; i < kept; ++i)
      if (keep[static_cast<std::size_t>(i)])
        next[static_cast<std::size_t>(i)] = group.rows[static_cast<std::size_t>(i)];
    for (std::size_t i = static_cast<std::size_t>(kept); i < keep.size(); ++i) {
      if (!keep[i]) continue;
      while (next[static_cast<std::size_t>(hole)]) ++hole;
      queue_slot(group, int(i), group.state, group.logits, group.sampler, hole, moves);
      next[static_cast<std::size_t>(hole)] = group.rows[i];
    }
  }
  if (live > 0) {
    auto& state = grow ? grown_state : group.state;
    auto& logits = grow ? grown_logits : group.logits;
    auto& sampler = grow ? grown_sampler : group.sampler;
    // Arrivals fill spare slots past the current live count.
    state.batch_size = std::max(state.batch_size, live);
    for (std::size_t a = 0; a < arrivals.size(); ++a) {
      const int slot = kept + static_cast<int>(a);
      auto& row = *arrivals[a];
      auto& request = *row.request;
      queue_state_row(*request.state, row.index, state, slot, appends);
      queue_logits_row(*request.logits, row.index, logits, slot, appends);
      if (row.saved_sampler) {
        append_sampler_row_copies(*row.saved_sampler, 0, sampler, slot, appends);
      } else {
        append_sampler_row_reset(sampler, slot, appends);
      }
      next[static_cast<std::size_t>(slot)] = arrivals[a];
    }
  }
  model->run_device_copies({exports, moves, appends});
  group.incoming.clear();
  for (auto& row : arrivals) row->saved_sampler.reset();
  for (auto& row : leaving) complete(*row);
  for (auto& row : paused) pending_rows.push_back(row);
  if (live == 0) {
    release(group);
    return;
  }
  // Rows keep their own adapter; the packed state carries only the per-row
  // table, so one base forward serves base and every adapter together.
  // Identity stays with each request (queue_export restores it).
  auto adapters = std::move(group.state.row_adapters);
  if (grow) {
    grown_logits.backend_workspace = std::move(group.logits.backend_workspace);
    group.state = std::move(grown_state);
    group.logits = std::move(grown_logits);
    group.sampler = std::move(grown_sampler);
    group.capacity = capacity;
  }
  auto& state = group.state;
  state.batch_size = live;
  state.row_capacity = group.capacity;
  group.logits.rows = live;
  group.logits.vocab_size = vocab;
  group.sampler.batch_size = live;
  state.adapter.reset();
  state.adapter_gpu.reset();
  state.adapter_identity.clear();
  state.advanced = false;
  if (!adapters) adapters = std::make_shared<RowAdapters>();
  adapters->leases.clear();
  adapters->scales.clear();
  for (const auto& row : next) {
    auto& owner = *row->request->state;
    if (owner.adapter && !owner.adapter_gpu) model->prepare_adapter(owner);
    adapters->leases.push_back(owner.adapter ? owner.adapter_gpu : nullptr);
    adapters->scales.push_back(owner.adapter ? owner.adapter->scale : 0.0f);
  }
  adapters->dirty = true;
  state.row_adapters = std::move(adapters);
  group.rows = std::move(next);
  group.options.clear();
  for (const auto& row : group.rows) group.options.push_back(row->request->options);
}

}  // namespace rwkv7_server
