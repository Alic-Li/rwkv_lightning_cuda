#include "scheduler.hpp"
#include <algorithm>
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

namespace rwkv7_server {

bool InferenceEngine::Scheduler::is_varlen_eligible_prefill(const PrefillJob& job) {
  return job.state != nullptr && job.state->batch_size == 1 && !job.state->adapter &&
         job.state->initial_state_identity == "zero";
}

// Unified indexed decode + 1D varlen hybrid prefill/decode step.
// - Ordinary decode uses indexed graphs. MTP verifies private prefixes in batches.
// - When eligible prefill chunks are queued, arbitrary-length chunks (including
//   short tails) piggyback onto active decode rows in ONE 32-layer weight sweep.
InferenceEngine::Scheduler::PrefillPassResult InferenceEngine::Scheduler::step_hybrid(
    Group& group, const std::vector<std::shared_ptr<PrefillJob>>& eligible_prefills) {
  PrefillPassResult prefill_res;
  rebuild_indexed(group, true);

  // 1) Sample active decode rows from last step's logits and drop EOS/cancelled rows.
  if (!group.rows.empty()) sample_decode_rows(group);

  // Check whether any active decode row carries a per-row adapter.
  bool any_row_adapter = false;
  if (group.state.row_adapters) {
    for (const auto& lease : group.state.row_adapters->leases) {
      if (lease != nullptr) {
        any_row_adapter = true;
        break;
      }
    }
  }

  // 2) Select variable-length prefill chunks up to `prefill_token_budget`.
  // Prioritize short finishing tails (<= chunk_size/2) so nearly-done prompts
  // never wait an extra full pass, then pack remaining chunks densely.
  struct PickedPrefill {
    std::shared_ptr<PrefillJob> job;
    int len = 0;
  };
  std::vector<PickedPrefill> picked;
  if (!eligible_prefills.empty() && !any_row_adapter) {
    std::vector<std::shared_ptr<PrefillJob>> ordered;
    ordered.reserve(eligible_prefills.size());
    for (const auto& job : eligible_prefills) {
      const int rem = job->total_length - job->offset;
      if (rem <= std::max(64, job->chunk_size / 2)) ordered.push_back(job);
    }
    for (const auto& job : eligible_prefills) {
      const int rem = job->total_length - job->offset;
      if (rem > std::max(64, job->chunk_size / 2)) ordered.push_back(job);
    }
    const int max_prefill_seqs = 32;
    int queued_tokens = 0;
    for (const auto& job : ordered) {
      queued_tokens += std::max(0, job->total_length - job->offset);
    }
    int pass_budget = prefill_token_budget;
    const int total_inflight = static_cast<int>(group.rows.size() + ordered.size());
    if (!prefill_budget_override && max_rows >= 96 &&
        (queued_tokens >= 40960 || (total_inflight >= 80 && queued_tokens >= 8192))) {
      // Under heavy high-concurrency bursts (e.g. C=128), double the varlen token
      // budget to halve hybrid sweeps and minimize active decode interference.
      pass_budget = std::max(pass_budget, 8192);
    }
    int prefill_tokens_used = 0;
    int new_slots_budget =
        std::max(1, max_rows - static_cast<int>(group.rows.size()) - group.pinned_prefill_slots);
    int new_slots_claimed = 0;
    for (const auto& job : ordered) {
      if (static_cast<int>(picked.size()) >= max_prefill_seqs) break;
      if (job->pool_slot < 0 && new_slots_claimed >= new_slots_budget) continue;
      const int rem = job->total_length - job->offset;
      // Absorb a small trailing sliver (<= 64 tokens past chunk_size) into the
      // current chunk so 521-token prompts finish in 1 pass instead of 512 + 9!
      const int want = (rem <= job->chunk_size + 64) ? rem : job->chunk_size;
      const int budget_left = pass_budget - prefill_tokens_used;
      if (budget_left <= 0) break;
      int take = 0;
      if (want <= budget_left) {
        take = want;
      } else if (want == rem && want <= budget_left + 128) {
        // Allow small budget slack (<= 128 tokens) to finish a prompt whole
        // instead of splitting a tiny orphan tail across two full model sweeps.
        take = want;
      } else if (picked.empty()) {
        take = std::min(want, std::max(1, pass_budget));
      } else if (budget_left >= 256 && rem - budget_left > 128) {
        take = budget_left;
      } else {
        continue;
      }
      picked.push_back({job, take});
      prefill_tokens_used += take;
      if (job->pool_slot < 0) ++new_slots_claimed;
    }
  }

  // 3A) Pure indexed decode (Bucketed Full CUDA Graph fast path!).
  if (picked.empty()) {
    if (group.rows.empty()) return prefill_res;
    std::vector<int64_t> decode;
    decode.reserve(group.rows.size());
    for (const auto& row : group.rows) decode.push_back(row->token);
    group.logits.backend_workspace = decode_workspace;
    if (!any_row_adapter && !group.draft_checked) {
      group.draft = model->speculative_decoder(static_cast<int>(group.rows.size()));
      group.draft_checked = true;
      if (group.draft && group.rows.size() == 1) {
        const auto& row = *group.rows.front();
        if (const auto& prompt = row.request->options.history) group.draft->history(*prompt, row.step == 1);
      }
    }
    if (group.draft && group.rows.size() > 1)
      group.draft->verify_batch(decode, group.active_slots, group.state, group.logits);
    else if (group.draft)
      group.draft->advance(decode.front(), group.active_slots.front(), group.state, group.logits);
    else
      model->forward_decode_indexed_async(decode, group.active_slots, group.state, group.logits);
    decode_workspace = group.logits.backend_workspace;
    group.decode_inflight = true;
    postprocess_decoded_rows(group);
    bool needs_rebuild = !group.incoming.empty();
    if (!needs_rebuild) {
      for (const auto& row : group.rows) {
        if (row->finished || row->completed || row->request->cancelled) {
          needs_rebuild = true;
          break;
        }
      }
    }
    if (needs_rebuild) {
      sync_group_if_inflight(group);
      rebuild_indexed(group);
    }
    return prefill_res;
  }

  // 3B) Unified 1D varlen hybrid pass (active decode rows + picked prefill chunks in ONE sweep!).
  sync_group_if_inflight(group);
  int new_slots_needed = 0;
  for (const auto& p : picked) {
    if (p.job->pool_slot < 0) ++new_slots_needed;
  }
  ensure_group_capacity(group, new_slots_needed);

  std::vector<DeviceCopy> init_copies;
  const auto now = std::chrono::steady_clock::now();
  for (const auto& p : picked) {
    auto& job = *p.job;
    if (job.pool_slot < 0) {
      const int slot = group.free_slots.back();
      group.free_slots.pop_back();
      job.pool_slot = slot;
      ++group.pinned_prefill_slots;
      auto& st = *job.state;
      if (st.request_started == std::chrono::steady_clock::time_point{}) st.request_started = now;
      if (!st.advanced && st.initial_state_identity == "zero") {
        model->append_state_row_zero(group.state, slot, init_copies);
      } else {
        queue_state_row(st, 0, group.state, slot, init_copies);
      }
    }
  }
  if (!init_copies.empty()) {
    model->run_device_copies({init_copies});
  }

  VarlenForwardBatch batch;
  const int active_B = static_cast<int>(group.rows.size());
  batch.num_decode_seqs = active_B;
  batch.cu_seqlens.reserve(static_cast<std::size_t>(active_B) + picked.size() + 1);
  batch.slot_indices.reserve(static_cast<std::size_t>(active_B) + picked.size());
  batch.output_seqs.reserve(static_cast<std::size_t>(active_B) + picked.size());
  batch.output_slots.reserve(static_cast<std::size_t>(active_B) + picked.size());
  batch.cu_seqlens.push_back(0);
  for (int i = 0; i < active_B; ++i) {
    batch.tokens.push_back(group.rows[static_cast<std::size_t>(i)]->token);
    batch.cu_seqlens.push_back(static_cast<int32_t>(batch.tokens.size()));
    batch.slot_indices.push_back(group.rows[static_cast<std::size_t>(i)]->slot);
    batch.output_seqs.push_back(i);
    batch.output_slots.push_back(group.rows[static_cast<std::size_t>(i)]->slot);
  }
  for (std::size_t p = 0; p < picked.size(); ++p) {
    auto& job = *picked[p].job;
    const int len = picked[p].len;
    const auto& src_row = (*job.tokens)[0];
    batch.tokens.insert(batch.tokens.end(), src_row.begin() + job.offset, src_row.begin() + job.offset + len);
    batch.cu_seqlens.push_back(static_cast<int32_t>(batch.tokens.size()));
    batch.slot_indices.push_back(job.pool_slot);
    if (job.offset + len >= job.total_length) {
      batch.output_seqs.push_back(active_B + static_cast<int>(p));
      batch.output_slots.push_back(job.pool_slot);
    }
  }

  auto saved_row_adapters = std::move(group.state.row_adapters);
  group.state.adapter.reset();
  group.state.adapter_gpu.reset();
  group.state.adapter_identity.clear();
  group.state.initial_state_identity = "zero";
  group.state.effective_key.clear();
  group.state.advanced = false;
  group.logits.backend_workspace = decode_workspace;
  try {
    group.discard_draft();
    model->forward_varlen_async(batch, group.state, group.logits);
    decode_workspace = group.logits.backend_workspace;
    if (!group.rows.empty()) {
      postprocess_decoded_rows(group);
    }
    model->sync_decode(group.logits);
  } catch (...) {
    group.state.row_adapters = std::move(saved_row_adapters);
    auto err = std::current_exception();
    for (const auto& p : picked) {
      if (p.job->pool_slot >= 0) {
        group.free_slots.push_back(p.job->pool_slot);
        p.job->pool_slot = -1;
        --group.pinned_prefill_slots;
      }
      p.job->error = err;
      prefill_res.finished.push_back(p.job);
    }
    if (!group.rows.empty()) throw;
    return prefill_res;
  }
  group.state.row_adapters = std::move(saved_row_adapters);

  const int vocab = model->vocab_size();
  std::vector<DeviceCopy> export_copies;
  for (const auto& p : picked) {
    auto& job = *p.job;
    job.offset += p.len;
    if (job.offset >= job.total_length) {
      auto& st = *job.state;
      if (st.advanced && st.effective_key != group.state.effective_key) {
        job.error = std::make_exception_ptr(
            std::runtime_error("incompatible model/adapter/initial-state cache identity"));
      } else {
        auto& dst_logits = *job.logits;
        dst_logits.rows = 1;
        dst_logits.vocab_size = vocab;
        dst_logits.values.resize(static_cast<std::size_t>(vocab), "allocate varlen prefill logits");
        queue_state_row(group.state, job.pool_slot, st, 0, export_copies);
        queue_logits_row(group.logits, job.pool_slot, dst_logits, 0, export_copies);
        st.effective_key = group.state.effective_key;
        st.adapter_identity.clear();
        st.advanced = true;
      }
      group.free_slots.push_back(job.pool_slot);
      job.pool_slot = -1;
      --group.pinned_prefill_slots;
      prefill_res.finished.push_back(p.job);
    } else {
      prefill_res.rotated.push_back(p.job);
    }
  }
  if (!export_copies.empty()) {
    model->run_device_copies({export_copies});
  }
  rebuild_indexed(group);
  return prefill_res;
}

}  // namespace rwkv7_server
