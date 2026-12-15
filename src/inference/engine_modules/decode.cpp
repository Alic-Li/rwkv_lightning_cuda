#include "scheduler.hpp"
#include "rwkv/inference/utf8.hpp"
#include <algorithm>
#include <unordered_set>

namespace rwkv7_server {

void InferenceEngine::Scheduler::postprocess_decoded_row(Row& row) {
  auto& req = *row.request;
  const auto& o = req.options;
  const auto decoded = tokenizer->decode(row.token);
  row.pending += decoded;
  ++row.buffered_tokens;
  if (o.stop) {
    auto matched = req.text_stops->append(row.stop_tail, decoded);
    if (!matched.empty()) {
      req.stats.matched_stops[row.index] = std::move(matched);
      req.stats.finish_reasons[row.index] = "stop";
      row.stop_tail.clear();
    }
  }
  if (req.chunk_size > 0 && (row.step == 1 || row.buffered_tokens >= req.chunk_size)) flush(row, false);
  if (row.step >= req.options.max_tokens || req.stats.finish_reasons[row.index] == "stop")
    row.finished = true;
}

void InferenceEngine::Scheduler::postprocess_decoded_rows(Group& group) {
  for (auto& row : group.rows) postprocess_decoded_row(*row);
}

// A miss already owns its sampled token and penalty update. Hold it until
// all other rows have exhausted their accepted prefixes, then verify once.
void InferenceEngine::Scheduler::sample_decode_rows(Group& group) {
  std::vector<int> active;
  for (int i = 0; i < static_cast<int>(group.rows.size()); ++i) active.push_back(i);
  bool first_pass = true;
  while (!active.empty()) {
    std::vector<int> steps, slots;
    std::vector<GenerateOptions> options;
    const bool subset = active.size() != group.rows.size();
    for (int i : active) {
      steps.push_back(group.rows[i]->step);
      if (subset) {
        slots.push_back(group.rows[i]->slot);
        options.push_back(group.options[i]);
      }
    }
    group.logits.backend_workspace = decode_workspace;
    const auto tokens =
        sample_rows_indexed(group.logits, group.sampler, subset ? slots : group.active_slots,
                            subset ? options : group.options, steps, model->decode_stream(group.logits));
    group.decode_inflight = false;
    if (first_pass && decode_stats_enabled()) group.record_sample();
    first_pass = false;
    bool accepted = false;
    std::unordered_set<Request*> sampled;
    std::vector<int> next;
    for (std::size_t j = 0; j < active.size(); ++j) {
      const int i = active[j];
      auto& row = *group.rows[i];
      auto& req = *row.request;
      if (sampled.insert(&req).second) req.metrics->token();
      const auto& o = req.options;
      row.token = tokens[j];
      if (req.cancelled) {
        row.finished = true;
        continue;
      }
      if (!o.stop &&
          std::find(o.stop_tokens.begin(), o.stop_tokens.end(), row.token) != o.stop_tokens.end()) {
        req.stats.stop_token = true;
        req.stats.finish_reasons[row.index] = "stop";
        row.finished = true;
        continue;
      }
      ++row.step;
      ++req.stats.generated_tokens;
      if (group.draft && group.rows.size() > 1 &&
          group.draft->accept(i, row.token, row.slot, group.state, group.logits)) {
        accepted = true;
        postprocess_decoded_row(row);
        if (!row.finished) next.push_back(i);
      }
    }
    if (accepted) group.draft->sync_accepted();
    active.swap(next);
  }
  rebuild_indexed(group);
}

void InferenceEngine::Scheduler::step(Group& group) {
  rebuild(group, true);
  if (group.rows.empty()) return;
  std::vector<int> steps;
  steps.reserve(group.rows.size());
  for (const auto& row : group.rows) {
    steps.push_back(row->step);
  }
  group.logits.backend_workspace = decode_workspace;
  const auto tokens =
      sample_rows(group.logits, group.sampler, group.options, steps, model->decode_stream(group.logits));
  std::unordered_set<Request*> sampled;
  // Fast O(B) pass: filter EOS/cancelled rows immediately; heavy detokenize,
  // TextStopMatcher, UTF-8 framing and SSE flush overlap with GPU decode!
  for (size_t i = 0; i < group.rows.size(); ++i) {
    auto& row = *group.rows[i];
    auto& req = *row.request;
    if (sampled.insert(&req).second) req.metrics->token();
    const auto& o = req.options;
    row.token = tokens[i];
    if (req.cancelled) {
      row.finished = true;
      continue;
    }
    if (!o.stop && std::find(o.stop_tokens.begin(), o.stop_tokens.end(), row.token) != o.stop_tokens.end()) {
      req.stats.stop_token = true;
      req.stats.finish_reasons[row.index] = "stop";
      row.finished = true;  // EOS is not fed back into the reusable state.
      continue;
    }
    ++row.step;
    ++req.stats.generated_tokens;
  }
  // Remove EOS/cancelled rows before forwarding. Length/text-stop rows must
  // consume their last visible token before exporting a resumable state.
  rebuild(group);
  if (group.rows.empty()) return;
  std::vector<int64_t> decode;
  decode.reserve(group.rows.size());
  for (const auto& row : group.rows) decode.push_back(row->token);
  group.logits.backend_workspace = decode_workspace;
  model->forward_decode_async(decode, group.state, group.logits);
  decode_workspace = group.logits.backend_workspace;

  // CPU post-processing runs concurrently while GPU executes decode!
  for (auto& row_ptr : group.rows) {
    auto& row = *row_ptr;
    auto& req = *row.request;
    const auto& o = req.options;
    const auto decoded = tokenizer->decode(row.token);
    row.pending += decoded;
    ++row.buffered_tokens;
    if (o.stop) {
      auto matched = req.text_stops->append(row.stop_tail, decoded);
      if (!matched.empty()) {
        req.stats.matched_stops[row.index] = std::move(matched);
        req.stats.finish_reasons[row.index] = "stop";
        row.stop_tail.clear();
      }
    }
    if (req.chunk_size > 0 && (row.step == 1 || row.buffered_tokens >= req.chunk_size)) flush(row, false);
    if (row.step >= req.options.max_tokens || req.stats.finish_reasons[row.index] == "stop")
      row.finished = true;
  }
  model->sync_decode(group.logits);
  rebuild(group);
}

}  // namespace rwkv7_server
