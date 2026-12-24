#include "runtime.hpp"

namespace rwkv_online_rl::detail {
bool Runtime::can_continuous_batch(const Json::Value &r) const {
  if (!o_.continuous_batching || is_learner_only())
    return false;
  if (r.isMember("policy_version") &&
      !(is_actor_only() && r["continuous"].isBool() &&
        r["continuous"].asBool()))
    return false; // Historical policies still require the legacy path.
  const int req_max = r.isMember("max_tokens") && r["max_tokens"].isInt()
                          ? r["max_tokens"].asInt()
                          : o_.max_tokens;
  return req_max > 0;
}

std::shared_ptr<Runtime::ContinuousReq>
Runtime::parse_continuous_req(const Json::Value &r) const {
  if (is_learner_only())
    throw HttpError(400, "completions disabled in learner role");
  const auto &prompts = r["prompts"];
  require(prompts.isArray() && !prompts.empty() &&
              prompts.size() <= unsigned(o_.batch),
          "invalid prompts batch");
  auto req = std::make_shared<ContinuousReq>();
  if (r.isMember("policy_version")) {
    require(r["policy_version"].isString() &&
                !r["policy_version"].asString().empty(),
            "invalid pinned actor version");
    req->expected_version = r["policy_version"].asString();
  }
  req->requested_max_new = number(r, "max_tokens", o_.max_tokens, 0, 1048576);
  req->temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
  req->use_cache = flag(r, "use_cache", true) && cache_->capacity() > 0;
  req->rules = stop_rules(r);
  req->matcher =
      std::make_unique<rwkv7_server::TextStopMatcher>(req->rules.strings);
  require(!r.isMember("seed") || r["seed"].isUInt64(),
          "seed must be a nonnegative integer");
  const uint64_t seed =
      r.isMember("seed")
          ? r["seed"].asUInt64()
          : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
  req->rows.resize(prompts.size());
  req->remaining_rows = 0;
  for (size_t i = 0; i < req->rows.size(); ++i) {
    auto &row = req->rows[i];
    row.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
    row.limit =
        std::min(req->requested_max_new, o_.ctx - int(row.prompt.size()));
    row.active = row.limit > 0;
    if (row.active)
      ++req->remaining_rows;
    std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
    row.rng.seed(seq);
  }
  req->started = Clock::now();
  return req;
}

bool Runtime::matches_active(const ContinuousReq &req) const {
  return req.expected_version.empty() ||
         req.expected_version == policies_.back()->version;
}

void Runtime::continuous_admit_and_step(std::vector<ActiveSlot> &active_slots,
                                        std::deque<ActiveSlot> &pending_slots,
                                        float &active_temp) {
  if (weights_inconsistent_)
    throw HttpError(503, "actor weights inconsistent after failed sync; "
                         "retry /v1/weights/sync");
  auto &p = *policies_.back();
  const FrozenModelView &view = active_view_;
  const float *init_ptr = active_initial_.p;
  const int V = learner_.vocab;
  // 1. Determine surviving slots and admit newly waiting rows up to o_.batch.
  std::vector<int> keep_indices;
  std::vector<ActiveSlot> next_active;
  keep_indices.reserve(active_slots.size());
  next_active.reserve(size_t(o_.batch));
  for (size_t s = 0; s < active_slots.size(); ++s) {
    auto &slot = active_slots[s];
    if (slot.req->rows[slot.row_idx].active) {
      keep_indices.push_back(int(s));
      next_active.push_back(slot);
    }
  }
  const int kept = int(next_active.size());
  if (kept == 0 && !pending_slots.empty())
    active_temp = pending_slots.front().req->temperature;
  const int previous = int(active_slots.size());
  // Make admitted rows visible to the worker's exception handler before
  // allocating/compacting GPU buffers or running the first prefill.
  active_slots = std::move(next_active);
  std::vector<ActiveSlot> admitted;
  admitted.reserve(size_t(o_.batch));
  for (auto it = pending_slots.begin();
       it != pending_slots.end() && kept + int(admitted.size()) < o_.batch;) {
    if (std::abs(it->req->temperature - active_temp) <= 1e-6f) {
      admitted.push_back(*it);
      active_slots.push_back(*it);
      it = pending_slots.erase(it);
    } else {
      ++it;
    }
  }
  const int total_B = kept + int(admitted.size());
  if (total_B == 0) {
    active_slots.clear();
    return;
  }
  if (fast_) {
    if (!kept || kept != previous || !admitted.empty()) {
      fast_->resize(keep_indices, total_B, stream_.value);
      if (admitted.empty())
        sync();
    }
  } else {
    if (!decoder_ || decoder_->capacity() < o_.batch) {
      decoder_.reset();
      decoder_ =
          std::make_unique<BatchDecoder>(active_view_, o_.batch, stream_.value);
    }
    // Single compact/resize pass: keeps surviving rows in [0..kept) and opens
    // [kept..total_B) for newly admitted rows.
    if (kept == 0) {
      decoder_->reset_rows(total_B);
    } else if (kept != previous || !admitted.empty()) {
      decoder_->compact(keep_indices, total_B);
    }
  }
  if (!admitted.empty()) {
    std::vector<std::pair<int, Rollout *>> prefill_items;
    prefill_items.reserve(admitted.size());
    bool all_cache = true;
    for (size_t a = 0; a < admitted.size(); ++a) {
      auto &req = *admitted[a].req;
      auto &row = req.rows[admitted[a].row_idx];
      row.weight_epoch = active_weight_epoch_;
      row.policy_version = p.version;
      if (req.policy_version.empty()) {
        req.policy_version = p.version;
        req.policy_step_start = p.step;
        req.policy_step_end = p.step;
      }
      all_cache &= (req.use_cache && p.cache_enabled && cache_->capacity() > 0);
      prefill_items.push_back({kept + int(a), &row});
    }
    std::vector<std::vector<float>> init_logits;
    const auto prefill_start = Clock::now();
    prefill_dedup_into_decoder(p, view, init_ptr, all_cache, prefill_items,
                               init_logits, true);
    sync();
    const auto decode_start = Clock::now();
    for (const auto &slot : admitted) {
      auto &row = slot.req->rows[slot.row_idx];
      row.prefill_start = prefill_start;
      row.decode_start = decode_start;
    }
    parallel_for(admitted.size(), [&](size_t a) {
      auto &row = admitted[a].req->rows[admitted[a].row_idx];
      std::tie(row.next, row.next_logprob) =
          sample(init_logits[a].data(), V, active_temp, row.rng);
    });
    if (kept)
      for (auto &a : admitted)
        a.req->refilled = true;
  }

  // 2. Run ONE decode step across all active_slots simultaneously (Full CUDA
  // Graph + fused GPU online-softmax sampler when sampling).
  const int cur_slots = int(active_slots.size());
  std::vector<int> feed(cur_slots, 0);
  std::vector<float> u01(cur_slots, 0.0f);
  std::vector<int> next_tok(cur_slots, 0);
  std::vector<float> next_lp(cur_slots, 0.0f);
  std::vector<float> cache_logits_f32;
  std::uniform_real_distribution<float> unif(0.0f, 1.0f);
  std::vector<int> finished_cache_slots;
  std::vector<std::shared_ptr<ContinuousReq>> completed_reqs;
  int still_active = 0;
  for (int s = 0; s < cur_slots; ++s) {
    auto &req = *active_slots[s].req;
    auto &row = req.rows[active_slots[s].row_idx];
    req.peak_width = std::max(req.peak_width, cur_slots);
    row.generated.push_back(row.next);
    row.logprobs.push_back(row.next_logprob);
    row.prefix.push_back(row.next);
    feed[s] = row.next;
    const bool stop = stopped(req.rules, *req.matcher, row);
    if (stop)
      row.finish = "stop";
    if (stop || int(row.generated.size()) == row.limit) {
      row.active = false;
      req.policy_step_end = p.step;
      if (!o_.aligned_prefixes && req.use_cache && p.cache_enabled &&
          cache_->capacity() > 0 &&
          row.weight_epoch == active_weight_epoch_ &&
          row.policy_version == p.version)
        finished_cache_slots.push_back(s);
      if (--req.remaining_rows == 0)
        completed_reqs.push_back(active_slots[s].req);
    } else {
      u01[s] = unif(row.rng);
      ++still_active;
    }
  }
  const bool need_sample = (still_active > 0);
  if (need_sample || !finished_cache_slots.empty()) {
    if (fast_)
      fast_->sample(feed, active_temp, u01.data(), next_tok.data(),
                    next_lp.data());
    else
      decoder_->forward_and_sample(view, feed.data(), active_temp, u01.data(),
                                   next_tok.data(), next_lp.data(),
                                   need_sample);
    for (int s : finished_cache_slots) {
      auto &row = active_slots[s].req->rows[active_slots[s].row_idx];
      decoder_->row_logits_f32(s, cache_logits_f32);
      cache_put(p, row.prefix, cache_logits_f32.data(), s);
    }
    if (need_sample) {
      for (int s = 0; s < cur_slots; ++s) {
        auto &row = active_slots[s].req->rows[active_slots[s].row_idx];
        if (row.active) {
          row.next = next_tok[s];
          row.next_logprob = next_lp[s];
        }
      }
    }
  }
  // Resolve completed HTTP requests immediately while other requests keep
  // decoding on the very next iteration!
  for (auto &req : completed_reqs) {
    try {
      auto result = format_completions_response(
          req->policy_version, req->policy_step_start, req->policy_step_end,
          req->temperature, req->requested_max_new, req->rows, req->started);
      result["continuous"] = true;
      result["refilled"] = req->refilled;
      result["peak_width"] = req->peak_width;
      req->resolve(result);
    } catch (...) {
      req->reject(std::current_exception());
    }
  }
}
} // namespace rwkv_online_rl::detail
