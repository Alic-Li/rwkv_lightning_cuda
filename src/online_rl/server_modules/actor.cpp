#include "runtime.hpp"

namespace rwkv_online_rl::detail {
StopRules Runtime::stop_rules(const Json::Value &r) const {
  StopRules rules;
  const bool numeric =
      r.isMember("stop_token_ids") || r.isMember("stop_token_sequences");
  const bool ignore_eos = flag(r, "ignore_eos", false);
  if (r.isMember("stop_token_ids")) {
    require(r["stop_token_ids"].isArray(), "stop_token_ids must be an array");
    for (const auto &id : r["stop_token_ids"]) {
      require(id.isInt() && id.asInt() >= 0 && id.asInt() < learner_.vocab,
              "invalid stop token");
      rules.ids.insert(id.asInt());
    }
  }
  if (r.isMember("stop_token_sequences")) {
    const auto &list = r["stop_token_sequences"];
    require(list.isArray() && list.size() <= kMaxStopSequences,
            "stop_token_sequences must be an array of at most 64 sequences");
    for (const auto &sequence : list) {
      require(sequence.isArray() && !sequence.empty() && sequence.size() <= 64,
              "each stop token sequence must hold 1..64 tokens");
      rules.sequences.push_back(tokens(sequence, 64));
    }
  }
  if (r.isMember("stop"))
    rules.strings = text_stops(r["stop"]);
  else if (!numeric)
    rules.strings = o_.stop;
  if (!ignore_eos && !r.isMember("stop_token_ids") && !rules.strings.empty() &&
      learner_.vocab > 0) {
    rules.ids.insert(0);
  }
  return rules;
}

bool Runtime::stopped(const StopRules &rules,
                      const rwkv7_server::TextStopMatcher &matcher,
                      Rollout &row) const {
  const int id = row.generated.back();
  if (rules.ids.count(id)) {
    row.matched = id;
    return true;
  }
  for (const auto &sequence : rules.sequences)
    if (row.generated.size() >= sequence.size() &&
        std::equal(sequence.rbegin(), sequence.rend(),
                   row.generated.rbegin())) {
      row.matched = Json::Value(Json::arrayValue);
      for (int t : sequence)
        row.matched.append(t);
      return true;
    }
  // Reuse inference semantics exactly: match only the generated suffix at
  // a token boundary, preserving raw UTF-8 bytes and request order.
  auto matched = matcher.append(row.stop_tail, tokenizer_.decode(id));
  if (!matched.empty()) {
    row.matched = std::move(matched);
    row.stop_tail.clear();
    return true;
  }
  return false;
}

void Runtime::prefill_dedup_into_decoder(
    Policy &p, const FrozenModelView &view, const float *init_ptr,
    bool use_cache, const std::vector<std::pair<int, Rollout *>> &items,
    std::vector<std::vector<float>> &out_logits, bool load_decoder) {
  const int V = learner_.vocab;
  out_logits.resize(items.size());
  // Group indices by identical prompt token sequence.
  std::vector<bool> visited(items.size(), false);
  for (size_t i = 0; i < items.size(); ++i) {
    if (visited[i])
      continue;
    std::vector<size_t> group{i};
    visited[i] = true;
    const auto &ref_prompt = items[i].second->prompt;
    for (size_t j = i + 1; j < items.size(); ++j) {
      if (!visited[j] && items[j].second->prompt == ref_prompt) {
        visited[j] = true;
        group.push_back(j);
      }
    }
    auto &lead = *items[i].second;
    lead.prefix.assign(lead.prompt.begin(), lead.prompt.end());
    const bool blocks = use_cache && o_.aligned_prefixes;
    auto hit = use_cache && !blocks ? cache_->find(p.version, lead.prefix)
                                    : rwkv7_server::PrefixCachePool::none;
    size_t cached = cache_->length(hit);
    std::vector<float> last;
    if (cached) {
      last.resize(V);
      auto *slot = cache_->data(hit);
      bool gpu = cache_->gpu(hit);
      auto &state = actor_exec_->state();
      auto &shifts = actor_exec_->shifts();
      sync();
      rwkv7_server::copy_cache_bytes(state.p, true, slot, gpu,
                                     state.n * sizeof(float));
      slot += state.n * sizeof(float);
      rwkv7_server::copy_cache_bytes(shifts.p, true, slot, gpu,
                                     shifts.n * sizeof(bf16));
      slot += shifts.n * sizeof(bf16);
      rwkv7_server::copy_cache_bytes(last.data(), false, slot, gpu,
                                     V * sizeof(float));
      rwkv7_server::check_cache_copy(cudaStreamSynchronize(nullptr));
      cache_->promote(hit, [&](unsigned char *hot) {
        write_snapshot(hot, true, last.data(), -1);
      });
    } else {
      actor_exec_->reset(init_ptr);
      // Keep the final prediction in its original chunk. Decoder states
      // can have different BF16 rounding and must not be substituted.
      if (blocks)
        cached =
            restore_block(p.version, lead.prompt, 0, lead.prompt.size() - 1);
    }
    for (size_t off = cached; off < lead.prompt.size(); off += o_.chunk) {
      actor_exec_->prefill(
          view, lead.prompt.data() + off,
          int(std::min(size_t(o_.chunk), lead.prompt.size() - off)),
          off + o_.chunk >= lead.prompt.size() ? LogitsMode::Last
                                               : LogitsMode::None);
      if (blocks && off + o_.chunk <= lead.prompt.size())
        save_block(p.version, lead.prompt, off + o_.chunk);
    }
    if (cached < lead.prompt.size()) {
      last = actor_exec_->last_logits();
      if (use_cache && !blocks)
        cache_put(p, lead.prefix, last.data());
    }
    for (size_t idx : group) {
      auto &r = *items[idx].second;
      r.prefix.assign(r.prompt.begin(), r.prompt.end());
      r.cached = cached;
      out_logits[idx] = last;
      if (load_decoder) {
        if (fast_)
          fast_->load(items[idx].first, actor_exec_->state().p,
                      actor_exec_->shifts().p, int(lead.prompt.size()),
                      stream_.value);
        else
          decoder_->load(items[idx].first, actor_exec_->state().p,
                         actor_exec_->shifts().p);
      }
    }
  }
}

Json::Value Runtime::format_completions_response(
    const std::string &policy_ver, uint64_t policy_step,
    uint64_t policy_step_end, float temperature, int requested_max_new,
    const std::vector<Rollout> &rows, Clock::time_point started) const {
  Json::Value out;
  out["policy_version"] = policy_ver;
  out["step"] = Json::UInt64(policy_step);
  if (policy_step_end != policy_step)
    out["policy_step_end"] = Json::UInt64(policy_step_end);
  out["temperature"] = temperature;
  out["max_tokens"] = requested_max_new;
  out["completions"] = Json::Value(Json::arrayValue);
  const auto response_ready = Clock::now();
  size_t cached = 0, prefilled = 0, generated = 0;
  for (const auto &row : rows) {
    Json::Value item;
    item["tokens"] = Json::Value(Json::arrayValue);
    item["logprobs"] = Json::Value(Json::arrayValue);
    for (size_t k = 0; k < row.generated.size(); ++k) {
      item["tokens"].append(row.generated[k]);
      item["logprobs"].append(row.logprobs[k]);
    }
    if (row.decode_start != Clock::time_point{}) {
      item["actor_queue_ms"] = elapsed_ms(started, row.prefill_start);
      item["prefill_ms"] = elapsed_ms(row.prefill_start, row.decode_start);
      item["decode_ms"] = elapsed_ms(row.decode_start, response_ready);
    }
    item["cached_prompt_tokens"] = Json::UInt64(row.cached);
    item["prefill_tokens"] = Json::UInt64(row.prompt.size() - row.cached);
    item["finish_reason"] = row.finish;
    item["max_tokens"] = row.limit;
    const bool truncated = requested_max_new > 0 && row.finish == "length";
    item["truncated"] = truncated;
    if (truncated)
      item["truncation_reason"] =
          row.limit < requested_max_new ? "context_length" : "max_tokens";
    if (!row.matched.isNull())
      item["matched_stop"] = row.matched;
    auto text = tokenizer_.decode(row.generated);
    item["text"] = rwkv7_server::take_complete_utf8(text, true);
    out["completions"].append(item);
    cached += row.cached;
    prefilled += row.prompt.size() - row.cached;
    generated += row.generated.size();
  }
  out["cached_prompt_tokens"] = Json::UInt64(cached);
  out["prefill_tokens"] = Json::UInt64(prefilled);
  out["generated_tokens"] = Json::UInt64(generated);
  out["seconds"] =
      std::chrono::duration<double>(Clock::now() - started).count();
  return out;
}

Json::Value Runtime::completions(const Json::Value &r) {
  if (!o_.decode_model.empty())
    throw HttpError(400, "actor decode requires continuous completions");
  if (is_learner_only())
    throw HttpError(400, "completions disabled in learner role");
  if (weights_inconsistent_)
    throw HttpError(503, "actor weights inconsistent after failed sync; "
                         "retry /v1/weights/sync");
  auto p = policy(r);
  const auto &prompts = r["prompts"];
  require(prompts.isArray() && !prompts.empty() &&
              prompts.size() <= unsigned(o_.batch),
          "invalid prompts batch");
  const int requested_max_new =
      number(r, "max_tokens", o_.max_tokens, 0, 1048576);
  int max_new = 0, active = 0;
  float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
  bool use_cache =
      flag(r, "use_cache", true) && p->cache_enabled && cache_->capacity() > 0;
  const StopRules rules = stop_rules(r);
  const rwkv7_server::TextStopMatcher matcher(rules.strings);
  require(!r.isMember("seed") || r["seed"].isUInt64(),
          "seed must be a nonnegative integer");
  // Row i draws from its own stream seeded by (seed, i), so a prompt's
  // sample does not depend on the other prompts in the request.
  const uint64_t seed =
      r.isMember("seed")
          ? r["seed"].asUInt64()
          : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
  std::vector<Rollout> rows(prompts.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    auto &row = rows[i];
    row.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
    // A safety cap need not fit in the remaining context. Stop each row
    // at its own capacity, without truncating any existing history.
    row.limit = std::min(requested_max_new, o_.ctx - int(row.prompt.size()));
    row.active = row.limit > 0;
    active += row.active;
    max_new = std::max(max_new, row.limit);
    std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
    row.rng.seed(seq);
  }
  auto started = Clock::now();
  const int V = learner_.vocab, B = int(rows.size());
  // Use fixed-address active_view_ for latest policy so BatchDecoder CUDA
  // Graphs survive across publish() without re-capture!
  const bool use_active_mirror =
      (p == policies_.back() && active_initial_.n == initial_.n);
  const FrozenModelView &run_view = use_active_mirror ? active_view_ : p->view;
  const float *run_init = use_active_mirror ? active_initial_.p : p->initial.p;
  if (max_new > 0) {
    if (!decoder_ || decoder_->capacity() < B) {
      decoder_.reset();
      decoder_ = std::make_unique<BatchDecoder>(run_view, B, stream_.value);
    } else {
      decoder_->reset_rows(B);
    }
  }
  std::vector<std::pair<int, Rollout *>> prefill_items;
  prefill_items.reserve(B);
  for (int i = 0; i < B; ++i)
    prefill_items.push_back({i, &rows[i]});
  std::vector<std::vector<float>> row_logits;
  prefill_dedup_into_decoder(*p, run_view, run_init, use_cache, prefill_items,
                             row_logits, max_new > 0);
  sync();
  std::vector<int> slot_to_row(B);
  std::iota(slot_to_row.begin(), slot_to_row.end(), 0);
  std::vector<int> feed(B, 0);
  std::vector<float> u01(B, 0.0f);
  std::vector<int> next_tok(B, 0);
  std::vector<float> next_lp(B, 0.0f);
  std::vector<float> cache_logits_f32;
  std::uniform_real_distribution<float> unif(0.0f, 1.0f);
  parallel_for(slot_to_row.size(), [&](size_t s) {
    const int i = slot_to_row[s];
    auto &row = rows[i];
    if (!row.active)
      return;
    std::tie(row.next, row.next_logprob) =
        sample(row_logits[i].data(), V, temperature, row.rng);
  });
  for (int j = 0; j < max_new && active; ++j) {
    const int cur_slots = int(slot_to_row.size());
    feed.resize(cur_slots);
    u01.resize(cur_slots);
    next_tok.resize(cur_slots);
    next_lp.resize(cur_slots);
    std::vector<int> finished_slots;
    int next_active = active;
    for (int s = 0; s < cur_slots; ++s) {
      auto &row = rows[slot_to_row[s]];
      if (!row.active) {
        feed[s] = row.next;
        u01[s] = 0.0f;
        continue;
      }
      row.generated.push_back(row.next);
      row.logprobs.push_back(row.next_logprob);
      row.prefix.push_back(row.next);
      feed[s] = row.next;
      const bool stop = stopped(rules, matcher, row);
      if (stop)
        row.finish = "stop";
      if (stop || int(row.generated.size()) == row.limit) {
        row.active = false;
        --next_active;
        if (use_cache && !o_.aligned_prefixes)
          finished_slots.push_back(s);
      } else if (j + 1 < max_new) {
        u01[s] = unif(row.rng);
      }
    }
    active = next_active;
    const bool need_sample = (j + 1 < max_new && active > 0);
    // Advance through the FINAL generated token too when caching or still
    // decoding so cached state & logits describe the entire returned history.
    if (need_sample || !finished_slots.empty()) {
      decoder_->forward_and_sample(run_view, feed.data(), temperature,
                                   u01.data(), next_tok.data(), next_lp.data(),
                                   need_sample);
      for (int s : finished_slots) {
        auto &row = rows[slot_to_row[s]];
        decoder_->row_logits_f32(s, cache_logits_f32);
        cache_put(*p, row.prefix, cache_logits_f32.data(), s);
      }
    }
    if (!need_sample)
      break;
    for (int s = 0; s < cur_slots; ++s) {
      auto &row = rows[slot_to_row[s]];
      if (row.active) {
        row.next = next_tok[s];
        row.next_logprob = next_lp[s];
      }
    }
    // Compact finished rows out of BatchDecoder so short sequences stop
    // wasting dense GEMM/WKV compute.
    if (active > 0 && active < cur_slots &&
        (cur_slots - active >= 2 || active <= 4)) {
      std::vector<int> keep_slots;
      std::vector<int> next_slot_to_row;
      keep_slots.reserve(active);
      next_slot_to_row.reserve(active);
      for (int s = 0; s < cur_slots; ++s) {
        if (rows[slot_to_row[s]].active) {
          keep_slots.push_back(s);
          next_slot_to_row.push_back(slot_to_row[s]);
        }
      }
      decoder_->compact(keep_slots);
      slot_to_row = std::move(next_slot_to_row);
    }
  }
  return format_completions_response(p->version, p->step, p->step, temperature,
                                     requested_max_new, rows, started);
}

Json::Value Runtime::logprobs(const Json::Value &r) {
  auto p = policy(r);
  const auto &sequences = r["sequences"];
  require(sequences.isArray() && !sequences.empty() &&
              sequences.size() <= unsigned(o_.batch),
          "invalid sequences batch");
  float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
  std::vector<std::vector<int>> batch;
  for (const auto &v : sequences) {
    batch.push_back(tokens(v, o_.ctx));
    require(batch.back().size() >= 2, "each sequence needs two tokens");
  }
  auto started = Clock::now();
  Json::Value out;
  out["policy_version"] = p->version;
  out["step"] = Json::UInt64(p->step);
  out["temperature"] = temperature;
  out["logprobs"] = Json::Value(Json::arrayValue);
  const bool use_active_mirror =
      (p == policies_.back() && active_initial_.n > 0 && !is_learner_only());
  if (weights_inconsistent_ && (is_actor_only() || use_active_mirror))
    throw HttpError(503, "actor weights inconsistent after failed sync; "
                         "retry /v1/weights/sync");
  const FrozenModelView &score_view =
      use_active_mirror ? active_view_ : p->view;
  const float *score_init =
      use_active_mirror ? active_initial_.p : p->initial.p;
  std::vector<std::vector<float>> suffixes;
  if (r.isMember("score_from")) {
    const auto &starts = r["score_from"];
    require(starts.isArray() && starts.size() == batch.size(),
            "score_from must align with sequences");
    std::vector<size_t> first;
    for (const auto &v : starts) {
      require(v.isUInt() && v.asUInt() > 0 &&
                  v.asUInt() < batch[first.size()].size(),
              "score_from requires valid target indices");
      first.push_back(v.asUInt());
    }
    size_t saved = 0;
    ScoreCheckpoints checkpoints;
    const bool persistent = o_.aligned_prefixes && is_learner_only() &&
                            p == reference_ && flag(r, "use_cache", true);
    const auto before = restored_tokens_;
    const auto id = "ref/" + p->version;
    if (persistent) {
      checkpoints.restore = [&](const auto &ids, size_t start, size_t end) {
        return restore_block(id, ids, start, end);
      };
      checkpoints.save = [&](const auto &ids, size_t end) {
        save_block(id, ids, end);
      };
    }
    suffixes = actor_exec_->score_tree(
        score_view, batch, first, score_init, temperature, saved,
        persistent ? &checkpoints : nullptr, flag(r, "suffix_head", false));
    out["cached_prefix_tokens"] = Json::UInt64(restored_tokens_ - before);
    out["prefix_saved_tokens"] = Json::UInt64(saved);
    out["score_from"] = starts;
  }
  for (size_t i = 0; i < batch.size(); ++i) {
    Json::Value row(Json::arrayValue);
    auto scores = suffixes.empty() ? actor_exec_->score(score_view, batch[i],
                                                        score_init, temperature)
                                   : std::move(suffixes[i]);
    for (float v : scores)
      row.append(v);
    out["logprobs"].append(row);
  }
  out["seconds"] =
      std::chrono::duration<double>(Clock::now() - started).count();
  return out;
}
} // namespace rwkv_online_rl::detail
