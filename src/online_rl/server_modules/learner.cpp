#include "runtime.hpp"

namespace rwkv_online_rl::detail {
float Runtime::accumulate_gradients(const std::vector<Sample> &batch,
                                    size_t global_kept,
                                    const BackwardOptions &bwd_opts,
                                    RlBackwardStats *rl_stats,
                                    size_t *prefix_saved, bool clear) {
  float loss = 0;
  if (trainer_) {
    if (clear)
      trainer_->zero_gradient();
  } else
    gpu_check(cudaMemsetAsync(gradient_.p, 0, gradient_.n * sizeof(float),
                              stream_.value),
              "clear state gradient");
  if (prefix_saved && trainer_ &&
      learner_exec_->backward_tree(learner_, batch, initial_.p, global_kept,
                                   bwd_opts, rl_stats, loss, *prefix_saved))
    return loss;
  // One CE temperature per packed pass: group equal temperatures, keeping
  // request order within each group.
  std::vector<size_t> order(batch.size());
  std::iota(order.begin(), order.end(), size_t(0));
  const size_t lanes = size_t(learner_exec_->lanes());
  // In a single lane, local length sorting changes FP32 summation order
  // when the same update arrives in several transport parts.
  if (lanes > 1)
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      if (batch[a].temperature != batch[b].temperature)
        return batch[a].temperature < batch[b].temperature;
      return batch[a].tokens.size() > batch[b].tokens.size();
    });
  for (size_t first = 0; first < order.size();) {
    const float temperature = batch[order[first]].temperature;
    size_t last = first;
    while (last < order.size() && last - first < lanes &&
           batch[order[last]].temperature == temperature)
      ++last;
    if (lanes == 1) {
      const auto &s = batch[order[first]];
      loss += learner_exec_->backward(
          learner_, s.tokens, s.weights, initial_.p, global_kept, temperature,
          nullptr, nullptr, bwd_opts, s.has_rl_meta ? &s.rl_meta : nullptr,
          s.has_rl_meta ? rl_stats : nullptr);
    } else {
      std::vector<std::vector<int>> tokens;
      std::vector<std::vector<float>> weights;
      std::vector<std::vector<TokenRlMeta>> rl_meta;
      bool any_rl = false;
      for (size_t i = first; i < last; ++i)
        any_rl |= batch[order[i]].has_rl_meta;
      for (size_t i = first; i < last; ++i) {
        tokens.push_back(batch[order[i]].tokens);
        weights.push_back(batch[order[i]].weights);
        if (any_rl) {
          if (batch[order[i]].has_rl_meta)
            rl_meta.push_back(batch[order[i]].rl_meta);
          else
            rl_meta.emplace_back(batch[order[i]].tokens.size());
        }
      }
      loss += learner_exec_->backward_packed(
          learner_, tokens, weights, initial_.p, global_kept, temperature,
          nullptr, nullptr, bwd_opts, any_rl ? &rl_meta : nullptr,
          any_rl ? rl_stats : nullptr);
    }
    // In consistent mode add samples in request order, one lane at a time;
    // in auto mode (LPT virtual-stream packing), state_gradient() already
    // holds the exact reduced sum across all virtual streams.
    if (!miss_) {
      const size_t lane = size_t(learner_.heads) * 4096;
      if (lanes == 1 || !consistent_forward_enabled()) {
        for (int l = 0; l < learner_.layers; ++l)
          reduce_state_gradient_f32(stream_.value, 1, learner_.heads, 64,
                                    learner_exec_->state_gradient() +
                                        size_t(l) * lane,
                                    gradient_.p + size_t(l) * lane, true);
      } else {
        for (size_t b = 0; b < last - first; ++b)
          for (int l = 0; l < learner_.layers; ++l)
            reduce_state_gradient_f32(stream_.value, 1, learner_.heads, 64,
                                      learner_exec_->lane_state_gradients() +
                                          (size_t(l) * lanes + b) * lane,
                                      gradient_.p + size_t(l) * lane, true);
      }
    }
    first = last;
  }
  return loss;
}

Json::Value Runtime::train(const Json::Value &r) {
  if (is_actor_only())
    throw HttpError(400, "train is disabled in actor role");
#ifdef RWKV_NCCL_DP
  const bool dp_active = dp_ != nullptr;
#else
  const bool dp_active = false;
#endif
  if (!dp_active && r.isMember("accumulation"))
    throw HttpError(400, "accumulation requires DP");
  std::exception_ptr validation_error;
  std::shared_ptr<Policy> p;
  uint64_t policy_lag = 0;
  float lr = 0.0f;
  float temperature = 1.0f;
  float max_grad_norm = o_.max_grad_norm;
  BackwardOptions bwd_opts;
  bwd_opts.ppo_clip_low = o_.ppo_clip_low;
  bwd_opts.ppo_clip_high = o_.ppo_clip_high;
  bwd_opts.ppo_dual_clip = o_.ppo_dual_clip;
  bwd_opts.tis_cap = o_.tis_cap;
  bwd_opts.kl_beta = o_.kl_beta;
  bwd_opts.kl_exp_cap = o_.kl_exp_cap;
  AnchorOpdConfig opd_cfg = o_.opd;
  AnchorOpdStats opd_stats;
  bool any_opd_input = false;
  AdvantageEquilibriumConfig eq_cfg = o_.adv_eq;
  AdvantageEquilibriumStats eq_stats;
  bool has_eq_request = false;
  struct SampleOpdMeta {
    std::string episode_id;
    bool has_episode_id = false;
    std::vector<float> teacher_pmi;
    std::vector<int> token_classes;
    bool has_opd = false;
    bool has_token_classes = false;
  };
  std::vector<Sample> batch;
  std::vector<SampleOpdMeta> opd_batch;
  size_t kept = 0, positions = 0;
  size_t expected_is = 0, expected_kl = 0;
  size_t global_kept = 0;
  bool any_weight = false;
  bool enforce_rl_metrics = false;
  Accumulation acc;
  int part = 0, parts = 1;
  std::string agreement;
  try {
    require(!r.isMember("enforce_rl_metrics") ||
                r["enforce_rl_metrics"].isBool(),
            "enforce_rl_metrics must be boolean");
    enforce_rl_metrics = r["enforce_rl_metrics"].asBool();
    require(!r.isMember("prefix_tree") || r["prefix_tree"].isBool(),
            "prefix_tree must be boolean");
    require(!r["prefix_tree"].asBool() || (trainer_ && o_.micro_bsz == 1),
            "prefix_tree needs adapter training with --micro-bsz 1");
    require(r["policy_version"].isString(),
            "train requires policy_version from rollout");
    p = policy(r);
    if (r.isMember("policy_step"))
      require(r["policy_step"].isUInt64() &&
                  r["policy_step"].asUInt64() == p->step,
              "policy_step disagrees with policy_version");
    if (r.isMember("expected_step"))
      require(r["expected_step"].isUInt64() &&
                  r["expected_step"].asUInt64() == step_,
              "unexpected learner step");
    if (o_.max_policy_lag == 0) {
      if (p != policies_.back() || p->step != step_)
        throw HttpError(409, "stale rollout: publish the learner and collect a "
                             "new on-policy batch");
    } else {
      if (p->step > step_ || (step_ - p->step) > uint64_t(o_.max_policy_lag))
        throw HttpError(409, "rollout exceeds --max-policy-lag (" +
                                 std::to_string(o_.max_policy_lag) + ")");
    }
    policy_lag = step_ >= p->step ? (step_ - p->step) : 0;
    const auto &rows = r["samples"];
    require(rows.isArray() && (dp_active || !rows.empty()) &&
                rows.size() <= unsigned(o_.batch),
            "invalid training batch");
    require(r.isMember("learning_rate"),
            "train requires learning_rate for every step");
    lr = real(r, "learning_rate", 0.0f, 1e-12f, 10.0f);
    temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    max_grad_norm = real(r, "max_grad_norm", o_.max_grad_norm, 0.0f, 1e6f);
    bwd_opts.ppo_clip_low =
        real(r, "ppo_clip_low", o_.ppo_clip_low, 0.0f, 0.9999f);
    bwd_opts.ppo_clip_high =
        real(r, "ppo_clip_high", o_.ppo_clip_high, 0.0f, 100.0f);
    bwd_opts.ppo_dual_clip =
        real(r, "ppo_dual_clip", o_.ppo_dual_clip, 0.0f, 1e6f);
    require(bwd_opts.ppo_dual_clip == 0.0f || bwd_opts.ppo_dual_clip > 1.0f,
            "ppo_dual_clip must be 0 (disabled) or > 1.0");
    bwd_opts.tis_cap = real(r, "tis_cap", o_.tis_cap, 0.0f, 1e6f);
    bwd_opts.kl_beta = real(r, "kl_beta", o_.kl_beta, 0.0f, 100.0f);
    bwd_opts.kl_exp_cap = real(r, "kl_exp_cap", o_.kl_exp_cap, 1.0f, 1e6f);
    if (r.isMember("anchor_opd") && !r["anchor_opd"].isNull()) {
      const auto &ao = r["anchor_opd"];
      require(ao.isObject(), "anchor_opd must be an object");
      opd_cfg.lambda = real(ao, "lambda", opd_cfg.lambda, 0.0f, 100.0f);
      opd_cfg.z_clip = real(ao, "z_clip", opd_cfg.z_clip, 1e-6f, 100.0f);
      opd_cfg.min_std = real(ao, "min_std", opd_cfg.min_std, 1e-6f, 100.0f);
      opd_cfg.min_factor =
          real(ao, "min_factor", opd_cfg.min_factor, 1e-6f, 1.0f);
      opd_cfg.max_factor =
          real(ao, "max_factor", opd_cfg.max_factor, 1.0f, 100.0f);
      opd_cfg.pmi_clip = real(ao, "pmi_clip", opd_cfg.pmi_clip, 1e-6f, 100.0f);
      if (ao.isMember("min_class_tokens") &&
          !ao["min_class_tokens"].isNull()) {
        require(ao["min_class_tokens"].isInt() &&
                    ao["min_class_tokens"].asInt() >= 1,
                "anchor_opd.min_class_tokens must be integer >= 1");
        opd_cfg.min_class_tokens = ao["min_class_tokens"].asInt();
      }
      if (ao.isMember("class_wise") && !ao["class_wise"].isNull()) {
        require(ao["class_wise"].isBool(),
                "anchor_opd.class_wise must be boolean");
        opd_cfg.class_wise = ao["class_wise"].asBool();
      }
    }
    opd_cfg.validate();
    if (r.isMember("advantage_equilibrium") &&
        !r["advantage_equilibrium"].isNull()) {
      has_eq_request = true;
      const auto &eq = r["advantage_equilibrium"];
      require(eq.isObject(), "advantage_equilibrium must be an object");
      if (eq.isMember("length_norm") && !eq["length_norm"].isNull()) {
        require(eq["length_norm"].isString(),
                "advantage_equilibrium.length_norm must be string");
        eq_cfg.length_norm = eq["length_norm"].asString();
      }
      eq_cfg.length_min_scale = real(eq, "length_min_scale",
                                     eq_cfg.length_min_scale, 1e-6f, 1.0f);
      eq_cfg.length_max_scale = real(eq, "length_max_scale",
                                     eq_cfg.length_max_scale, 1.0f, 100.0f);
      eq_cfg.neg_scale = real(eq, "neg_scale", eq_cfg.neg_scale, 0.0f, 2.0f);
      eq_cfg.max_neg_pos_ratio = real(eq, "max_neg_pos_ratio",
                                      eq_cfg.max_neg_pos_ratio, 0.0f, 10.0f);
      eq_cfg.neg_damp_floor =
          real(eq, "neg_damp_floor", eq_cfg.neg_damp_floor, 0.0f, 1.0f);
      if (eq.isMember("preserve_l1_cap") && !eq["preserve_l1_cap"].isNull()) {
        require(eq["preserve_l1_cap"].isBool(),
                "advantage_equilibrium.preserve_l1_cap must be boolean");
        eq_cfg.preserve_l1_cap = eq["preserve_l1_cap"].asBool();
      }
    }
    try {
      eq_cfg.validate();
    } catch (const std::invalid_argument &e) {
      throw HttpError(400, e.what());
    }
    for (const auto &row : rows) {
      require(row.isObject(), "sample must be an object");
      Sample s;
      SampleOpdMeta om;
      s.temperature = real(row, "temperature", temperature, 0.01f, 100.0f);
      if (row.isMember("episode_id") && !row["episode_id"].isNull()) {
        if (row["episode_id"].isString())
          om.episode_id = row["episode_id"].asString();
        else if (row["episode_id"].isInt64())
          om.episode_id = std::to_string(row["episode_id"].asInt64());
        else
          throw HttpError(400, "episode_id must be a string or integer");
        om.has_episode_id = true;
      }
      auto append = [&](const Json::Value &turn, const Json::Value &fallback) {
        require(turn.isObject(), "turn must be an object");
        auto ids = tokens(turn["tokens"], o_.ctx);
        const auto &mask = turn["loss_mask"];
        require(mask.isArray() && mask.size() == ids.size(),
                "loss_mask must align with tokens");
        const auto &adv =
            turn.isMember("advantages") ? turn["advantages"] : fallback;
        require(adv.isNumeric() || (adv.isArray() && adv.size() == ids.size()),
                "advantages must be a signed scalar or token-aligned array");
        const char *beh_key =
            turn.isMember("behavior_logprobs")
                ? "behavior_logprobs"
                : (turn.isMember("old_logprobs") ? "old_logprobs" : nullptr);
        const bool has_beh = beh_key != nullptr && !turn[beh_key].isNull();
        if (has_beh) {
          require(turn[beh_key].isArray() && turn[beh_key].size() == ids.size(),
                  std::string(beh_key) + " must align with tokens");
        }
        const bool has_ref =
            turn.isMember("ref_logprobs") && !turn["ref_logprobs"].isNull();
        if (has_ref) {
          require(turn["ref_logprobs"].isArray() &&
                      turn["ref_logprobs"].size() == ids.size(),
                  "ref_logprobs must align with tokens");
        }
        const bool has_pmi =
            turn.isMember("teacher_pmi") && !turn["teacher_pmi"].isNull();
        const bool has_priv = turn.isMember("teacher_priv_logprobs") &&
                              !turn["teacher_priv_logprobs"].isNull();
        const bool has_blind = turn.isMember("teacher_blind_logprobs") &&
                               !turn["teacher_blind_logprobs"].isNull();
        require(!(has_pmi && (has_priv || has_blind)),
                "use either teacher_pmi or "
                "teacher_priv_logprobs+teacher_blind_logprobs");
        require(has_priv == has_blind,
                "teacher_priv_logprobs and teacher_blind_logprobs must be "
                "provided together");
        if (has_pmi) {
          require(turn["teacher_pmi"].isArray() &&
                      turn["teacher_pmi"].size() == ids.size(),
                  "teacher_pmi must align with tokens");
        }
        if (has_priv) {
          require(turn["teacher_priv_logprobs"].isArray() &&
                      turn["teacher_priv_logprobs"].size() == ids.size() &&
                      turn["teacher_blind_logprobs"].isArray() &&
                      turn["teacher_blind_logprobs"].size() == ids.size(),
                  "teacher_priv_logprobs/teacher_blind_logprobs must align "
                  "with tokens");
        }
        const bool has_cls =
            turn.isMember("token_classes") && !turn["token_classes"].isNull();
        if (has_cls) {
          require(turn["token_classes"].isArray() &&
                      turn["token_classes"].size() == ids.size(),
                  "token_classes must align with tokens");
        }
        require(s.tokens.size() + ids.size() <= size_t(o_.ctx),
                "training history of " +
                    std::to_string(s.tokens.size() + ids.size()) +
                    " tokens exceeds ctx " + std::to_string(o_.ctx) +
                    "; no truncation is performed (raise --ctx)");
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 0; i < ids.size(); ++i) {
          const auto &m = mask[Json::ArrayIndex(i)];
          require(m.isBool() ||
                      (m.isInt() && (m.asInt() == 0 || m.asInt() == 1)),
                  "loss_mask entries must be boolean or 0/1");
          const auto &a = adv.isArray() ? adv[Json::ArrayIndex(i)] : adv;
          require(a.isNumeric() && std::isfinite(a.asFloat()) &&
                      std::abs(a.asFloat()) <= 1e6f,
                  "invalid signed advantage");
          bool selected = m.asBool() && !s.tokens.empty();
          if (selected)
            ++kept;
          float weight = selected ? a.asFloat() : 0.0f;
          // Do not infer expected coverage from supplied metadata: a missing
          // behavior/reference logprob must still fail the pre-update gate.
          expected_is += weight != 0.0f;
          expected_kl += selected && bwd_opts.kl_beta > 0.0f;
          TokenRlMeta rm;
          if (selected && has_beh) {
            const auto &bv = turn[beh_key][Json::ArrayIndex(i)];
            if (!bv.isNull()) {
              require(bv.isNumeric() && std::isfinite(bv.asFloat()) &&
                          bv.asFloat() <= 1e-4f,
                      "behavior_logprobs entries must be finite <= 0");
              rm.behavior_logp = bv.asFloat();
              s.has_rl_meta = true;
            }
          }
          if (selected && has_ref) {
            const auto &rv = turn["ref_logprobs"][Json::ArrayIndex(i)];
            if (!rv.isNull()) {
              require(rv.isNumeric() && std::isfinite(rv.asFloat()) &&
                          rv.asFloat() <= 1e-4f,
                      "ref_logprobs entries must be finite <= 0");
              rm.ref_logp = rv.asFloat();
              s.has_rl_meta = true;
            }
          }
          float pmi_v = nan_val;
          if (selected && has_pmi) {
            const auto &pv = turn["teacher_pmi"][Json::ArrayIndex(i)];
            if (!pv.isNull()) {
              require(pv.isNumeric() && std::isfinite(pv.asFloat()) &&
                          std::abs(pv.asFloat()) <= 1e4f,
                      "teacher_pmi entries must be finite");
              pmi_v = pv.asFloat();
              om.has_opd = true;
            }
          } else if (selected && has_priv) {
            const auto &pr =
                turn["teacher_priv_logprobs"][Json::ArrayIndex(i)];
            const auto &bl =
                turn["teacher_blind_logprobs"][Json::ArrayIndex(i)];
            if (!pr.isNull() && !bl.isNull()) {
              require(pr.isNumeric() && std::isfinite(pr.asFloat()) &&
                          pr.asFloat() <= 1e-4f && bl.isNumeric() &&
                          std::isfinite(bl.asFloat()) && bl.asFloat() <= 1e-4f,
                      "teacher_priv_logprobs/teacher_blind_logprobs entries "
                      "must be finite <= 0");
              pmi_v = static_cast<float>(pr.asDouble() - bl.asDouble());
              om.has_opd = true;
            }
          }
          int cls_v = 1;
          if (has_cls) {
            om.has_token_classes = true;
            const auto &cv = turn["token_classes"][Json::ArrayIndex(i)];
            if (cv.isNull()) {
              cls_v = 0;
            } else {
              require(cv.isInt() && cv.asInt() >= 0,
                      "token_classes entries must be non-negative integers or "
                      "null");
              cls_v = cv.asInt();
            }
          }
          if (!selected) {
            rm.behavior_logp = nan_val;
            rm.ref_logp = nan_val;
            pmi_v = nan_val;
            cls_v = 0;
          }
          any_weight |= (weight != 0.0f) ||
                        (bwd_opts.kl_beta > 0.0f && std::isfinite(rm.ref_logp));
          s.tokens.push_back(ids[i]);
          s.weights.push_back(weight);
          s.rl_meta.push_back(rm);
          om.teacher_pmi.push_back(pmi_v);
          om.token_classes.push_back(cls_v);
        }
      };
      if (row.isMember("turns")) {
        require(!row.isMember("tokens") && row["turns"].isArray() &&
                    !row["turns"].empty(),
                "use tokens or nonempty turns");
        require(!row["advantages"].isArray(),
                "multi-turn sample-level advantages must be scalar; put arrays "
                "inside each turn");
        for (const auto &turn : row["turns"])
          append(turn, row["advantages"]);
      } else
        append(row, Json::Value());
      require(s.tokens.size() >= 2,
              "training sample needs at least two tokens");
      positions += s.tokens.size() - 1;
      any_opd_input |= om.has_opd;
      batch.push_back(std::move(s));
      opd_batch.push_back(std::move(om));
    }
    if (any_opd_input) {
      // Group slices sharing an episode_id (e.g. folded multi-epoch rollouts)
      // in deterministic first-seen order so within-episode zero-mean
      // standardization covers the entire episode. Include neutral slices
      // (weighted tokens without PMI) that share an active episode_id so
      // neutral_tokens telemetry counts them accurately.
      std::set<std::string> active_ep_keys;
      for (size_t idx = 0; idx < batch.size(); ++idx) {
        if (opd_batch[idx].has_opd && opd_batch[idx].has_episode_id)
          active_ep_keys.insert("ep:" + opd_batch[idx].episode_id);
      }
      std::vector<std::string> ep_order;
      std::unordered_map<std::string, std::vector<size_t>> ep_groups;
      for (size_t idx = 0; idx < batch.size(); ++idx) {
        const auto &om = opd_batch[idx];
        const std::string ep_key =
            om.has_episode_id ? ("ep:" + om.episode_id) : std::string();
        if (!om.has_opd &&
            (!om.has_episode_id || !active_ep_keys.count(ep_key)))
          continue;
        const std::string key =
            om.has_episode_id ? ep_key : ("__sample_" + std::to_string(idx));
        auto &vec = ep_groups[key];
        if (vec.empty())
          ep_order.push_back(key);
        vec.push_back(idx);
      }
      for (const auto &key : ep_order) {
        std::vector<AnchorOpdSlice> slices;
        for (size_t idx : ep_groups[key]) {
          auto &s = batch[idx];
          auto &om = opd_batch[idx];
          slices.push_back(AnchorOpdSlice{
              &s.weights, &om.teacher_pmi,
              om.has_token_classes ? &om.token_classes : nullptr});
        }
        apply_anchor_opd_episode(slices, opd_cfg, &opd_stats);
      }
    }
    global_kept = kept;
    if (dp_active) {
      require(r.isMember("global_trained_tokens") &&
                  r["global_trained_tokens"].isUInt64(),
              "DP train requires global_trained_tokens");
      global_kept = r["global_trained_tokens"].asUInt64();
      require(global_kept > 0 && global_kept <= (1u << 24),
              "global_trained_tokens must be in [1, 2^24]");
      std::string id;
      if (r.isMember("accumulation")) {
        const auto &a = r["accumulation"];
        require(is_learner_only() && trainer_ && enforce_rl_metrics &&
                    r.isMember("expected_step") && r.isMember("policy_step") &&
                    a.isObject() && a["id"].isString() && a["index"].isInt() &&
                    a["count"].isInt(),
                "accumulation needs pinned DP adapter training and RL gate");
        id = a["id"].asString();
        part = a["index"].asInt();
        parts = a["count"].asInt();
        require(id.size() == 32 &&
                    id.find_first_not_of("0123456789abcdef") ==
                        std::string::npos &&
                    parts >= 2 && parts <= 65536 && part >= 0 && part < parts,
                "invalid accumulation cursor");
        require(!eq_cfg.is_active(),
                "advantage_equilibrium does not support multi-part "
                "accumulation; send one full batch per step or disable "
                "advantage_equilibrium");
      }
      // Compare optimizer controls as well as the cursor across ranks.
      std::ostringstream key;
      key << id << ':' << parts << ':' << step_ << ':' << p->version << ':'
          << global_kept << ':' << enforce_rl_metrics << ':'
          << r["prefix_tree"].asBool() << std::hexfloat << ':' << lr << ':'
          << max_grad_norm << ':' << temperature << ':' << bwd_opts.ppo_clip_low
          << ':' << bwd_opts.ppo_clip_high << ':' << bwd_opts.ppo_dual_clip
          << ':' << bwd_opts.tis_cap << ':'
          << bwd_opts.kl_beta << ':' << bwd_opts.kl_exp_cap << ':'
          << opd_cfg.lambda << ':' << opd_cfg.z_clip << ':' << opd_cfg.min_std
          << ':' << opd_cfg.min_factor << ':' << opd_cfg.max_factor << ':'
          << opd_cfg.pmi_clip << ':' << opd_cfg.min_class_tokens << ':'
          << opd_cfg.class_wise << ':' << eq_cfg.length_norm << ':'
          << eq_cfg.length_min_scale << ':' << eq_cfg.length_max_scale << ':'
          << eq_cfg.neg_scale << ':' << eq_cfg.max_neg_pos_ratio << ':'
          << eq_cfg.neg_damp_floor << ':' << eq_cfg.preserve_l1_cap;
      const auto spec = key.str();
      const auto signature = digest(spec.data(), spec.size());
      if (part) {
        require(pending_update_.next == part &&
                    pending_update_.signature == signature,
                "missing, reordered or incompatible accumulation part");
        acc = pending_update_;
      }
      acc.signature = signature;
      const auto cursor = signature + ":" + std::to_string(part);
      agreement = digest(cursor.data(), cursor.size());
    } else {
      require(kept > 0, "batch has no selected prediction targets");
    }
  } catch (...) {
    if (!dp_active)
      throw;
    validation_error = std::current_exception();
  }
#ifdef RWKV_NCCL_DP
  if (dp_) {
    // Synchronize validation outcome across all DP ranks before entering
    // backward/AllReduce so a single-rank 400/409 can never deadlock NCCL.
    pending_update_ = {};
    const float local_err = validation_error ? 1.0f : 0.0f;
    const float global_err = dp_->sum_loss(local_err, stream_.value);
    if (validation_error)
      std::rethrow_exception(validation_error);
    if (global_err > 0.0f)
      throw HttpError(
          400,
          "peer DP rank rejected /v1/train request; aborted before backward");
    uint64_t root[8];
    std::memcpy(root, agreement.data(), sizeof(root));
    dp_->broadcast_u64(root, 8, stream_.value);
    const bool mismatch =
        std::memcmp(root, agreement.data(), sizeof(root)) != 0;
    if (dp_->sum_loss(mismatch ? 1.f : 0.f, stream_.value))
      throw HttpError(400,
                      "DP update controls or accumulation cursor disagree");
    // Counts up to 2^24 are exact in the scalar FP32 collective.
    const auto total = size_t(dp_->sum_loss(float(kept), stream_.value));
    acc.global_seen += total;
    if (!total || (part + 1 == parts ? acc.global_seen != global_kept
                                     : acc.global_seen >= global_kept))
      throw HttpError(400,
                      "global_trained_tokens inconsistent with accumulation");
    any_weight = dp_->sum_loss(any_weight ? 1.0f : 0.0f, stream_.value) > 0;
  }
#endif
  if (eq_cfg.is_active()) {
    std::vector<AdvantageEquilibriumSample> eq_samples;
    eq_samples.reserve(batch.size());
    for (size_t idx = 0; idx < batch.size(); ++idx) {
      eq_samples.push_back(AdvantageEquilibriumSample{
          &batch[idx].weights, opd_batch[idx].episode_id,
          opd_batch[idx].has_episode_id});
    }
    auto reduce_doubles = [&](double *vals, size_t count) {
#ifdef RWKV_NCCL_DP
      if (dp_)
        dp_->sum_doubles(vals, count, stream_.value);
#else
      (void)vals;
      (void)count;
#endif
    };
    eq_stats = apply_advantage_equilibrium(eq_samples, eq_cfg, reduce_doubles);
    // Recompute exact expected_is and any_weight after shaping (e.g. Online
    // RFT with neg_scale == 0.0 zeroes negative weights before backward).
    expected_is = 0;
    bool local_any = false;
    for (const auto &s : batch) {
      for (size_t i = 1; i < s.weights.size(); ++i) {
        const float w = s.weights[i];
        if (w != 0.0f) {
          ++expected_is;
          local_any = true;
        } else if (bwd_opts.kl_beta > 0.0f && s.has_rl_meta &&
                   i < s.rl_meta.size() &&
                   std::isfinite(s.rl_meta[i].ref_logp)) {
          local_any = true;
        }
      }
    }
    any_weight = local_any;
#ifdef RWKV_NCCL_DP
    if (dp_)
      any_weight = dp_->sum_loss(local_any ? 1.0f : 0.0f, stream_.value) > 0;
#endif
  }
  Json::Value out;
  out["policy_version"] = p->version;
  out["policy_lag"] = Json::UInt64(policy_lag);
  acc.local_seen += kept;
  acc.positions += positions;
  acc.expected_is += expected_is;
  acc.expected_kl += expected_kl;
  acc.any_weight |= any_weight;
  out["trained_tokens"] = Json::UInt64(acc.local_seen);
  out["total_tokens"] = Json::UInt64(acc.positions);
  out["accumulation_parts"] = parts;
  out["learning_rate"] = lr;
  out["max_grad_norm"] = max_grad_norm;
  auto started = Clock::now();
  float loss = 0;
  double grad_norm = 0;
  auto collective_start = started;
  auto &rl_stats = acc.stats;
  size_t saved = 0;
  size_t *prefix_saved = r["prefix_tree"].asBool() ? &saved : nullptr;
  if (any_weight || parts > 1) {
#ifdef RWKV_NCCL_DP
    if (dp_) {
      std::exception_ptr failure;
      try {
        if (any_weight)
          loss = accumulate_gradients(batch, global_kept, bwd_opts, &rl_stats,
                                      prefix_saved, part == 0);
        else if (part == 0)
          trainer_->zero_gradient(); // Discard an abandoned update, even for a
                                     // zero first part.
        sync();
      } catch (...) {
        // Peers must reach the same collective even if a local window OOMs.
        failure = std::current_exception();
        loss = std::numeric_limits<float>::quiet_NaN();
      }
      collective_start = Clock::now();
      out["fwd_bwd_ms"] = elapsed_ms(started, collective_start);
      loss = dp_->sum_loss(loss, stream_.value) + acc.loss;
      if (failure)
        std::rethrow_exception(failure);
      if (!std::isfinite(loss))
        throw std::runtime_error("DP backward failed or produced nonfinite "
                                 "loss; optimizer not executed");
      saved += acc.saved;
      if (part + 1 < parts) {
        acc.loss = loss;
        acc.saved = saved;
        acc.next = part + 1;
        acc.seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
        out["accumulated_tokens"] = Json::UInt64(acc.global_seen);
        out["updated"] = false;
        out["publish_required"] = false;
        out["step"] = Json::UInt64(step_);
        out["allreduce_optim_ms"] = elapsed_ms(collective_start, Clock::now());
        pending_update_ = std::move(acc);
        return out;
      }
      if (acc.any_weight) {
        if (trainer_)
          dp_->sum(trainer_->gradient_data(), trainer_->gradient_size(),
                   stream_.value);
        else
          dp_->sum(gradient_.p, gradient_.n, stream_.value);
      }
    } else
#endif
    {
      loss = accumulate_gradients(batch, global_kept, bwd_opts, &rl_stats,
                                  prefix_saved);
      if (!std::isfinite(loss))
        throw std::runtime_error(
            "nonfinite batch loss; optimizer not executed");
    }
  }
#ifdef RWKV_NCCL_DP
  if (dp_) {
    // Reduce sums and denominators, including ranks with no selected rows.
    auto sum = [&](double v) { return dp_->sum_loss(float(v), stream_.value); };
    acc.expected_is = size_t(sum(acc.expected_is));
    acc.expected_kl = size_t(sum(acc.expected_kl));
    rl_stats.is_ratio_sum = sum(rl_stats.is_ratio_sum);
    rl_stats.kl_k3_sum = sum(rl_stats.kl_k3_sum);
    rl_stats.is_tokens = sum(rl_stats.is_tokens);
    rl_stats.kl_tokens = sum(rl_stats.kl_tokens);
    rl_stats.clipped_tokens = sum(rl_stats.clipped_tokens);
    rl_stats.tis_capped_tokens = sum(rl_stats.tis_capped_tokens);
  }
#endif
  any_weight = acc.any_weight;
  // All peers must agree before modifying weights, moments or step.
  bool reject =
      enforce_rl_metrics &&
      (rl_stats.is_tokens != acc.expected_is ||
       !std::isfinite(rl_stats.is_ratio_sum) ||
       rl_stats.clipped_tokens > 0.3 * acc.expected_is ||
       (bwd_opts.kl_beta > 0 && (rl_stats.kl_tokens != acc.expected_kl ||
                                 !std::isfinite(rl_stats.kl_k3_sum) ||
                                 rl_stats.kl_k3_sum > 0.2 * acc.expected_kl)));
#ifdef RWKV_NCCL_DP
  if (dp_)
    reject = dp_->sum_loss(reject ? 1.f : 0.f, stream_.value) > 0;
#endif
  if (reject)
    throw HttpError(409,
                    "RL gate rejected before optimizer: expected_is=" +
                        std::to_string(acc.expected_is) +
                        " expected_kl=" + std::to_string(acc.expected_kl) +
                        " selected=" + std::to_string(global_kept) +
                        " is=" + std::to_string(rl_stats.is_tokens) +
                        " kl=" + std::to_string(rl_stats.kl_tokens) +
                        " clipped=" + std::to_string(rl_stats.clipped_tokens) +
                        " k3_sum=" + std::to_string(rl_stats.kl_k3_sum));
  if (any_weight) {
    if (trainer_)
      grad_norm = trainer_->update(lr, step_ + 1, max_grad_norm);
    else {
      // Accumulate samples on GPU and transfer only once for validation.
      const auto accumulated = download(gradient_, stream_.value);
      for (float v : accumulated) {
        if (!std::isfinite(v) || std::abs(v) > 1e18f)
          throw std::runtime_error(
              "nonfinite/overflow state gradient; optimizer not executed");
        grad_norm += double(v) * v;
      }
      grad_norm = std::sqrt(grad_norm);
      AdamConfig adam;
      adam.learning_rate = lr;
      if (max_grad_norm > 0.0f && grad_norm > double(max_grad_norm))
        adam.grad_scale = float(double(max_grad_norm) / grad_norm);
      adam_update_state_f32(stream_.value, initial_.p, gradient_.p, adam_m_.p,
                            adam_v_.p, initial_.n, step_ + 1, adam, true);
    }
    sync();
    ++step_;
  }
  out["prefix_saved_tokens"] = Json::UInt64(saved);
  if (out.isMember("fwd_bwd_ms"))
    out["allreduce_optim_ms"] = elapsed_ms(collective_start, Clock::now());
  out["updated"] = any_weight;
  out["publish_required"] = any_weight;
  out["step"] = Json::UInt64(step_);
  out["loss"] = loss;
  const bool clipped =
      (any_weight && max_grad_norm > 0.0f && grad_norm > double(max_grad_norm));
  const double grad_clip_scale =
      clipped ? (double(max_grad_norm) / grad_norm) : 1.0;
  const double grad_norm_post_clip =
      any_weight ? (grad_norm * grad_clip_scale) : 0.0;
  out["grad_norm"] = grad_norm;
  out["grad_norm_clipped"] = clipped;
  out["grad_clip_scale"] = grad_clip_scale;
  out["grad_norm_post_clip"] = grad_norm_post_clip;
  if (trainer_ && trainer_->is_nora()) {
    out["grad_norm_b"] = any_weight ? trainer_->last_grad_norm_b() : 0.0;
    out["grad_norm_a"] = any_weight ? trainer_->last_grad_norm_a() : 0.0;
  }
  out["expected_is_tokens"] = Json::UInt64(acc.expected_is);
  out["expected_kl_tokens"] = Json::UInt64(acc.expected_kl);
  out["is_tokens"] = Json::UInt64(rl_stats.is_tokens);
  out["kl_tokens"] = Json::UInt64(rl_stats.kl_tokens);
  if (rl_stats.is_tokens > 0) {
    out["mean_is_ratio"] = rl_stats.is_ratio_sum / double(rl_stats.is_tokens);
    out["clip_fraction"] =
        double(rl_stats.clipped_tokens) / double(rl_stats.is_tokens);
    out["tis_capped_fraction"] =
        double(rl_stats.tis_capped_tokens) / double(rl_stats.is_tokens);
  }
  if (rl_stats.kl_tokens > 0) {
    out["mean_kl_k3"] = rl_stats.kl_k3_sum / double(rl_stats.kl_tokens);
  }
  if (any_opd_input || opd_cfg.lambda > 0.0f) {
    auto &ao = out["anchor_opd"];
    ao["enabled"] = (any_opd_input && opd_cfg.lambda > 0.0f);
    ao["lambda"] = opd_cfg.lambda;
    ao["episodes"] = Json::UInt64(opd_stats.episodes);
    ao["active_tokens"] = Json::UInt64(opd_stats.active_tokens);
    ao["neutral_tokens"] = Json::UInt64(opd_stats.neutral_tokens);
    ao["max_zero_mean_residual"] = opd_stats.max_zero_mean_residual;
    ao["sign_violations"] = Json::UInt64(opd_stats.sign_violations);
    if (opd_stats.pmi_pos_count > 0)
      ao["mean_pmi_pos"] =
          opd_stats.pmi_pos_sum / double(opd_stats.pmi_pos_count);
    if (opd_stats.pmi_neg_count > 0)
      ao["mean_pmi_neg"] =
          opd_stats.pmi_neg_sum / double(opd_stats.pmi_neg_count);
    if (opd_stats.pmi_pos_count > 0 && opd_stats.pmi_neg_count > 0) {
      ao["pass_minus_fail_pmi"] =
          (opd_stats.pmi_pos_sum / double(opd_stats.pmi_pos_count)) -
          (opd_stats.pmi_neg_sum / double(opd_stats.pmi_neg_count));
    }
    if (opd_stats.factor_count > 0) {
      ao["mean_factor"] =
          opd_stats.factor_sum / double(opd_stats.factor_count);
      ao["clamp_low_fraction"] =
          double(opd_stats.clamp_low) / double(opd_stats.factor_count);
      ao["clamp_high_fraction"] =
          double(opd_stats.clamp_high) / double(opd_stats.factor_count);
    }
  }
  if (eq_cfg.is_active() || has_eq_request) {
    auto &eq = out["advantage_equilibrium"];
    eq["enabled"] = eq_cfg.is_active();
    eq["length_norm"] = eq_cfg.length_norm;
    eq["length_min_scale"] = eq_cfg.length_min_scale;
    eq["length_max_scale"] = eq_cfg.length_max_scale;
    eq["neg_scale"] = eq_cfg.neg_scale;
    eq["max_neg_pos_ratio"] = eq_cfg.max_neg_pos_ratio;
    eq["neg_damp_floor"] = eq_cfg.neg_damp_floor;
    eq["preserve_l1_cap"] = eq_cfg.preserve_l1_cap;
    eq["neg_damp_applied"] = eq_stats.neg_damp_applied;
    eq["l1_rescale_applied"] = eq_stats.l1_rescale_applied;
    if (eq_cfg.is_active()) {
      eq["active_episodes"] = Json::UInt64(eq_stats.active_episodes);
      eq["active_tokens"] = Json::UInt64(eq_stats.active_tokens);
      eq["mean_episode_tokens"] = eq_stats.mean_episode_tokens;
      eq["orig_abs_mass"] = eq_stats.orig_abs_mass;
      eq["pos_adv_mass"] = eq_stats.pos_adv_mass;
      eq["neg_adv_mass"] = eq_stats.neg_adv_mass;
      eq["pos_tokens"] = Json::UInt64(eq_stats.pos_tokens);
      eq["neg_tokens"] = Json::UInt64(eq_stats.neg_tokens);
      eq["eff_neg_pos_ratio"] = eq_stats.eff_neg_pos_ratio;
      bool log_rank = true;
#ifdef RWKV_NCCL_DP
      if (dp_ && rwkv_dp::rank() != 0)
        log_rank = false;
#endif
      if (log_rank) {
        std::fprintf(
            stderr,
            "[online_rl] step=%llu adv_eq norm=%s neg=%.2f cap=%.2f "
            "floor=%.2f damp=%.2f l1=%.3f pos=%.1f(%llu) neg=%.1f(%llu) "
            "ratio=%.3f loss=%+.4f kl_k3=%.4f grad=%.3f\n",
            (unsigned long long)step_, eq_cfg.length_norm.c_str(),
            eq_cfg.neg_scale, eq_cfg.max_neg_pos_ratio, eq_cfg.neg_damp_floor,
            eq_stats.neg_damp_applied, eq_stats.l1_rescale_applied,
            eq_stats.pos_adv_mass, (unsigned long long)eq_stats.pos_tokens,
            eq_stats.neg_adv_mass, (unsigned long long)eq_stats.neg_tokens,
            eq_stats.eff_neg_pos_ratio, double(loss),
            rl_stats.kl_tokens > 0
                ? rl_stats.kl_k3_sum / double(rl_stats.kl_tokens)
                : 0.0,
            grad_norm);
      }
    }
  }
  out["seconds"] =
      acc.seconds +
      std::chrono::duration<double>(Clock::now() - started).count();
  return out;
}
} // namespace rwkv_online_rl::detail
