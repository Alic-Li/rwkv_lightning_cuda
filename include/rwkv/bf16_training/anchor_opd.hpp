#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace rwkv_bf16_training {

// RWKV-AnchorOPD (Anchor-OPD):
// Outcome-Anchored Dr.GRPO + Within-Trajectory Zero-Mean Sign-Preserving
// Privileged PMI modulation.
//
// Mathematical invariants guaranteed by construction:
//   1. Within every rollout episode, active semantic PMI tokens are
//      standardized (optionally per semantic class when count >=
//      min_class_tokens, otherwise episode-wide), clipped to [-z_clip, +z_clip],
//      and re-centered to exact zero mean in FP64 (residual < 1e-12).
//   2. Sign preservation:
//        w_new = clamp(w + lambda * |w| * d_tilde, lo, hi)
//      with [lo, hi] = [min_factor*|w|, max_factor*|w|] for w > 0 and
//      [-max_factor*|w|, -min_factor*|w|] for w < 0.
//      Passing rollouts never receive negative token updates; failing rollouts
//      never receive positive reinforcement.
//   3. Neutral tokens (NaN PMI, token_class == 0, or bridge/tool-wrapper spans)
//      retain their exact outer outcome weight `w`.
//   4. lambda == 0 reduces bit-identically to the unmodulated outcome anchor.
struct AnchorOpdConfig {
  float lambda = 0.0f;
  float z_clip = 2.0f;
  float min_std = 0.15f;
  float min_factor = 0.15f;
  float max_factor = 1.85f;
  float pmi_clip = 6.0f;
  int min_class_tokens = 16;
  bool class_wise = true;

  void validate() const {
    if (!std::isfinite(lambda) || lambda < 0.0f || lambda > 100.0f)
      throw std::invalid_argument("anchor_opd lambda must be finite in [0, 100]");
    if (!std::isfinite(z_clip) || z_clip <= 0.0f || z_clip > 100.0f)
      throw std::invalid_argument("anchor_opd z_clip must be finite in (0, 100]");
    if (!std::isfinite(min_std) || min_std <= 0.0f || min_std > 100.0f)
      throw std::invalid_argument("anchor_opd min_std must be finite in (0, 100]");
    if (!std::isfinite(min_factor) || min_factor <= 0.0f || min_factor > 1.0f)
      throw std::invalid_argument("anchor_opd min_factor must be finite in (0, 1]");
    if (!std::isfinite(max_factor) || max_factor < 1.0f || max_factor > 100.0f)
      throw std::invalid_argument("anchor_opd max_factor must be finite in [1, 100]");
    if (!std::isfinite(pmi_clip) || pmi_clip <= 0.0f || pmi_clip > 100.0f)
      throw std::invalid_argument("anchor_opd pmi_clip must be finite in (0, 100]");
    if (min_class_tokens < 1)
      throw std::invalid_argument("anchor_opd min_class_tokens must be >= 1");
  }
};

struct AnchorOpdStats {
  std::size_t episodes = 0;
  std::size_t active_tokens = 0;
  std::size_t neutral_tokens = 0;
  std::size_t sign_violations = 0;
  std::size_t clamp_low = 0;
  std::size_t clamp_high = 0;
  double max_zero_mean_residual = 0.0;
  double pmi_pos_sum = 0.0;
  std::size_t pmi_pos_count = 0;
  double pmi_neg_sum = 0.0;
  std::size_t pmi_neg_count = 0;
  double factor_sum = 0.0;
  std::size_t factor_count = 0;
};

struct AnchorOpdSlice {
  std::vector<float> *weights = nullptr;
  const std::vector<float> *teacher_pmi = nullptr;
  const std::vector<int> *token_classes = nullptr; // optional: 0=neutral, >0=class
};

inline void apply_anchor_opd_episode(const std::vector<AnchorOpdSlice> &slices,
                                     const AnchorOpdConfig &cfg,
                                     AnchorOpdStats *stats = nullptr) {
  cfg.validate();

  struct ActiveItem {
    std::size_t slice_idx;
    std::size_t tok_idx;
    double pmi;
    int cls;
  };
  struct MeanStd {
    double mean = 0.0;
    double std = 0.15;
  };

  auto calc_mean_std = [&](const std::vector<double> &vals) -> MeanStd {
    if (vals.empty())
      return {0.0, static_cast<double>(cfg.min_std)};
    double sum = 0.0;
    for (double v : vals)
      sum += v;
    const double mean = sum / static_cast<double>(vals.size());
    double var_sum = 0.0;
    for (double v : vals) {
      const double d = v - mean;
      var_sum += d * d;
    }
    const double sd =
        (std::max)(static_cast<double>(cfg.min_std),
                   std::sqrt(var_sum / static_cast<double>(vals.size())));
    return {mean, sd};
  };

  std::vector<ActiveItem> active;
  std::vector<double> all_pmis;
  std::unordered_map<int, std::vector<double>> by_class;
  std::size_t neutral_cnt = 0;

  const double pmi_cap = static_cast<double>(cfg.pmi_clip);

  for (std::size_t s_idx = 0; s_idx < slices.size(); ++s_idx) {
    const auto &sl = slices[s_idx];
    if (!sl.weights)
      continue;
    const auto &w = *sl.weights;
    const bool has_pmi = sl.teacher_pmi && sl.teacher_pmi->size() == w.size();
    const bool has_cls =
        sl.token_classes && sl.token_classes->size() == w.size();
    for (std::size_t i = 0; i < w.size(); ++i) {
      const float wi = w[i];
      if (!std::isfinite(wi))
        throw std::invalid_argument("anchor_opd weights must be finite");
      if (wi == 0.0f)
        continue;
      const int cls = has_cls ? (*sl.token_classes)[i] : 1;
      const bool pmi_ok =
          has_pmi && std::isfinite((*sl.teacher_pmi)[i]) && cls > 0;
      if (!pmi_ok) {
        ++neutral_cnt;
        continue;
      }
      const double raw = static_cast<double>((*sl.teacher_pmi)[i]);
      const double clipped = (std::max)(-pmi_cap, (std::min)(pmi_cap, raw));
      active.push_back({s_idx, i, clipped, cls});
      all_pmis.push_back(clipped);
      if (cfg.class_wise)
        by_class[cls].push_back(clipped);
      if (stats) {
        if (wi > 0.0f) {
          stats->pmi_pos_sum += clipped;
          ++stats->pmi_pos_count;
        } else {
          stats->pmi_neg_sum += clipped;
          ++stats->pmi_neg_count;
        }
      }
    }
  }

  if (stats) {
    ++stats->episodes;
    stats->active_tokens += active.size();
    stats->neutral_tokens += neutral_cnt;
  }
  if (active.empty())
    return;

  const MeanStd ep_stats = calc_mean_std(all_pmis);
  std::unordered_map<int, MeanStd> cls_stats;
  if (cfg.class_wise) {
    for (const auto &kv : by_class) {
      if (static_cast<int>(kv.second.size()) >= cfg.min_class_tokens)
        cls_stats[kv.first] = calc_mean_std(kv.second);
      else
        cls_stats[kv.first] = ep_stats;
    }
  }

  // Standardize, clip to [-z_clip, +z_clip], and re-center to exact zero mean
  // over all active tokens in this episode.
  const double z_cap = static_cast<double>(cfg.z_clip);
  std::vector<double> z_vals(active.size());
  double z_sum = 0.0;
  for (std::size_t i = 0; i < active.size(); ++i) {
    const MeanStd st =
        (cfg.class_wise && cls_stats.count(active[i].cls))
            ? cls_stats[active[i].cls]
            : ep_stats;
    const double u = (std::max)(
        -z_cap, (std::min)(z_cap, (active[i].pmi - st.mean) / st.std));
    z_vals[i] = u;
    z_sum += u;
  }
  const double z_mean = z_sum / static_cast<double>(active.size());

  double residual_sum = 0.0;
  const double lam = static_cast<double>(cfg.lambda);
  const double min_f = static_cast<double>(cfg.min_factor);
  const double max_f = static_cast<double>(cfg.max_factor);
  struct PendingUpdate {
    std::size_t slice_idx;
    std::size_t tok_idx;
    float value;
    bool is_pos;
    double abs_out;
    bool clamped_low;
    bool clamped_high;
  };
  std::vector<PendingUpdate> updates;
  if (lam != 0.0)
    updates.reserve(active.size());

  for (std::size_t i = 0; i < active.size(); ++i) {
    const double d_tilde = z_vals[i] - z_mean;
    residual_sum += d_tilde;
    if (lam == 0.0)
      continue;
    const auto &w_vec = *slices[active[i].slice_idx].weights;
    const double w_out = static_cast<double>(w_vec[active[i].tok_idx]);
    const double abs_out = std::abs(w_out);
    if (abs_out <= 1e-12)
      continue;
    const bool is_pos = w_out > 0.0;
    const double lo = is_pos ? (min_f * abs_out) : (-max_f * abs_out);
    const double hi = is_pos ? (max_f * abs_out) : (-min_f * abs_out);
    const double raw_adv = w_out + lam * abs_out * d_tilde;
    double clamped = raw_adv;
    bool c_low = false;
    bool c_high = false;
    if (clamped < lo) {
      clamped = lo;
      if (is_pos)
        c_low = true;
      else
        c_high = true;
    } else if (clamped > hi) {
      clamped = hi;
      if (is_pos)
        c_high = true;
      else
        c_low = true;
    }
    const float out_f = static_cast<float>(clamped);
    if (!std::isfinite(out_f) || (is_pos ? out_f <= 0.0f : out_f >= 0.0f))
      throw std::invalid_argument(
          "anchor_opd modulated weight overflowed or underflowed float32");
    updates.push_back(
        {active[i].slice_idx, active[i].tok_idx, out_f, is_pos, abs_out, c_low,
         c_high});
  }

  for (const auto &u : updates) {
    (*slices[u.slice_idx].weights)[u.tok_idx] = u.value;
    if (stats) {
      if (u.clamped_low)
        ++stats->clamp_low;
      if (u.clamped_high)
        ++stats->clamp_high;
      if ((u.is_pos && u.value <= 0.0f) || (!u.is_pos && u.value >= 0.0f))
        ++stats->sign_violations;
      stats->factor_sum += std::abs(static_cast<double>(u.value)) / u.abs_out;
      ++stats->factor_count;
    }
  }

  if (stats) {
    const double res =
        std::abs(residual_sum / static_cast<double>(active.size()));
    if (res > stats->max_zero_mean_residual)
      stats->max_zero_mean_residual = res;
  }
}

} // namespace rwkv_bf16_training
