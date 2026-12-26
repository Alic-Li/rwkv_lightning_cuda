#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace rwkv_bf16_training {

// Advantage Equilibrium:
// Long-horizon online RL advantage shaping combining:
//   1. Episode length-balanced advantage normalization (`none` | `seq` | `sqrt`)
//      with bounded per-episode scale factors `[length_min_scale, length_max_scale]`,
//      preventing long failing trajectories from overwhelming shorter passing ones.
//   2. Orthogonal negative advantage scaling (`neg_scale`, `0.0` = Online RFT).
//   3. Bounded global negative-to-positive mass ratio cap (`max_neg_pos_ratio`)
//      with a negative damping safety floor (`neg_damp_floor`), capping excess
//      negative gradient mass without inflating negative tokens or crushing the
//      loop-braking negative signal on hard batches.
//   4. Scale-preserving L1 mass cap (`preserve_l1_cap`), capping post-shaping
//      global L1 advantage mass at most at the pre-shaping DR-GRPO / GRPO scale
//      to prevent advantage-mass amplification relative to `--kl-beta` (it does
//      not re-amplify damped batches or change `--kl-beta`).
//
// Mathematical invariants:
//   - Inactive default config (`length_norm == "none"`, `neg_scale == 1.0`,
//     `max_neg_pos_ratio == 0.0`) leaves all weights bit-identically untouched.
//   - Sign preservation: positive weights remain positive; negative weights
//     remain negative (or become exact `+0.0f` when `neg_scale == 0.0`).
//   - Every distributed collective condition depends solely on rank-invariant
//     config fields and globally reduced quantities, preventing DP deadlocks
//     even when a rank holds zero active samples.
//   - `episode_id` grouping is per-request and rank-local: under DP, callers
//     must place all folded slices sharing an `episode_id` on the same rank
//     in a single-part request (splitting an `episode_id` across ranks causes
//     each rank to count and normalize its fragment separately).
struct AdvantageEquilibriumConfig {
  std::string length_norm = "none"; // none | seq | sqrt
  float length_min_scale = 0.1f;
  float length_max_scale = 1.5f;
  float neg_scale = 1.0f;
  float max_neg_pos_ratio = 0.0f; // 0 disables ratio cap
  float neg_damp_floor = 0.35f;
  bool preserve_l1_cap = true;

  bool is_active() const {
    return length_norm != "none" || neg_scale != 1.0f ||
           max_neg_pos_ratio > 0.0f;
  }

  void validate() const {
    if (length_norm != "none" && length_norm != "seq" && length_norm != "sqrt")
      throw std::invalid_argument(
          "advantage_equilibrium length_norm must be none, seq, or sqrt");
    if (!std::isfinite(length_min_scale) || length_min_scale <= 0.0f ||
        length_min_scale > 1.0f)
      throw std::invalid_argument(
          "advantage_equilibrium length_min_scale must be finite in (0, 1]");
    if (!std::isfinite(length_max_scale) || length_max_scale < 1.0f ||
        length_max_scale > 100.0f)
      throw std::invalid_argument(
          "advantage_equilibrium length_max_scale must be finite in [1, 100]");
    if (length_min_scale > length_max_scale)
      throw std::invalid_argument(
          "advantage_equilibrium length_min_scale must be <= length_max_scale");
    if (!std::isfinite(neg_scale) || neg_scale < 0.0f || neg_scale > 2.0f)
      throw std::invalid_argument(
          "advantage_equilibrium neg_scale must be finite in [0, 2]");
    if (!std::isfinite(max_neg_pos_ratio) || max_neg_pos_ratio < 0.0f ||
        max_neg_pos_ratio > 10.0f)
      throw std::invalid_argument(
          "advantage_equilibrium max_neg_pos_ratio must be finite in [0, 10]");
    if (!std::isfinite(neg_damp_floor) || neg_damp_floor < 0.0f ||
        neg_damp_floor > 1.0f)
      throw std::invalid_argument(
          "advantage_equilibrium neg_damp_floor must be finite in [0, 1]");
  }
};

struct AdvantageEquilibriumStats {
  std::size_t active_episodes = 0;
  std::size_t active_tokens = 0;
  double mean_episode_tokens = 0.0;
  double orig_abs_mass = 0.0;
  double pos_adv_mass = 0.0;
  double neg_adv_mass = 0.0;
  std::size_t pos_tokens = 0;
  std::size_t neg_tokens = 0;
  double eff_neg_pos_ratio = 0.0;
  float neg_damp_applied = 1.0f;
  float l1_rescale_applied = 1.0f;
};

struct AdvantageEquilibriumSample {
  std::vector<float> *weights = nullptr;
  std::string episode_id;
  bool has_episode_id = false;
};

template <class AllReduceFn>
inline AdvantageEquilibriumStats
apply_advantage_equilibrium(const std::vector<AdvantageEquilibriumSample> &samples,
                            const AdvantageEquilibriumConfig &cfg,
                            AllReduceFn &&allreduce_sum_doubles) {
  cfg.validate();

  AdvantageEquilibriumStats stats;
  std::unordered_map<std::string, std::size_t> ep_index;
  std::vector<std::size_t> sample_ep(samples.size(), 0);
  std::vector<std::size_t> ep_active_tokens;
  double local_orig_abs_mass = 0.0;

  for (std::size_t si = 0; si < samples.size(); ++si) {
    const auto &s = samples[si];
    if (!s.weights)
      continue;
    const std::string key =
        s.has_episode_id ? ("ep:" + s.episode_id)
                         : ("__sample_" + std::to_string(si));
    auto it = ep_index.find(key);
    std::size_t eidx = 0;
    if (it == ep_index.end()) {
      eidx = ep_active_tokens.size();
      ep_index.emplace(key, eidx);
      ep_active_tokens.push_back(0);
    } else {
      eidx = it->second;
    }
    sample_ep[si] = eidx;
    for (float w : *s.weights) {
      if (!std::isfinite(w))
        throw std::invalid_argument(
            "advantage_equilibrium weight must be finite");
      if (w != 0.0f) {
        ++ep_active_tokens[eidx];
        local_orig_abs_mass += std::fabs(static_cast<double>(w));
      }
    }
  }

  std::size_t local_active_episodes = 0;
  std::size_t local_active_tokens = 0;
  for (std::size_t cnt : ep_active_tokens) {
    if (cnt > 0) {
      ++local_active_episodes;
      local_active_tokens += cnt;
    }
  }

  double pre[3] = {static_cast<double>(local_active_episodes),
                   static_cast<double>(local_active_tokens),
                   local_orig_abs_mass};
  allreduce_sum_doubles(pre, 3);
  stats.active_episodes =
      pre[0] > 0.0 ? static_cast<std::size_t>(std::llround(pre[0])) : 0;
  stats.active_tokens =
      pre[1] > 0.0 ? static_cast<std::size_t>(std::llround(pre[1])) : 0;
  stats.orig_abs_mass = pre[2];
  stats.mean_episode_tokens = (pre[0] > 0.0) ? (pre[1] / pre[0]) : 0.0;

  if (cfg.is_active()) {
    // Stage 1: Per-episode length normalization and orthogonal negative scaling.
    if (cfg.length_norm != "none" || cfg.neg_scale != 1.0f) {
      for (std::size_t si = 0; si < samples.size(); ++si) {
        if (!samples[si].weights)
          continue;
        double len_scale = 1.0;
        const std::size_t ep_tok = ep_active_tokens[sample_ep[si]];
        if (cfg.length_norm != "none" && ep_tok > 0 &&
            stats.mean_episode_tokens > 0.0) {
          double ratio = stats.mean_episode_tokens / static_cast<double>(ep_tok);
          if (cfg.length_norm == "sqrt")
            ratio = std::sqrt(ratio);
          len_scale = (std::max)(
              static_cast<double>(cfg.length_min_scale),
              (std::min)(static_cast<double>(cfg.length_max_scale), ratio));
        }
        auto &wvec = *samples[si].weights;
        for (float &w : wvec) {
          if (w == 0.0f)
            continue;
          double nw = static_cast<double>(w) * len_scale;
          if (nw < 0.0) {
            if (cfg.neg_scale == 0.0f) {
              w = 0.0f;
              continue;
            }
            nw *= static_cast<double>(cfg.neg_scale);
          }
          const float out_w = static_cast<float>(nw);
          if (!std::isfinite(out_w))
            throw std::invalid_argument(
                "advantage_equilibrium scaled weight overflowed float32");
          w = (out_w == 0.0f) ? 0.0f : out_w;
        }
      }
    }

    // Stage 2: Bounded global negative-to-positive mass ratio cap with
    // damping safety floor (never inflates negative weights).
    if (cfg.max_neg_pos_ratio > 0.0f) {
      double masses[2] = {0.0, 0.0};
      for (const auto &s : samples) {
        if (!s.weights)
          continue;
        for (float w : *s.weights) {
          if (w > 0.0f)
            masses[0] += static_cast<double>(w);
          else if (w < 0.0f)
            masses[1] += static_cast<double>(-w);
        }
      }
      allreduce_sum_doubles(masses, 2);
      if (masses[0] > 0.0) {
        const double max_neg =
            static_cast<double>(cfg.max_neg_pos_ratio) * masses[0];
        if (masses[1] > max_neg) {
          const double raw_damp = max_neg / masses[1];
          const double damp =
              (std::max)(static_cast<double>(cfg.neg_damp_floor), raw_damp);
          stats.neg_damp_applied = static_cast<float>(damp);
          for (const auto &s : samples) {
            if (!s.weights)
              continue;
            for (float &w : *s.weights) {
              if (w < 0.0f) {
                if (damp == 0.0) {
                  w = 0.0f;
                } else {
                  const float nw =
                      static_cast<float>(static_cast<double>(w) * damp);
                  w = (nw == 0.0f) ? 0.0f : nw;
                }
              }
            }
          }
        }
      }
    }

    // Stage 3: Upper-bound L1 mass cap limiting post-shaping global L1
    // advantage-mass amplification to at most the pre-shaping scale (prevents
    // inflation relative to `--kl-beta` without re-amplifying damped batches).
    if (cfg.preserve_l1_cap && stats.orig_abs_mass > 0.0) {
      double post_abs = 0.0;
      for (const auto &s : samples) {
        if (!s.weights)
          continue;
        for (float w : *s.weights)
          post_abs += std::fabs(static_cast<double>(w));
      }
      allreduce_sum_doubles(&post_abs, 1);
      if (post_abs > stats.orig_abs_mass) {
        const double rescale = stats.orig_abs_mass / post_abs;
        stats.l1_rescale_applied = static_cast<float>(rescale);
        for (const auto &s : samples) {
          if (!s.weights)
            continue;
          for (float &w : *s.weights) {
            if (w != 0.0f) {
              const float nw =
                  static_cast<float>(static_cast<double>(w) * rescale);
              w = (nw == 0.0f) ? 0.0f : nw;
            }
          }
        }
      }
    }
  }

  // Stage 4: Exact global post-shaping telemetry.
  double post[4] = {0.0, 0.0, 0.0, 0.0};
  for (const auto &s : samples) {
    if (!s.weights)
      continue;
    for (float w : *s.weights) {
      if (w > 0.0f) {
        post[0] += static_cast<double>(w);
        post[2] += 1.0;
      } else if (w < 0.0f) {
        post[1] += static_cast<double>(-w);
        post[3] += 1.0;
      }
    }
  }
  allreduce_sum_doubles(post, 4);
  stats.pos_adv_mass = post[0];
  stats.neg_adv_mass = post[1];
  stats.pos_tokens =
      post[2] > 0.0 ? static_cast<std::size_t>(std::llround(post[2])) : 0;
  stats.neg_tokens =
      post[3] > 0.0 ? static_cast<std::size_t>(std::llround(post[3])) : 0;
  stats.eff_neg_pos_ratio = (post[0] > 0.0) ? (post[1] / post[0]) : 0.0;
  return stats;
}

inline AdvantageEquilibriumStats
apply_advantage_equilibrium(const std::vector<AdvantageEquilibriumSample> &samples,
                            const AdvantageEquilibriumConfig &cfg) {
  return apply_advantage_equilibrium(samples, cfg,
                                     [](double *, std::size_t) {});
}

} // namespace rwkv_bf16_training
