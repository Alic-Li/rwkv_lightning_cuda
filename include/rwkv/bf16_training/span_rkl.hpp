#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace rwkv_bf16_training {

// Per-token Reverse-KL span metadata aligned 1:1 with sample tokens (index 0
// unused; index i applies to target tokens[i] predicted from tokens[i - 1]).
// - Non-RKL token: teacher_logp is NaN, span_len == 0.
// - Single-token RKL span (m == 1): teacher_logp <= 0, span_len == 1,
//   span_offset == 0.
// - Multi-token RKL span (m > 1): every token k in [0, m) of the span stores
//   the span's total teacher_logp <= 0, span_len == m, and span_offset == k.
struct TokenRklMeta {
  float teacher_logp = std::numeric_limits<float>::quiet_NaN();
  int span_len = 0;
  int span_offset = 0;
  std::uint64_t span_id = 0;
};

// Per-token off-policy RL / KL metadata aligned 1:1 with sample tokens (index 0
// unused; index i applies to target tokens[i] predicted from tokens[i - 1]).
// NaN disables that term for the token.
struct TokenRlMeta {
  float behavior_logp = std::numeric_limits<float>::quiet_NaN();
  float ref_logp = std::numeric_limits<float>::quiet_NaN();
};

// Aggregated diagnostic metrics accumulated on-device during RL backward.
struct RlBackwardStats {
  double kl_k3_sum = 0.0;
  double is_ratio_sum = 0.0;
  std::uint64_t is_tokens = 0;
  std::uint64_t kl_tokens = 0;
  std::uint64_t clipped_tokens = 0;
  std::uint64_t tis_capped_tokens = 0;
};

// Optional training-objective settings for Executor::backward / backward_packed.
struct BackwardOptions {
  // When true, negative row weights use target_prob-damped soft Unlikelihood
  // (L = |w| * p_target) instead of undamped signed REINFORCE.
  bool soft_unlikelihood = false;
  // Symmetric clip bound for online Reverse-KL advantage (nats per token, > 0).
  float rkl_clip = 2.0f;
  // Asymmetric PPO/GRPO ratio clipping bounds (ratio in [1 - low, 1 + high]).
  // 0 disables PPO clipping.
  float ppo_clip_low = 0.0f;
  float ppo_clip_high = 0.0f;
  // Dual-Clip PPO upper ratio cap c > 1.0 for negative advantages (0 disables).
  // Prevents extreme negative-advantage updates when pi / pi_old >> 1.
  float ppo_dual_clip = 3.0f;
  // Truncated Importance Sampling upper cap on ratio (0 disables).
  float tis_cap = 0.0f;
  // Schulman non-negative k3 KL penalty weight beta >= 0 (0 disables).
  float kl_beta = 0.0f;
  // Upper cap on exp(ref_logp - student_logp) inside k3 KL (>= 1.0).
  float kl_exp_cap = 10.0f;
  // When true, finish_backward returns NaN on non-finite chunk losses instead
  // of throwing so Spike Guard / DP collectives can skip the step gracefully.
  bool allow_nonfinite_loss = false;
};

// Summary of resolved RKL spans for one output-head tile.
struct RklTileSummary {
  bool has_rkl = false;
  bool has_multi_token_spans = false;
  int complete_spans = 0;
  int fallback_spans = 0;
  int multi_token_positions = 0;
  int fallback_positions = 0;
};

// Resolves per-token RKL span metadata for one contiguous output-head tile of
// `cnt` active rows.
// - Complete multi-token spans [r, r + m) contained inside [0, cnt) keep exact
//   span-level teacher_logp and tile-local span_start = r, span_len = m.
// - Partial spans that crossed a chunk, tile, or sample-start boundary fall
//   back gracefully to per-token teacher_logp / m with span_len = 1.
// - Single-token spans (m == 1) and non-RKL rows stay on the zero-overhead
//   single-pass path.
inline RklTileSummary resolve_rkl_tile_spans(
    const TokenRklMeta *in, int cnt, float *out_teacher_lp,
    int *out_span_start, int *out_span_len,
    const int *active_rows = nullptr,
    const std::uint8_t *row_boundary = nullptr) {
  RklTileSummary summary;
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  int r = 0;
  while (r < cnt) {
    const TokenRklMeta &meta = in[r];
    if (!std::isfinite(meta.teacher_logp) || meta.span_len <= 0) {
      out_teacher_lp[r] = nan_val;
      out_span_start[r] = r;
      out_span_len[r] = 0;
      ++r;
      continue;
    }
    summary.has_rkl = true;
    const int m = meta.span_len;
    if (m == 1) {
      out_teacher_lp[r] = std::clamp(meta.teacher_logp, -50.0f, 0.0f);
      out_span_start[r] = r;
      out_span_len[r] = 1;
      ++r;
      continue;
    }
    bool complete = (meta.span_offset == 0 && r + m <= cnt);
    if (complete) {
      for (int j = 1; j < m; ++j) {
        if (in[r + j].span_len != m || in[r + j].span_offset != j ||
            !std::isfinite(in[r + j].teacher_logp) ||
            in[r + j].teacher_logp != meta.teacher_logp ||
            in[r + j].span_id != meta.span_id ||
            (active_rows && active_rows[r + j] != active_rows[r] + j) ||
            (row_boundary && row_boundary[r + j] != 0)) {
          complete = false;
          break;
        }
      }
    }
    if (complete) {
      summary.has_multi_token_spans = true;
      summary.complete_spans += 1;
      summary.multi_token_positions += m;
      const float span_t_lp =
          std::clamp(meta.teacher_logp, -50.0f * static_cast<float>(m), 0.0f);
      for (int j = 0; j < m; ++j) {
        out_teacher_lp[r + j] = span_t_lp;
        out_span_start[r + j] = r;
        out_span_len[r + j] = m;
      }
      r += m;
    } else {
      summary.multi_token_positions += 1;
      summary.fallback_positions += 1;
      const bool cont_prev =
          (r > 0 && meta.span_offset > 0 && in[r - 1].span_len == m &&
           in[r - 1].span_offset + 1 == meta.span_offset &&
           in[r - 1].span_id == meta.span_id &&
           in[r - 1].teacher_logp == meta.teacher_logp &&
           (!active_rows || active_rows[r] == active_rows[r - 1] + 1) &&
           (!row_boundary || row_boundary[r] == 0));
      if (!cont_prev) {
        summary.fallback_spans += 1;
      }
      const float per_tok =
          std::clamp(meta.teacher_logp / static_cast<float>(m), -50.0f, 0.0f);
      out_teacher_lp[r] = per_tok;
      out_span_start[r] = r;
      out_span_len[r] = 1;
      ++r;
    }
  }
  return summary;
}

} // namespace rwkv_bf16_training
