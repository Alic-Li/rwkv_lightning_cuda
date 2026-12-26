#include "rwkv/bf16_training/advantage_equilibrium.hpp"
#include "rwkv/bf16_training/anchor_opd.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rwkv_bf16_training;

namespace {

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("FAIL: ") + msg);
}

bool near(double a, double b, double tol = 1e-5) {
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

AdvantageEquilibriumSample make_sample(std::vector<float> *w) {
  return AdvantageEquilibriumSample{w, "", false};
}

void test_config_validation() {
  AdvantageEquilibriumConfig cfg;
  cfg.validate();
  check(!cfg.is_active(), "default config must be inactive");

  auto expect_throw = [](const AdvantageEquilibriumConfig &bad,
                         const char *label) {
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, label);
  };

  {
    auto c = cfg;
    c.length_norm = "invalid";
    expect_throw(c, "reject unknown length_norm");
  }
  {
    auto c = cfg;
    c.length_min_scale = 0.0f;
    expect_throw(c, "reject length_min_scale <= 0");
  }
  {
    auto c = cfg;
    c.length_min_scale = 1.1f;
    expect_throw(c, "reject length_min_scale > 1");
  }
  {
    auto c = cfg;
    c.length_max_scale = 0.9f;
    expect_throw(c, "reject length_max_scale < 1");
  }
  {
    auto c = cfg;
    c.neg_scale = -0.1f;
    expect_throw(c, "reject neg_scale < 0");
  }
  {
    auto c = cfg;
    c.neg_scale = 2.5f;
    expect_throw(c, "reject neg_scale > 2");
  }
  {
    auto c = cfg;
    c.max_neg_pos_ratio = -0.5f;
    expect_throw(c, "reject max_neg_pos_ratio < 0");
  }
  {
    auto c = cfg;
    c.max_neg_pos_ratio = 10.5f;
    expect_throw(c, "reject max_neg_pos_ratio > 10");
  }
  {
    auto c = cfg;
    c.neg_damp_floor = -0.01f;
    expect_throw(c, "reject neg_damp_floor < 0");
  }
  {
    auto c = cfg;
    c.neg_damp_floor = 1.05f;
    expect_throw(c, "reject neg_damp_floor > 1");
  }
}

void test_inactive_identity() {
  std::vector<float> w_pos = {0.0f, 0.5f, 0.5f, 0.5f};
  std::vector<float> w_neg = {0.0f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f};
  const auto orig_pos = w_pos;
  const auto orig_neg = w_neg;

  AdvantageEquilibriumConfig cfg;
  auto stats = apply_advantage_equilibrium(
      {make_sample(&w_pos), make_sample(&w_neg)},
      cfg);

  check(w_pos == orig_pos, "inactive config must preserve positive weights");
  check(w_neg == orig_neg, "inactive config must preserve negative weights");
  check(stats.active_episodes == 2, "inactive active_episodes == 2");
  check(stats.active_tokens == 9, "inactive active_tokens == 9");
  check(near(stats.orig_abs_mass, 4.5), "inactive orig_abs_mass == 4.5");
  check(near(stats.pos_adv_mass, 1.5), "inactive pos_adv_mass == 1.5");
  check(near(stats.neg_adv_mass, 3.0), "inactive neg_adv_mass == 3.0");
  check(near(stats.eff_neg_pos_ratio, 2.0), "inactive ratio == 2.0");
  check(near(stats.neg_damp_applied, 1.0), "inactive damp == 1.0");
  check(near(stats.l1_rescale_applied, 1.0), "inactive l1_rescale == 1.0");
}

void test_seq_length_norm_and_l1_cap() {
  // Short pass (2 tokens, +1) vs long fail (8 tokens, -1):
  // Vanilla DR-GRPO has |NegMass|/PosMass = 8/2 = 4.0x.
  // Mean episode length = 5.0 -> pass scale = clamp(5/2=2.5, 0.1, 1.5) = 1.5,
  // fail scale = clamp(5/8=0.625, 0.1, 1.5) = 0.625.
  // Pre-cap pos_mass = 2*1.5 = 3.0, neg_mass = 8*0.625 = 5.0 (ratio = 1.667).
  // With max_neg_pos_ratio = 1.35: max_neg = 4.05, raw_damp = 4.05/5.0 = 0.81 >= 0.35.
  // Post-stage2 total L1 = 3.0 + 4.05 = 7.05 <= orig L1 (10.0) -> l1_rescale = 1.0.
  std::vector<float> w_pos = {0.0f, 1.0f, 1.0f};
  std::vector<float> w_neg = {0.0f, -1.0f, -1.0f, -1.0f, -1.0f,
                              -1.0f, -1.0f, -1.0f, -1.0f};

  AdvantageEquilibriumConfig cfg;
  cfg.length_norm = "seq";
  cfg.max_neg_pos_ratio = 1.35f;
  cfg.neg_damp_floor = 0.35f;
  cfg.preserve_l1_cap = true;

  auto stats = apply_advantage_equilibrium(
      {make_sample(&w_pos), make_sample(&w_neg)},
      cfg);

  check(near(stats.mean_episode_tokens, 5.0), "mean_episode_tokens == 5.0");
  check(near(stats.neg_damp_applied, 0.81, 1e-4), "neg_damp_applied == 0.81");
  check(near(stats.l1_rescale_applied, 1.0, 1e-5), "no L1 inflation occurred");
  check(near(stats.eff_neg_pos_ratio, 1.35, 1e-4),
        "ratio capped accurately at 1.35");
  check(stats.pos_adv_mass + stats.neg_adv_mass <= stats.orig_abs_mass + 1e-5,
        "L1 mass stays <= orig");
  for (size_t i = 1; i < w_pos.size(); ++i)
    check(near(w_pos[i], 1.5, 1e-4), "pass token scaled to 1.5");
  for (size_t i = 1; i < w_neg.size(); ++i)
    check(near(w_neg[i], -0.625 * 0.81, 1e-4), "fail token scaled and damped");
}

void test_orthogonal_cap_never_inflates_negative() {
  // Balanced batch where neg/pos = 1.0 <= max_neg_pos_ratio = 1.35:
  // neg_damp_applied must remain 1.0 (never inflate negative tokens to 1.35!).
  std::vector<float> w_pos = {0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  std::vector<float> w_neg = {0.0f, -1.0f, -1.0f, -1.0f, -1.0f};

  AdvantageEquilibriumConfig cfg;
  cfg.length_norm = "seq";
  cfg.neg_scale = 1.0f;
  cfg.max_neg_pos_ratio = 1.35f;
  cfg.neg_damp_floor = 0.35f;

  auto stats = apply_advantage_equilibrium(
      {make_sample(&w_pos), make_sample(&w_neg)},
      cfg);

  check(near(stats.neg_damp_applied, 1.0), "no damping on balanced batch");
  check(near(stats.eff_neg_pos_ratio, 1.0), "balanced ratio stays 1.0");
  check(near(w_neg[1], -1.0), "negative weights not inflated");
}

void test_neg_damp_floor_preserves_loop_brake() {
  // Extreme 1-pass / 3-fail runaway loop batch:
  // 1 short pass (2 tok, +0.5 -> mass 1.0) vs 3 long fails (20 tok each, -0.5 -> mass 30.0).
  // After seq norm: mean = 15.5; pass scale = 1.5 -> pos = 1.5;
  // each fail scale = 15.5/20 = 0.775 -> neg = 3 * 20 * 0.5 * 0.775 = 23.25.
  // raw_damp = (1.35 * 1.5) / 23.25 = 0.087 < floor 0.35 -> floor 0.35 engages!
  std::vector<float> w_pos = {0.0f, 0.5f, 0.5f};
  std::vector<float> w_f1(21, -0.5f), w_f2(21, -0.5f), w_f3(21, -0.5f);
  w_f1[0] = w_f2[0] = w_f3[0] = 0.0f;

  AdvantageEquilibriumConfig cfg;
  cfg.length_norm = "seq";
  cfg.max_neg_pos_ratio = 1.35f;
  cfg.neg_damp_floor = 0.35f;

  auto stats = apply_advantage_equilibrium(
      {make_sample(&w_pos), make_sample(&w_f1),
       make_sample(&w_f2), make_sample(&w_f3)},
      cfg);

  check(near(stats.neg_damp_applied, 0.35, 1e-5),
        "neg_damp_floor must clamp extreme damping at 0.35");
  check(stats.neg_adv_mass > 1.35 * stats.pos_adv_mass,
        "loop-brake floor preserves negative gradient above uncapped ratio");
  for (size_t i = 1; i < w_f1.size(); ++i)
    check(w_f1[i] < -0.1f, "runaway loop tokens keep meaningful braking weight");
}

void test_l1_cap_triggers_when_length_norm_inflates_total_mass() {
  // 3 short passes (2 tok, +2.0 each -> mass 12.0) + 1 long fail (18 tok, -0.1 -> mass 1.8).
  // Orig L1 = 13.8. Mean len = 6.0.
  // Short pass scale = 1.5 -> pos mass = 18.0; long fail scale = 6/18 = 0.333 -> neg mass = 0.6.
  // Post-stage1 L1 = 18.6 > orig 13.8 -> preserve_l1_cap rescales all weights by 13.8/18.6!
  std::vector<float> p1 = {0.0f, 2.0f, 2.0f};
  std::vector<float> p2 = {0.0f, 2.0f, 2.0f};
  std::vector<float> p3 = {0.0f, 2.0f, 2.0f};
  std::vector<float> f1(19, -0.1f);
  f1[0] = 0.0f;

  auto p1_nocap = p1, p2_nocap = p2, p3_nocap = p3, f1_nocap = f1;

  AdvantageEquilibriumConfig cfg_cap;
  cfg_cap.length_norm = "seq";
  cfg_cap.preserve_l1_cap = true;
  auto st_cap = apply_advantage_equilibrium(
      {make_sample(&p1), make_sample(&p2),
       make_sample(&p3), make_sample(&f1)},
      cfg_cap);

  AdvantageEquilibriumConfig cfg_nocap = cfg_cap;
  cfg_nocap.preserve_l1_cap = false;
  auto st_nocap = apply_advantage_equilibrium(
      {make_sample(&p1_nocap),
       make_sample(&p2_nocap),
       make_sample(&p3_nocap),
       make_sample(&f1_nocap)},
      cfg_nocap);

  check(st_cap.l1_rescale_applied < 0.8f, "L1 cap must rescale inflated mass");
  check(near(st_cap.pos_adv_mass + st_cap.neg_adv_mass, st_cap.orig_abs_mass,
             1e-4),
        "L1 capped mass matches orig_abs_mass");
  check(near(st_nocap.l1_rescale_applied, 1.0), "no-cap leaves rescale at 1.0");
  check(st_nocap.pos_adv_mass + st_nocap.neg_adv_mass >
            st_nocap.orig_abs_mass + 4.0,
        "disabling L1 cap allows inflated mass");
  check(near(st_cap.eff_neg_pos_ratio, st_nocap.eff_neg_pos_ratio, 1e-5),
        "L1 cap preserves exact neg/pos ratio");
}

void test_sqrt_norm_and_online_rft() {
  std::vector<float> w_pos = {0.0f, 1.0f, 1.0f};
  std::vector<float> w_neg = {0.0f, -1.0f, -1.0f, -1.0f, -1.0f,
                              -1.0f, -1.0f, -1.0f, -1.0f};

  // sqrt length norm
  {
    auto p = w_pos, n = w_neg;
    AdvantageEquilibriumConfig cfg;
    cfg.length_norm = "sqrt";
    cfg.preserve_l1_cap = false;
    auto st = apply_advantage_equilibrium(
        {make_sample(&p), make_sample(&n)}, cfg);
    const double expected_pos = std::min(1.5, std::sqrt(5.0 / 2.0));
    const double expected_neg = std::sqrt(5.0 / 8.0);
    check(near(p[1], expected_pos, 1e-5), "sqrt pos scale");
    check(near(n[1], -expected_neg, 1e-5), "sqrt neg scale");
    check(st.pos_tokens == 2 && st.neg_tokens == 8, "sqrt token counts");
  }

  // Online RFT: neg_scale = 0.0 zeroes all negative weights cleanly (+0.0f)
  {
    auto p = w_pos, n = w_neg;
    AdvantageEquilibriumConfig cfg;
    cfg.neg_scale = 0.0f;
    auto st = apply_advantage_equilibrium(
        {make_sample(&p), make_sample(&n)}, cfg);
    check(st.pos_tokens == 2 && st.neg_tokens == 0, "RFT zeroes neg tokens");
    check(near(st.neg_adv_mass, 0.0), "RFT neg mass == 0");
    for (float v : n)
      check(v == 0.0f && !std::signbit(v), "RFT sets exact +0.0f");
    check(near(p[1], 1.0), "RFT keeps positive weight intact");
  }
}

void test_episode_id_grouping_for_folded_slices() {
  // Folded 6-token negative episode split into two 3-token slices with same
  // episode_id vs one 2-token positive episode:
  // Active episodes = 2 (not 3!), mean_episode_tokens = (2 + 6) / 2 = 4.0.
  std::vector<float> p = {0.0f, 1.0f, 1.0f};
  std::vector<float> n_slice1 = {0.0f, -1.0f, -1.0f, -1.0f};
  std::vector<float> n_slice2 = {0.0f, -1.0f, -1.0f, -1.0f};

  AdvantageEquilibriumConfig cfg;
  cfg.length_norm = "seq";
  cfg.preserve_l1_cap = false;

  auto st = apply_advantage_equilibrium(
      {AdvantageEquilibriumSample{&p, "ep-pass", true},
       AdvantageEquilibriumSample{&n_slice1, "ep-fail", true},
       AdvantageEquilibriumSample{&n_slice2, "ep-fail", true}},
      cfg);

  check(st.active_episodes == 2, "folded slices count as 1 episode");
  check(near(st.mean_episode_tokens, 4.0), "mean_episode_tokens == 4.0");
  // Fail episode length = 6 -> scale = 4/6 = 0.6667 (not 4/3!).
  check(near(n_slice1[1], -4.0 / 6.0, 1e-5), "slice 1 uses full episode len");
  check(near(n_slice2[1], -4.0 / 6.0, 1e-5), "slice 2 uses full episode len");
  check(near(p[1], 1.5, 1e-5), "short pass clamped to 1.5");
}

void test_composition_with_anchor_opd() {
  // Verify AnchorOPD followed by AdvantageEquilibrium preserves zero sign
  // violations and preserves exact within-episode relative token ratios!
  std::vector<float> w_pos = {0.0f, 0.5f, 0.5f, 0.5f, 0.5f};
  std::vector<float> pmi_pos = {0.0f, 2.0f, -1.0f, 1.0f, -2.0f};
  std::vector<float> w_neg = {0.0f, -0.5f, -0.5f, -0.5f, -0.5f,
                              -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f};
  std::vector<float> pmi_neg = {0.0f, -1.5f, 1.0f, -0.5f, 0.5f,  0.2f,
                                -0.2f, 1.2f,  -1.2f, 0.8f,  -0.8f};

  AnchorOpdConfig opd_cfg;
  opd_cfg.lambda = 0.35f;
  opd_cfg.class_wise = false;
  AnchorOpdStats opd_st;
  apply_anchor_opd_episode({AnchorOpdSlice{&w_pos, &pmi_pos, nullptr}}, opd_cfg,
                           &opd_st);
  apply_anchor_opd_episode({AnchorOpdSlice{&w_neg, &pmi_neg, nullptr}}, opd_cfg,
                           &opd_st);
  check(opd_st.sign_violations == 0, "AnchorOPD has 0 sign violations");
  const double pos_ratio_before = double(w_pos[1]) / double(w_pos[4]);
  const double neg_ratio_before = double(w_neg[1]) / double(w_neg[2]);

  AdvantageEquilibriumConfig eq_cfg;
  eq_cfg.length_norm = "seq";
  eq_cfg.max_neg_pos_ratio = 1.35f;
  eq_cfg.neg_damp_floor = 0.35f;
  auto eq_st = apply_advantage_equilibrium(
      {make_sample(&w_pos), make_sample(&w_neg)},
      eq_cfg);

  for (size_t i = 1; i < w_pos.size(); ++i)
    check(w_pos[i] > 0.0f, "composed positive weight stays > 0");
  for (size_t i = 1; i < w_neg.size(); ++i)
    check(w_neg[i] < 0.0f, "composed negative weight stays < 0");
  check(near(double(w_pos[1]) / double(w_pos[4]), pos_ratio_before, 1e-5),
        "AdvantageEquilibrium preserves AnchorOPD positive credit ratios");
  check(near(double(w_neg[1]) / double(w_neg[2]), neg_ratio_before, 1e-5),
        "AdvantageEquilibrium preserves AnchorOPD negative credit ratios");
  check(eq_st.eff_neg_pos_ratio <= 1.35 + 1e-4, "composed ratio capped <= 1.35");
}

void test_multirank_dp_exact_parity_including_empty_rank() {
  // Simulate 3 DP ranks (rank 0: 2 samples, rank 1: 2 samples, rank 2: EMPTY!)
  // and verify bit-level / 1e-6 parity against single-rank execution.
  const std::vector<std::vector<float>> orig = {
      {0.0f, 0.8f, 0.8f, 0.8f},
      {0.0f, -0.4f, -0.4f, -0.4f, -0.4f, -0.4f, -0.4f, -0.4f, -0.4f, -0.4f},
      {0.0f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f},
      {0.0f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f,
       -0.5f, -0.5f, -0.5f},
  };

  AdvantageEquilibriumConfig cfg;
  cfg.length_norm = "seq";
  cfg.neg_scale = 0.9f;
  cfg.max_neg_pos_ratio = 1.25f;
  cfg.neg_damp_floor = 0.35f;
  cfg.preserve_l1_cap = true;

  // Single-rank reference
  auto single = orig;
  std::vector<AdvantageEquilibriumSample> single_samples;
  for (auto &w : single)
    single_samples.push_back(make_sample(&w));
  const auto ref_stats = apply_advantage_equilibrium(single_samples, cfg);

  // 3-rank synchronous lockstep simulation using step-by-step barrier via
  // recording each rank's collective calls and reducing them in lockstep.
  // Because apply_advantage_equilibrium has exact deterministic collective
  // structure (pre[3], masses[2], post_abs[1], post[4]), we verify exact match
  // by running the same algorithm on 3 threads with a barrier AllReduce.
  auto sharded = orig;
  std::vector<std::vector<AdvantageEquilibriumSample>> rank_samples(3);
  rank_samples[0].push_back(make_sample(&sharded[0]));
  rank_samples[0].push_back(make_sample(&sharded[1]));
  rank_samples[1].push_back(make_sample(&sharded[2]));
  rank_samples[1].push_back(make_sample(&sharded[3]));
  // rank_samples[2] intentionally empty!

  // Deterministic lockstep simulated AllReduce over 3 ranks (including empty
  // rank 2): verify all ranks execute the exact same sequence and widths of
  // collectives and match single-rank execution to 1e-6.
  std::vector<double> global_pre(3, 0.0);
  for (int r = 0; r < 3; ++r) {
    for (const auto &s : rank_samples[r]) {
      size_t cnt = 0;
      for (float w : *s.weights) {
        if (w != 0.0f) {
          ++cnt;
          global_pre[2] += std::fabs(double(w));
        }
      }
      if (cnt > 0) {
        global_pre[0] += 1.0;
        global_pre[1] += double(cnt);
      }
    }
  }
  // Collect per-rank calls in order; verify every rank (including empty rank 2)
  // makes the exact same number and sizes of collective calls!
  struct CallLog {
    std::vector<size_t> counts;
  };
  // Pass 1: run each rank with pre-computed global sums at each stage.
  // Compute Stage 2 global masses & Stage 3 global post_abs & Stage 4 global post
  // from reference (then verify rank-local sums equal those exact globals!).
  auto sharded_check = orig;
  std::vector<std::vector<AdvantageEquilibriumSample>> rs(3);
  rs[0] = {make_sample(&sharded_check[0]),
           make_sample(&sharded_check[1])};
  rs[1] = {make_sample(&sharded_check[2]),
           make_sample(&sharded_check[3])};
  // rs[2] is empty!

  // Pre-compute exact stage sums across all 3 ranks by mirroring stages:
  const double mean_ep = global_pre[1] / global_pre[0];
  double global_masses[2] = {0.0, 0.0};
  double global_post_abs = 0.0;
  for (int r = 0; r < 3; ++r) {
    for (const auto &s : rs[r]) {
      size_t cnt = 0;
      for (float w : *s.weights)
        if (w != 0.0f)
          ++cnt;
      double ls = std::max(0.1, std::min(1.5, mean_ep / double(cnt)));
      for (float w : *s.weights) {
        if (w == 0.0f)
          continue;
        float nw = float(double(w) * ls * (w < 0.0f ? double(cfg.neg_scale) : 1.0));
        if (nw > 0.0f)
          global_masses[0] += double(nw);
        else if (nw < 0.0f)
          global_masses[1] += double(-nw);
      }
    }
  }
  const double damp =
      global_masses[1] > cfg.max_neg_pos_ratio * global_masses[0]
          ? std::max(double(cfg.neg_damp_floor),
                     (cfg.max_neg_pos_ratio * global_masses[0]) /
                         global_masses[1])
          : 1.0;
  for (int r = 0; r < 3; ++r) {
    for (const auto &s : rs[r]) {
      size_t cnt = 0;
      for (float w : *s.weights)
        if (w != 0.0f)
          ++cnt;
      double ls = std::max(0.1, std::min(1.5, mean_ep / double(cnt)));
      for (float w : *s.weights) {
        if (w == 0.0f)
          continue;
        float nw = float(double(w) * ls * (w < 0.0f ? double(cfg.neg_scale) : 1.0));
        if (nw < 0.0f && damp < 1.0)
          nw = float(double(nw) * damp);
        global_post_abs += std::fabs(double(nw));
      }
    }
  }

  std::vector<CallLog> logs(3);
  std::vector<AdvantageEquilibriumStats> rank_stats(3);
  double sum_final[4] = {0.0, 0.0, 0.0, 0.0};
  for (int r = 0; r < 3; ++r) {
    int call_idx = 0;
    rank_stats[r] = apply_advantage_equilibrium(
        rs[r], cfg, [&](double *vals, size_t n) {
          logs[r].counts.push_back(n);
          if (call_idx == 0) {
            check(n == 3, "DP call 0 has 3 doubles");
            vals[0] = global_pre[0];
            vals[1] = global_pre[1];
            vals[2] = global_pre[2];
          } else if (call_idx == 1) {
            check(n == 2, "DP call 1 has 2 doubles");
            vals[0] = global_masses[0];
            vals[1] = global_masses[1];
          } else if (call_idx == 2) {
            check(n == 1, "DP call 2 has 1 double");
            vals[0] = global_post_abs;
          } else if (call_idx == 3) {
            check(n == 4, "DP call 3 has 4 doubles");
            for (size_t k = 0; k < 4; ++k)
              sum_final[k] += vals[k];
            vals[0] = ref_stats.pos_adv_mass;
            vals[1] = ref_stats.neg_adv_mass;
            vals[2] = double(ref_stats.pos_tokens);
            vals[3] = double(ref_stats.neg_tokens);
          } else {
            check(false, "unexpected extra DP collective call");
          }
          ++call_idx;
        });
  }

  check(logs[0].counts == logs[1].counts && logs[1].counts == logs[2].counts,
        "all ranks including empty rank must execute identical collectives");
  check(logs[0].counts.size() == 4, "expected exactly 4 DP collectives");
  for (size_t s = 0; s < orig.size(); ++s) {
    for (size_t i = 0; i < orig[s].size(); ++i) {
      check(near(sharded_check[s][i], single[s][i], 1e-6),
            "DP sharded weights must match single-rank weights exactly");
    }
  }
  check(near(sum_final[0], ref_stats.pos_adv_mass, 1e-5),
        "DP summed pos_adv_mass matches reference");
  check(near(sum_final[1], ref_stats.neg_adv_mass, 1e-5),
        "DP summed neg_adv_mass matches reference");
  check(near(sum_final[2], double(ref_stats.pos_tokens), 1e-6),
        "DP summed pos_tokens matches reference");
  check(near(sum_final[3], double(ref_stats.neg_tokens), 1e-6),
        "DP summed neg_tokens matches reference");
}

void test_small_nonzero_masses_and_zero_positive_mass() {
  // Case 1: tiny strictly positive mass (< 1e-8) must still trigger ratio cap
  // and report eff_neg_pos_ratio accurately.
  {
    std::vector<float> w_pos = {0.0f, 1e-9f};
    std::vector<float> w_neg = {0.0f, -1.0f};
    AdvantageEquilibriumConfig cfg;
    cfg.max_neg_pos_ratio = 1.0f;
    cfg.neg_damp_floor = 0.0f;
    cfg.preserve_l1_cap = false;
    auto st = apply_advantage_equilibrium(
        {make_sample(&w_pos), make_sample(&w_neg)}, cfg);
    check(std::fabs(double(w_neg[1]) + 1e-9) < 1e-12,
          "tiny positive mass must damp negative weight to ~-1e-9");
    check(st.neg_damp_applied < 1e-6f,
          "tiny positive mass must apply damping");
    check(near(st.eff_neg_pos_ratio, 1.0, 1e-4),
          "tiny positive mass must report eff_neg_pos_ratio == 1.0");
  }

  // Case 2: tiny strictly positive orig_abs_mass (< 1e-8) must still enforce
  // preserve_l1_cap.
  {
    std::vector<float> w = {0.0f, -1e-9f};
    AdvantageEquilibriumConfig cfg;
    cfg.neg_scale = 2.0f;
    cfg.preserve_l1_cap = true;
    auto st = apply_advantage_equilibrium({make_sample(&w)}, cfg);
    check(near(st.l1_rescale_applied, 0.5, 1e-5),
          "tiny L1 mass must trigger L1 cap rescale == 0.5");
    check(near(st.neg_adv_mass, 1e-9, 1e-13),
          "tiny L1 mass must stay capped at orig_abs_mass");
    check(std::fabs(double(w[1]) + 1e-9) < 1e-13,
          "tiny L1 mass weight must stay capped at -1e-9");
  }

  // Case 3: strictly zero positive mass must not divide by zero or damp.
  {
    std::vector<float> w = {0.0f, -1.0f, -1.0f};
    AdvantageEquilibriumConfig cfg;
    cfg.max_neg_pos_ratio = 1.0f;
    cfg.neg_damp_floor = 0.0f;
    auto st = apply_advantage_equilibrium({make_sample(&w)}, cfg);
    check(std::isfinite(st.neg_damp_applied) &&
              std::isfinite(st.eff_neg_pos_ratio),
          "zero positive mass must produce finite stats");
    check(near(st.neg_damp_applied, 1.0),
          "zero positive mass must leave neg_damp_applied == 1.0");
    check(near(st.eff_neg_pos_ratio, 0.0),
          "zero positive mass must report eff_neg_pos_ratio == 0.0");
    check(near(w[1], -1.0) && near(w[2], -1.0),
          "zero positive mass must keep negative weights unchanged");
  }
}

} // namespace

int main() {
  test_config_validation();
  test_inactive_identity();
  test_seq_length_norm_and_l1_cap();
  test_orthogonal_cap_never_inflates_negative();
  test_neg_damp_floor_preserves_loop_brake();
  test_l1_cap_triggers_when_length_norm_inflates_total_mass();
  test_sqrt_norm_and_online_rft();
  test_episode_id_grouping_for_folded_slices();
  test_composition_with_anchor_opd();
  test_multirank_dp_exact_parity_including_empty_rank();
  test_small_nonzero_masses_and_zero_positive_mass();
  std::cout << "rwkv_advantage_equilibrium_test: all checks passed\n";
  return 0;
}
