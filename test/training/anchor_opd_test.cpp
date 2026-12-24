#include "rwkv/bf16_training/anchor_opd.hpp"
#include "dataset.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using rwkv_bf16_training::AnchorOpdConfig;
using rwkv_bf16_training::AnchorOpdSlice;
using rwkv_bf16_training::AnchorOpdStats;
using rwkv_bf16_training::apply_anchor_opd_episode;

namespace {

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void test_adversarial_skewed_negative_pmi() {
  // Stress test under 80%-negative skewed PMI:
  // Passing episode (A_out = +0.5) & Failing episode (A_out = -0.5).
  AnchorOpdConfig cfg;
  cfg.lambda = 0.35f;
  cfg.z_clip = 2.0f;
  cfg.min_std = 0.15f;
  cfg.min_factor = 0.15f;
  cfg.max_factor = 1.85f;
  cfg.pmi_clip = 6.0f;
  cfg.min_class_tokens = 16;
  cfg.class_wise = true;

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> w_pos(25, 0.5f);
  w_pos[0] = 0.0f;
  std::vector<float> pmi_pos(25, -2.5f);
  std::vector<int> cls_pos(25, 1);
  pmi_pos[0] = nan_v;
  cls_pos[0] = 0;
  cls_pos[1] = 0;    // bridge neutral
  pmi_pos[1] = 5.0f; // must be ignored because class == 0
  pmi_pos[2] = nan_v;
  pmi_pos[22] = 1.5f;
  pmi_pos[23] = 2.5f;
  pmi_pos[24] = 4.0f;

  AnchorOpdStats st;
  apply_anchor_opd_episode({{&w_pos, &pmi_pos, &cls_pos}}, cfg, &st);
  require(st.episodes == 1, "expected 1 episode");
  require(st.active_tokens == 22, "expected 22 active tokens");
  require(st.neutral_tokens == 2, "expected 2 neutral tokens");
  require(st.sign_violations == 0, "sign violation on positive episode");
  require(st.max_zero_mean_residual < 1e-12, "zero-mean residual too large");
  require(w_pos[0] == 0.0f, "masked token mutated");
  require(w_pos[1] == 0.5f, "class-0 bridge token mutated");
  require(w_pos[2] == 0.5f, "NaN PMI fallback token mutated");
  for (std::size_t i = 3; i < w_pos.size(); ++i) {
    require(w_pos[i] >= 0.15f * 0.5f - 1e-6f, "positive weight below min_factor");
    require(w_pos[i] <= 1.85f * 0.5f + 1e-6f, "positive weight above max_factor");
  }
  require(w_pos[24] > 0.5f && w_pos[3] < 0.5f && w_pos[24] > w_pos[3],
          "positive PMI ordering inverted");

  std::vector<float> w_neg(25, -0.5f);
  w_neg[0] = 0.0f;
  std::vector<float> pmi_neg = pmi_pos;
  apply_anchor_opd_episode({{&w_neg, &pmi_neg, &cls_pos}}, cfg, &st);
  require(st.sign_violations == 0, "sign violation on negative episode");
  require(st.max_zero_mean_residual < 1e-12, "zero-mean residual too large (neg)");
  require(w_neg[1] == -0.5f && w_neg[2] == -0.5f, "neutral tokens mutated (neg)");
  for (std::size_t i = 3; i < w_neg.size(); ++i) {
    require(w_neg[i] <= -0.15f * 0.5f + 1e-6f, "negative weight above -min_factor");
    require(w_neg[i] >= -1.85f * 0.5f - 1e-6f, "negative weight below -max_factor");
  }
  require(w_neg[24] > w_neg[3] && w_neg[24] > -0.5f && w_neg[3] < -0.5f,
          "negative PMI sparing/penalizing ordering inverted");
}

void test_lambda_zero_bit_exact_dr_grpo() {
  AnchorOpdConfig cfg;
  cfg.lambda = 0.0f;
  std::vector<float> w = {0.0f, 0.75f, 0.75f, -0.25f, -0.25f};
  const std::vector<float> orig = w;
  const std::vector<float> pmi = {0.0f, 3.0f, -3.0f, 2.0f, -2.0f};
  AnchorOpdStats st;
  apply_anchor_opd_episode({{&w, &pmi, nullptr}}, cfg, &st);
  require(w == orig, "lambda=0 must preserve weights bit-identically");
  require(st.active_tokens == 4, "expected 4 active tokens");
  require(st.max_zero_mean_residual < 1e-12, "zero-mean residual (lambda=0)");
  require(st.sign_violations == 0, "sign violation (lambda=0)");
}

void test_multi_slice_folded_episode_equivalence() {
  AnchorOpdConfig cfg;
  cfg.lambda = 0.35f;
  cfg.class_wise = true;
  cfg.min_class_tokens = 4;

  std::vector<float> w_full = {0.0f, 0.4f, 0.4f, 0.4f, 0.4f, 0.0f, 0.4f, 0.4f, 0.4f, 0.4f};
  std::vector<float> pmi_full = {0.0f, -1.0f, 0.2f, 0.8f, 2.0f, 0.0f, -2.0f, -0.5f, 1.0f, 1.5f};
  std::vector<int> cls_full = {0, 1, 1, 1, 1, 0, 2, 2, 2, 2};

  std::vector<float> w_s1(w_full.begin(), w_full.begin() + 5);
  std::vector<float> w_s2(w_full.begin() + 5, w_full.end());
  std::vector<float> pmi_s1(pmi_full.begin(), pmi_full.begin() + 5);
  std::vector<float> pmi_s2(pmi_full.begin() + 5, pmi_full.end());
  std::vector<int> cls_s1(cls_full.begin(), cls_full.begin() + 5);
  std::vector<int> cls_s2(cls_full.begin() + 5, cls_full.end());

  AnchorOpdStats st1, st2;
  apply_anchor_opd_episode({{&w_full, &pmi_full, &cls_full}}, cfg, &st1);
  apply_anchor_opd_episode(
      {{&w_s1, &pmi_s1, &cls_s1}, {&w_s2, &pmi_s2, &cls_s2}}, cfg, &st2);

  for (std::size_t i = 0; i < 5; ++i) {
    require(std::abs(w_full[i] - w_s1[i]) < 1e-6f, "folded slice 1 mismatch");
    require(std::abs(w_full[5 + i] - w_s2[i]) < 1e-6f, "folded slice 2 mismatch");
  }
  require(st1.max_zero_mean_residual < 1e-12 && st2.max_zero_mean_residual < 1e-12,
          "folded zero-mean residual too large");
}

void test_float_bounds_and_nonfinite_weights() {
  const auto expect_throw = [](auto &&fn, const char *msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    require(threw, msg);
  };

  // Underflow to 0.0f must throw without mutating any weight.
  {
    AnchorOpdConfig cfg;
    cfg.lambda = 2.0f;
    cfg.min_factor = 1e-35f;
    std::vector<float> w = {1e-11f, 1e-11f};
    const std::vector<float> orig = w;
    const std::vector<float> pmi = {-1.0f, 1.0f};
    expect_throw([&] { apply_anchor_opd_episode({{&w, &pmi, nullptr}}, cfg); },
                 "expected throw on float32 underflow to zero");
    require(w == orig, "weights mutated on underflow throw");
  }

  // Overflow to +inf must throw without mutating any weight.
  {
    AnchorOpdConfig cfg;
    cfg.lambda = 0.35f;
    std::vector<float> w = {3e38f, 3e38f};
    const std::vector<float> orig = w;
    const std::vector<float> pmi = {-1.0f, 1.0f};
    expect_throw([&] { apply_anchor_opd_episode({{&w, &pmi, nullptr}}, cfg); },
                 "expected throw on float32 overflow to inf");
    require(w == orig, "weights mutated on overflow throw");
  }

  // Non-finite weights must throw without mutating any weight.
  {
    AnchorOpdConfig cfg;
    cfg.lambda = 0.35f;
    std::vector<float> w_nan = {std::numeric_limits<float>::quiet_NaN(), 0.5f};
    const std::vector<float> pmi = {0.5f, -0.5f};
    expect_throw(
        [&] { apply_anchor_opd_episode({{&w_nan, &pmi, nullptr}}, cfg); },
        "expected throw on NaN weight");
    std::vector<float> w_inf = {std::numeric_limits<float>::infinity(), 0.5f};
    expect_throw(
        [&] { apply_anchor_opd_episode({{&w_inf, &pmi, nullptr}}, cfg); },
        "expected throw on Inf weight");
  }
}

void test_offline_jsonl_segment_parsing() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "rwkv_anchor_opd_test.jsonl";
  {
    std::ofstream f(tmp);
    f << "{\"segments\":["
      << "{\"text\":\"User: hi\",\"train\":false},"
      << "{\"text\":\" plan\",\"train\":true,\"advantage\":-0.5,\"teacher_priv_logp\":-0.2,\"teacher_blind_logp\":-1.2,\"token_class\":1},"
      << "{\"text\":\" loop\",\"train\":true,\"advantage\":-0.5,\"teacher_pmi\":-2.5,\"token_class\":16777217},"
      << "{\"text\":\" max\",\"train\":true,\"advantage\":0.5,\"token_class\":2147483647},"
      << "{\"text\":\"</think>\",\"train\":true,\"advantage\":-0.5,\"token_class\":0}"
      << "]}\n";
  }
  {
    rwkv7_state_tuning::JsonlTextReader reader(tmp.string());
    std::vector<rwkv7_state_tuning::TextSegment> segs;
    require(reader.next(segs), "expected 1 JSONL row");
    require(segs.size() == 5, "expected 5 segments");
    require(segs[1].has_teacher_pmi && std::abs(segs[1].teacher_pmi - 1.0f) < 1e-5f,
            "priv-blind PMI mismatch");
    require(segs[1].weight == -0.5f && segs[1].token_class == 1,
            "negative advantage + token_class mismatch");
    require(segs[2].has_teacher_pmi && std::abs(segs[2].teacher_pmi - (-2.5f)) < 1e-5f,
            "direct teacher_pmi mismatch");
    require(segs[2].token_class == 16777217,
            "token_class > 2^24 rounded through float");
    require(segs[3].token_class == 2147483647,
            "INT_MAX token_class mismatch");
    require(!segs[4].has_teacher_pmi && segs[4].token_class == 0,
            "neutral token_class=0 mismatch");
  }
  fs::remove(tmp);

  for (const char *bad_cls : {"2147483648", "-1", "1.5", "1e2", "01"}) {
    {
      std::ofstream f(tmp);
      f << "{\"segments\":[{\"text\":\"x\",\"train\":true,\"token_class\":"
        << bad_cls << "}]}\n";
    }
    bool threw = false;
    try {
      rwkv7_state_tuning::JsonlTextReader reader(tmp.string());
      std::vector<rwkv7_state_tuning::TextSegment> segs;
      (void)reader.next(segs);
    } catch (const std::exception &) {
      threw = true;
    }
    fs::remove(tmp);
    require(threw, "invalid token_class should be rejected");
  }
}

} // namespace

int main() {
  try {
    test_adversarial_skewed_negative_pmi();
    test_lambda_zero_bit_exact_dr_grpo();
    test_multi_slice_folded_episode_equivalence();
    test_float_bounds_and_nonfinite_weights();
    test_offline_jsonl_segment_parsing();
    std::cout << "ALL RWKV-AnchorOPD C++ UNIT TESTS PASSED!\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
