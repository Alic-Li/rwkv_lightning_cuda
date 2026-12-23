#include <cmath>
#include <iostream>
#include <vector>

#include "rwkv/inference/rwkv_sampler.hpp"
#include "test_common.hpp"
#include "sampling.h"

namespace {

rwkv7_server::DeviceLogits make_logits(const std::vector<float>& host_logits) {
  rwkv7_server::DeviceLogits logits;
  logits.rows = 1;
  logits.vocab_size = static_cast<int>(host_logits.size());
  rwkv_test::copy_host_to_device(host_logits, logits.values, "alloc sampler test logits", "copy sampler test logits");
  return logits;
}

std::vector<rwkv_sampling::TokenHistory> copy_penalties(const rwkv7_server::SamplerPenaltyState& state) {
  return rwkv_test::copy_device_buffer(state.penalties, "copy sampler penalties");
}

}  // namespace

int main() {
  try {
    if (!rwkv_test::cuda_device_available()) {
      std::cout << "rwkv_sampler_test skipped: no CUDA device available\n";
      return 0;
    }

    // Nonpositive temperature selects argmax, positive temperatures have
    // a floor of 0.2. A greedy step must not consume the next random draw.
    {
      auto logits = make_logits({0.0f, 0.1f, 0.2f});
      auto low = rwkv7_server::make_sampler_penalties(3);
      auto floor = rwkv7_server::make_sampler_penalties(3);
      rwkv7_server::copy_sampler_row(low, 0, floor, 0);
      rwkv7_server::GenerateOptions opt;
      opt.alpha_presence = opt.alpha_frequency = 0;
      opt.top_p = 1;
      opt.temperature = -1;
      TEST_EQ(rwkv7_server::sample_rows(logits, low, {opt}, {0})[0], 2);
      auto ref = opt;
      ref.temperature = 0.2;
      opt.temperature = 0.01;
      for (int i = 0; i < 64; ++i)
        TEST_EQ(rwkv7_server::sample_rows(logits, low, {opt}, {i})[0],
                rwkv7_server::sample_repetition_temperature_topk_topp(logits, floor, ref));
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({0.25f, 3.0f, 1.0f, -1.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 0;
      options.top_p = 0.0;
      options.temperature = 1.0;
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({0.25f, 3.0f, 1.0f, -1.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 0;
      options.top_p = 0.0;
      options.temperature = 1.0;
      options.alpha_presence = 0.0;
      options.alpha_frequency = 0.0;

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
      auto penalties = copy_penalties(state);
      for (auto h : penalties) {
        TEST_EQ(__half2float(h.presence), 0.0f);
        TEST_EQ(__half2float(h.count), 0.0f);
      }
    }

    // Albatross example: cat, cat, then ten other tokens.
    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto cat = make_logits({0, 0, 0, 100});
      auto fish = make_logits({0, 100, 0, 0});
      rwkv7_server::GenerateOptions opt;
      opt.top_p = 0;
      opt.alpha_presence = 0.5;
      opt.alpha_frequency = 0.8;
      opt.alpha_decay = 0.9;
      auto penalty = [&] {
        auto h = copy_penalties(state).at(3);
        TEST_EQ(__half2float(h.presence), 0.5f);
        return __half2float(h.presence) + opt.alpha_frequency * __half2float(h.count);
      };
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(cat, state, opt), 3);
      TEST_NEAR(penalty(), 1.3, 1e-6);
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(cat, state, opt), 3);
      auto fp16 = [](float x) { return __half2float(__float2half_rn(x)); };
      float count = fp16(fp16(0.9f) + 1);
      TEST_EQ(penalty(), 0.5 + 0.8 * count);
      TEST_EQ(rwkv7_server::sample_rows(fish, state, {opt}, {2})[0], 1);
      count = fp16(count * 0.9f);
      TEST_EQ(penalty(), 0.5 + 0.8 * count);
      for (int step = 3; step < 12; ++step) {
        TEST_EQ(rwkv7_server::sample_rows(fish, state, {opt}, {step})[0], 1);
        count = fp16(count * 0.9f);
      }
      TEST_EQ(penalty(), 0.5 + 0.8 * count);

      // An exact zero count still incurs the fixed presence penalty.
      opt.alpha_decay = 0;
      TEST_EQ(rwkv7_server::sample_rows(fish, state, {opt}, {12})[0], 1);
      TEST_EQ(penalty(), 0.5);
      auto close = make_logits({1, 0, 0, 1.4f});
      TEST_EQ(rwkv7_server::sample_rows(close, state, {opt}, {13})[0], 0);

      auto moved = rwkv7_server::make_sampler_penalties(4);
      std::vector<rwkv7_server::DeviceCopy> copies;
      rwkv7_server::append_sampler_row_copies(state, 0, moved, 0, copies);
      rwkv7_server::run_device_copies_serially({copies});
      TEST_EQ(__half2float(copy_penalties(moved).at(3).presence), 0.5f);
      TEST_EQ(__half2float(copy_penalties(moved).at(0).count), 1.0f);
      copies.clear();
      rwkv7_server::append_sampler_row_reset(moved, 0, copies);
      rwkv7_server::run_device_copies_serially({copies});
      for (auto h : copy_penalties(moved)) {
        TEST_EQ(__half2float(h.presence), 0.0f);
        TEST_EQ(__half2float(h.count), 0.0f);
      }
    }

    {
      // A frequency penalty alone changes the next winner on both paths.
      for (int k : {1, 4}) {
        auto state = rwkv7_server::make_sampler_penalties(4);
        auto logits = make_logits({1.5f, 1, 0, 0});
        rwkv7_server::GenerateOptions opt;
        opt.top_k = k;
        opt.top_p = 0.1;
        opt.alpha_presence = 0;
        opt.alpha_frequency = 0.8;
        opt.alpha_decay = 1;
        TEST_EQ(rwkv7_server::sample_rows(logits, state, {opt}, {0})[0], 0);
        TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, opt), 1);
        TEST_EQ(rwkv7_server::sample_rows(logits, state, {opt}, {2})[0], 0);
        TEST_EQ(__half2float(copy_penalties(state).at(0).count), 2.0f);
      }
    }

    // Check every greedy winner over a long decode against Albatross's
    // in-place FP16 operations. The initial count exercises a gfx90a midpoint
    // where directly rounding the mixed-precision product gives a different bit.
    {
      const std::vector<float> x{0, 1, 2, 3, 4, 5, 6, 7};
      auto logits = make_logits(x);
      auto state = rwkv7_server::make_sampler_penalties(x.size());
      std::vector<rwkv_sampling::TokenHistory> history(x.size());
      history[0].count = __float2half_rn(1.8310546875f);
      history[0].presence = __float2half_rn(0.5f);
      rwkv_test::copy_host_to_device(history, state.penalties, "init history", "copy history");
      rwkv7_server::GenerateOptions opt;
      opt.top_k = 1;
      opt.alpha_presence = 0.5;
      opt.alpha_frequency = 0.8;
      opt.alpha_decay = 0.996;
      for (int step = 0; step < 8192; ++step) {
        float best = -INFINITY;
        int winner = -1;
        for (size_t id = 0; id < x.size(); ++id) {
          auto& h = history[id];
          float count = __half2float(h.count);
          half adjusted = __float2half_rn(std::fma(-0.8f, count, x[id]));
          float score = __half2float(__float2half_rn(__half2float(adjusted) - __half2float(h.presence)));
          if (score > best) {
            best = score;
            winner = static_cast<int>(id);
          }
          h.count = __float2half_rn(count * 0.996f);
        }
        history[winner].count = __float2half_rn(__half2float(history[winner].count) + 1);
        history[winner].presence = __float2half_rn(0.5f);
        TEST_EQ(rwkv7_server::sample_rows(logits, state, {opt}, {step})[0], winner);
        if (step == 0 || step == 8191) {
          auto actual = copy_penalties(state);
          for (size_t id = 0; id < x.size(); ++id) {
            TEST_EQ(__half2float(actual[id].count), __half2float(history[id].count));
            TEST_EQ(__half2float(actual[id].presence), __half2float(history[id].presence));
          }
        }
      }
    }

    // First two weights have ratio 3:2. At p=.55 the first alone
    // suffices after top-k, but would not suffice with the full denominator.
    {
      auto logits = make_logits({0, std::log(2.0f), std::log(3.0f), 0});
      auto state = rwkv7_server::make_sampler_penalties(4);
      rwkv_test::require_cuda(rwkv_sampling::setup_rand_raw(state.rand_states.p, 42, 1, nullptr),
                              "seed top-p test");
      rwkv7_server::GenerateOptions opt;
      opt.alpha_presence = opt.alpha_frequency = 0;
      opt.top_k = 2;
      opt.top_p = 0.55;
      for (int i = 0; i < 32; ++i)
        TEST_EQ(rwkv7_server::sample_rows(logits, state, {opt}, {i})[0], 2);
      opt.top_p = 0.61;
      int second = 0;
      for (int i = 0; i < 256; ++i) {
        int token = rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, opt);
        TEST_CHECK(token == 1 || token == 2);
        second += token == 1;
      }
      TEST_CHECK(second > 60 && second < 145);
      opt.temperature = 0;
      TEST_EQ(rwkv7_server::sample_rows(logits, state, {opt}, {0})[0], 2);
    }

    // Schema masks apply before top-k, follow logical rows across indexed
    // compaction and are refreshed even if the device pointer stays constant.
    {
      struct Mask final : rwkv7_server::TokenConstraint {
        std::vector<std::uint32_t> bits{1u};
        const std::vector<std::uint32_t>& allowed_tokens() override { return bits; }
        bool advance(const std::string&) override { return false; }
      };
      auto logits = make_logits({0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
      logits.rows = 2;
      logits.vocab_size = 3;
      auto state = rwkv7_server::make_sampler_penalties(3, 2);
      rwkv7_server::GenerateOptions greedy;
      greedy.temperature = 0;
      greedy.alpha_presence = greedy.alpha_frequency = 0;
      auto constrained = greedy;
      auto mask = std::make_shared<Mask>();
      constrained.constraint = mask;
      for (int i = 0; i < 8; ++i) {
        mask->bits[0] = 1u << (i % 2);
        constrained.temperature = i < 4 ? 0 : 1;
        auto result = rwkv7_server::sample_rows_indexed(
            logits, state, {1, 0}, {constrained, greedy}, {i, i}, nullptr);
        TEST_EQ(result[0], i % 2);
        TEST_EQ(result[1], 2);
      }
      TEST_EQ(rwkv7_server::sample_rows_indexed(
          logits, state, {1}, {greedy}, {0}, nullptr)[0], 2);
    }

    // Ties at the top-k and nucleus boundaries must not enlarge either set.
    // Exercise both cached candidates and a search over the full vocabulary.
    {
      constexpr int vocab = 4100;
      auto logits = make_logits(std::vector<float>(vocab, -1.0f));
      auto state = rwkv7_server::make_sampler_penalties(vocab);
      rwkv7_server::GenerateOptions opt;
      opt.alpha_presence = opt.alpha_frequency = 0;
      opt.top_p = 0.5;
      for (int k : {1024, 1025, vocab}) {
        opt.top_k = k;
        for (int i = 0; i < 16; ++i) {
          int token = rwkv7_server::sample_rows(logits, state, {opt}, {i})[0];
          TEST_CHECK(token >= 0 && token < (k + 1) / 2);
        }
      }
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({1.0f, 2.0f, 3.0f, 4.0f});
      logits.rows = 2;
      TEST_THROW(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, rwkv7_server::GenerateOptions{}));
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4, 3);
      auto logits = make_logits({9, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9, 0});
      logits.rows = 3;
      logits.vocab_size = 4;
      rwkv7_server::GenerateOptions opt;
      opt.top_k = 1;
      opt.alpha_presence = 2.0;
      auto tokens = rwkv7_server::sample_rows_indexed(logits, state, {2, 0}, {opt, opt}, {0, 0});
      TEST_EQ(tokens[0], 2);
      TEST_EQ(tokens[1], 0);
      auto penalties = copy_penalties(state);
      TEST_EQ(__half2float(penalties.at(10).presence), 2.0f);
      TEST_EQ(__half2float(penalties.at(10).count), 1.0f);
      TEST_EQ(__half2float(penalties.at(5).presence), 0.0f);
      TEST_EQ(__half2float(penalties.at(5).count), 0.0f);
    }

    // Both score modes read the original logits at the physical slot and
    // return compact results, including when the target overrides the sample.
    {
      auto logits = make_logits({0, 0, 0, 0, 0, 0, std::log(3.0f), 0});
      logits.rows = 2;
      logits.vocab_size = 4;
      auto state = rwkv7_server::make_sampler_penalties(4, 2);
      rwkv7_server::GenerateOptions sampled;
      sampled.top_k = 1;
      sampled.alpha_presence = sampled.alpha_frequency = 0;
      auto target = sampled;
      sampled.scores = std::make_shared<rwkv7_server::TokenScores>();
      target.scores = std::make_shared<rwkv7_server::TokenScores>();
      target.scores->targets = {3};
      const auto tokens = rwkv7_server::sample_rows_indexed(
          logits, state, {1, 0}, {sampled, target}, {0, 0});
      TEST_EQ(tokens[0], 2);
      TEST_EQ(tokens[1], 3);
      TEST_NEAR(sampled.scores->logprobs.at(0), std::log(0.5), 1e-6);
      TEST_NEAR(target.scores->logprobs.at(0), std::log(0.25), 1e-6);
    }

    // Independent parameters must agree with isolated samplers using identical
    // RNG histories, including after a slot moves during compaction.
    {
      rwkv7_server::DeviceLogits logits;
      logits.rows = 3; logits.vocab_size = 4;
      rwkv_test::copy_host_to_device(std::vector<float>{2, 1, 0, -1, 2, 1, 0, -1, 2, 1, 0, -1},
                                    logits.values, "rows", "rows");
      auto batch = rwkv7_server::make_sampler_penalties(4, 3);
      std::vector<rwkv7_server::GenerateOptions> options(3);
      std::vector<rwkv7_server::SamplerPenaltyState> isolated;
      for (int i = 0; i < 3; ++i) {
        options[i].temperature = 0.2 + i;
        options[i].top_k = i + 2;
        options[i].top_p = 0.3 + i * 0.3;
        options[i].alpha_presence = 0.5 + i;
        options[i].alpha_frequency = 0.1 * i;
        options[i].alpha_decay = 0.7 + i * 0.1;
        isolated.push_back(rwkv7_server::make_sampler_penalties(4));
        rwkv7_server::copy_sampler_row(batch, i, isolated.back(), 0);
      }
      auto single = make_logits({2, 1, 0, -1});
      for (int step = 0; step < 32; ++step) {
        auto tokens = rwkv7_server::sample_rows(logits, batch, options, {step, step, step});
        for (int i = 0; i < 3; ++i)
          TEST_EQ(tokens[i], rwkv7_server::sample_repetition_temperature_topk_topp(
              single, isolated[i], options[i]));
      }
      // A sparse, reordered subset must keep each slot's RNG and penalty history.
      for (int step = 32; step < 48; ++step) {
        auto tokens = rwkv7_server::sample_rows_indexed(
            logits, batch, {2, 0}, {options[2], options[0]}, {step, step});
        TEST_EQ(tokens[0], rwkv7_server::sample_repetition_temperature_topk_topp(
            single, isolated[2], options[2]));
        TEST_EQ(tokens[1], rwkv7_server::sample_repetition_temperature_topk_topp(
            single, isolated[0], options[0]));
      }
      auto moved = rwkv7_server::make_sampler_penalties(4, 1);
      rwkv7_server::copy_sampler_row(batch, 2, moved, 0);
      TEST_EQ(rwkv7_server::sample_rows(single, moved, {options[2]}, {48})[0],
              rwkv7_server::sample_repetition_temperature_topk_topp(single, isolated[2], options[2]));
      TEST_THROW(rwkv7_server::sample_rows(logits, batch, {options[0]}, {0}));
    }

    std::cout << "rwkv_sampler_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rwkv_sampler_test failed: " << e.what() << "\n";
    return 1;
  }
}
