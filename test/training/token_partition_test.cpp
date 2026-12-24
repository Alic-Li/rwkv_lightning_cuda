#include "training/token_partition.hpp"
#ifdef RWKV_HAS_NCCL_DP
#include "training/nccl_dp.hpp"
#endif
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char *reason) {
  if (!condition) throw std::runtime_error(reason);
}
std::vector<std::size_t> loads(const std::vector<std::size_t> &lengths, int ranks) {
  auto owners = rwkv_dp::assign_by_tokens(lengths, ranks);
  require(owners.size() == lengths.size(), "sample lost");
  require(owners == rwkv_dp::assign_by_tokens(lengths, ranks), "unstable ownership");
  std::vector<std::size_t> result(ranks);
  for (std::size_t i = 0; i < owners.size(); ++i)
    result.at(owners[i]) += lengths[i];
  return result;
}
}

int main() {
  try {
    require(loads({8,7,6,5,4}, 2) == std::vector<std::size_t>({15,15}),
            "failed to refine longest-first assignment");
    require(loads({3,3,3}, 8) == std::vector<std::size_t>({3,3,3,0,0,0,0,0}),
            "partial batch or stable tie handling failed");
    require(loads({}, 2) == std::vector<std::size_t>({0,0}), "empty batch");
    require(loads({3,5,7}, 1) == std::vector<std::size_t>({15}), "single rank");
    std::vector<std::size_t> large(257, 1);
    auto result = loads(large, 8);
    require(result[0] == 33 && result[7] == 32, "large batch fallback");
    for (int ranks = 1; ranks <= 8; ++ranks) {
      for (std::size_t n = 0; n <= 64; ++n) {
        std::vector<std::size_t> input(n);
        for (std::size_t i = 0; i < n; ++i)
          input[i] = (i * 37 + n) % 23;
        const auto owners = rwkv_dp::assign_by_tokens(input, ranks, true);
        require(owners.size() == n, "fixed-count sample lost");
        require(owners == rwkv_dp::assign_by_tokens(input, ranks, true),
                "unstable fixed-count ownership");
        std::vector<std::size_t> counts(ranks);
        for (int owner : owners) ++counts.at(owner);
        for (int r = 0; r < ranks; ++r)
          require(counts[r] == n / ranks + (std::size_t(r) < n % ranks),
                  "rank count outside quota");
      }
    }
    bool rejected = false;
    try { rwkv_dp::assign_by_tokens({}, 0); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "zero ranks accepted");
#ifdef RWKV_HAS_NCCL_DP
    // Regression: packed_cost_v1 assign() must report true raw token loads in
    // out_raw_loads (free of the 5x synthetic spill scheduling penalty) so
    // update_speed_model() does not misestimate rank speed by 6x on spill.
    {
      const std::vector<std::size_t> lens = {100, 100, 100, 100, 100};
      std::vector<std::size_t> raw_loads;
      const auto owners =
          rwkv_dp::assign(lens, /*ranks=*/2, /*micro_bsz=*/2, nullptr, &raw_loads);
      std::vector<std::size_t> actual(2, 0);
      for (std::size_t i = 0; i < lens.size(); ++i)
        actual.at(owners[i]) += lens[i];
      require(raw_loads == actual,
              "assign() out_raw_loads must equal exact per-rank token sums");
      // Homogeneous ranks with time proportional to true tokens must keep
      // inv_speeds == 1.0 even when rank 0 spills past micro_bsz.
      std::vector<double> inv_speeds(2, 1.0);
      bool ema_ready = false;
      const std::vector<float> times = {float(actual[0]) * 0.01f,
                                        float(actual[1]) * 0.01f};
      rwkv_dp::update_speed_model(raw_loads, times, inv_speeds, ema_ready);
      require(ema_ready && std::abs(inv_speeds[0] - 1.0) < 1e-5 &&
                  std::abs(inv_speeds[1] - 1.0) < 1e-5,
              "homogeneous spilled ranks must preserve inv_speeds == 1.0");
    }
#endif
  } catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
