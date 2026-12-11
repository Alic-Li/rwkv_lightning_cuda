#include "training/token_partition.hpp"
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
  } catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
