#pragma once
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rwkv_dp {
// Masked prompt tokens still run through the model. Balance all positions on
// homogeneous ranks without making ownership depend on measured wall time.
inline std::vector<int> assign_by_tokens(const std::vector<std::size_t> &lengths,
                                         int ranks, bool fixed_count = false) {
  if (ranks < 1)
    throw std::invalid_argument("invalid DP world size");
  std::vector<std::size_t> order(lengths.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return lengths[a] > lengths[b];
  });

  std::vector<int> owners(lengths.size());
  std::vector<std::size_t> loads(ranks);
  const auto minimum_count = lengths.size() / ranks;
  const auto extra = lengths.size() % ranks;
  std::vector<std::size_t> counts(ranks);
  for (auto i : order) {
    int best = -1;
    for (int r = 0; r < ranks; ++r) {
      if (fixed_count && counts[r] >= minimum_count + (std::size_t(r) < extra))
        continue;
      if (best < 0 || loads[r] < loads[best])
        best = r;
    }
    owners[i] = best;
    loads[best] += lengths[i];
    ++counts[best];
  }

  // Refine the heaviest rank. Each move or swap strictly reduces the larger
  // of the two affected loads. Bound pair searches for large global batches.
  const std::size_t n = lengths.size();
  for (int pass = 0; n <= 256 && pass < 8; ++pass) {
    const int heavy = static_cast<int>(
        std::max_element(loads.begin(), loads.end()) - loads.begin());
    std::size_t best_gain = 0, send = n, receive = n;
    int destination = heavy;
    for (std::size_t i = 0; i < n; ++i) {
      if (owners[i] != heavy)
        continue;
      auto consider = [&](int other, std::size_t j, std::size_t returned) {
        if (lengths[i] <= returned || other == heavy)
          return;
        const auto transfer = lengths[i] - returned;
        const auto gap = loads[heavy] - loads[other];
        if (transfer >= gap)
          return;
        const auto gain = std::min(transfer, gap - transfer);
        if (gain > best_gain) {
          best_gain = gain;
          send = i;
          receive = j;
          destination = other;
        }
      };
      if (!fixed_count)
        for (int r = 0; r < ranks; ++r)
          consider(r, n, 0);
      for (std::size_t j = 0; j < n; ++j)
        consider(owners[j], j, lengths[j]);
    }
    if (best_gain == 0)
      break;
    const auto transfer = lengths[send] - (receive == n ? 0 : lengths[receive]);
    owners[send] = destination;
    if (receive != n)
      owners[receive] = heavy;
    loads[heavy] -= transfer;
    loads[destination] += transfer;
  }
  return owners;
}
} // namespace rwkv_dp
