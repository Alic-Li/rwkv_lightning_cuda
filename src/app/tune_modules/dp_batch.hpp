#pragma once
#include "batch.hpp"
#include "nccl_dp.hpp"
#include "token_partition.hpp"
#include <algorithm>
#include <utility>

namespace rwkv_tune {

// Only replace the samples. Token counts and the data cursor stay global.
inline void partition_batch(std::vector<Sample> &batch, const std::string &mode,
                            int micro_bsz,
                            const std::vector<double> *inv_speeds,
                            std::vector<size_t> &rank_loads) {
  std::vector<size_t> lengths;
  for (const auto &sample : batch)
    lengths.push_back(sample.tokens.size() - 1);
  const bool balance_tokens = mode != "packed_cost_v1";
  const auto owners =
      balance_tokens ? rwkv_dp::assign_by_tokens(lengths, rwkv_dp::size(),
                                                 mode == "balanced_count_v1")
                     : rwkv_dp::assign(lengths, rwkv_dp::size(), micro_bsz,
                                       inv_speeds, &rank_loads);
  std::vector<Sample> local;
  for (size_t i = 0; i < batch.size(); ++i)
    if (owners[i] == rwkv_dp::rank())
      local.push_back(std::move(batch[i]));
  std::stable_sort(local.begin(), local.end(),
                   [](const Sample &a, const Sample &b) {
                     return a.tokens.size() > b.tokens.size();
                   });
  batch = std::move(local);
}

} // namespace rwkv_tune
