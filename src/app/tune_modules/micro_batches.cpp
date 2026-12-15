#include "batch.hpp"
#include <algorithm>
#include <utility>

namespace rwkv_tune {

MicroGroups state_groups(const std::vector<Sample> &batch, int micro_bsz) {
  MicroGroups micro_groups;
  const std::size_t step_bsz = static_cast<std::size_t>(micro_bsz);
  for (std::size_t first = 0; first < batch.size(); first += step_bsz) {
    const std::size_t last = std::min(batch.size(), first + step_bsz);
    std::vector<std::size_t> grp;
    grp.reserve(last - first);
    for (std::size_t i = first; i < last; ++i)
      grp.push_back(i);
    micro_groups.push_back(std::move(grp));
  }
  return micro_groups;
}

MicroGroups adapter_groups(const std::vector<Sample> &batch, int micro_bsz,
                           std::size_t cap_s1, bool consistent) {
  MicroGroups micro_groups;
  if (micro_bsz == 1) {
    micro_groups.reserve(batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i)
      micro_groups.push_back({i});
  } else if (!consistent) {
    // Partition local samples into balanced LPT micro-batches that try to
    // stay within the executor's stride=1 layer-input cache, WITHOUT ever
    // shrinking average group size below --micro-bsz (on VRAM-tight 24GB
    // GPUs, splitting micro-bsz=4 down to 1 quadruples weight sweeps and
    // costs far more than stride=2 recomputation).
    const std::size_t max_per_group =
        std::max<std::size_t>(1, static_cast<std::size_t>(micro_bsz) * 2);
    const std::size_t max_s1_groups =
        (batch.size() + static_cast<std::size_t>(micro_bsz) - 1) /
        static_cast<std::size_t>(micro_bsz);
    std::vector<std::size_t> order(batch.size());
    std::size_t total_rows = 0;
    for (std::size_t i = 0; i < batch.size(); ++i) {
      order[i] = i;
      total_rows += batch[i].tokens.size() - 1;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                       return batch[a].tokens.size() > batch[b].tokens.size();
                     });
    std::size_t num_groups = (batch.size() + max_per_group - 1) / max_per_group;
    if (cap_s1 > 0 && total_rows > cap_s1) {
      num_groups = std::max(num_groups, (total_rows + cap_s1 - 1) / cap_s1);
    }
    num_groups = std::min(num_groups, max_s1_groups);
    for (; num_groups <= max_s1_groups; ++num_groups) {
      std::vector<std::vector<std::size_t>> cand(num_groups);
      std::vector<std::size_t> cand_rows(num_groups, 0);
      for (const std::size_t idx : order) {
        std::size_t best = num_groups;
        for (std::size_t g = 0; g < num_groups; ++g) {
          if (cand[g].size() >= max_per_group)
            continue;
          if (best == num_groups || cand_rows[g] < cand_rows[best])
            best = g;
        }
        if (best == num_groups) {
          best = 0;
          for (std::size_t g = 1; g < num_groups; ++g)
            if (cand_rows[g] < cand_rows[best])
              best = g;
        }
        cand[best].push_back(idx);
        cand_rows[best] += batch[idx].tokens.size() - 1;
      }
      bool overflow = false;
      if (cap_s1 > 0 && num_groups < max_s1_groups) {
        for (std::size_t g = 0; g < num_groups; ++g) {
          if (cand[g].size() > 1 && cand_rows[g] > cap_s1) {
            overflow = true;
            break;
          }
        }
      }
      if (!overflow) {
        for (auto &g : cand)
          if (!g.empty())
            micro_groups.push_back(std::move(g));
        break;
      }
    }
  } else {
    // Consistent mode preserves sequential sample order while still
    // staying inside stride=1 capacity whenever possible.
    const std::size_t max_per_group = static_cast<std::size_t>(micro_bsz);
    for (std::size_t i = 0; i < batch.size();) {
      std::vector<std::size_t> grp;
      std::size_t rows_acc = 0;
      while (i < batch.size() && grp.size() < max_per_group) {
        const std::size_t r = batch[i].tokens.size() - 1;
        if (!grp.empty() && cap_s1 > 0 && rows_acc + r > cap_s1)
          break;
        grp.push_back(i++);
        rows_acc += r;
      }
      micro_groups.push_back(std::move(grp));
    }
  }
  return micro_groups;
}

} // namespace rwkv_tune
