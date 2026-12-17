#pragma once
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rwkv_bf16_training::executor_detail {

// A node consumes [parent.end, end). Leaves keep the input immediately
// preceding the first scored target, even for identical prompts.
struct PrefixNode {
  size_t row, end;
  std::vector<PrefixNode> children;
};

struct PrefixPlan {
  std::vector<PrefixNode> roots;
  size_t saved = 0, depth = 0;

  PrefixPlan(const std::vector<const std::vector<int> *> &rows,
             const std::vector<size_t> &first, size_t block = 512,
             size_t max_depth = 6) {
    if (rows.size() != first.size() || block == 0)
      throw std::invalid_argument("invalid prefix plan");
    for (size_t i = 0; i < rows.size(); ++i)
      if (!rows[i] || !first[i] || first[i] >= rows[i]->size())
        throw std::invalid_argument("invalid first scored token");
    std::vector<size_t> order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      const auto &x = *rows[a], &y = *rows[b];
      return std::lexicographical_compare(x.begin(), x.begin() + first[a] - 1,
                                          y.begin(), y.begin() + first[b] - 1);
    });
    auto build = [&](auto &self, std::vector<PrefixNode> &out, size_t lo,
                     size_t hi, size_t start, size_t level) -> void {
      while (lo < hi) {
        const size_t i = order[lo];
        const auto &x = *rows[i];
        size_t end = first[i] - 1, j = lo + 1;
        if (level < max_depth && end - start >= block) {
          for (; j < hi; ++j) {
            const size_t k = order[j];
            const auto &y = *rows[k];
            size_t t = start;
            const size_t limit = std::min(end, first[k] - 1);
            while (t < limit && x[t] == y[t])
              ++t;
            if (t - start < block)
              break;
            end = t;
          }
        }
        if (j == lo + 1) {
          out.push_back({i, x.size() - 1, {}});
        } else {
          // Keep the original GEMM shapes and recurrent checkpoint boundaries.
          end -= end % block;
          saved += (end - start) * (j - lo - 1);
          depth = std::max(depth, level + 1);
          out.push_back({i, end, {}});
          self(self, out.back().children, lo, j, end, level + 1);
        }
        lo = j;
      }
    };
    build(build, roots, 0, rows.size(), 0, 0);
  }
};
} // namespace rwkv_bf16_training::executor_detail
