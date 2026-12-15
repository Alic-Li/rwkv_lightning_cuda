#pragma once
#include "mtp.hpp"
#include <algorithm>

namespace mtp_train {
// Masked tokens advance the backbone only. A contiguous positive run models
// one cold speculative session, independent of JSON segment boundaries.
template <class Fn> void runs(const std::vector<float> &weights, Fn visit) {
  int n = int(weights.size());
  for (int i = 0; i < n;) {
    if (weights[i] < 0)
      throw std::invalid_argument("MTP KL does not support negative weights");
    if (weights[i] == 0) {
      ++i;
      continue;
    }
    int start = i++;
    while (i < n && weights[i] > 0)
      ++i;
    if (i - start >= 3)
      visit(start, i);
  }
}
template <class Fn> void tiles(int start, int end, Fn visit) {
  for (int offset = start; offset < end - 2; offset += Window) {
    // A depth-0 FFN needs the preceding ln2, whose attention sees another
    // Window-1 keys. Replay this halo so that backward also reaches those keys.
    int first = std::max(start, offset - Window);
    int last = std::min(end - 2, offset + Window);
    visit(first, last - first, offset - first, end - first);
  }
}
inline Counts targets(const std::vector<float> &weights) {
  Counts out{};
  runs(weights, [&](int a, int b) {
    for (int d = 0; d < K; ++d)
      out[d] += std::max(0, b - a - 2 - d);
  });
  return out;
}
} // namespace mtp_train
