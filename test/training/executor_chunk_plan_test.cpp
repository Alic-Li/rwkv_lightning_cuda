#include "rwkv/bf16_training/ops.hpp"
#include "training/executor_modules/chunk_plan.hpp"
#include <iostream>
#include <stdexcept>

using namespace rwkv_bf16_training;
using executor_detail::ChunkPlanner;

namespace {
void require(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}

void single_sequence() {
  const ChunkPlanner planner{32, 2, 1, 1};
  const std::vector<int> tokens{1, 2, 3, 4, 5}, labels{9, 8, 7, 6, 5};
  std::vector<TokenRlMeta> rl(tokens.size());
  rl[3].ref_logp = -2.0f;
  std::vector<TokenRklMeta> rkl(tokens.size());
  rkl[2] = {-1.0f, 1, 0};
  BackwardOptions options;
  options.kl_beta = 0.1f;
  const auto chunks = planner.single(tokens, {0, 0, 1, 0, 0}, 4, 1, &labels,
                                     &rkl, options, &rl);
  require(chunks.size() == 2, "KL-only row or trailing mask lost");
  const auto &a = chunks[0];
  const auto &b = chunks[1];
  require(!a.packed && a.rows == 2 && a.inv_normalizer == 0.25f &&
              a.inputs == std::vector<int>{1, 2} &&
              a.targets == std::vector<int>{8, 7} &&
              a.weights == std::vector<float>{0, 1} &&
              a.rkl.at(1).teacher_logp == -1.0f,
          "next-token labels and span metadata misaligned");
  require(b.rows == 1 && b.inputs.at(0) == 3 && b.targets.at(0) == 6 &&
              b.rl.at(0).ref_logp == -2.0f,
          "incorrect KL-only tail");
  require(planner
              .single(tokens, std::vector<float>(tokens.size()), 1, 1, nullptr,
                      nullptr, {}, nullptr)
              .empty(),
          "masked sample should produce no chunks");
}

void packed_sequences() {
  set_consistent_forward(true);
  const ChunkPlanner planner{32, 2, 2, 1};
  const auto fixed =
      planner.packed({{1, 2}, {3, 4, 5, 6}}, {{0, 1}, {0, 1, 1, 1}}, 4, 1,
                     nullptr, nullptr, {}, nullptr);
  require(fixed.size() == 2 && fixed[0].offsets == std::vector<int>{0, 1, 3} &&
              fixed[1].offsets == std::vector<int>{0, 0, 1} &&
              fixed[1].active_lanes == 2 && !fixed[1].has_doc_start,
          "fixed lane order or empty lane changed");

  // Lengths 3, 1, 2 give two equal streams. The short document starts at
  // the first position of chunk two in the second lane.
  const auto merged = planner.packed({{1, 2, 3, 4}, {5, 6}, {7, 8, 9}},
                                     {{0, 1, 1, 1}, {0, 1}, {0, 1, 1}}, 6, 1,
                                     nullptr, nullptr, {}, nullptr);
  require(merged.size() == 2 && merged[0].has_doc_start &&
              merged[0].doc_start == std::vector<uint8_t>{1, 0, 1, 0} &&
              merged[1].doc_start == std::vector<uint8_t>{0, 1} &&
              merged[1].inputs == std::vector<int>{3, 5} &&
              merged[1].targets == std::vector<int>{4, 6},
          "document boundary or labels lost during packing");
}
} // namespace

int main() {
  single_sequence();
  packed_sequences();
  std::cout << "Executor chunk planning passed\n";
}
