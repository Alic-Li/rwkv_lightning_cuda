#include "app/tune_modules/batch.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace rwkv_tune;

void require(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}

void read_batches(const char *vocab, const char *path) {
  rwkv7_server::TrieTokenizer tokenizer;
  require(tokenizer.load(vocab) == rwkv7_server::kTokenizerSuccess, "vocab");
  BatchReader reader(path, tokenizer, 1, 4, 0);
  const auto first = reader.next();
  const auto next = reader.next(); // The prefetch task can already be ahead.
  require(first.end_row == 2 && first.skipped_rows == 1 &&
              first.batch.size() == 1,
          "checkpoint must include skipped rows and exclude prefetched rows");
  require(first.batch_tokens == 2 && first.batch_positions == 3,
          "loss targets and model positions must be counted separately");
  const auto &s = first.batch.front();
  require(s.weights == std::vector<float>{0, 0, 1, 1} && s.labels.at(3) == 0 &&
              s.tokens.at(3) == tokenizer.encode("e").at(0),
          "EOS label and masked tail");
  require(s.has_rkl && s.rkl.size() == 4 && s.rkl[2].teacher_logp == -2.5f &&
              s.rkl[2].span_len == 1 && s.rkl[2].span_id != 0 &&
              s.rkl[3].span_len == 0,
          "RKL alignment and unique span_id");

  // Two distinct RKL segments must receive distinct non-zero span_ids, and a
  // token-0-only RKL segment must not leave a phantom has_rkl=true flag.
  {
    std::vector<rwkv7_state_tuning::TextSegment> two_rkl = {
        {"a", false, -1, 1.0f, false, 0.0f},
        {"b", true, -1, 1.0f, true, -1.0f},
        {"c", true, -1, 1.0f, true, -1.0f},
    };
    Sample sr;
    std::size_t trained = 0;
    require(encode_segments_sample(two_rkl, tokenizer, 16, sr, trained) &&
                sr.has_rkl && sr.rkl.size() == 3 &&
                sr.rkl[1].span_id != 0 && sr.rkl[2].span_id != 0 &&
                sr.rkl[1].span_id != sr.rkl[2].span_id,
            "distinct RKL segments must receive distinct non-zero span_ids");

    std::vector<rwkv7_state_tuning::TextSegment> tok0_rkl = {
        {"a", true, -1, 1.0f, true, -1.0f},
        {"b", true, -1, 1.0f, false, 0.0f},
    };
    Sample s0;
    require(encode_segments_sample(tok0_rkl, tokenizer, 16, s0, trained) &&
                !s0.has_rkl && s0.rkl.empty(),
            "token-0-only RKL segment must not set phantom has_rkl");
  }

  BatchReader resumed(path, tokenizer, 2, 4, first.end_row);
  const auto last = resumed.next();
  require(last.exhausted && last.end_row == 3 && last.batch.size() == 1 &&
              last.batch[0].tokens == next.batch.at(0).tokens &&
              last.batch[0].weights == std::vector<float>{0, -0.5f},
          "partial batch after resume");

  const auto weighted_eos_path =
      std::filesystem::temp_directory_path() / "rwkv_tune_weighted_eos_test.jsonl";
  {
    std::ofstream f(weighted_eos_path, std::ios::trunc);
    f << R"({"segments":[{"text":"a","train":false},{"text":"b","train":true,"weight":0.25,"end_target":0},{"text":"c","train":false}]})"
      << '\n';
  }
  try {
    BatchReader weighted(weighted_eos_path.string(), tokenizer, 1, 4, 0);
    const auto wb = weighted.next();
    require(wb.batch.size() == 1 &&
                wb.batch[0].weights == std::vector<float>{0, 0.25f, 0.25f} &&
                wb.batch[0].labels.at(2) == 0,
            "EOS label must inherit segment weight instead of hardcoding 1.0");
  } catch (...) {
    std::filesystem::remove(weighted_eos_path);
    throw;
  }
  std::filesystem::remove(weighted_eos_path);

  bool rejected = false;
  try {
    BatchReader too_short(path, tokenizer, 1, 3, 0);
    too_short.next();
  } catch (const std::runtime_error &error) {
    rejected =
        std::string(error.what()).find("exceeds ctx") != std::string::npos;
  }
  require(rejected, "enforce ctx before trimming masked positions");

  // Deterministic epoch shuffling + exact zero-duplication resume cursor
  const auto p1a = deterministic_epoch_permutation(16, 42, 1);
  const auto p1b = deterministic_epoch_permutation(16, 42, 1);
  const auto p2 = deterministic_epoch_permutation(16, 42, 2);
  require(p1a == p1b, "epoch permutation must be deterministic");
  require(p1a != p2, "distinct epochs must produce distinct permutations");
  {
    auto sorted = p1a;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < sorted.size(); ++i)
      require(sorted[i] == i, "epoch permutation must be a bijection");
  }
  // Regression for SplitMix64 shifted-stream collision (previously hit exact
  // shifted-stream collisions for seed=0 e=1 vs 2, seed=1 e=1 vs 3, and
  // default seed=1234 e=1 vs 13).
  for (std::uint64_t seed : {0ULL, 1ULL, 1234ULL}) {
    constexpr std::size_t N = 64;
    std::vector<std::vector<std::size_t>> perms;
    for (int ep = 1; ep <= 20; ++ep)
      perms.push_back(deterministic_epoch_permutation(N, seed, ep));
    for (std::size_t a = 0; a < perms.size(); ++a) {
      for (std::size_t b = a + 1; b < perms.size(); ++b) {
        require(perms[a] != perms[b], "epochs must not collide");
        // Under the broken shifted-stream bug, tail swaps collided with shifted
        // indices so >= N/3 elements landed in identical or 1-shifted positions.
        std::size_t same = 0, shift1 = 0;
        for (std::size_t i = 0; i < N; ++i) {
          if (perms[a][i] == perms[b][i])
            ++same;
          if (i + 1 < N && perms[a][i] == perms[b][i + 1])
            ++shift1;
        }
        require(same < 12 && shift1 < 12,
                "epochs must not exhibit shifted SplitMix64 stream collision");
      }
    }
  }

  const auto shuf_path =
      std::filesystem::temp_directory_path() / "rwkv_tune_shuffle_test.jsonl";
  {
    std::ofstream f(shuf_path, std::ios::binary | std::ios::trunc);
    // Mix LF and CRLF + blank lines to test cross-platform offset indexing.
    f << R"({"text":"alpha one"})" << "\n";
    f << "\r\n";
    f << R"({"text":"bravo two"})" << "\r\n";
    f << R"({"text":"charlie three"})" << "\n";
    f << R"({"text":"delta four"})" << "\r\n";
    f << R"({"text":"echo five"})" << "\n";
    f << R"({"text":"foxtrot six"})" << "\n";
  }
  try {
    BatchReader full_reader(shuf_path.string(), tokenizer, 2, 32, 0, true, 999,
                            1);
    std::vector<std::vector<int>> full_order;
    std::uint64_t mid_cursor = 0;
    int batch_idx = 0;
    while (true) {
      auto b = full_reader.next();
      if (b.batch.empty())
        break;
      for (const auto &s : b.batch)
        full_order.push_back(s.tokens);
      if (batch_idx == 1)
        mid_cursor = b.end_row;
      ++batch_idx;
      if (b.exhausted)
        break;
    }
    require(full_order.size() == 6 && mid_cursor == 4,
            "shuffled pass must visit all 6 rows once");

    // Resume mid-epoch from mid_cursor and confirm exact remaining rows
    BatchReader resumed_shuf(shuf_path.string(), tokenizer, 2, 32, mid_cursor,
                             true, 999, 1);
    std::vector<std::vector<int>> tail_order;
    while (true) {
      auto b = resumed_shuf.next();
      if (b.batch.empty())
        break;
      for (const auto &s : b.batch)
        tail_order.push_back(s.tokens);
      if (b.exhausted)
        break;
    }
    require(tail_order.size() == 2 && tail_order[0] == full_order[4] &&
                tail_order[1] == full_order[5],
            "shuffled resume must yield exact remaining rows with zero dupes");

    // Boundary: resume_row == dataset_rows returns exhausted empty batch cleanly.
    BatchReader end_shuf(shuf_path.string(), tokenizer, 2, 32, 6, true, 999, 1);
    const auto end_b = end_shuf.next();
    require(end_b.exhausted && end_b.batch.empty() && end_b.end_row == 6,
            "shuffled resume at exact EOF must be exhausted");

    // Out-of-bounds resume_row must throw.
    bool oob_threw = false;
    try {
      BatchReader bad_shuf(shuf_path.string(), tokenizer, 2, 32, 7, true, 999,
                           1);
      (void)bad_shuf;
    } catch (const std::runtime_error &) {
      oob_threw = true;
    }
    require(oob_threw, "shuffled resume past EOF must throw");
  } catch (...) {
    std::filesystem::remove(shuf_path);
    throw;
  }
  std::filesystem::remove(shuf_path);
}

void group_samples() {
  std::vector<Sample> batch(4);
  const int positions[] = {2, 5, 3, 4};
  for (std::size_t i = 0; i < batch.size(); ++i)
    batch[i].tokens.resize(positions[i] + 1);
  require(state_groups(batch, 3) == MicroGroups{{0, 1, 2}, {3}}, "state order");
  require(adapter_groups(batch, 2, 6, true) == MicroGroups{{0}, {1}, {2}, {3}},
          "consistent mode respects stride-1 capacity");
  require(adapter_groups(batch, 2, 7, false) == MicroGroups{{1, 0}, {3, 2}},
          "LPT load balancing");
  require(adapter_groups({}, 2, 7, false).empty(), "empty rank");

  // Eval snapshot fingerprint must match identical copies and distinguish
  // bucket names, sample order, tokens, labels, and weights.
  Sample sa{{1, 2, 3}, {1, 2, 3}, {0.0f, 1.0f, 1.0f}, {}, false};
  Sample sb{{1, 4, 3}, {1, 4, 3}, {0.0f, 1.0f, 1.0f}, {}, false};
  const std::vector<EvalBucket> ref{{"math", {sa, sb}}, {"code", {sb}}};
  const auto fp_ref = eval_buckets_fingerprint(ref);
  require(fp_ref == eval_buckets_fingerprint(ref), "eval fp deterministic");
  {
    auto d = ref;
    d[0].name = "logic";
    require(eval_buckets_fingerprint(d) != fp_ref, "eval fp bucket name");
  }
  {
    auto d = ref;
    std::swap(d[0].samples[0], d[0].samples[1]);
    require(eval_buckets_fingerprint(d) != fp_ref, "eval fp sample order");
  }
  {
    auto d = ref;
    d[0].samples[0].tokens[1] = 9;
    require(eval_buckets_fingerprint(d) != fp_ref, "eval fp token");
  }
  {
    auto d = ref;
    d[0].samples[0].labels[2] = 0;
    require(eval_buckets_fingerprint(d) != fp_ref, "eval fp label");
  }
  {
    auto d = ref;
    d[0].samples[0].weights[1] = 0.5f;
    require(eval_buckets_fingerprint(d) != fp_ref, "eval fp weight");
  }
  {
    auto d = ref;
    d[0].samples[0].weights[0] = -0.0f;
    require(eval_buckets_fingerprint(d) == fp_ref, "eval fp normalizes -0.0f");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected vocab and JSONL fixture");
    read_batches(argv[1], argv[2]);
    group_samples();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
