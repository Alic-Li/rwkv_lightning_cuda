#include "app/tune_modules/batch.hpp"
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
              s.rkl[2].span_len == 1 && s.rkl[3].span_len == 0,
          "RKL alignment");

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
