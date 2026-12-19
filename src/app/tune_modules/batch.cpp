#include "batch.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rwkv_tune {

BatchReader::BatchReader(const std::string &path,
                         const rwkv7_server::TrieTokenizer &tokenizer,
                         int batch_size, int ctx, std::uint64_t resume_row)
    : dataset(path), tokenizer(tokenizer), batch_size(batch_size), ctx(ctx) {
  std::vector<rwkv7_state_tuning::TextSegment> skipped_row;
  while (reader_row < resume_row) {
    if (!dataset.next(skipped_row))
      throw std::runtime_error("resume data progress exceeds dataset");
    ++reader_row;
  }
}

PrefetchedBatch BatchReader::next() {
  PrefetchedBatch out;
  while (out.batch.size() < static_cast<std::size_t>(batch_size)) {
    std::vector<rwkv7_state_tuning::TextSegment> segments;
    if (!dataset.next(segments)) {
      out.exhausted = true;
      break;
    }
    ++reader_row;
    // Segments are tokenized independently so the mask and byte-span
    // Reverse-KL boundaries align exactly.
    Sample sample;
    std::vector<std::pair<std::size_t, float>> eos_positions;
    const rwkv_bf16_training::TokenRklMeta no_rkl{};
    for (const auto &segment : segments) {
      const auto encoded = tokenizer.encode(segment.text);
      sample.tokens.insert(sample.tokens.end(), encoded.begin(), encoded.end());
      const float seg_w = segment.train ? segment.weight : 0.0f;
      sample.weights.insert(sample.weights.end(), encoded.size(), seg_w);
      if (segment.train && seg_w != 0.0f && segment.has_teacher_logp &&
          !encoded.empty()) {
        sample.has_rkl = true;
        const int span_len = static_cast<int>(encoded.size());
        for (int k = 0; k < span_len; ++k)
          sample.rkl.push_back({segment.teacher_logp, span_len, k});
      } else {
        sample.rkl.insert(sample.rkl.end(), encoded.size(), no_rkl);
      }
      if (segment.end_target == 0)
        eos_positions.push_back({sample.tokens.size(), segment.weight});
    }
    sample.labels = sample.tokens;
    for (const auto &[position, weight] : eos_positions) {
      if (position >= sample.tokens.size() || sample.weights[position] != 0.0f)
        throw std::runtime_error(
            "EOS label collides with trained input or missing boundary");
      sample.labels[position] = 0;
      sample.weights[position] = weight;
      sample.rkl[position] = no_rkl;
    }
    if (sample.tokens.size() > static_cast<std::size_t>(ctx) + 1)
      throw std::runtime_error("Training row exceeds ctx; use a longer context "
                               "bucket (truncation forbidden)");
    std::size_t count = sample.tokens.size();
    // Positions after the last trained target carry no gradient.
    while (count >= 2 && sample.weights[count - 1] == 0.0f)
      --count;
    if (count < 2) {
      ++out.skipped_rows;
      continue;
    }
    sample.tokens.resize(count);
    sample.labels.resize(count);
    sample.weights.resize(count);
    if (sample.has_rkl)
      sample.rkl.resize(count);
    else
      sample.rkl.clear();
    out.batch_tokens += static_cast<std::size_t>(
        std::count_if(sample.weights.begin() + 1, sample.weights.end(),
                      [](float w) { return w != 0.0f; }));
    out.batch_positions += count - 1;
    out.batch.push_back(std::move(sample));
  }
  out.end_row = reader_row;
  return out;
}

} // namespace rwkv_tune
