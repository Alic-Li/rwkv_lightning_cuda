#include "batch.hpp"
#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rwkv_tune {

bool encode_segments_sample(
    const std::vector<rwkv7_state_tuning::TextSegment> &segments,
    const rwkv7_server::TrieTokenizer &tokenizer, int ctx, Sample &sample,
    std::size_t &out_trained_tokens,
    const rwkv_bf16_training::AnchorOpdConfig *opd_cfg,
    rwkv_bf16_training::AnchorOpdStats *opd_stats) {
  // Segments are tokenized independently so the mask and byte-span
  // Reverse-KL / Anchor-OPD boundaries align exactly.
  sample = Sample{};
  std::vector<std::pair<std::size_t, float>> eos_positions;
  std::vector<float> teacher_pmi;
  std::vector<int> token_classes;
  bool any_pmi = false;
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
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
    if (segment.train && seg_w != 0.0f && segment.has_teacher_pmi &&
        !encoded.empty()) {
      any_pmi = true;
      const float per_tok_pmi =
          segment.teacher_pmi / static_cast<float>(encoded.size());
      teacher_pmi.insert(teacher_pmi.end(), encoded.size(), per_tok_pmi);
      token_classes.insert(token_classes.end(), encoded.size(),
                           segment.token_class);
    } else {
      teacher_pmi.insert(teacher_pmi.end(), encoded.size(), nan_val);
      token_classes.insert(token_classes.end(), encoded.size(), 0);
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
    teacher_pmi[position] = nan_val;
    token_classes[position] = 0;
  }
  if (sample.tokens.size() > static_cast<std::size_t>(ctx) + 1)
    throw std::runtime_error("Training row exceeds ctx; use a longer context "
                             "bucket (truncation forbidden)");
  std::size_t count = sample.tokens.size();
  // Positions after the last trained target carry no gradient.
  while (count >= 2 && sample.weights[count - 1] == 0.0f)
    --count;
  if (count < 2) {
    out_trained_tokens = 0;
    return false;
  }
  sample.tokens.resize(count);
  sample.labels.resize(count);
  sample.weights.resize(count);
  teacher_pmi.resize(count);
  token_classes.resize(count);
  // Position 0 is never a causal prediction target; ensure it stays neutral.
  teacher_pmi[0] = nan_val;
  token_classes[0] = 0;
  if (any_pmi && opd_cfg && opd_cfg->lambda > 0.0f) {
    std::vector<float> saved_w0_guard = {sample.weights[0]};
    sample.weights[0] = 0.0f;
    rwkv_bf16_training::apply_anchor_opd_episode(
        {{&sample.weights, &teacher_pmi, &token_classes}}, *opd_cfg, opd_stats);
    sample.weights[0] = saved_w0_guard[0];
  }
  if (sample.has_rkl)
    sample.rkl.resize(count);
  else
    sample.rkl.clear();
  out_trained_tokens = static_cast<std::size_t>(
      std::count_if(sample.weights.begin() + 1, sample.weights.end(),
                    [](float w) { return w != 0.0f; }));
  return true;
}

BatchReader::BatchReader(const std::string &path,
                         const rwkv7_server::TrieTokenizer &tokenizer,
                         int batch_size, int ctx, std::uint64_t resume_row,
                         const rwkv_bf16_training::AnchorOpdConfig &opd)
    : dataset(path), tokenizer(tokenizer), batch_size(batch_size), ctx(ctx),
      opd(opd) {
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
    Sample sample;
    std::size_t trained_tokens = 0;
    if (!encode_segments_sample(segments, tokenizer, ctx, sample,
                                trained_tokens, &opd)) {
      ++out.skipped_rows;
      continue;
    }
    out.batch_tokens += trained_tokens;
    out.batch_positions += sample.tokens.size() - 1;
    out.batch.push_back(std::move(sample));
  }
  out.end_row = reader_row;
  return out;
}

std::vector<EvalBucket>
load_eval_buckets(const std::string &path,
                  const rwkv7_server::TrieTokenizer &tokenizer, int ctx) {
  namespace fs = std::filesystem;
  const fs::path p(path);
  if (!fs::exists(p))
    throw std::runtime_error("eval-data path does not exist: " + path);
  std::vector<std::pair<std::string, fs::path>> files;
  if (fs::is_directory(p)) {
    for (const auto &ent : fs::directory_iterator(p)) {
      if (ent.is_regular_file() && ent.path().extension() == ".jsonl")
        files.push_back({ent.path().stem().string(), ent.path()});
    }
    std::sort(files.begin(), files.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    if (files.empty())
      throw std::runtime_error("no *.jsonl eval files in directory: " + path);
  } else {
    files.push_back({"eval", p});
  }
  std::vector<EvalBucket> buckets;
  for (const auto &[name, fp] : files) {
    rwkv7_state_tuning::JsonlTextReader reader(fp.string());
    EvalBucket bucket;
    bucket.name = name;
    std::vector<rwkv7_state_tuning::TextSegment> segments;
    while (reader.next(segments)) {
      Sample s;
      std::size_t trained = 0;
      if (encode_segments_sample(segments, tokenizer, ctx, s, trained) &&
          trained > 0)
        bucket.samples.push_back(std::move(s));
    }
    if (!bucket.samples.empty())
      buckets.push_back(std::move(bucket));
  }
  if (buckets.empty())
    throw std::runtime_error("eval-data yielded 0 valid samples: " + path);
  return buckets;
}

} // namespace rwkv_tune
