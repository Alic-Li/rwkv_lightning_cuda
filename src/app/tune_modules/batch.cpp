#include "batch.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rwkv_tune {

namespace {
std::uint64_t splitmix64_next(std::uint64_t &state) {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Unbiased uniform integer in [0, bound) using rejection sampling.
std::uint64_t uniform_u64(std::uint64_t &state, std::uint64_t bound) {
  if (bound <= 1)
    return 0;
  const std::uint64_t threshold = (0ULL - bound) % bound;
  while (true) {
    const std::uint64_t r = splitmix64_next(state);
    if (r >= threshold)
      return r % bound;
  }
}

std::string expand_env_vars(const std::string &in) {
  std::string out;
  out.reserve(in.size());
  for (std::size_t i = 0; i < in.size();) {
    if (in[i] == '$' && i + 1 < in.size() && in[i + 1] == '{') {
      const auto end = in.find('}', i + 2);
      if (end != std::string::npos) {
        const std::string name = in.substr(i + 2, end - (i + 2));
        if (const char *val = std::getenv(name.c_str()); val && *val)
          out += val;
        i = end + 1;
        continue;
      }
    }
    out.push_back(in[i++]);
  }
  return out;
}

bool has_json_ext(const std::string &path) {
  const auto ext = std::filesystem::path(path).extension().string();
  return ext == ".json";
}

Json::Value parse_mix_json(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("failed to open mix manifest: " + path);
  Json::Value root;
  Json::CharReaderBuilder rb;
  std::string errs;
  if (!Json::parseFromStream(rb, f, &root, &errs))
    throw std::runtime_error("invalid mix manifest JSON (" + path +
                             "): " + errs);
  if (!root.isObject() || !root.isMember("buckets") ||
      !root["buckets"].isArray() || root["buckets"].empty())
    throw std::runtime_error("mix manifest requires non-empty \"buckets\": " +
                             path);
  return root;
}

std::vector<std::string> expand_bucket_paths(const Json::Value &paths_val,
                                             const std::filesystem::path &base,
                                             const std::string &bucket_name) {
  namespace fs = std::filesystem;
  if (!paths_val.isArray() || paths_val.empty())
    throw std::runtime_error("mix bucket has empty paths: " + bucket_name);
  std::vector<std::string> files;
  for (const auto &entry : paths_val) {
    const std::string raw = expand_env_vars(entry.asString());
    fs::path p(raw);
    if (p.is_relative())
      p = base / p;
    if (!fs::exists(p))
      throw std::runtime_error("mix bucket '" + bucket_name +
                               "' path does not exist: " + p.string());
    if (fs::is_regular_file(p)) {
      files.push_back(p.string());
      continue;
    }
    if (fs::is_directory(p)) {
      std::vector<std::string> shard_files;
      std::vector<std::string> other_jsonl;
      for (const auto &ent : fs::directory_iterator(p)) {
        if (!ent.is_regular_file())
          continue;
        const auto fname = ent.path().filename().string();
        if (ent.path().extension() != ".jsonl")
          continue;
        if (fname == "qc_audit_samples.jsonl" ||
            fname == "clone_provenance.jsonl")
          continue;
        if (fname.rfind("shard_", 0) == 0)
          shard_files.push_back(ent.path().string());
        else
          other_jsonl.push_back(ent.path().string());
      }
      auto &chosen = shard_files.empty() ? other_jsonl : shard_files;
      std::sort(chosen.begin(), chosen.end());
      files.insert(files.end(), chosen.begin(), chosen.end());
    }
  }
  if (files.empty())
    throw std::runtime_error("mix bucket resolved to 0 JSONL files: " +
                             bucket_name);
  return files;
}
} // namespace

bool is_mix_manifest_path(const std::string &path) {
  if (!has_json_ext(path))
    return false;
  std::ifstream f(path);
  if (!f)
    return false;
  Json::Value root;
  Json::CharReaderBuilder rb;
  std::string errs;
  if (!Json::parseFromStream(rb, f, &root, &errs))
    return false;
  return root.isObject() && root.isMember("buckets") &&
         root["buckets"].isArray();
}

std::size_t count_dataset_rows(const std::string &path) {
  if (!is_mix_manifest_path(path))
    return rwkv7_state_tuning::count_jsonl_rows(path);
  const Json::Value root = parse_mix_json(path);
  if (root.isMember("target_rows") && root["target_rows"].asUInt64() > 0)
    return static_cast<std::size_t>(root["target_rows"].asUInt64());
  return 1000000000ULL;
}

struct BatchReader::MixImpl {
  struct BucketCursor {
    std::string name;
    double norm_weight = 0.0;
    std::vector<std::string> files;
    std::uint64_t seed_salt = 0;
    bool shuffle = false;
    int local_epoch = 0;
    std::size_t shard_pos = 0;
    std::size_t row_in_shard = 0;
    double consumed_tokens = 0.0;
    std::uint64_t rows_emitted = 0;

    std::vector<std::size_t> shard_order;
    std::vector<rwkv7_state_tuning::JsonlRowOffset> row_offsets;
    std::vector<std::size_t> row_order;
    std::ifstream shuffle_stream;
    std::unique_ptr<rwkv7_state_tuning::JsonlTextReader> seq_reader;
    bool shard_open = false;

    void prepare_epoch(int ep) {
      local_epoch = ep;
      shard_order = shuffle
                        ? deterministic_epoch_permutation(
                              files.size(), seed_salt, local_epoch)
                        : std::vector<std::size_t>(files.size());
      if (!shuffle)
        std::iota(shard_order.begin(), shard_order.end(), 0);
      shard_open = false;
    }

    void open_current_shard() {
      const std::string &fp = files[shard_order[shard_pos]];
      if (shuffle) {
        row_offsets = rwkv7_state_tuning::index_jsonl_rows(fp);
        row_order = deterministic_epoch_permutation(
            row_offsets.size(),
            seed_salt ^ (static_cast<std::uint64_t>(shard_pos) * 0x517cc1b727220a95ULL),
            local_epoch);
        shuffle_stream.close();
        shuffle_stream.clear();
        shuffle_stream.open(fp, std::ios::binary);
        if (!shuffle_stream)
          throw std::runtime_error("failed to open mix shard: " + fp);
      } else {
        seq_reader = std::make_unique<rwkv7_state_tuning::JsonlTextReader>(fp);
        std::vector<rwkv7_state_tuning::TextSegment> tmp;
        for (std::size_t k = 0; k < row_in_shard; ++k) {
          if (!seq_reader->next(tmp, nullptr, /*allow_extra_fields=*/true))
            break;
        }
      }
      shard_open = true;
    }

    void advance_shard() {
      ++shard_pos;
      row_in_shard = 0;
      shard_open = false;
      if (shard_pos >= files.size()) {
        shard_pos = 0;
        prepare_epoch(local_epoch + 1);
      }
    }

    void next_row(std::vector<rwkv7_state_tuning::TextSegment> &out) {
      for (std::size_t tries = 0; tries < files.size() * 2 + 2; ++tries) {
        if (!shard_open)
          open_current_shard();
        if (shuffle) {
          if (row_in_shard >= row_order.size()) {
            advance_shard();
            continue;
          }
          const auto &loc = row_offsets[row_order[row_in_shard++]];
          shuffle_stream.clear();
          shuffle_stream.seekg(static_cast<std::streamoff>(loc.offset),
                               std::ios::beg);
          std::string line;
          if (!shuffle_stream || !std::getline(shuffle_stream, line))
            throw std::runtime_error("failed reading mix shard row in " +
                                     files[shard_order[shard_pos]]);
          if (!line.empty() && line.back() == '\r')
            line.pop_back();
          out = rwkv7_state_tuning::parse_jsonl_row(
              line, files[shard_order[shard_pos]], loc.line_number, nullptr,
              /*allow_extra_fields=*/true);
          return;
        } else {
          if (seq_reader->next(out, nullptr, /*allow_extra_fields=*/true)) {
            ++row_in_shard;
            return;
          }
          advance_shard();
        }
      }
      throw std::runtime_error("mix bucket yielded no readable rows: " + name);
    }
  };

  std::vector<BucketCursor> buckets;
  std::uint64_t target_rows = 0;
  bool weight_by_active = false;

  MixImpl(const std::string &manifest_path, bool shuffle, std::uint64_t seed,
          int outer_epoch, const Json::Value *resume_state) {
    const Json::Value root = parse_mix_json(manifest_path);
    const std::filesystem::path manifest_dir =
        std::filesystem::path(manifest_path).parent_path();
    std::filesystem::path base_dir = manifest_dir;
    if (root.isMember("base_dir")) {
      std::string expanded = expand_env_vars(root["base_dir"].asString());
      if (expanded.empty() && root.isMember("base_dir_default"))
        expanded = expand_env_vars(root["base_dir_default"].asString());
      if (!expanded.empty()) {
        std::filesystem::path bd(expanded);
        base_dir = bd.is_relative() ? (manifest_dir / bd) : bd;
      }
    }
    target_rows = root.get("target_rows", Json::UInt64(0)).asUInt64();
    weight_by_active =
        (root.get("weight_by", "raw_tokens").asString() == "active_tokens");

    const auto &arr = root["buckets"];
    double weight_sum = 0.0;
    buckets.reserve(arr.size());
    for (Json::ArrayIndex i = 0; i < arr.size(); ++i) {
      const auto &b = arr[i];
      BucketCursor cur;
      cur.name = b.get("name", "bucket_" + std::to_string(i)).asString();
      cur.norm_weight = b.get("weight", 0.0).asDouble();
      if (!(cur.norm_weight > 0.0) || !std::isfinite(cur.norm_weight))
        throw std::runtime_error("mix bucket weight must be > 0: " + cur.name);
      cur.files = expand_bucket_paths(b["paths"], base_dir, cur.name);
      cur.shuffle = shuffle;
      cur.seed_salt =
          seed ^
          (static_cast<std::uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL) ^
          (static_cast<std::uint64_t>(outer_epoch) * 0xbf58476d1ce4e5b9ULL);
      cur.prepare_epoch(0);
      weight_sum += cur.norm_weight;
      buckets.push_back(std::move(cur));
    }
    for (auto &cur : buckets)
      cur.norm_weight /= weight_sum;

    if (resume_state && resume_state->isObject() &&
        resume_state->isMember("buckets") &&
        (*resume_state)["buckets"].isArray() &&
        (*resume_state)["buckets"].size() == buckets.size()) {
      const auto &rb = (*resume_state)["buckets"];
      for (std::size_t i = 0; i < buckets.size(); ++i) {
        const auto &s = rb[static_cast<Json::ArrayIndex>(i)];
        if (s.get("name", "").asString() != buckets[i].name)
          throw std::runtime_error("mix resume bucket name mismatch: " +
                                   buckets[i].name);
        buckets[i].prepare_epoch(s.get("local_epoch", 0).asInt());
        buckets[i].shard_pos =
            static_cast<std::size_t>(s.get("shard_pos", Json::UInt64(0)).asUInt64());
        buckets[i].row_in_shard =
            static_cast<std::size_t>(s.get("row_in_shard", Json::UInt64(0)).asUInt64());
        buckets[i].consumed_tokens = s.get("consumed_tokens", 0.0).asDouble();
        buckets[i].rows_emitted =
            s.get("rows_emitted", Json::UInt64(0)).asUInt64();
        if (buckets[i].shard_pos >= buckets[i].files.size())
          throw std::runtime_error("mix resume shard_pos out of range: " +
                                   buckets[i].name);
      }
    }
  }

  std::size_t pick_bucket() const {
    std::size_t best = 0;
    double best_ratio = buckets[0].consumed_tokens / buckets[0].norm_weight;
    for (std::size_t i = 1; i < buckets.size(); ++i) {
      const double r = buckets[i].consumed_tokens / buckets[i].norm_weight;
      if (r < best_ratio) {
        best_ratio = r;
        best = i;
      }
    }
    return best;
  }

  Json::Value snapshot() const {
    Json::Value root(Json::objectValue);
    Json::Value arr(Json::arrayValue);
    for (const auto &b : buckets) {
      Json::Value o(Json::objectValue);
      o["name"] = b.name;
      o["local_epoch"] = b.local_epoch;
      o["shard_pos"] = Json::UInt64(b.shard_pos);
      o["row_in_shard"] = Json::UInt64(b.row_in_shard);
      o["consumed_tokens"] = b.consumed_tokens;
      o["rows_emitted"] = Json::UInt64(b.rows_emitted);
      arr.append(o);
    }
    root["buckets"] = arr;
    return root;
  }
};

std::vector<std::size_t>
deterministic_epoch_permutation(std::size_t count, std::uint64_t seed,
                                int epoch) {
  std::vector<std::size_t> order(count);
  std::iota(order.begin(), order.end(), std::size_t{0});
  if (count <= 1)
    return order;
  // Mix both seed and epoch through the full SplitMix64 bijection so distinct
  // epochs jump to independent non-overlapping points on the 2^64 stream.
  std::uint64_t s = seed;
  s = splitmix64_next(s);
  s ^= static_cast<std::uint64_t>(epoch) * 0x9e3779b97f4a7c15ULL;
  std::uint64_t state = splitmix64_next(s);
  for (std::size_t i = count - 1; i > 0; --i) {
    const std::size_t j =
        static_cast<std::size_t>(uniform_u64(state, static_cast<std::uint64_t>(i + 1)));
    std::swap(order[i], order[j]);
  }
  return order;
}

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
  static std::atomic<std::uint64_t> next_rkl_span_id{1};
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
      const std::uint64_t span_id =
          next_rkl_span_id.fetch_add(1, std::memory_order_relaxed);
      const int span_len = static_cast<int>(encoded.size());
      for (int k = 0; k < span_len; ++k)
        sample.rkl.push_back({segment.teacher_logp, span_len, k, span_id});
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
  sample.has_rkl = false;
  for (std::size_t i = 1; i < count; ++i) {
    if (sample.rkl[i].span_len > 0) {
      sample.has_rkl = true;
      break;
    }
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
                         bool shuffle, std::uint64_t seed, int epoch,
                         const rwkv_bf16_training::AnchorOpdConfig &opd,
                         const Json::Value *mix_resume_state)
    : path_(path), shuffle_(shuffle), tokenizer(tokenizer),
      batch_size(batch_size), ctx(ctx), opd(opd) {
  if (is_mix_manifest_path(path_)) {
    mix_ = std::make_unique<MixImpl>(path_, shuffle_, seed, epoch,
                                     mix_resume_state);
    if (mix_resume_state && mix_resume_state->isObject() &&
        mix_resume_state->isMember("buckets")) {
      reader_row = resume_row;
    } else if (resume_row > 0) {
      // Fallback deterministic fast-forward if no mix_state was supplied.
      while (reader_row < resume_row) {
        const std::size_t bi = mix_->pick_bucket();
        std::vector<rwkv7_state_tuning::TextSegment> segs;
        mix_->buckets[bi].next_row(segs);
        ++reader_row;
        Sample sample;
        std::size_t trained = 0;
        if (encode_segments_sample(segs, tokenizer, ctx, sample, trained,
                                   &this->opd)) {
          const double tok_credit = static_cast<double>(
              mix_->weight_by_active ? trained : (sample.tokens.size() - 1));
          mix_->buckets[bi].consumed_tokens += std::max(1.0, tok_credit);
          ++mix_->buckets[bi].rows_emitted;
        }
      }
    }
    return;
  }
  if (shuffle_) {
    row_offsets_ = rwkv7_state_tuning::index_jsonl_rows(path_);
    if (resume_row > row_offsets_.size())
      throw std::runtime_error("resume data progress exceeds dataset");
    row_order_ =
        deterministic_epoch_permutation(row_offsets_.size(), seed, epoch);
    shuffle_input_.open(path_, std::ios::binary);
    if (!shuffle_input_)
      throw std::runtime_error("failed to open dataset: " + path_);
    reader_row = resume_row;
    return;
  }
  dataset = std::make_unique<rwkv7_state_tuning::JsonlTextReader>(path_);
  std::vector<rwkv7_state_tuning::TextSegment> skipped_row;
  while (reader_row < resume_row) {
    if (!dataset->next(skipped_row))
      throw std::runtime_error("resume data progress exceeds dataset");
    ++reader_row;
  }
}

BatchReader::~BatchReader() = default;

Json::Value BatchReader::mix_state() const {
  return mix_ ? mix_->snapshot() : Json::Value(Json::nullValue);
}

bool BatchReader::read_next_row(
    std::vector<rwkv7_state_tuning::TextSegment> &segments) {
  if (!shuffle_)
    return dataset->next(segments);
  if (reader_row >= row_order_.size())
    return false;
  const auto &loc = row_offsets_[row_order_[static_cast<std::size_t>(reader_row)]];
  shuffle_input_.clear();
  shuffle_input_.seekg(static_cast<std::streamoff>(loc.offset), std::ios::beg);
  std::string line;
  if (!shuffle_input_ || !std::getline(shuffle_input_, line))
    throw std::runtime_error("failed to seek/read dataset row in " + path_);
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  segments = rwkv7_state_tuning::parse_jsonl_row(line, path_, loc.line_number);
  return true;
}

PrefetchedBatch BatchReader::next() {
  PrefetchedBatch out;
  if (mix_) {
    std::size_t consec_skips = 0;
    while (out.batch.size() < static_cast<std::size_t>(batch_size)) {
      if (mix_->target_rows > 0 && reader_row >= mix_->target_rows) {
        out.exhausted = true;
        break;
      }
      const std::size_t bi = mix_->pick_bucket();
      std::vector<rwkv7_state_tuning::TextSegment> segments;
      mix_->buckets[bi].next_row(segments);
      ++reader_row;
      Sample sample;
      std::size_t trained_tokens = 0;
      if (!encode_segments_sample(segments, tokenizer, ctx, sample,
                                  trained_tokens, &opd)) {
        ++out.skipped_rows;
        if (++consec_skips > 10000)
          throw std::runtime_error("mix bucket '" + mix_->buckets[bi].name +
                                   "' produced >10000 consecutive empty rows");
        continue;
      }
      consec_skips = 0;
      const std::size_t pos_count = sample.tokens.size() - 1;
      const double tok_credit =
          static_cast<double>(mix_->weight_by_active ? trained_tokens
                                                     : pos_count);
      mix_->buckets[bi].consumed_tokens += std::max(1.0, tok_credit);
      ++mix_->buckets[bi].rows_emitted;
      out.batch_tokens += trained_tokens;
      out.batch_positions += pos_count;
      out.batch.push_back(std::move(sample));
    }
    out.end_row = reader_row;
    out.mix_state = mix_->snapshot();
    return out;
  }
  while (out.batch.size() < static_cast<std::size_t>(batch_size)) {
    std::vector<rwkv7_state_tuning::TextSegment> segments;
    if (!read_next_row(segments)) {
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
  auto has_positive_target = [](const Sample &s) {
    return std::any_of(s.weights.begin() + 1, s.weights.end(),
                       [](float w) { return w > 0.0f; });
  };
  namespace fs = std::filesystem;
  const fs::path p(path);
  if (!fs::exists(p))
    throw std::runtime_error("eval-data path does not exist: " + path);
  std::vector<EvalBucket> buckets;
  if (fs::is_directory(p)) {
    std::vector<std::pair<std::string, fs::path>> files;
    for (const auto &ent : fs::directory_iterator(p)) {
      if (ent.is_regular_file() && ent.path().extension() == ".jsonl")
        files.push_back({ent.path().stem().string(), ent.path()});
    }
    std::sort(files.begin(), files.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    if (files.empty())
      throw std::runtime_error("no *.jsonl eval files in directory: " + path);
    for (const auto &[name, fp] : files) {
      rwkv7_state_tuning::JsonlTextReader reader(fp.string());
      EvalBucket bucket;
      bucket.name = name;
      std::vector<rwkv7_state_tuning::TextSegment> segments;
      while (reader.next(segments)) {
        Sample s;
        std::size_t trained = 0;
        if (encode_segments_sample(segments, tokenizer, ctx, s, trained) &&
            trained > 0 && has_positive_target(s))
          bucket.samples.push_back(std::move(s));
      }
      if (!bucket.samples.empty())
        buckets.push_back(std::move(bucket));
    }
  } else {
    // Single JSONL file: group by optional per-row `"bucket"` tag (defaulting
    // untagged rows to `"eval"`), emitted in deterministic alphabetical order.
    rwkv7_state_tuning::JsonlTextReader reader(p.string());
    std::map<std::string, std::vector<Sample>> grouped;
    std::vector<rwkv7_state_tuning::TextSegment> segments;
    std::string row_bucket;
    while (reader.next(segments, &row_bucket)) {
      Sample s;
      std::size_t trained = 0;
      if (encode_segments_sample(segments, tokenizer, ctx, s, trained) &&
          trained > 0 && has_positive_target(s)) {
        grouped[row_bucket.empty() ? std::string("eval") : row_bucket]
            .push_back(std::move(s));
      }
    }
    for (auto &[name, samples] : grouped) {
      if (!samples.empty())
        buckets.push_back({name, std::move(samples)});
    }
  }
  if (buckets.empty())
    throw std::runtime_error("eval-data yielded 0 valid samples: " + path);
  return buckets;
}

std::uint64_t eval_buckets_fingerprint(const std::vector<EvalBucket> &buckets) {
  std::uint64_t h = 14695981039346656037ULL;
  auto mix_byte = [&](unsigned char b) {
    h ^= static_cast<std::uint64_t>(b);
    h *= 1099511628211ULL;
  };
  auto mix_u64 = [&](std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
      mix_byte(static_cast<unsigned char>((v >> (i * 8)) & 0xffULL));
  };
  auto mix_i32 = [&](int v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 4; ++i)
      mix_byte(static_cast<unsigned char>((u >> (i * 8)) & 0xffU));
  };
  auto mix_f32 = [&](float v) {
    if (v == 0.0f)
      v = 0.0f; // normalize -0.0f to +0.0f
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 4; ++i)
      mix_byte(static_cast<unsigned char>((u >> (i * 8)) & 0xffU));
  };
  mix_u64(static_cast<std::uint64_t>(buckets.size()));
  for (const auto &bucket : buckets) {
    mix_u64(static_cast<std::uint64_t>(bucket.name.size()));
    for (char ch : bucket.name)
      mix_byte(static_cast<unsigned char>(ch));
    mix_u64(static_cast<std::uint64_t>(bucket.samples.size()));
    for (const auto &s : bucket.samples) {
      mix_u64(static_cast<std::uint64_t>(s.tokens.size()));
      for (int tok : s.tokens)
        mix_i32(tok);
      mix_u64(static_cast<std::uint64_t>(s.labels.size()));
      for (int lbl : s.labels)
        mix_i32(lbl);
      mix_u64(static_cast<std::uint64_t>(s.weights.size()));
      for (float w : s.weights)
        mix_f32(w);
    }
  }
  return h;
}

} // namespace rwkv_tune
