#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace rwkv7_state_tuning {

// One tokenization unit of a sample. Tokens produced from a segment with
// train == false are context only: they are fed forward but never used as
// loss targets.
struct TextSegment {
  std::string text;
  bool train = true;
  // Optional training label after this segment; never inserted into inputs.
  int end_target = -1;
  // Optional signed per-segment loss weight / advantage (default 1.0 for
  // standard SFT; negative values select soft-damped Unlikelihood; 0 masks).
  float weight = 1.0f;
  // Optional teacher log-probability (<= 0) for online byte-span Reverse-KL.
  bool has_teacher_logp = false;
  float teacher_logp = 0.0f;
  // Optional RWKV-AnchorOPD per-segment privileged PMI (either direct
  // teacher_pmi or derived from teacher_priv_logp - teacher_blind_logp) and
  // semantic token class (0 = neutral/bridge/wrapper, >0 = semantic class ID).
  bool has_teacher_pmi = false;
  float teacher_pmi = 0.0f;
  int token_class = 1;
};

struct JsonlRowOffset {
  std::uint64_t offset = 0;
  std::size_t line_number = 0;
};

// Parses one JSONL row into segments. When `out_bucket` is non-null, an
// optional string `"bucket"` field is accepted and written to `*out_bucket`
// (cleared when absent). When `allow_extra_fields` is true (used for sealed
// multi-bucket `.mix.json` shards carrying provenance metadata such as `id`,
// `source`, `exact_tokens`), valid non-payload JSON metadata fields are skipped.
std::vector<TextSegment> parse_jsonl_row(const std::string &line,
                                         const std::string &path = {},
                                         std::size_t line_number = 0,
                                         std::string *out_bucket = nullptr,
                                         bool allow_extra_fields = false);

// Scans byte offsets of all non-empty lines in a JSONL file (binary mode) for
// deterministic shuffled O(1) random-access reading and exact cursor resume.
std::vector<JsonlRowOffset> index_jsonl_rows(const std::string &path);

class JsonlTextReader {
public:
  explicit JsonlTextReader(const std::string &path);
  bool next(std::vector<TextSegment> &segments,
            std::string *out_bucket = nullptr,
            bool allow_extra_fields = false);
  // Plain {"text": ...} rows only; throws on rows with masked segments.
  bool next(std::string &text);
  std::size_t line_number() const { return line_number_; }

private:
  std::ifstream input_;
  std::string path_;
  std::size_t line_number_ = 0;
};

std::size_t count_jsonl_rows(const std::string &path);

} // namespace rwkv7_state_tuning
