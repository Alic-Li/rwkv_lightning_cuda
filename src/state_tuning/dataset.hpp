#pragma once

#include <cstddef>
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

class JsonlTextReader {
public:
  explicit JsonlTextReader(const std::string &path);
  bool next(std::vector<TextSegment> &segments);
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
