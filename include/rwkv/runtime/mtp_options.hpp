#pragma once

#include <stdexcept>
#include <string>

namespace rwkv7_server {

// Model-scoped configuration. Only a nonempty sidecar path enables speculation.
struct MtpOptions {
  static constexpr int MaxBatch = 128;
  static constexpr int MaxDepth = 8;
  static constexpr int BatchDefaultDepth = 3;
  static constexpr int DefaultDepth = 6;
  static constexpr float DefaultMinConfidence = 0.4f;
  static constexpr int DefaultCopyMatch = 4;

  std::string path;
  int depth = DefaultDepth;
  int max_batch_size = 32;
  bool stats = false;
  // Single-row decoding only. Stop drafting once the product of the drafter's
  // own probabilities falls below this value. 0 always drafts `depth` tokens.
  float min_confidence = DefaultMinConfidence;
  // Single-row decoding only. When the last copy_match tokens already occurred
  // in the prompt or reply, propose what followed them. 0 disables copying.
  int copy_match = DefaultCopyMatch;

  // Rows reserved per sweep: copied proposals may be longer than drafted ones.
  int max_proposals() const { return copy_match ? MaxDepth : depth; }

  void validate(bool wkv32) const {
    if (depth < 1 || depth > MaxDepth)
      throw std::invalid_argument("--mtp-k must be between 1 and 8");
    if (max_batch_size < 1 || max_batch_size > MaxBatch)
      throw std::invalid_argument("--mtp-max-batch-size must be between 1 and 128");
    if (!(min_confidence >= 0 && min_confidence < 1))
      throw std::invalid_argument("--mtp-min-confidence must be in [0, 1)");
    if (copy_match < 0 || copy_match == 1 || copy_match > 64)
      throw std::invalid_argument("--mtp-copy-match must be 0 or between 2 and 64");
    if (!path.empty() && wkv32)
      throw std::invalid_argument("--mtp-path requires FP16 WKV and cannot be used with --wkv32");
  }
};

}  // namespace rwkv7_server
