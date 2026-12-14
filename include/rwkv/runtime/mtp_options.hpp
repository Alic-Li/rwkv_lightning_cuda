#pragma once

#include <stdexcept>
#include <string>

namespace rwkv7_server {

// Model-scoped configuration. Only a nonempty sidecar path enables speculation.
struct MtpOptions {
  static constexpr int MaxBatch = 128;
  static constexpr int MaxDepth = 8;
  static constexpr int DefaultDepth = 3;

  std::string path;
  int depth = DefaultDepth;
  int max_batch_size = 32;
  bool stats = false;

  void validate(bool wkv32) const {
    if (depth < 1 || depth > MaxDepth)
      throw std::invalid_argument("--mtp-k must be between 1 and 8");
    if (max_batch_size < 1 || max_batch_size > MaxBatch)
      throw std::invalid_argument("--mtp-max-batch-size must be between 1 and 128");
    if (!path.empty() && wkv32)
      throw std::invalid_argument("--mtp-path requires FP16 WKV and cannot be used with --wkv32");
  }
};

}  // namespace rwkv7_server
