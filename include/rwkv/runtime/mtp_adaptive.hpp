#pragma once

#include "rwkv/runtime/mtp_options.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rwkv7_server::mtp {

inline bool env_flag(const char* name) {
  const char* value = std::getenv(name);
  return value && *value == '1';
}

inline int batch_draft_depth(int batch, int draft, float min_confidence) {
  return (batch > 1 && min_confidence > 0) ? std::min(draft, MtpOptions::BatchDefaultDepth) : draft;
}

inline int effective_depth(int batch, int depth, int draft, float min_confidence) {
  return batch > 1 ? batch_draft_depth(batch, draft, min_confidence) : depth;
}

// Remembers where every run of `match` tokens last ended in one sequence.
class CopySource {
  const int match;
  std::vector<int64_t> text;
  std::unordered_map<std::uint64_t, int> last;
  int found = -1;

 public:
  explicit CopySource(int match_) : match(match_) {}

  void append(int64_t token) {
    text.push_back(token);
    found = -1;
    const int end = int(text.size()) - 1;
    if (end + 1 < match) return;
    std::uint64_t key = 1469598103934665603ULL;
    for (int i = end - match + 1; i <= end; ++i) {
      if (text[i] < 0) return;  // unknown tokens never match
      key = (key ^ std::uint64_t(text[i])) * 1099511628211ULL;
      key ^= key >> 29;
    }
    auto [it, fresh] = last.try_emplace(key, end);
    if (!fresh) {
      if (std::equal(text.end() - match, text.end(), text.begin() + (it->second - match + 1)))
        found = it->second;
      it->second = end;
    }
  }

  void reserve(std::size_t n) {
    text.reserve(n);
    last.reserve(n);
  }

  // What followed the latest earlier occurrence of the last `match` tokens.
  bool propose(int limit, std::vector<int64_t>& out) const {
    if (found < 0) return false;
    std::vector<int64_t> copy;
    for (int i = found + 1; i < int(text.size()) && int(copy.size()) < limit && text[i] >= 0; ++i)
      copy.push_back(text[i]);
    if (copy.empty()) return false;
    out = std::move(copy);
    return true;
  }
};

struct TraceStats {
  static constexpr int MaxVerifyRows = MtpOptions::MaxDepth + 1;
  int sweeps = 0;
  std::array<int, MtpOptions::MaxDepth> hits{};
  int copy_sweeps = 0;
  int copied = 0;
  int copy_hits = 0;
  int drafted = 0;
  std::array<int, MaxVerifyRows + 1> verify_count{};
  std::array<int, MaxVerifyRows + 1> draft_count{};
  std::array<double, MaxVerifyRows + 1> verify_ms{};
  std::array<double, MaxVerifyRows + 1> draft_ms{};

  static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  void reset() {
    sweeps = copy_sweeps = copied = copy_hits = drafted = 0;
    hits = {};
    verify_count = draft_count = {};
    verify_ms = draft_ms = {};
  }

  void report(int batch, int depth, bool has_source, float min_confidence, bool trace) const {
    if (!sweeps) return;
    const int accepted = std::accumulate(hits.begin(), hits.end(), 0);
    std::fprintf(stderr, "[mtp] sweeps=%d accepted=%d tokens=%d hits_by_depth=", sweeps, accepted,
                 sweeps * batch + accepted);
    for (int i = 0; i < depth; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", hits[i]);
    std::fprintf(stderr, " batch=%d\n", batch);
    if (has_source || min_confidence > 0)
      std::fprintf(stderr, "[mtp-adaptive] drafted=%d copy_sweeps=%d copied=%d copy_hits=%d\n",
                   drafted, copy_sweeps, copied, copy_hits);
    if (trace) {
      std::fprintf(stderr, "[mtp-trace]");
      for (int i = 0; i <= MaxVerifyRows; ++i)
        if (draft_count[i]) std::fprintf(stderr, " d%d:%d:%.2f", i, draft_count[i], draft_ms[i]);
      for (int i = 0; i <= MaxVerifyRows; ++i)
        if (verify_count[i]) std::fprintf(stderr, " v%d:%d:%.2f", i, verify_count[i], verify_ms[i]);
      std::fprintf(stderr, "\n");
    }
  }
};

// Hands a single-row decoder back to the model weights when the request ends so
// buffer addresses remain stable across requests and captured graphs stay valid.
template <typename Decoder, typename Weights>
class Lease final : public SpeculativeDecoder {
  std::shared_ptr<Decoder> decoder;
  const Weights& weights;

 public:
  Lease(std::shared_ptr<Decoder> d, const Weights& w) : decoder(std::move(d)), weights(w) {}
  ~Lease() override {
    decoder->finish();
    std::lock_guard<std::mutex> lock(weights.idle_mu);
    weights.idle = std::move(decoder);
  }
  void history(const std::vector<int64_t>& prompt, bool contiguous) override {
    decoder->history(prompt, contiguous);
  }
  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    return decoder->accept(b, token, slot, pool, logits);
  }
  void sync_accepted() override { decoder->sync_accepted(); }
  void verify_batch(const std::vector<int64_t>& tokens, const std::vector<int>& slots,
                    GenerationState& pool, DeviceLogits& logits) override {
    decoder->verify_batch(tokens, slots, pool, logits);
  }
  bool advance(int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    return decoder->advance(token, slot, pool, logits);
  }
};

template <typename Decoder, typename Weights, typename Backend, typename MainWeights>
std::unique_ptr<SpeculativeDecoder> acquire_single_row_decoder(const Backend& backend,
                                                               const MainWeights& main,
                                                               const Weights& weights,
                                                               const std::string& sparse) {
  std::shared_ptr<Decoder> decoder;
  {
    std::lock_guard<std::mutex> lock(weights.idle_mu);
    decoder = std::static_pointer_cast<Decoder>(std::exchange(weights.idle, nullptr));
  }
  if (decoder)
    decoder->begin(weights.copy_match);
  else
    decoder = std::make_shared<Decoder>(backend, main, weights, sparse, 1);
  return std::make_unique<Lease<Decoder, Weights>>(std::move(decoder), weights);
}

}  // namespace rwkv7_server::mtp
