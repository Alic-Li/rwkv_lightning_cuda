#include "profile.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rwkv_bf16_training::executor_detail {

namespace {
bool train_profile_summary_enabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("RWKV_PROFILE_SUMMARY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
  }();
  return enabled;
}
struct TrainProfileSummary {
  std::atomic<std::uint64_t> windowed_calls{0};
  std::atomic<std::uint64_t> stride1_calls{0};
  std::atomic<std::uint64_t> stride2_calls{0};
  std::atomic<std::uint64_t> total_chunks{0};
  std::atomic<std::uint64_t> total_rows{0};
  std::atomic<std::uint64_t> rkl_complete_spans{0};
  std::atomic<std::uint64_t> rkl_fallback_spans{0};
  std::atomic<std::uint64_t> rkl_multi_positions{0};
  std::atomic<std::uint64_t> rkl_fallback_positions{0};

  ~TrainProfileSummary() {
    const auto wc = windowed_calls.load();
    const auto mp = rkl_multi_positions.load();
    if (wc == 0 && mp == 0)
      return;
    const auto fp = rkl_fallback_positions.load();
    std::fprintf(
        stderr,
        "\n[RWKV_PROFILE_SUMMARY] Training executor:\n"
        "  windowed_backward=%llu (x_stride=1: %llu, x_stride=2: %llu) "
        "chunks=%llu rows=%llu\n",
        static_cast<unsigned long long>(wc),
        static_cast<unsigned long long>(stride1_calls.load()),
        static_cast<unsigned long long>(stride2_calls.load()),
        static_cast<unsigned long long>(total_chunks.load()),
        static_cast<unsigned long long>(total_rows.load()));
    if (mp > 0) {
      const double ratio = static_cast<double>(fp) / static_cast<double>(mp);
      std::fprintf(stderr,
                   "  rkl_complete_spans=%llu rkl_fallback_spans=%llu "
                   "rkl_multi_positions=%llu rkl_fallback_positions=%llu "
                   "rkl_fallback_token_ratio=%.4f\n",
                   static_cast<unsigned long long>(rkl_complete_spans.load()),
                   static_cast<unsigned long long>(rkl_fallback_spans.load()),
                   static_cast<unsigned long long>(mp),
                   static_cast<unsigned long long>(fp), ratio);
    }
  }
};
TrainProfileSummary &train_profile_summary() {
  static TrainProfileSummary summary;
  return summary;
}
} // namespace

void profile_window(int x_stride, int steps, std::size_t total_rows) {
  if (train_profile_summary_enabled()) {
    auto &ps = train_profile_summary();
    ps.windowed_calls.fetch_add(1, std::memory_order_relaxed);
    if (x_stride == 1)
      ps.stride1_calls.fetch_add(1, std::memory_order_relaxed);
    else
      ps.stride2_calls.fetch_add(1, std::memory_order_relaxed);
    ps.total_chunks.fetch_add(static_cast<std::uint64_t>(steps),
                              std::memory_order_relaxed);
    ps.total_rows.fetch_add(static_cast<std::uint64_t>(total_rows),
                            std::memory_order_relaxed);
  }
}

void profile_rkl_tile(const RklTileSummary &tile) {
  if (train_profile_summary_enabled() && tile.multi_token_positions > 0) {
    auto &ps = train_profile_summary();
    ps.rkl_complete_spans.fetch_add(
        static_cast<std::uint64_t>(tile.complete_spans),
        std::memory_order_relaxed);
    ps.rkl_fallback_spans.fetch_add(
        static_cast<std::uint64_t>(tile.fallback_spans),
        std::memory_order_relaxed);
    ps.rkl_multi_positions.fetch_add(
        static_cast<std::uint64_t>(tile.multi_token_positions),
        std::memory_order_relaxed);
    ps.rkl_fallback_positions.fetch_add(
        static_cast<std::uint64_t>(tile.fallback_positions),
        std::memory_order_relaxed);
  }
}

} // namespace rwkv_bf16_training::executor_detail
