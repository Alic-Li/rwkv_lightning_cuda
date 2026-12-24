#include "runtime.hpp"

namespace rwkv_online_rl::detail {
size_t Runtime::restore_block(const std::string &id,
                              const std::vector<int> &tokens, size_t start,
                              size_t end) {
  if (end <= start)
    return start;
  const auto hit = cache_->find(id, {tokens.begin(), tokens.begin() + end});
  const auto n = cache_->length(hit);
  if (n <= start)
    return start;
  auto *slot = cache_->data(hit);
  const auto &state = actor_exec_->state();
  const auto &shifts = actor_exec_->shifts();
  copy(state.p, slot, state.n * sizeof(float));
  copy(shifts.p, slot + state.n * sizeof(float), shifts.n * sizeof(bf16));
  restored_tokens_ += n - start;
  return n;
}

void Runtime::save_block(const std::string &id, const std::vector<int> &tokens,
                         size_t n) {
  // Reads, eviction and writes are ordered on the same worker stream.
  cache_->put(
      id, {tokens.begin(), tokens.begin() + n}, [&](unsigned char *slot, bool) {
        const auto &state = actor_exec_->state();
        const auto &shifts = actor_exec_->shifts();
        copy(slot, state.p, state.n * sizeof(float));
        copy(slot + state.n * sizeof(float), shifts.p, shifts.n * sizeof(bf16));
      });
}

void Runtime::write_snapshot(unsigned char *slot, bool gpu, const float *logits,
                             int row) {
  const auto &state = actor_exec_->state();
  const auto &shifts = actor_exec_->shifts();
  const size_t state_bytes = state.n * sizeof(float);
  const size_t shift_bytes = shifts.n * sizeof(bf16);
  if (row < 0) {
    sync();
    rwkv7_server::copy_cache_bytes(slot, gpu, state.p, true, state_bytes);
    rwkv7_server::copy_cache_bytes(slot + state_bytes, gpu, shifts.p, true,
                                   shift_bytes);
  } else {
    decoder_->copy_snapshot_row(row, slot, slot + state_bytes, gpu);
  }
  rwkv7_server::copy_cache_bytes(slot + state_bytes + shift_bytes, gpu, logits,
                                 false, learner_.vocab * sizeof(float));
  rwkv7_server::check_cache_copy(cudaStreamSynchronize(nullptr));
}

void Runtime::cache_put(Policy &p, const std::vector<int64_t> &prefix,
                        const float *logits, int row) {
  if (p.cache_enabled)
    cache_->put(p.version, prefix, [&](unsigned char *slot, bool gpu) {
      write_snapshot(slot, gpu, logits, row);
    });
}
} // namespace rwkv_online_rl::detail
