#include "rwkv/bf16_training/executor.hpp"
#include "executor_modules/executor_impl.hpp"
#include <utility>

namespace rwkv_bf16_training {

Executor::Executor(const FrozenModelView &m, int chunk, cudaStream_t s,
                   int lanes)
    : impl_(std::make_unique<Impl>(m, chunk, s, lanes)) {}
Executor::~Executor() = default;

std::vector<BlockTapeView> &Executor::tapes() { return impl_->tapes; }
DeviceBuffer<float> &Executor::state() { return impl_->carried; }
DeviceBuffer<bf16> &Executor::shifts() { return impl_->shifts; }
const float *Executor::state_gradient() const {
  return impl_->B == 1 ? impl_->state_gradient.p : impl_->reduced_gradient.p;
}
const float *Executor::lane_state_gradients() const {
  return impl_->state_gradient.p;
}
int Executor::lanes() const { return impl_->B; }

void Executor::reset(const float *initial) { impl_->reset(initial); }
void Executor::forward(const FrozenModelView &m, const int *tokens, int count,
                       LogitsMode mode) {
  impl_->forward(m, tokens, count, mode, /*record_tape=*/true);
}
void Executor::prefill(const FrozenModelView &m, const int *tokens, int count,
                       LogitsMode mode) {
  impl_->forward(m, tokens, count, mode, /*record_tape=*/false);
}
void Executor::prefill_features(const FrozenModelView &m, const int *tokens,
                                int count, const ForwardFeatures &features) {
  impl_->forward(m, tokens, count, LogitsMode::None, false, &features);
}
void Executor::prefill_packed(const FrozenModelView &m, const int *tokens,
                              const std::vector<int> &offsets,
                              const ForwardFeatures *features) {
  if (!tokens || offsets.size() != size_t(impl_->B + 1) || offsets.front() != 0)
    throw std::invalid_argument("invalid packed prefill inputs");
  for (int i = 0; i < impl_->B; ++i)
    if (offsets[i + 1] < offsets[i] ||
        offsets[i + 1] - offsets[i] > impl_->chunk)
      throw std::invalid_argument("invalid packed prefill lane length");
  impl_->forward(m, tokens, offsets.back(), LogitsMode::None, false, features,
                 impl_->B == 1 ? nullptr : offsets.data());
}
std::vector<float> Executor::last_logits() const {
  return impl_->last_logits();
}
std::vector<float> Executor::score(const FrozenModelView &m,
                                   const std::vector<int> &tokens,
                                   const float *initial, float temperature,
                                   const std::vector<int> *label_ids) {
  return impl_->score(m, tokens, initial, temperature, label_ids);
}

void Executor::reserve_sequence(int tokens) { impl_->reserve_sequence(tokens); }

size_t Executor::stride1_row_capacity() const {
  return impl_->stride1_row_capacity();
}

void Executor::set_layer_backward_hook(std::function<void(int)> hook) {
  impl_->layer_bwd_hook = std::move(hook);
}

float Executor::backward(
    const FrozenModelView &m, const std::vector<int> &tokens,
    const std::vector<float> &weights, const float *initial, size_t normalizer,
    float temperature, const std::vector<int> *label_ids,
    const std::vector<TokenRklMeta> *rkl_meta, const BackwardOptions &options,
    const std::vector<TokenRlMeta> *rl_meta, RlBackwardStats *rl_stats) {
  impl_->single_lane();
  const auto chunks =
      impl_->planner().single(tokens, weights, normalizer, temperature,
                              label_ids, rkl_meta, options, rl_meta);
  return impl_->execute_windowed_backward(m, chunks, initial, temperature,
                                          options, rl_stats);
}

float Executor::backward_packed(
    const FrozenModelView &m, const std::vector<std::vector<int>> &tokens,
    const std::vector<std::vector<float>> &weights, const float *initial,
    size_t normalizer, float temperature,
    const std::vector<std::vector<int>> *label_ids,
    const std::vector<std::vector<TokenRklMeta>> *rkl_meta,
    const BackwardOptions &options,
    const std::vector<std::vector<TokenRlMeta>> *rl_meta,
    RlBackwardStats *rl_stats) {
  const auto chunks =
      impl_->planner().packed(tokens, weights, normalizer, temperature,
                              label_ids, rkl_meta, options, rl_meta);
  return impl_->execute_windowed_backward(m, chunks, initial, temperature,
                                          options, rl_stats);
}

} // namespace rwkv_bf16_training
