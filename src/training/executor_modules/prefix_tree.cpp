#include "executor_impl.hpp"
#include "prefix_plan.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <cmath>

namespace rwkv_bf16_training {
namespace {
using executor_detail::PrefixNode;
using executor_detail::PrefixPlan;

// One slot per live fork, not per request. Never cache across model updates.
struct Fork {
  DeviceBuffer<float> state, grad;
  DeviceBuffer<bf16> shift;
  DeviceBuffer<float> shift_grad;
  void allocate(size_t states, size_t shifts, bool training) {
    state.resize(states, "prefix WKV");
    shift.resize(shifts, "prefix shifts");
    if (training) {
      grad.resize(states, "prefix WKV adjoint");
      shift_grad.resize(shifts, "prefix shift adjoint");
    }
  }
};

template <class T>
std::vector<T> suffix(const std::vector<T> &v, size_t offset) {
  return {v.begin() + offset, v.end()};
}
} // namespace

std::vector<std::vector<float>> Executor::score_tree(
    const FrozenModelView &m, const std::vector<std::vector<int>> &tokens,
    const std::vector<size_t> &first, const float *initial, float temperature,
    size_t &saved, const ScoreCheckpoints *cache, bool suffix_head) {
  auto &e = *impl_;
  e.single_lane();
  if (!std::isfinite(temperature) || temperature <= 0)
    throw std::invalid_argument("invalid score temperature");
  if (cache && (!cache->restore || !cache->save))
    throw std::invalid_argument("incomplete score checkpoint callbacks");
  // Match ordinary score() boundaries and cap each vocabulary projection.
  const int score_chunk = std::min(e.chunk, kOutputTileRows);
  std::vector<const std::vector<int> *> rows;
  for (const auto &row : tokens) {
    for (int t : row)
      if (t < 0 || t >= e.V)
        throw std::invalid_argument("invalid token");
    rows.push_back(&row);
  }
  PrefixPlan plan(rows, first, score_chunk);
  saved = plan.saved;
  std::vector<Fork> stack(plan.depth);
  for (auto &f : stack)
    f.allocate(e.states, e.shift_count, false);
  std::vector<std::vector<float>> result(tokens.size());
  DeviceBuffer<float> out;
  out.resize(score_chunk, "suffix log probabilities");
  auto visit = [&](auto &self, const PrefixNode &node, size_t start,
                   size_t depth) -> void {
    const auto &ids = tokens[node.row];
    const size_t from = first[node.row] - 1;
    const size_t aligned = from - from % size_t(score_chunk);
    const size_t limit = std::min(aligned, node.end);
    if (cache && start < limit) {
      const size_t resume = cache->restore(ids, start, limit);
      if (resume < start || resume > limit || resume % score_chunk)
        throw std::logic_error("unsafe score checkpoint");
      start = resume;
    }
    for (size_t pos = start; pos < limit;) {
      const int n = score_chunk;
      prefill(m, ids.data() + pos, n, LogitsMode::None);
      pos += n;
      if (cache)
        cache->save(ids, pos);
    }
    if (!node.children.empty()) {
      auto &f = stack[depth];
      e.copy(f.state.p, e.carried.p, e.states * sizeof(float));
      e.copy(f.shift.p, e.shifts.p, e.shift_count * sizeof(bf16));
      for (auto &child : node.children) {
        e.copy(e.carried.p, f.state.p, e.states * sizeof(float));
        e.copy(e.shifts.p, f.shift.p, e.shift_count * sizeof(bf16));
        self(self, child, node.end, depth + 1);
      }
      return;
    }
    auto &scores = result[node.row];
    scores.resize(node.end - from);
    for (size_t pos = aligned; pos < node.end;) {
      const int n = int(std::min<size_t>(score_chunk, node.end - pos));
      const size_t skip = pos < from ? from - pos : 0;
      const int offset = suffix_head ? int(skip) : 0;
      e.forward(m, ids.data() + pos, n, LogitsMode::All, false, nullptr,
                nullptr, offset);
      gpu_check(cudaMemcpyAsync(e.targets.p, ids.data() + pos + 1 + offset,
                                (n - offset) * sizeof(int), cudaMemcpyHostToDevice,
                                e.stream), "upload suffix targets");
      target_logprobs_bf16(e.stream, n - offset, e.V, e.logits.p, e.targets.p, out.p,
                            temperature);
      gpu_check(cudaMemcpyAsync(scores.data() + (pos + skip - from), out.p + skip - offset,
                                (n - skip) * sizeof(float), cudaMemcpyDeviceToHost,
                                e.stream), "download suffix scores");
      pos += n;
    }
  };
  for (auto &root : plan.roots) {
    reset(initial);
    visit(visit, root, 0, 0);
  }
  e.sync();
  return result;
}

bool Executor::backward_tree(const FrozenModelView &m,
                             const std::vector<RlSample> &batch,
                             const float *initial, size_t normalizer,
                             const BackwardOptions &options,
                             RlBackwardStats *stats, float &loss, size_t &saved) {
  auto &e = *impl_;
  saved = 0;
  if (batch.size() < 2 || e.layer_bwd_hook || e.B != 1)
    return false;
  if (!normalizer || !std::isfinite(batch.front().temperature) ||
      batch.front().temperature <= 0 || !std::isfinite(options.rkl_clip) ||
      options.rkl_clip <= 0)
    throw std::invalid_argument("invalid prefix batch normalization or temperature");
  std::vector<const std::vector<int> *> rows;
  std::vector<const RlSample *> active;
  std::vector<size_t> first;
  size_t total = 0;
  for (const auto &s : batch) {
    if (s.temperature != batch.front().temperature)
      return false;
    if (s.tokens.size() < 2 || s.tokens.size() != s.weights.size() ||
        (s.has_rl_meta && s.rl_meta.size() != s.tokens.size()))
      throw std::invalid_argument("misaligned prefix batch");
    // Shared inputs never reach the leaf planner. Validate them, too,
    // before any branch accumulates a partial gradient.
    for (size_t i = 0; i < s.tokens.size(); ++i)
      if (s.tokens[i] < 0 || s.tokens[i] >= e.V || !std::isfinite(s.weights[i]))
        throw std::invalid_argument("invalid prefix token or weight");
    size_t t = 1;
    while (t < s.tokens.size() && s.weights[t] == 0 &&
           !(s.has_rl_meta && options.kl_beta > 0 &&
             std::isfinite(s.rl_meta[t].ref_logp)))
      ++t;
    if (t >= s.tokens.size())
      continue;
    active.push_back(&s);
    rows.push_back(&s.tokens);
    first.push_back(t);
    total += s.tokens.size() - 1;
  }
  PrefixPlan plan(rows, first, e.chunk);
  if (!plan.saved || plan.saved < total / 5)
    return false;
  saved = plan.saved;
  std::vector<Fork> stack(plan.depth);
  for (auto &f : stack)
    f.allocate(e.states, e.shift_count, true);
  DeviceBuffer<float> shift_scratch;
  shift_scratch.resize(e.shift_count, "prefix shift reduction");
  const size_t state_bytes = e.states * sizeof(float);
  const size_t shift_bytes = e.shift_count * sizeof(bf16);
  const float temperature = batch.front().temperature;
  auto visit = [&](auto &self, const PrefixNode &node, size_t start,
                   size_t depth) -> void {
    auto restore = [&] {
      if (!depth) {
        e.reset(initial);
      } else {
        e.copy(e.carried.p, stack[depth - 1].state.p, state_bytes);
        e.copy(e.shifts.p, stack[depth - 1].shift.p, shift_bytes);
      }
    };
    const auto &s = *active[node.row];
    restore();
    std::vector<Impl::ChunkSpec> chunks;
    if (node.children.empty()) {
      auto meta = s.has_rl_meta ? suffix(s.rl_meta, start)
                                : std::vector<TokenRlMeta>{};
      chunks = e.planner().single(suffix(s.tokens, start), suffix(s.weights, start),
                                  normalizer, temperature, nullptr, nullptr,
                                  options, s.has_rl_meta ? &meta : nullptr);
      e.zero(e.state_gradient.p, state_bytes);
      e.zero(e.terminal_shift.p, shift_bytes);
    } else {
      // These input rows only transmit state. No CE, PPO or KL target is
      // removed: the last input predicting a scored token stays in its leaf.
      for (size_t pos = start; pos < node.end;) {
        const int n = int(std::min<size_t>(e.chunk, node.end - pos));
        chunks.emplace_back();
        auto &ch = chunks.back();
        ch.rows = n;
        ch.inputs.assign(s.tokens.begin() + pos, s.tokens.begin() + pos + n);
        ch.targets.assign(n, 0);
        ch.weights.assign(n, 0);
        pos += n;
      }
      const auto windows = e.plan_windows(m, chunks);
      e.checkpoint_windows(m, chunks, windows.windows, true);
      auto &f = stack[depth];
      e.copy(f.state.p, e.carried.p, state_bytes);
      e.copy(f.shift.p, e.shifts.p, shift_bytes);
      e.zero(f.grad.p, state_bytes);
      e.zero(f.shift_grad.p, e.shift_count * sizeof(float));
      for (const auto &child : node.children) {
        self(self, child, node.end, depth + 1);
        reduce_state_gradient_f32(e.stream, 1, e.L * e.B * e.H, 64,
                                  e.state_gradient.p, f.grad.p, true);
        // Accumulate fan-out in FP32, rounding only once per fork.
        cast_bf16_to_f32(e.stream, e.shift_grad.p, shift_scratch.p, e.shift_count);
        reduce_state_gradient_f32(e.stream, 1, int(e.shift_count), 1,
                                  shift_scratch.p, f.shift_grad.p, true);
      }
      restore();
      e.copy(e.state_gradient.p, f.grad.p, state_bytes);
      cast_f32_to_bf16(e.stream, f.shift_grad.p, e.terminal_shift.p, e.shift_count);
    }
    loss += e.execute_windowed_backward(m, chunks, initial, temperature, options,
                                        stats, true);
  };
  for (const auto &root : plan.roots)
    visit(visit, root, 0, 0);
  return true;
}
} // namespace rwkv_bf16_training
