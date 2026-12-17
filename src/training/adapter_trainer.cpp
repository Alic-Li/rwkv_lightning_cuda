#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "gpu_check.hpp"
#include "rwkv/io/adapter_layout.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <sstream>
namespace rwkv_bf16_miss {
using detail::check;
Trainer::Trainer(rwkv_bf16_training::FrozenModelView &model, int rank,
                 float alpha, const std::string &targets, int time,
                 Json::Value config, cudaStream_t stream)
    : stream_(stream), config_(config), nora_(config["method"] == "nora"),
      rank_(rank), alpha_(alpha) {
  if (rank < 1 || rank > 1024 || !std::isfinite(alpha))
    throw std::invalid_argument("invalid adapter rank/alpha");
  if (nora_ && (alpha != rank || config_["initialization"] != "nora_init"))
    throw std::invalid_argument("NoRA requires nora_init and alpha/rank = 1");
  if (time < 1 || time > 65535)
    throw std::invalid_argument("adapter chunk must be 1..65535");
  std::set<int> selected;
  if (targets == "all")
    for (int i = 0; i < TargetCount; ++i)
      selected.insert(i);
  else {
    std::istringstream list(targets);
    std::string t;
    while (std::getline(list, t, ',')) {
      int i = 0;
      for (; i < TargetCount; ++i)
        if (t == target_names[i])
          break;
      if (i == TargetCount || !selected.insert(i).second)
        throw std::invalid_argument("unknown/duplicate adapter target: " + t);
    }
  }
  if (selected.empty())
    throw std::invalid_argument("empty adapter targets");
  const auto gates = config_.get("native_gates", "").asString();
  mult_a_ = config_.get("lr_a_mult", 1).asFloat();
  mult_b_ = config_.get("lr_b_mult", 1).asFloat();
  mult_gate_ = config_.get("lr_gate_mult", 1).asFloat();
  if (gates.find_first_not_of("wagv") != std::string::npos ||
      std::set<char>(gates.begin(), gates.end()).size() != gates.size() ||
      (!gates.empty() && (!nora_ || targets != "all")) ||
      (!nora_ && (mult_a_ != 1 || mult_b_ != 1)) ||
      !std::isfinite(mult_a_) || !std::isfinite(mult_b_) || !std::isfinite(mult_gate_) ||
      !(mult_gate_ > 0) || !(mult_a_ >= 0) || !(mult_b_ >= 0) ||
      (!mult_b_ && gates.empty()))
    throw std::invalid_argument("invalid native gates or LR multipliers");
  size_t count = 0;
  reduced_.resize(model.layers);
  layer_offsets_.resize(static_cast<size_t>(model.layers) + 1, 0);
  for (int l = 0; l < model.layers; ++l) {
    layer_offsets_[l] = count;
    for (int i : selected) {
      const auto &w = model.blocks[l];
      HostTensor t{l,
                   i,
                   i == FfnValue ? w.ffn : w.channels,
                   i == FfnKey ? w.ffn : w.channels,
                   rank,
                   count};
      count += size_t(t.out) * rank;
      if (nora_) {
        t.a_offset = count;
        count += size_t(rank) * t.in;
      }
      targets_.push_back(t);
      reduced_[l][i].resize(size_t(time) * rank, "adapter latent tape");
    }
  }
  for (int l = 0; l < model.layers; ++l) {
    auto &w = model.blocks[l];
    auto append = [&](char tag, int r, const bf16 **u, const bf16 **v, float **grad) {
      if (gates.find(tag) == std::string::npos) return;
      if (r <= 0 || r > w.channels || !*u || !*v)
        throw std::invalid_argument("invalid native gate shape");
      native_.push_back({"blocks." + std::to_string(l) + ".att." + tag,
                         w.channels, r, count, u, v, grad});
      count += 2 * size_t(w.channels) * r;
    };
    append('w', w.rank_w, &w.w1, &w.w2, &w.gate_w);
    append('a', w.rank_a, &w.a1, &w.a2, &w.gate_a);
    append('g', w.rank_g, &w.g1, &w.g2, &w.gate_g);
    if (l) append('v', w.rank_v, &w.v1, &w.v2, &w.gate_v);
  }
  layer_offsets_[model.layers] = count;
  master_.resize(count, "adapter FP32 master");
  gradient_.resize(count, "adapter FP32 gradient");
  m_.resize(count, "adapter Adam m");
  v_.resize(count, "adapter Adam v");
  norm_sq_.resize(1, "adapter gradient norm_sq");
  bad_flag_.resize(1, "adapter gradient bad_flag");
  forward_.resize(count, "adapter BF16 factors");
  const bool need_twice = nora_ && !rwkv_bf16_nora::fast_bf16_enabled();
  if (need_twice)
    forward_twice_.resize(2 * count, "adapter BF16 repeated factors");
  for (auto *p : {master_.p, gradient_.p, m_.p, v_.p})
    check(cudaMemsetAsync(p, 0, count * 4, stream_));
  check(cudaMemsetAsync(forward_.p, 0, count * 2, stream_));
  if (need_twice)
    check(cudaMemsetAsync(forward_twice_.p, 0, 2 * count * 2, stream_));
  if (nora_) {
    // Random Kaiming-uniform directions, normalized along rank (each input
    // column), exactly once. B remains zero; both factors are then trainable.
    std::mt19937_64 rng(config_.get("seed", Json::UInt64(1234)).asUInt64());
    std::vector<float> initial(count, 0);
    for (const auto &t : targets_) {
      const float bound = 1 / std::sqrt(float(t.in));
      for (int k = 0; k < t.in; ++k) {
        double norm = 0;
        for (int j = 0; j < rank; ++j) {
          float v = float(double(rng() >> 11) * 0x1.0p-53 * 2 - 1) * bound;
          initial[t.a_offset + size_t(j) * t.in + k] = v;
          norm += double(v) * v;
        }
        const float denom = float(std::max(std::sqrt(norm), 1e-12));
        for (int j = 0; j < rank; ++j)
          initial[t.a_offset + size_t(j) * t.in + k] /= denom;
      }
    }
    for (auto &g : native_) {
      const size_t n = size_t(g.rank) * g.channels;
      std::vector<uint16_t> bits(2*n);
      check(cudaMemcpyAsync(bits.data(), *g.first, n*2, cudaMemcpyDeviceToHost, stream_));
      check(cudaMemcpyAsync(bits.data()+n, *g.second, n*2, cudaMemcpyDeviceToHost, stream_));
      check(cudaStreamSynchronize(stream_));
      for (size_t j=0; j<2*n; ++j)
        initial[g.offset+j] = llm_infer::bf16_bits_to_float(bits[j]);
      *g.first = forward_.p + g.offset;
      *g.second = forward_.p + g.offset + n;
      *g.grad = gradient_.p + g.offset;
    }
    check(cudaMemcpyAsync(master_.p, initial.data(), count * 4,
                          cudaMemcpyHostToDevice, stream_));
    sync_forward_weights();
    check(cudaStreamSynchronize(stream_));
  }
  for (const auto &t : targets_)
    model.blocks[t.layer].miss[t.target] = {
        t.in,
        t.out,
        rank,
        alpha / rank,
        forward_.p + t.offset,
        mult_b_ ? gradient_.p + t.offset : nullptr,
        nora_ ? forward_.p + t.a_offset : nullptr,
        nora_ && mult_a_ ? gradient_.p + t.a_offset : nullptr,
        need_twice ? forward_twice_.p + 2 * t.offset : nullptr,
        need_twice ? forward_twice_.p + 2 * t.a_offset : nullptr};
}
void Trainer::sync_forward_weights() {
  cast_master(stream_, master_.p, forward_.p, master_.n);
  if (nora_ && forward_twice_.p) {
    for (const auto &t : targets_) {
      rwkv_bf16_nora::refresh_weight_twice(
          stream_, t.out, rank_, true, forward_.p + t.offset,
          forward_twice_.p + 2 * t.offset);
      rwkv_bf16_nora::refresh_weight_twice(
          stream_, rank_, t.in, false, forward_.p + t.a_offset,
          forward_twice_.p + 2 * t.a_offset);
    }
  }
}
void Trainer::bind_tapes(
    std::vector<rwkv_bf16_training::BlockTapeView> &tapes) {
  for (const auto &t : targets_)
    tapes[t.layer].miss_reduced[t.target] = reduced_[t.layer][t.target].p;
}
double Trainer::update(float lr, uint64_t step, float max_grad_norm) {
  if (!std::isfinite(max_grad_norm) || max_grad_norm < 0.0f)
    throw std::invalid_argument("max_grad_norm must be finite and >= 0");
  // Check the whole accumulated gradient on-device before touching optimizer state.
  rwkv_bf16_training::gradient_norm_and_check_f32(
      stream_, gradient_.p, gradient_.n, norm_sq_.p, bad_flag_.p);
  double norm_sq = 0.0;
  int bad = 0;
  check(cudaMemcpyAsync(&norm_sq, norm_sq_.p, sizeof(double),
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaMemcpyAsync(&bad, bad_flag_.p, sizeof(int),
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaStreamSynchronize(stream_));
  if (bad || !std::isfinite(norm_sq))
    throw std::runtime_error(
        "nonfinite/overflow adapter gradient; optimizer not executed");
  const double grad_norm = std::sqrt(norm_sq);
  rwkv_bf16_training::AdamConfig adam;
  adam.learning_rate = lr;
  if (max_grad_norm > 0.0f && grad_norm > static_cast<double>(max_grad_norm))
    adam.grad_scale = static_cast<float>(static_cast<double>(max_grad_norm) /
                                         grad_norm);
  auto apply = [&](size_t off, size_t n, float mult) {
    if (!mult) return;
    adam.learning_rate = lr * mult;
    rwkv_bf16_training::adam_update_state_f32(
        stream_, master_.p+off, gradient_.p+off, m_.p+off, v_.p+off, n, step, adam, true);
  };
  const size_t end = native_.empty() ? master_.n : native_.front().offset;
  if (mult_a_ == 1 && mult_b_ == 1)
    apply(0, end, 1);
  else for (const auto &t : targets_) {
    apply(t.offset, size_t(t.out)*rank_, mult_b_);
    apply(t.a_offset, size_t(t.in)*rank_, mult_a_);
  }
  if (end < master_.n) apply(end, master_.n-end, mult_gate_);
  sync_forward_weights();
  return grad_norm;
}
void Trainer::zero_gradient() {
  check(cudaMemsetAsync(gradient_.p, 0, gradient_.n * 4, stream_));
}
void Trainer::load_adapter(const rwkv7_miss::Package &package) {
  if (!native_.empty())
    throw std::invalid_argument("native gates require checkpoint resume, not adapter initialization");
  if ((package.manifest["method"] == "nora") != nora_ ||
      package.base != config_["base_fingerprint"].asString() ||
      package.manifest["rank"].asInt() != rank_ ||
      package.scale != alpha_ / rank_ ||
      package.tensors.size() != targets_.size())
    throw std::invalid_argument(
        "cold adapter base/rank/scale/targets mismatch");
  std::vector<float> values(master_.n);
  for (const auto &t : targets_) {
    auto it = std::find_if(package.tensors.begin(), package.tensors.end(),
                           [&](const auto &p) {
                             return t.layer == p.layer && t.target == p.target;
                           });
    if (it == package.tensors.end() || it->in != t.in || it->out != t.out ||
        it->rank != t.rank)
      throw std::invalid_argument("cold adapter tensor mismatch");
    rwkv_adapter_detail::components(
        t, nora_, target_names,
        [&](const std::string &name, int rows, int cols, size_t offset) {
          size_t source =
              nora_ && name.back() == 'A' ? it->a_offset : it->offset;
          for (size_t j = 0; j < size_t(rows) * cols; ++j) {
            auto bits = package.data.at(source + j);
            values[offset + j] = package.manifest["dtype"] == "bfloat16"
                                     ? llm_infer::bf16_bits_to_float(bits)
                                     : llm_infer::f16_bits_to_float(bits);
          }
        });
  }
  check(cudaMemcpyAsync(master_.p, values.data(), values.size() * 4,
                        cudaMemcpyHostToDevice, stream_));
  for (auto *p : {gradient_.p, m_.p, v_.p})
    check(cudaMemsetAsync(p, 0, master_.n * 4, stream_));
  sync_forward_weights();
  check(cudaStreamSynchronize(stream_));
}
void Trainer::bind_buffer_to_view(rwkv_bf16_training::FrozenModelView &model,
                                  bf16 *buf) const {
  bind_layout_to_view(model, targets_, rank_, alpha_, nora_, buf);
}
std::size_t Trainer::build_layout(const rwkv_bf16_training::FrozenModelView &model,
                                  int rank, const std::string &targets,
                                  bool nora,
                                  std::vector<HostTensor> &out_targets) {
  std::set<int> selected;
  if (targets == "all")
    for (int i = 0; i < TargetCount; ++i)
      selected.insert(i);
  else {
    std::istringstream list(targets);
    std::string t;
    while (std::getline(list, t, ',')) {
      int i = 0;
      for (; i < TargetCount; ++i)
        if (t == target_names[i])
          break;
      if (i == TargetCount || !selected.insert(i).second)
        throw std::invalid_argument("unknown/duplicate adapter target: " + t);
    }
  }
  if (selected.empty())
    throw std::invalid_argument("empty adapter targets");
  out_targets.clear();
  std::size_t count = 0;
  for (int l = 0; l < model.layers; ++l) {
    for (int i : selected) {
      const auto &w = model.blocks[l];
      HostTensor ht{l,
                    i,
                    i == FfnValue ? w.ffn : w.channels,
                    i == FfnKey ? w.ffn : w.channels,
                    rank,
                    count};
      count += std::size_t(ht.out) * rank;
      if (nora) {
        ht.a_offset = count;
        count += std::size_t(rank) * ht.in;
      }
      out_targets.push_back(ht);
    }
  }
  return count;
}
void Trainer::bind_layout_to_view(rwkv_bf16_training::FrozenModelView &model,
                                  const std::vector<HostTensor> &targets,
                                  int rank, float alpha, bool nora, bf16 *buf) {
  const float s = alpha / float(rank);
  for (const auto &t : targets) {
    auto &linear = model.blocks[t.layer].miss[t.target];
    linear.in = t.in;
    linear.out = t.out;
    linear.rank = rank;
    linear.scale = s;
    linear.d = buf + t.offset;
    linear.gradient = nullptr;
    linear.a = nora ? buf + t.a_offset : nullptr;
    linear.gradient_a = nullptr;
    linear.d_twice = nullptr;
    linear.a_twice = nullptr;
  }
}
rwkv_bf16_training::DeviceBuffer<bf16>
Trainer::snapshot(rwkv_bf16_training::FrozenModelView &model) const {
  if (!native_.empty())
    throw std::invalid_argument("native gate snapshots are unsupported");
  rwkv_bf16_training::DeviceBuffer<bf16> result;
  result.resize(forward_.n, "actor BF16 adapter snapshot");
  check(cudaMemcpyAsync(result.p, forward_.p, forward_.n * 2,
                        cudaMemcpyDeviceToDevice, stream_));
  for (const auto &t : targets_) {
    auto &linear = model.blocks[t.layer].miss[t.target];
    linear.d = result.p + t.offset;
    linear.gradient = nullptr;
    linear.a = nora_ ? result.p + t.a_offset : nullptr;
    linear.gradient_a = nullptr;
    linear.d_twice = nullptr;
    linear.a_twice = nullptr;
  }
  check(cudaStreamSynchronize(stream_));
  return result;
}
} // namespace rwkv_bf16_miss
