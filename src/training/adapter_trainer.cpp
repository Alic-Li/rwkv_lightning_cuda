#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "gpu_check.hpp"
#include "rwkv/io/adapter_layout.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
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
  lr_a_mult_ = config_.get("lr_a_mult", 1.0f).asFloat();
  mult_b_ = config_.get("lr_b_mult", 1.0f).asFloat();
  mult_gate_ = config_.get("lr_gate_mult", 1.0f).asFloat();
  weight_decay_ = config_.get("weight_decay", 0.0f).asFloat();
  if (!std::isfinite(weight_decay_) || weight_decay_ < 0.0f)
    throw std::invalid_argument("weight_decay must be finite and >= 0");
  if (gates.find_first_not_of("wagv") != std::string::npos ||
      std::set<char>(gates.begin(), gates.end()).size() != gates.size() ||
      (!gates.empty() && (!nora_ || targets != "all")) ||
      (!nora_ && (lr_a_mult_ != 1.0f || mult_b_ != 1.0f)) ||
      !std::isfinite(lr_a_mult_) || !std::isfinite(mult_b_) ||
      !std::isfinite(mult_gate_) || !(mult_gate_ > 0.0f) ||
      !(lr_a_mult_ >= 0.0f) || !(mult_b_ >= 0.0f) ||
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
  layer_offsets_[model.layers] = count;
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
  master_.resize(count, "adapter FP32 master");
  gradient_.resize(count, "adapter FP32 gradient");
  m_.resize(count, "adapter Adam m");
  v_.resize(count, "adapter Adam v");
  const size_t adapter_end = native_.empty() ? count : native_.front().offset;
  norm_sq_.resize(nora_ ? (native_.empty() ? 2 : 3) : 1,
                  "adapter gradient norm_sq");
  bad_flag_.resize(1, "adapter gradient bad_flag");
  if (nora_) {
    std::vector<rwkv_bf16_training::GradNormSegment> segs;
    segs.reserve(targets_.size() * 2 + (native_.empty() ? 0 : 1));
    for (const auto &t : targets_) {
      segs.push_back({static_cast<std::uint64_t>(t.offset),
                      static_cast<std::uint64_t>(t.out) * rank, 0});
      segs.push_back({static_cast<std::uint64_t>(t.a_offset),
                      static_cast<std::uint64_t>(rank) * t.in, 1});
    }
    if (!native_.empty()) {
      segs.push_back({static_cast<std::uint64_t>(adapter_end),
                      static_cast<std::uint64_t>(count - adapter_end), 2});
    }
    grad_segments_.resize(segs.size(), "NoRA gradient norm segments");
    check(cudaMemcpyAsync(
        grad_segments_.p, segs.data(),
        segs.size() * sizeof(rwkv_bf16_training::GradNormSegment),
        cudaMemcpyHostToDevice, stream_));
  }
  forward_.resize(count, "adapter BF16 factors");
  const bool need_twice =
      nora_ && !rwkv_bf16_nora::fast_bf16_enabled() && adapter_end > 0;
  if (need_twice)
    forward_twice_.resize(2 * adapter_end, "adapter BF16 repeated factors");
  for (auto *p : {master_.p, gradient_.p, m_.p, v_.p})
    check(cudaMemsetAsync(p, 0, count * 4, stream_));
  check(cudaMemsetAsync(forward_.p, 0, count * 2, stream_));
  if (need_twice)
    check(cudaMemsetAsync(forward_twice_.p, 0, 2 * adapter_end * 2, stream_));
  if (nora_) {
    lora_init_ = config_.get("lora_init", "paper").asString();
    lr_a_mult_ = config_.get("lr_a_mult", 1.0f).asFloat();
    adam_eps_ = config_.get("adam_eps", 1.0e-8f).asFloat();
    if (!std::isfinite(lr_a_mult_) || lr_a_mult_ < 0.0f)
      throw std::invalid_argument("lr_a_mult must be finite and non-negative");
    if (!std::isfinite(adam_eps_) || adam_eps_ <= 0.0f)
      throw std::invalid_argument("adam_eps must be finite and positive");
    std::mt19937_64 rng(config_.get("seed", Json::UInt64(1234)).asUInt64());
    std::vector<float> initial(count, 0);
    double sample_ortho_err = -1.0;
    double sample_a_norm = 0.0;
    auto uniform01 = [&]() -> double {
      return double(rng() >> 11) * 0x1.0p-53;
    };
    const double kTwoPi = 6.283185307179586476925286766559;
    for (const auto &t : targets_) {
      const bool use_ortho = (lora_init_ == "ortho" && rank <= t.in);
      if (use_ortho) {
        // Exact Haar-random row-orthonormal A (A A^T = I_r) via 2-pass Modified
        // Gram-Schmidt in FP64. Gives ||A||_2 = 1.0, cond(A) = 1.0 across all
        // input widths (4096 and 14336) and ranks, unfreezing A in BF16.
        std::vector<double> rows(size_t(rank) * t.in);
        for (size_t idx = 0; idx < rows.size(); idx += 2) {
          const double u1 = std::max(uniform01(), 1.0e-15);
          const double u2 = uniform01();
          const double rad = std::sqrt(-2.0 * std::log(u1));
          rows[idx] = rad * std::cos(kTwoPi * u2);
          if (idx + 1 < rows.size())
            rows[idx + 1] = rad * std::sin(kTwoPi * u2);
        }
        for (int j = 0; j < rank; ++j) {
          double *rj = rows.data() + size_t(j) * t.in;
          for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
              const double *rp = rows.data() + size_t(p) * t.in;
              double dot = 0.0;
              for (int k = 0; k < t.in; ++k)
                dot += rj[k] * rp[k];
              for (int k = 0; k < t.in; ++k)
                rj[k] -= dot * rp[k];
            }
          }
          double n2 = 0.0;
          for (int k = 0; k < t.in; ++k)
            n2 += rj[k] * rj[k];
          const double inv = 1.0 / std::max(std::sqrt(n2), 1.0e-15);
          for (int k = 0; k < t.in; ++k) {
            rj[k] *= inv;
            initial[t.a_offset + size_t(j) * t.in + k] = float(rj[k]);
          }
        }
      } else {
        // Column-normalized A: paper uses ||A[:,k]||_2 = 1.0; scaled uses
        // ||A[:,k]||_2 = sqrt(r / d_in) so E[A A^T] = I_r.
        const float col_target =
            (lora_init_ == "paper") ? 1.0f : std::sqrt(float(rank) / float(t.in));
        const float bound = 1 / std::sqrt(float(t.in));
        for (int k = 0; k < t.in; ++k) {
          double norm = 0;
          for (int j = 0; j < rank; ++j) {
            float v = float(uniform01() * 2 - 1) * bound;
            initial[t.a_offset + size_t(j) * t.in + k] = v;
            norm += double(v) * v;
          }
          const float scale_fac =
              col_target / float(std::max(std::sqrt(norm), 1e-12));
          for (int j = 0; j < rank; ++j)
            initial[t.a_offset + size_t(j) * t.in + k] *= scale_fac;
        }
      }
      if (t.layer == std::min(15, model.layers - 1) && t.target == 1) {
        a_init_sample_layer_ = t.layer;
        const size_t nA = size_t(rank) * t.in;
        a_init_sample_.assign(initial.begin() + t.a_offset,
                              initial.begin() + t.a_offset + nA);
        double nsq = 0.0;
        for (float v : a_init_sample_)
          nsq += double(v) * v;
        sample_a_norm = std::sqrt(nsq);
        // Check max |AA^T - I_r| on sample layer
        double max_err = 0.0;
        for (int j = 0; j < rank; ++j) {
          for (int p = j; p < rank; ++p) {
            double dot = 0.0;
            for (int k = 0; k < t.in; ++k)
              dot += double(a_init_sample_[size_t(j) * t.in + k]) *
                     double(a_init_sample_[size_t(p) * t.in + k]);
            max_err = std::max(max_err, std::abs(dot - (j == p ? 1.0 : 0.0)));
          }
        }
        sample_ortho_err = max_err;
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
    if (lora_init_ != "paper" || std::abs(lr_a_mult_ - 1.0f) > 1.0e-6f ||
        std::abs(adam_eps_ - 1.0e-8f) > 1.0e-12f) {
      std::cerr << "[Ortho-LoRA] init=" << lora_init_ << " rank=" << rank
                << " lr_a_mult=" << lr_a_mult_ << " adam_eps=" << adam_eps_;
      if (sample_ortho_err >= 0.0) {
        std::cerr << " (sample ||A||=" << std::fixed << std::setprecision(3)
                  << sample_a_norm << " max|AA^T-I|=" << std::scientific
                  << std::setprecision(2) << sample_ortho_err
                  << std::defaultfloat << ")";
      }
      std::cerr << "\n";
    }
  }
  const bool train_a = nora_ && lr_a_mult_ > 0.0f;
  for (const auto &t : targets_)
    model.blocks[t.layer].miss[t.target] = {
        t.in,
        t.out,
        rank,
        alpha / rank,
        forward_.p + t.offset,
        mult_b_ ? gradient_.p + t.offset : nullptr,
        nora_ ? forward_.p + t.a_offset : nullptr,
        train_a ? gradient_.p + t.a_offset : nullptr,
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
bool Trainer::check_gradient(double &out_grad_norm) {
  // Check the whole accumulated gradient on-device before touching optimizer state.
  int bad = 0;
  if (nora_) {
    const int num_groups = native_.empty() ? 2 : 3;
    rwkv_bf16_training::gradient_norm_and_check_grouped_f32(
        stream_, gradient_.p, grad_segments_.p,
        static_cast<int>(grad_segments_.n), norm_sq_.p, num_groups,
        bad_flag_.p);
    double norm_sq[3] = {0.0, 0.0, 0.0};
    check(cudaMemcpyAsync(norm_sq, norm_sq_.p, num_groups * sizeof(double),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(&bad, bad_flag_.p, sizeof(int),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    if (bad || !std::isfinite(norm_sq[0]) || !std::isfinite(norm_sq[1]) ||
        !std::isfinite(norm_sq[2])) {
      out_grad_norm = std::numeric_limits<double>::quiet_NaN();
      return false;
    }
    const double norm_b = std::sqrt(norm_sq[0]);
    const double norm_a = std::sqrt(norm_sq[1]);
    const double total = std::sqrt(norm_sq[0] + norm_sq[1] + norm_sq[2]);
    if (!std::isfinite(norm_b) || !std::isfinite(norm_a) || !std::isfinite(total)) {
      out_grad_norm = std::numeric_limits<double>::quiet_NaN();
      return false;
    }
    last_grad_norm_b_ = norm_b;
    last_grad_norm_a_ = norm_a;
    out_grad_norm = total;
    return true;
  }
  rwkv_bf16_training::gradient_norm_and_check_f32(
      stream_, gradient_.p, gradient_.n, norm_sq_.p, bad_flag_.p);
  double norm_sq = 0.0;
  check(cudaMemcpyAsync(&norm_sq, norm_sq_.p, sizeof(double),
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaMemcpyAsync(&bad, bad_flag_.p, sizeof(int),
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaStreamSynchronize(stream_));
  if (bad || !std::isfinite(norm_sq)) {
    out_grad_norm = std::numeric_limits<double>::quiet_NaN();
    return false;
  }
  const double total = std::sqrt(norm_sq);
  if (!std::isfinite(total)) {
    out_grad_norm = std::numeric_limits<double>::quiet_NaN();
    return false;
  }
  last_grad_norm_b_ = total;
  last_grad_norm_a_ = 0.0;
  out_grad_norm = total;
  return true;
}
void Trainer::apply_update(float lr, uint64_t step, float max_grad_norm,
                           double grad_norm, float extra_scale) {
  if (!std::isfinite(max_grad_norm) || max_grad_norm < 0.0f)
    throw std::invalid_argument("max_grad_norm must be finite and >= 0");
  if (!std::isfinite(grad_norm) || grad_norm < 0.0)
    throw std::invalid_argument("grad_norm must be finite and >= 0");
  if (!std::isfinite(extra_scale) || extra_scale <= 0.0f)
    throw std::invalid_argument("extra_scale must be finite and > 0");
  const float eff_lr = lr * extra_scale;
  if (!std::isfinite(eff_lr) || eff_lr <= 0.0f)
    throw std::invalid_argument("effective learning rate must be finite and > 0");
  rwkv_bf16_training::AdamConfig adam;
  adam.learning_rate = eff_lr;
  adam.epsilon = adam_eps_;
  if (max_grad_norm > 0.0f && grad_norm > static_cast<double>(max_grad_norm))
    adam.grad_scale = static_cast<float>(static_cast<double>(max_grad_norm) /
                                         grad_norm);
  // Damp both effective learning rate (for scale-invariant AdamW step &
  // decoupled weight decay) and post-clip gradient (limiting moment pollution).
  adam.grad_scale *= extra_scale;
  auto apply = [&](size_t off, size_t n, float mult, float wd) {
    if (mult <= 0.0f || n == 0)
      return;
    adam.learning_rate = eff_lr * mult;
    // Decouple AdamW shrinkage (1 - eff_lr * wd) from per-factor LR
    // multipliers (e.g. Ortho-LoRA lr_a_mult=2.0) so A and B receive uniform
    // weight decay while Spike Guard damping scales both step and decay.
    adam.weight_decay = (wd > 0.0f) ? (wd / mult) : 0.0f;
    rwkv_bf16_training::adam_update_state_f32(
        stream_, master_.p + off, gradient_.p + off, m_.p + off, v_.p + off, n,
        step, adam, true);
  };
  const size_t end = native_.empty() ? master_.n : native_.front().offset;
  if (!nora_ ||
      (std::abs(lr_a_mult_ - 1.0f) <= 1.0e-6f &&
       std::abs(mult_b_ - 1.0f) <= 1.0e-6f)) {
    apply(0, end, 1.0f, weight_decay_);
  } else {
    for (const auto &t : targets_) {
      apply(t.offset, size_t(t.out) * rank_, mult_b_, weight_decay_);
      apply(t.a_offset, size_t(t.in) * rank_, lr_a_mult_, weight_decay_);
    }
  }
  // Pretrained native RWKV gates are initialized from the base checkpoint; keep
  // weight decay at 0.0 on them to avoid shrinking pretrained decay/gate scales.
  if (end < master_.n)
    apply(end, master_.n - end, mult_gate_, 0.0f);
  sync_forward_weights();
}
double Trainer::update(float lr, uint64_t step, float max_grad_norm) {
  if (!std::isfinite(max_grad_norm) || max_grad_norm < 0.0f)
    throw std::invalid_argument("max_grad_norm must be finite and >= 0");
  double grad_norm = 0.0;
  if (!check_gradient(grad_norm))
    throw std::runtime_error(
        "nonfinite/overflow adapter gradient; optimizer not executed");
  apply_update(lr, step, max_grad_norm, grad_norm, 1.0f);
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
  const bool pack_twice = nora_ && forward_twice_.p != nullptr && forward_twice_.n > 0;
  // Align repeated-factor section to 16 bytes (8 BF16 elements) within the single buffer.
  const std::size_t twice_offset = (forward_.n + 7u) & ~std::size_t(7u);
  rwkv_bf16_training::DeviceBuffer<bf16> result;
  result.resize(pack_twice ? (twice_offset + forward_twice_.n) : forward_.n,
                "actor BF16 adapter snapshot");
  check(cudaMemcpyAsync(result.p, forward_.p, forward_.n * 2,
                        cudaMemcpyDeviceToDevice, stream_));
  if (pack_twice) {
    check(cudaMemcpyAsync(result.p + twice_offset, forward_twice_.p,
                          forward_twice_.n * 2, cudaMemcpyDeviceToDevice,
                          stream_));
  }
  bf16 *const twice_base = pack_twice ? (result.p + twice_offset) : nullptr;
  for (const auto &t : targets_) {
    auto &linear = model.blocks[t.layer].miss[t.target];
    linear.d = result.p + t.offset;
    linear.gradient = nullptr;
    linear.a = nora_ ? result.p + t.a_offset : nullptr;
    linear.gradient_a = nullptr;
    linear.d_twice = pack_twice ? (twice_base + 2 * t.offset) : nullptr;
    linear.a_twice = pack_twice ? (twice_base + 2 * t.a_offset) : nullptr;
  }
  check(cudaStreamSynchronize(stream_));
  return result;
}

void Trainer::print_adapter_health(const std::string &tag) {
  if (!nora_ || a_init_sample_layer_ < 0 || a_init_sample_.empty())
    return;
  if (lora_init_ == "paper" && std::abs(lr_a_mult_ - 1.0f) <= 1.0e-6f &&
      std::abs(adam_eps_ - 1.0e-8f) <= 1.0e-12f)
    return;
  auto f32_to_bf16 = [](float x) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
  };
  for (const auto &t : targets_) {
    const size_t nA = size_t(t.rank) * t.in;
    if (t.layer != a_init_sample_layer_ || t.target != 1 ||
        nA != a_init_sample_.size())
      continue;
    const size_t nB = size_t(t.out) * t.rank;
    std::vector<float> hA(nA), hB(nB), hvA(nA), hvB(nB);
    check(cudaMemcpyAsync(hA.data(), master_.p + t.a_offset, nA * 4,
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(hB.data(), master_.p + t.offset, nB * 4,
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(hvA.data(), v_.p + t.a_offset, nA * 4,
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(hvB.data(), v_.p + t.offset, nB * 4,
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
    double diff_sq = 0, init_sq = 0, b_sq = 0, va_sum = 0, vb_sum = 0;
    size_t active_bf16 = 0;
    for (size_t i = 0; i < nA; ++i) {
      double a0 = a_init_sample_[i], a1 = hA[i];
      diff_sq += (a1 - a0) * (a1 - a0);
      init_sq += a0 * a0;
      va_sum += hvA[i];
      if (f32_to_bf16(float(a0)) != f32_to_bf16(float(a1)))
        ++active_bf16;
    }
    for (size_t i = 0; i < nB; ++i) {
      b_sq += double(hB[i]) * hB[i];
      vb_sum += hvB[i];
    }
    double rms_va = std::sqrt(va_sum / std::max<size_t>(1, nA));
    double rms_vb = std::sqrt(vb_sum / std::max<size_t>(1, nB));
    std::cout << "[Ortho-LoRA " << tag << "] L" << t.layer << ".att.key:"
              << " ||dA||/||A0||=" << std::fixed << std::setprecision(2)
              << (100.0 * std::sqrt(diff_sq / std::max(init_sq, 1e-30))) << "%"
              << " BF16_active_A=" << (100.0 * active_bf16 / std::max<size_t>(1, nA)) << "%"
              << " ||B||=" << std::setprecision(4) << std::sqrt(b_sq)
              << " gB/gA=" << std::setprecision(1) << (rms_vb / std::max(rms_va, 1e-15)) << "x"
              << std::defaultfloat << "\n";
    break;
  }
}
} // namespace rwkv_bf16_miss
