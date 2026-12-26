#include "rwkv/bf16_training/full_trainer.hpp"
#include "gpu_check.hpp"
#include "rwkv/bf16_training/checkpoint_config.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace rwkv_bf16_training {
namespace {

constexpr char kOptimMagic[8] = {'R', 'W', 'K', 'V', 'F', 'U', 'L', 'L'};
constexpr std::uint32_t kOptimFormatVersion = 1;

std::size_t align_up(std::size_t v, std::size_t align) {
  return ((v + align - 1) / align) * align;
}

std::vector<int> to_int_shape(const std::vector<std::int64_t> &s) {
  std::vector<int> out;
  out.reserve(s.size());
  for (std::int64_t d : s)
    out.push_back(static_cast<int>(d));
  return out;
}

struct OptimFileHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t dp_rank;
  std::uint32_t dp_world_size;
  std::uint32_t reserved;
  std::uint64_t shard_elems;
};

void write_device_f32_streamed(std::ofstream &os, const float *dev_ptr,
                               std::size_t count, cudaStream_t stream) {
  constexpr std::size_t kChunkElems = 4ULL * 1024ULL * 1024ULL; // 16 MiB
  std::vector<float> buf(std::min(count, kChunkElems));
  for (std::size_t off = 0; off < count; off += buf.size()) {
    const std::size_t n = std::min(buf.size(), count - off);
    gpu_check(cudaMemcpyAsync(buf.data(), dev_ptr + off, n * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              "full checkpoint D2H");
    gpu_check(cudaStreamSynchronize(stream), "full checkpoint D2H sync");
    os.write(reinterpret_cast<const char *>(buf.data()),
             static_cast<std::streamsize>(n * sizeof(float)));
    if (!os)
      throw std::runtime_error("failed writing full optimizer shard");
  }
}

void read_device_f32_streamed(std::ifstream &is, float *dev_ptr,
                              std::size_t count, cudaStream_t stream) {
  constexpr std::size_t kChunkElems = 4ULL * 1024ULL * 1024ULL; // 16 MiB
  std::vector<float> buf(std::min(count, kChunkElems));
  for (std::size_t off = 0; off < count; off += buf.size()) {
    const std::size_t n = std::min(buf.size(), count - off);
    is.read(reinterpret_cast<char *>(buf.data()),
            static_cast<std::streamsize>(n * sizeof(float)));
    if (!is)
      throw std::runtime_error("failed reading full optimizer shard");
    gpu_check(cudaMemcpyAsync(dev_ptr + off, buf.data(), n * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "full resume H2D");
    gpu_check(cudaStreamSynchronize(stream), "full resume H2D sync");
  }
}

} // namespace

FullTrainer::FullTrainer(Model &model, FrozenModelView &view,
                         const FullTrainerConfig &cfg,
                         Json::Value checkpoint_config, cudaStream_t stream)
    : stream_(stream), cfg_(cfg), config_(std::move(checkpoint_config)) {
  if (cfg_.dp_world_size < 1 || cfg_.dp_rank < 0 ||
      cfg_.dp_rank >= cfg_.dp_world_size)
    throw std::invalid_argument("invalid DP rank/world size for FullTrainer");
  if (!std::isfinite(cfg_.weight_decay) || cfg_.weight_decay < 0.0f ||
      !std::isfinite(cfg_.w0_lr_scale) || cfg_.w0_lr_scale < 0.0f ||
      !std::isfinite(cfg_.ln0_lr_scale) || cfg_.ln0_lr_scale < 0.0f ||
      !std::isfinite(cfg_.adam_beta1) || cfg_.adam_beta1 < 0.0f ||
      cfg_.adam_beta1 >= 1.0f || !std::isfinite(cfg_.adam_beta2) ||
      cfg_.adam_beta2 < 0.0f || cfg_.adam_beta2 >= 1.0f ||
      !std::isfinite(cfg_.adam_eps) || cfg_.adam_eps <= 0.0f ||
      !std::isfinite(cfg_.l2wrap_factor) || cfg_.l2wrap_factor < 0.0f)
    throw std::invalid_argument("invalid FullTrainerConfig hyperparameters");
  if (!view.gpu_emb_weight || !view.gpu_ln0_weight || !view.gpu_ln0_bias)
    throw std::invalid_argument(
        "FullTrainer requires Model constructed with keep_gpu_emb=true");

  const int L = view.layers;
  const int C = view.channels;
  const int V = view.vocab;
  const std::size_t group_align = static_cast<std::size_t>(cfg_.dp_world_size) * 16u;

  std::size_t cursor = 0;
  std::size_t opt_cursor = 0;

  auto begin_group = [&](int layer_id) -> int {
    GroupSpan g;
    g.layer_id = layer_id;
    g.offset = cursor;
    groups_.push_back(g);
    return static_cast<int>(groups_.size()) - 1;
  };

  auto add_slice = [&](int g_idx, const std::string &name, std::size_t numel,
                       float lr_scale, bool use_wd, bool keep_contiguous = false,
                       bool transposed = false, int r_rows = 0,
                       int r_cols = 0) -> std::size_t {
    if (!keep_contiguous)
      cursor = align_up(cursor, 16u);
    ParamSlice s;
    s.name = name;
    s.pth_shape = to_int_shape(model.weight_shape(name));
    s.group_idx = g_idx;
    s.offset = cursor;
    s.numel = numel;
    s.lr_scale = lr_scale;
    s.use_weight_decay = use_wd;
    s.transposed_runtime = transposed;
    s.runtime_rows = r_rows;
    s.runtime_cols = r_cols;
    slices_.push_back(std::move(s));
    cursor += numel;
    total_raw_params_ += numel;
    return slices_.size() - 1;
  };

  auto finish_group = [&](int g_idx) {
    auto &g = groups_[g_idx];
    g.raw_elems = cursor - g.offset;
    g.padded_elems = align_up(g.raw_elems, group_align);
    g.shard_elems = g.padded_elems / static_cast<std::size_t>(cfg_.dp_world_size);
    g.shard_offset_in_opt = opt_cursor;
    g.owned_begin =
        g.offset + static_cast<std::size_t>(cfg_.dp_rank) * g.shard_elems;
    g.owned_end = g.owned_begin + g.shard_elems;
    cursor = g.offset + g.padded_elems;
    opt_cursor += g.shard_elems;
  };

  // Group 0: Embedding + blocks.0.ln0
  const int g_emb = begin_group(-1);
  const std::size_t s_emb = add_slice(g_emb, "emb.weight", static_cast<std::size_t>(V) * C,
                                      cfg_.ln0_lr_scale, false);
  const std::size_t s_ln0_w = add_slice(g_emb, "blocks.0.ln0.weight", C,
                                        cfg_.ln0_lr_scale, false);
  const std::size_t s_ln0_b = add_slice(g_emb, "blocks.0.ln0.bias", C,
                                        cfg_.ln0_lr_scale, false);
  finish_group(g_emb);

  // Groups 1..L: Transformer/RWKV blocks 0..L-1
  struct BlockSliceIdx {
    std::size_t ln1_w, ln1_b, ln2_w, ln2_b;
    std::size_t mix_r, mix_w, mix_k, mix_v, mix_a, mix_g;
    std::size_t w0, a0, v0 = ~std::size_t(0);
    std::size_t k_k, k_a, r_k, gn_w, gn_b;
    std::size_t r, k, v, o;
    std::size_t w1, w2, a1, a2, g1, g2;
    std::size_t v1 = ~std::size_t(0), v2 = ~std::size_t(0);
    std::size_t ffn_mix, ffn_key, ffn_val;
  };
  std::vector<BlockSliceIdx> b_idx(L);
  for (int l = 0; l < L; ++l) {
    const auto &bw = view.blocks[l];
    const std::string p = "blocks." + std::to_string(l) + ".";
    const int g_blk = begin_group(l);
    const float att_2d_lr = 1.0f;
    const float gn_lr = 1.0f;
    auto &bi = b_idx[l];
    bi.ln1_w = add_slice(g_blk, p + "ln1.weight", C, 1.0f, false);
    bi.ln1_b = add_slice(g_blk, p + "ln1.bias", C, 1.0f, false);
    bi.ln2_w = add_slice(g_blk, p + "ln2.weight", C, 1.0f, false);
    bi.ln2_b = add_slice(g_blk, p + "ln2.bias", C, 1.0f, false);
    bi.mix_r = add_slice(g_blk, p + "att.x_r", C, 1.0f, false);
    bi.mix_w = add_slice(g_blk, p + "att.x_w", C, 1.0f, false);
    bi.mix_k = add_slice(g_blk, p + "att.x_k", C, 1.0f, false);
    bi.mix_v = add_slice(g_blk, p + "att.x_v", C, 1.0f, false);
    bi.mix_a = add_slice(g_blk, p + "att.x_a", C, 1.0f, false);
    bi.mix_g = add_slice(g_blk, p + "att.x_g", C, 1.0f, false);
    bi.w0 = add_slice(g_blk, p + "att.w0", C, cfg_.w0_lr_scale, false);
    bi.a0 = add_slice(g_blk, p + "att.a0", C, 1.0f, false);
    if (l > 0)
      bi.v0 = add_slice(g_blk, p + "att.v0", C, 1.0f, false);
    bi.k_k = add_slice(g_blk, p + "att.k_k", C, 1.0f, false);
    bi.k_a = add_slice(g_blk, p + "att.k_a", C, 1.0f, false);
    bi.r_k = add_slice(g_blk, p + "att.r_k", C, 1.0f, false);
    bi.gn_w = add_slice(g_blk, p + "att.ln_x.weight", C, gn_lr, false);
    bi.gn_b = add_slice(g_blk, p + "att.ln_x.bias", C, gn_lr, false);
    bi.r = add_slice(g_blk, p + "att.receptance.weight",
                     static_cast<std::size_t>(C) * C, att_2d_lr, true);
    bi.k = add_slice(g_blk, p + "att.key.weight",
                     static_cast<std::size_t>(C) * C, att_2d_lr, true);
    bi.v = add_slice(g_blk, p + "att.value.weight",
                     static_cast<std::size_t>(C) * C, att_2d_lr, true);
    bi.o = add_slice(g_blk, p + "att.output.weight",
                     static_cast<std::size_t>(C) * C, att_2d_lr, true);
    // Low-rank gate pairs MUST be directly adjacent (w1 immediately followed by
    // w2, etc.) so rwkv_bf16_nora::gate_backward writes [0..C*r) and [C*r..2*C*r).
    // Keep weight_decay=0 on low-rank decay/iclr/gate subspaces (matching
    // BlinkDL RWKV-7 ".weight"-only WD policy).
    bi.w1 = add_slice(g_blk, p + "att.w1",
                      static_cast<std::size_t>(C) * bw.rank_w, att_2d_lr,
                      false);
    bi.w2 = add_slice(g_blk, p + "att.w2",
                      static_cast<std::size_t>(bw.rank_w) * C, att_2d_lr, false,
                      /*keep_contiguous=*/true);
    bi.a1 = add_slice(g_blk, p + "att.a1",
                      static_cast<std::size_t>(C) * bw.rank_a, att_2d_lr,
                      false);
    bi.a2 = add_slice(g_blk, p + "att.a2",
                      static_cast<std::size_t>(bw.rank_a) * C, att_2d_lr, false,
                      /*keep_contiguous=*/true);
    bi.g1 = add_slice(g_blk, p + "att.g1",
                      static_cast<std::size_t>(C) * bw.rank_g, att_2d_lr,
                      false);
    bi.g2 = add_slice(g_blk, p + "att.g2",
                      static_cast<std::size_t>(bw.rank_g) * C, att_2d_lr, false,
                      /*keep_contiguous=*/true);
    if (l > 0) {
      bi.v1 = add_slice(g_blk, p + "att.v1",
                        static_cast<std::size_t>(C) * bw.rank_v, att_2d_lr,
                        false);
      bi.v2 = add_slice(g_blk, p + "att.v2",
                        static_cast<std::size_t>(bw.rank_v) * C, att_2d_lr,
                        false, /*keep_contiguous=*/true);
    }
    bi.ffn_mix = add_slice(g_blk, p + "ffn.x_k", C, 1.0f, false);
    bi.ffn_key = add_slice(g_blk, p + "ffn.key.weight",
                           static_cast<std::size_t>(bw.ffn) * C, 1.0f, true);
    bi.ffn_val = add_slice(g_blk, p + "ffn.value.weight",
                           static_cast<std::size_t>(bw.ffn) * C, 1.0f, true,
                           false, /*transposed=*/true, bw.ffn, C);
    finish_group(g_blk);
  }

  // Group L+1: ln_out + head
  const int g_head = begin_group(L);
  const std::size_t s_ln_out_w =
      add_slice(g_head, "ln_out.weight", C, 1.0f, false);
  const std::size_t s_ln_out_b =
      add_slice(g_head, "ln_out.bias", C, 1.0f, false);
  const std::size_t s_head = add_slice(
      g_head, "head.weight", static_cast<std::size_t>(V) * C, 1.0f, true);
  finish_group(g_head);

  total_padded_elems_ = cursor;
  total_shard_elems_ = opt_cursor;

  // Allocate contiguous BF16 forward slab, migrate Model weights tensor-by-tensor
  // (freeing each old Model buffer immediately so peak VRAM stays bounded!).
  weights_bf16_.resize(total_padded_elems_, "full BF16 live weights");
  weights_bf16_.zero_async(stream_, "zero full BF16 weights padding");
  for (const auto &s : slices_) {
    DeviceBuffer<bf16> taken = model.take_weight(s.name);
    if (taken.n != s.numel)
      throw std::runtime_error("FullTrainer weight size mismatch: " + s.name);
    gpu_check(cudaMemcpyAsync(weights_bf16_.p + s.offset, taken.p,
                              s.numel * sizeof(bf16), cudaMemcpyDeviceToDevice,
                              stream_),
              "migrate full BF16 weight");
    gpu_check(cudaStreamSynchronize(stream_), "migrate full BF16 weight sync");
    // `taken` is freed right here before next tensor.
  }
  model.release_gpu_weights();

  passthrough_.reserve(model.passthrough_tensors().size());
  for (const auto &pt : model.passthrough_tensors()) {
    PassthroughExport pe;
    pe.name = pt.name;
    pe.pth_shape = to_int_shape(pt.shape);
    pe.bf16_bytes = pt.bf16_bytes;
    passthrough_.push_back(std::move(pe));
  }

  // Allocate FP32 gradient buffer & ZeRO-1 sharded FP32 master/m/v.
  grad_f32_.resize(total_padded_elems_, "full FP32 gradients");
  grad_f32_.zero_async(stream_, "zero full FP32 gradients");
  master_shard_f32_.resize(total_shard_elems_, "full ZeRO-1 FP32 master shard");
  m_shard_f32_.resize(total_shard_elems_, "full ZeRO-1 Adam m shard");
  v_shard_f32_.resize(total_shard_elems_, "full ZeRO-1 Adam v shard");
  m_shard_f32_.zero_async(stream_, "zero full Adam m shard");
  v_shard_f32_.zero_async(stream_, "zero full Adam v shard");
  norm_sq_dev_.resize(1, "full grad norm_sq");
  bad_flag_dev_.resize(1, "full grad bad_flag");
  {
    constexpr std::size_t kGradNormChunk = 262144u;
    std::vector<GradNormSegment> host_segs;
    for (const auto &s : slices_) {
      if (s.lr_scale <= 0.0f)
        continue;
      const auto &g = groups_[s.group_idx];
      const std::size_t lo = std::max(s.offset, g.owned_begin);
      const std::size_t hi = std::min(s.offset + s.numel, g.owned_end);
      for (std::size_t pos = lo; pos < hi; pos += kGradNormChunk) {
        const std::size_t cnt = std::min(kGradNormChunk, hi - pos);
        host_segs.push_back(GradNormSegment{static_cast<std::uint64_t>(pos),
                                            static_cast<std::uint64_t>(cnt),
                                            0});
      }
    }
    num_grad_norm_segs_ = static_cast<int>(host_segs.size());
    if (num_grad_norm_segs_ > 0) {
      grad_norm_segs_.resize(host_segs.size(), "full active grad norm segments");
      gpu_check(cudaMemcpyAsync(grad_norm_segs_.p, host_segs.data(),
                                host_segs.size() * sizeof(GradNormSegment),
                                cudaMemcpyHostToDevice, stream_),
                "upload full active grad norm segments");
      gpu_check(cudaStreamSynchronize(stream_),
                "sync full active grad norm segments");
    }
  }

  // Initialize FP32 master shards from live BF16 weights.
  for (const auto &g : groups_) {
    cast_bf16_to_f32(stream_, weights_bf16_.p + g.owned_begin,
                     master_shard_f32_.p + g.shard_offset_in_opt,
                     g.shard_elems);
  }
  gpu_check(cudaStreamSynchronize(stream_), "init full FP32 master shards");

  // Bind FrozenModelView & FrozenBlockWeights pointers to our live BF16 slab
  // and bind FullModelGrads / FullBlockGrads / gate_* pointers to grad_f32_.
  auto w_ptr = [&](std::size_t si) -> const bf16 * {
    return weights_bf16_.p + slices_[si].offset;
  };
  auto g_ptr = [&](std::size_t si) -> float * {
    return grad_f32_.p + slices_[si].offset;
  };

  view.gpu_emb_weight = w_ptr(s_emb);
  view.gpu_ln0_weight = w_ptr(s_ln0_w);
  view.gpu_ln0_bias = w_ptr(s_ln0_b);
  view.ln_out_weight = w_ptr(s_ln_out_w);
  view.ln_out_bias = w_ptr(s_ln_out_b);
  view.head_weight_orig = w_ptr(s_head);

  model_grads_.emb_weight = g_ptr(s_emb);
  model_grads_.ln0_weight = g_ptr(s_ln0_w);
  model_grads_.ln0_bias = g_ptr(s_ln0_b);
  model_grads_.ln_out_weight = g_ptr(s_ln_out_w);
  model_grads_.ln_out_bias = g_ptr(s_ln_out_b);
  model_grads_.head_weight = g_ptr(s_head);
  model_grads_.l2wrap_factor = cfg_.l2wrap_factor;
  view.full_grad = &model_grads_;

  block_grads_.resize(L);
  for (int l = 0; l < L; ++l) {
    const auto &bi = b_idx[l];
    auto &bw = view.blocks[l];
    auto &bg = block_grads_[l];

    bw.ln1_weight = w_ptr(bi.ln1_w);
    bw.ln1_bias = w_ptr(bi.ln1_b);
    bw.ln2_weight = w_ptr(bi.ln2_w);
    bw.ln2_bias = w_ptr(bi.ln2_b);
    bw.mix_r = w_ptr(bi.mix_r);
    bw.mix_w = w_ptr(bi.mix_w);
    bw.mix_k = w_ptr(bi.mix_k);
    bw.mix_v = w_ptr(bi.mix_v);
    bw.mix_a = w_ptr(bi.mix_a);
    bw.mix_g = w_ptr(bi.mix_g);
    bw.w0 = w_ptr(bi.w0);
    bw.a0 = w_ptr(bi.a0);
    if (l > 0)
      bw.v0 = w_ptr(bi.v0);
    bw.k_k = w_ptr(bi.k_k);
    bw.k_a = w_ptr(bi.k_a);
    bw.r_k = w_ptr(bi.r_k);
    bw.att_group_norm_weight = w_ptr(bi.gn_w);
    bw.att_group_norm_bias = w_ptr(bi.gn_b);
    bw.receptance = w_ptr(bi.r);
    bw.key = w_ptr(bi.k);
    bw.value = w_ptr(bi.v);
    bw.output = w_ptr(bi.o);
    bw.w1 = w_ptr(bi.w1);
    bw.w2 = w_ptr(bi.w2);
    bw.a1 = w_ptr(bi.a1);
    bw.a2 = w_ptr(bi.a2);
    bw.g1 = w_ptr(bi.g1);
    bw.g2 = w_ptr(bi.g2);
    if (l > 0) {
      bw.v1 = w_ptr(bi.v1);
      bw.v2 = w_ptr(bi.v2);
    }
    bw.ffn_mix = w_ptr(bi.ffn_mix);
    bw.ffn_key = w_ptr(bi.ffn_key);
    bw.ffn_value = w_ptr(bi.ffn_val);

    // Paired low-rank native gate gradients reuse block_backward's gate_backward.
    bw.gate_w = g_ptr(bi.w1);
    bw.gate_a = g_ptr(bi.a1);
    bw.gate_g = g_ptr(bi.g1);
    bw.gate_v = (l > 0) ? g_ptr(bi.v1) : nullptr;

    bg.ln1_weight = g_ptr(bi.ln1_w);
    bg.ln1_bias = g_ptr(bi.ln1_b);
    bg.ln2_weight = g_ptr(bi.ln2_w);
    bg.ln2_bias = g_ptr(bi.ln2_b);
    bg.mix_r = g_ptr(bi.mix_r);
    bg.mix_w = g_ptr(bi.mix_w);
    bg.mix_k = g_ptr(bi.mix_k);
    bg.mix_v = g_ptr(bi.mix_v);
    bg.mix_a = g_ptr(bi.mix_a);
    bg.mix_g = g_ptr(bi.mix_g);
    bg.w0 = g_ptr(bi.w0);
    bg.a0 = g_ptr(bi.a0);
    bg.v0 = (l > 0) ? g_ptr(bi.v0) : nullptr;
    bg.k_k = g_ptr(bi.k_k);
    bg.k_a = g_ptr(bi.k_a);
    bg.r_k = g_ptr(bi.r_k);
    bg.att_group_norm_weight = g_ptr(bi.gn_w);
    bg.att_group_norm_bias = g_ptr(bi.gn_b);
    bg.receptance = g_ptr(bi.r);
    bg.key = g_ptr(bi.k);
    bg.value = g_ptr(bi.v);
    bg.output = g_ptr(bi.o);
    bg.ffn_mix = g_ptr(bi.ffn_mix);
    bg.ffn_key = g_ptr(bi.ffn_key);
    bg.ffn_value = g_ptr(bi.ffn_val);
    bw.full_grad = &bg;
  }
}

void FullTrainer::zero_gradient() {
  gpu_check(cudaMemsetAsync(grad_f32_.p, 0, total_padded_elems_ * sizeof(float),
                            stream_),
            "zero full FP32 gradients");
}

bool FullTrainer::check_local_gradient(double &out_local_norm_sq) {
  out_local_norm_sq = 0.0;
  if (num_grad_norm_segs_ <= 0)
    return true;
  gradient_norm_and_check_grouped_f32(stream_, grad_f32_.p, grad_norm_segs_.p,
                                      num_grad_norm_segs_, norm_sq_dev_.p, 1,
                                      bad_flag_dev_.p);
  double host_nsq = 0.0;
  int host_bad = 0;
  gpu_check(cudaMemcpyAsync(&host_nsq, norm_sq_dev_.p, sizeof(double),
                            cudaMemcpyDeviceToHost, stream_),
            "read full grad norm_sq");
  gpu_check(cudaMemcpyAsync(&host_bad, bad_flag_dev_.p, sizeof(int),
                            cudaMemcpyDeviceToHost, stream_),
            "read full grad bad_flag");
  gpu_check(cudaStreamSynchronize(stream_), "sync full grad check");
  if (host_bad != 0 || !std::isfinite(host_nsq))
    return false;
  out_local_norm_sq = host_nsq;
  return true;
}

void FullTrainer::apply_update(float lr, std::uint64_t step, float grad_scale) {
  for (const auto &s : slices_) {
    const auto &g = groups_[s.group_idx];
    const std::size_t lo = std::max(s.offset, g.owned_begin);
    const std::size_t hi = std::min(s.offset + s.numel, g.owned_end);
    if (lo >= hi)
      continue;
    const std::size_t count = hi - lo;
    const std::size_t opt_off = g.shard_offset_in_opt + (lo - g.owned_begin);
    const float eff_lr = lr * s.lr_scale;
    if (eff_lr > 0.0f) {
      AdamConfig acfg;
      acfg.learning_rate = eff_lr;
      acfg.beta1 = cfg_.adam_beta1;
      acfg.beta2 = cfg_.adam_beta2;
      acfg.epsilon = cfg_.adam_eps;
      acfg.weight_decay = s.use_weight_decay ? cfg_.weight_decay : 0.0f;
      acfg.grad_scale = grad_scale;
      adam_update_state_f32(stream_, master_shard_f32_.p + opt_off,
                            grad_f32_.p + lo, m_shard_f32_.p + opt_off,
                            v_shard_f32_.p + opt_off, count, step, acfg,
                            /*zero_gradient=*/true);
    } else {
      gpu_check(cudaMemsetAsync(grad_f32_.p + lo, 0, count * sizeof(float),
                                stream_),
                "zero frozen slice grad");
    }
  }
  sync_owned_bf16_from_master();
}

void FullTrainer::sync_owned_bf16_from_master() {
  for (const auto &g : groups_) {
    cast_f32_to_bf16(stream_, master_shard_f32_.p + g.shard_offset_in_opt,
                     weights_bf16_.p + g.owned_begin, g.shard_elems);
  }
}

void FullTrainer::export_model(const std::string &path) const {
  gpu_check(cudaStreamSynchronize(stream_), "sync before full PTH export");
  std::vector<llm_infer::StreamingTensorMeta> metas;
  metas.reserve(slices_.size() + passthrough_.size());
  std::size_t max_trans_elems = 0;
  for (const auto &s : slices_) {
    metas.push_back({s.name, s.pth_shape, /*fp16=*/false, /*bf16=*/true});
    if (s.transposed_runtime)
      max_trans_elems = std::max(max_trans_elems, s.numel);
  }
  for (const auto &pt : passthrough_) {
    metas.push_back({pt.name, pt.pth_shape, /*fp16=*/false, /*bf16=*/true});
  }
  DeviceBuffer<bf16> trans_buf;
  if (max_trans_elems > 0)
    trans_buf.resize(max_trans_elems, "full PTH transpose scratch");

  llm_infer::write_pth_streaming(
      path, metas,
      [&](std::size_t idx, std::vector<std::uint8_t> &out) {
        if (idx >= slices_.size()) {
          const auto &pt = passthrough_[idx - slices_.size()];
          if (out.size() != pt.bf16_bytes.size())
            throw std::runtime_error("passthrough export size mismatch: " +
                                     pt.name);
          std::memcpy(out.data(), pt.bf16_bytes.data(), pt.bf16_bytes.size());
          return;
        }
        const auto &s = slices_[idx];
        const bf16 *src = weights_bf16_.p + s.offset;
        if (s.transposed_runtime) {
          transpose_bf16(s.runtime_rows, s.runtime_cols, src, trans_buf.p);
          src = trans_buf.p;
        }
        gpu_check(cudaMemcpy(out.data(), src, s.numel * sizeof(bf16),
                             cudaMemcpyDeviceToHost),
                  "download BF16 tensor for PTH export");
      });
}

void FullTrainer::save_rank_optim(const std::string &tmp_dir) const {
  std::filesystem::create_directories(tmp_dir);
  const auto opt_path = std::filesystem::path(tmp_dir) /
                        ("optim-rank" + std::to_string(cfg_.dp_rank) + ".bin");
  std::ofstream os(opt_path, std::ios::binary | std::ios::trunc);
  if (!os)
    throw std::runtime_error("failed to create " + opt_path.string());
  OptimFileHeader hdr{};
  std::memcpy(hdr.magic, kOptimMagic, 8);
  hdr.version = kOptimFormatVersion;
  hdr.dp_rank = static_cast<std::uint32_t>(cfg_.dp_rank);
  hdr.dp_world_size = static_cast<std::uint32_t>(cfg_.dp_world_size);
  hdr.shard_elems = static_cast<std::uint64_t>(total_shard_elems_);
  os.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  write_device_f32_streamed(os, master_shard_f32_.p, total_shard_elems_,
                            stream_);
  write_device_f32_streamed(os, m_shard_f32_.p, total_shard_elems_, stream_);
  write_device_f32_streamed(os, v_shard_f32_.p, total_shard_elems_, stream_);
  os.flush();
  if (!os)
    throw std::runtime_error("failed flushing " + opt_path.string());
}

void FullTrainer::save_primary_meta(const std::string &tmp_dir,
                                    std::uint64_t step, int epoch,
                                    std::uint64_t row,
                                    const Json::Value *extra_meta) const {
  std::filesystem::create_directories(tmp_dir);
  const auto model_path =
      (std::filesystem::path(tmp_dir) / "model.pth").string();
  export_model(model_path);

  Json::Value cfg = config_;
  if (planned_steps_override_ > 0)
    cfg["planned_steps"] = Json::UInt64(planned_steps_override_);
  Json::Value m(Json::objectValue);
  m["kind"] = "full_training_checkpoint";
  m["format_version"] = 1;
  m["config"] = cfg;
  m["dp_world_size"] = cfg_.dp_world_size;
  m["total_params"] = Json::UInt64(total_raw_params_);
  m["total_shard_elems"] = Json::UInt64(total_shard_elems_);
  m["step"] = Json::UInt64(step);
  m["epoch"] = epoch;
  m["row"] = Json::UInt64(row);
  if (extra_meta && !extra_meta->isNull())
    m["session"] = *extra_meta;
  const auto meta_path = std::filesystem::path(tmp_dir) / "checkpoint.json";
  std::ofstream f(meta_path, std::ios::trunc);
  f << m;
  if (!f)
    throw std::runtime_error("failed writing " + meta_path.string());
}

void FullTrainer::resume(const std::string &dir, std::uint64_t &step,
                         int &epoch, std::uint64_t &row,
                         Json::Value *out_extra_meta) {
  Json::Value m;
  std::ifstream mf(std::filesystem::path(dir) / "checkpoint.json");
  if (!mf)
    throw std::runtime_error("full resume requires a checkpoint directory: " +
                             dir);
  mf >> m;
  if (m["kind"] != "full_training_checkpoint" || m["format_version"] != 1 ||
      m["config"]["training_dtype"] != "bfloat16" ||
      !rwkv_bf16_miss::checkpoint_config_matches(m["config"], config_))
    throw std::runtime_error(
        "full resume requires a matching BF16 full_training_checkpoint/config");
  if (m["dp_world_size"].asInt() != cfg_.dp_world_size ||
      m["total_shard_elems"].asUInt64() != total_shard_elems_)
    throw std::runtime_error(
        "full resume requires matching DP world size and model layout");

  const auto opt_path = std::filesystem::path(dir) /
                        ("optim-rank" + std::to_string(cfg_.dp_rank) + ".bin");
  std::ifstream is(opt_path, std::ios::binary);
  if (!is)
    throw std::runtime_error("missing optimizer shard for rank: " +
                             opt_path.string());
  OptimFileHeader hdr{};
  is.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!is || std::memcmp(hdr.magic, kOptimMagic, 8) != 0 ||
      hdr.version != kOptimFormatVersion ||
      static_cast<int>(hdr.dp_rank) != cfg_.dp_rank ||
      static_cast<int>(hdr.dp_world_size) != cfg_.dp_world_size ||
      hdr.shard_elems != total_shard_elems_)
    throw std::runtime_error("corrupt or mismatched optimizer shard: " +
                             opt_path.string());

  read_device_f32_streamed(is, master_shard_f32_.p, total_shard_elems_,
                           stream_);
  read_device_f32_streamed(is, m_shard_f32_.p, total_shard_elems_, stream_);
  read_device_f32_streamed(is, v_shard_f32_.p, total_shard_elems_, stream_);
  sync_owned_bf16_from_master();
  zero_gradient();
  gpu_check(cudaStreamSynchronize(stream_), "sync full resume");

  step = m["step"].asUInt64();
  epoch = m["epoch"].asInt();
  row = m["row"].asUInt64();
  if (m["config"].isObject() && m["config"].isMember("planned_steps"))
    planned_steps_override_ = m["config"]["planned_steps"].asUInt64();
  if (out_extra_meta)
    *out_extra_meta = m.get("session", Json::Value(Json::nullValue));
}

std::vector<float> FullTrainer::download_grad_f32(const std::string &name,
                                                  bool untranspose) const {
  for (const auto &s : slices_) {
    if (s.name != name)
      continue;
    std::vector<float> host(s.numel);
    gpu_check(cudaMemcpyAsync(host.data(), grad_f32_.p + s.offset,
                              s.numel * sizeof(float), cudaMemcpyDeviceToHost,
                              stream_),
              "download full grad f32");
    gpu_check(cudaStreamSynchronize(stream_), "download full grad f32 sync");
    if (untranspose && s.transposed_runtime) {
      std::vector<float> tr(s.numel);
      for (int r = 0; r < s.runtime_rows; ++r)
        for (int c = 0; c < s.runtime_cols; ++c)
          tr[static_cast<std::size_t>(c) * s.runtime_rows + r] =
              host[static_cast<std::size_t>(r) * s.runtime_cols + c];
      return tr;
    }
    return host;
  }
  throw std::invalid_argument("unknown full parameter name: " + name);
}

} // namespace rwkv_bf16_training
