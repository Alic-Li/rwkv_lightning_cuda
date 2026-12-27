#include "forward.hpp"
#include "mtp_attention.vk.hpp"
#include "mtp_config.hpp"
#include "mtp_kernels.vk.hpp"
#include "rwkv/runtime/mtp_adaptive.hpp"
#include "rwkv/vulkan/w8a16.hpp"
#include "rwkv7_fast_v4_kernels.vk.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace rwkv7_server::modeling {

struct MtpWeights {
  using Buffer = DeviceBuffer<half>;
  struct Norm {
    Buffer weight, bias;
  };
  struct W8Matrix {
    DeviceBuffer<std::int8_t> i8;
    DeviceBuffer<half> scale;
  };
  int depth = mtp::DefaultDepth;  // proposals reserved per sweep
  int draft = mtp::DefaultDepth;  // longest drafted proposal
  float min_confidence = 0;
  int copy_match = 0;
  bool use_w8 = false;
  bool use_sparse_value = false;
  int effective_depth(int batch_size) const {
    return rwkv7_server::mtp::effective_depth(batch_size, depth, draft, min_confidence);
  }
  mutable std::mutex idle_mu;
  mutable std::shared_ptr<void> idle;
  bool stats = false;
  Norm hidden, tap0, tap1, embedding, recurrent, output, ln0, ln1, ln2;
  Buffer fusion, projection, depth_bias;
  Buffer q, k, v, gate, out, q_norm, k_norm;
  Buffer mix, key, value, value_kn, head;
  W8Matrix fusion_w8, projection_w8, q_w8, k_w8, v_w8, gate_w8, out_w8, key_w8, value_w8, head_w8;
  DeviceBuffer<std::int32_t> ids;
};

namespace mtp {
namespace {
constexpr float Eps = 1.e-5f;
}  // namespace

class Drafter {
 public:
  Drafter(const VulkanWeights& main, const MtpWeights& weights, int batch_);
  ~Drafter();
  void reset();
  void propose(cudaStream_t stream, const half* features, int width,
               const std::vector<int>& accepted, const std::vector<int64_t>& input,
               std::vector<std::vector<int64_t>>& drafts, int limit, float min_confidence);

 private:
  void block(int width, int depth, const std::int32_t* input, std::int32_t* next,
             const half* features, int stride, float* confidence = nullptr);
  const MtpWeights& m;
  const half* embedding;
  const bool coop_f16;
  const int batch;
  const int max_depth;
  std::vector<int> positions;
  cudaStream_t stream = nullptr;
  DeviceBuffer<half> keys, values, shift, hidden, sparse_partials;
  DeviceBuffer<std::int32_t> tokens;
  DeviceBuffer<unsigned char> lt_ws;
  PinnedHostBuffer host;
  HalfArena scratch;
};

Drafter::Drafter(const VulkanWeights& main, const MtpWeights& weights, int batch_)
    : m(weights),
      embedding(reinterpret_cast<const half*>(main.gpu_emb_ln0_f16.p)),
      coop_f16(main.coop_f16),
      batch(batch_),
      max_depth(weights.effective_depth(batch_)),
      positions(batch) {
  keys.resize(static_cast<std::size_t>(batch) * CacheSize, "MTP keys");
  values.resize(static_cast<std::size_t>(batch) * CacheSize, "MTP values");
  shift.resize(static_cast<std::size_t>(batch) * 2 * C, "MTP shift");
  hidden.resize(static_cast<std::size_t>(batch) * C, "MTP hidden");
  tokens.resize(static_cast<std::size_t>(batch) * (3 * max_depth + 4), "MTP tokens");
  host.resize(tokens.n * sizeof(std::int32_t));
  // Per-row buffers for fusion, projections, attention and ChannelMix.
  constexpr int per_row = 20 * C + (3 * H + 2 * KV) * D + ScratchPerRow;
  scratch.allocate(static_cast<std::size_t>(batch) * ((max_depth + 1) * per_row + 7 * C + DraftVocab));
  if (batch == 1 && m.use_sparse_value) {
    sparse_partials.resize(static_cast<std::size_t>(64) * C, "MTP sparse partials");
  }
  if (m.use_w8) {
    lt_ws.resize(4u << 20, "MTP W8 workspace");
  }
  keys.zero("zero MTP keys");
  values.zero("zero MTP values");
  shift.zero("zero MTP shift");
}

Drafter::~Drafter() = default;

void Drafter::reset() {
  std::fill(positions.begin(), positions.end(), 0);
  keys.zero("clear MTP keys");
  values.zero("clear MTP values");
  shift.zero("clear MTP shift");
}

void Drafter::block(int width, int depth, const std::int32_t* input, std::int32_t* next,
                    const half* features, int stride, float* confidence) {
  const int n = batch * width;
  auto norm = [&](const MtpWeights::Norm& params, const half* x, half* out, int rows) {
    rwkv7_v3a_layer_norm_f16_launch(stream, rows, C, x, params.weight.p, params.bias.p, out, Eps);
  };
  auto linear = [&](const MtpWeights::Buffer& weight, const MtpWeights::W8Matrix& w8,
                    int rows, int in, int out, const half* x, half* y) {
    if (m.use_w8) {
      rwkv7_w8a16_linear_launch(stream, rows, in, out, x, w8.i8.p, w8.scale.p,
                                W8BLayout::NK, y, lt_ws.p, lt_ws.n);
    } else {
      rwkv7_v3a_linear_f16_orig_launch(stream, rows, in, out, x, weight.p, y);
    }
  };

  scratch.off = 0;
  auto take = [&](int count) { return scratch.take(static_cast<std::size_t>(count), "MTP block"); };
  auto rows = [&](int channels) { return take(n * channels); };

  half* emb = rows(C);
  half* pairs = rows(2 * C);
  half* u = rows(C);
  rwkv7_v4_gather_emb_f16_launch(stream, n, C, input, embedding, emb);
  if (depth == 0) {
    half* planes = rows(3 * C);
    half* fuse = rows(3 * C);
    norm(m.hidden, features, planes, n);
    norm(m.tap0, features + static_cast<std::size_t>(stride) * C, planes + static_cast<std::size_t>(n) * C, n);
    norm(m.tap1, features + static_cast<std::size_t>(2 * stride) * C, planes + static_cast<std::size_t>(2 * n) * C, n);
    interleave_launch(stream, planes, fuse, n, 3);
    linear(m.fusion, m.fusion_w8, n, 3 * C, C, fuse, u);
  } else {
    norm(m.recurrent, hidden.p, u, n);
  }

  half* normalized = rows(2 * C);
  check_cuda(
      cudaMemcpyAsync(normalized, u, static_cast<std::size_t>(n) * C * sizeof(half),
                      cudaMemcpyDeviceToDevice, stream),
      "MTP pair");
  norm(m.embedding, emb, normalized + static_cast<std::size_t>(n) * C, n);
  interleave_launch(stream, normalized, pairs, n, 2);

  half* proj = rows(C);
  half* biased = rows(C);
  half* x = rows(C);
  half* xl = rows(C);
  linear(m.projection, m.projection_w8, n, 2 * C, C, pairs, proj);
  rwkv7_add_vec_launch(stream, C, proj, m.depth_bias.p + static_cast<std::size_t>(depth) * C,
                       biased, static_cast<long long>(n) * C);
  norm(m.ln0, biased, x, n);
  norm(m.ln1, x, xl, n);

  half* q = rows(H * D);
  half* k = rows(KV * D);
  half* v = rows(KV * D);
  half* gate = rows(H * D);
  linear(m.q, m.q_w8, n, C, H * D, xl, q);
  linear(m.k, m.k_w8, n, C, KV * D, xl, k);
  linear(m.v, m.v_w8, n, C, KV * D, xl, v);
  linear(m.gate, m.gate_w8, n, C, H * D, xl, gate);

  half* y = rows(H * D);
  mtp::attention(stream, width, depth ? depth - 1 : 0, q, k, v, m.q_norm.p, m.k_norm.p,
                 gate, keys.p, values.p, y, scratch, batch, tokens.p + (depth ? batch : 0));

  half* att = rows(C);
  half* res = rows(C);
  half* ln2 = rows(C);
  half* mixed = rows(C);
  linear(m.out, m.out_w8, n, H * D, C, y, att);
  rwkv7_v3a_add_layer_norm_f16_launch(stream, n, C, x, att, m.ln2.weight.p, m.ln2.bias.p,
                                      res, ln2, Eps);
  rwkv7_cmix_mix_launch(stream, batch, width, C, ln2,
                        shift.p + (depth ? static_cast<std::size_t>(batch) * C : 0),
                        m.mix.p, mixed);
  if (width > 1) {
    half* last_mix = take(batch * C);
    half* last_res = take(batch * C);
    select_last_launch(stream, batch, width, tokens.p + 2 * batch, ln2, mixed, res,
                       shift.p, last_mix, last_res);
    mixed = last_mix;
    res = last_res;
  }

  half* ff = take(batch * 4 * C);
  half* down = take(batch * C);
  half* logits = take(batch * DraftVocab);
  linear(m.key, m.key_w8, batch, C, 4 * C, mixed, ff);
  if (batch == 1 && m.use_sparse_value) {
    rwkv7_cmix_sparse_down_relu_one_launch(stream, C, 4 * C, ff, m.value_kn.p, down,
                                           coop_f16, nullptr, sparse_partials.p);
  } else {
    rwkv7_relu_square_launch(stream, ff, ff, static_cast<long long>(batch) * 4 * C);
    if (batch == 1 && !m.use_w8) {
      draft_down_launch(stream, ff, m.value.p, down);
    } else {
      linear(m.value, m.value_w8, batch, 4 * C, C, ff, down);
    }
  }
  rwkv7_v3a_add_last_layer_norm_f16_launch(stream, batch, 1, C, res, down,
                                           m.output.weight.p, m.output.bias.p, hidden.p, Eps);
  linear(m.head, m.head_w8, batch, C, DraftVocab, hidden.p, logits);
  if (confidence) {
    pick_confident_launch(stream, logits, m.ids.p, next, confidence);
  } else {
    pick_launch(stream, batch, logits, m.ids.p, next);
  }
  check_cuda(cudaGetLastError(), "MTP draft block");
}

void Drafter::propose(cudaStream_t verification_stream, const half* features, int width,
                      const std::vector<int>& accepted, const std::vector<int64_t>& input,
                      std::vector<std::vector<int64_t>>& drafts, int limit, float min_confidence) {
  stream = verification_stream;
  auto* ids = reinterpret_cast<std::int32_t*>(host.p);
  // Keep the full tap stride for a rectangular batch. Single-row decoding
  // can skip the padded suffix without gathering the feature planes.
  const int n = (batch == 1) ? (accepted[0] + 1) : width;
  for (int b = 0; b < batch; ++b) {
    ids[b] = positions[b];
    positions[b] += accepted[b] + 1;
    ids[batch + b] = positions[b];
    ids[2 * batch + b] = accepted[b];
    auto* row = ids + 3 * batch + b * n;
    std::copy_n(drafts[b].begin(), accepted[b], row);
    row[accepted[b]] = static_cast<std::int32_t>(input[b]);
    std::fill(row + accepted[b] + 1, row + n, 0);
  }

  auto* out = tokens.p + batch * (max_depth + 4);
  check_cuda(
      cudaMemcpyAsync(tokens.p, ids, static_cast<std::size_t>(batch) * (3 + n) * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice, stream),
      "MTP tokens");

  const bool adaptive = (batch == 1 && min_confidence > 0 && limit > 1);
  auto* confidence = reinterpret_cast<float*>(tokens.p + batch * (2 * max_depth + 4));
  block(n, 0, tokens.p + 3 * batch, out, features, batch * width, adaptive ? confidence : nullptr);

  if (limit > 1) {
    check_cuda(
        cudaMemcpyAsync(shift.p + static_cast<std::size_t>(batch) * C, shift.p,
                        static_cast<std::size_t>(batch) * C * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream),
        "MTP shift");
  }

  if (adaptive) {
    drafts[0].clear();
    auto* seen = reinterpret_cast<float*>(ids + 1);
    for (float joint = 1.0f; static_cast<int>(drafts[0].size()) < limit && joint >= min_confidence;) {
      const int d = static_cast<int>(drafts[0].size());
      if (d) block(1, d, out + d - 1, out + d, nullptr, 0, confidence + d);
      check_cuda(cudaMemcpyAsync(ids, out + d, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream),
                 "MTP draft");
      check_cuda(cudaMemcpyAsync(seen, confidence + d, sizeof(float), cudaMemcpyDeviceToHost, stream),
                 "MTP confidence");
      check_cuda(cudaStreamSynchronize(stream), "read MTP draft");
      drafts[0].push_back(ids[0]);
      joint *= *seen;
    }
    return;
  }

  for (int d = 1; d < limit; ++d) {
    block(1, d, out + (d - 1) * batch, out + d * batch, nullptr, 0, nullptr);
  }
  check_cuda(
      cudaMemcpyAsync(ids, out, static_cast<std::size_t>(batch) * limit * sizeof(std::int32_t),
                      cudaMemcpyDeviceToHost, stream),
      "MTP drafts");
  check_cuda(cudaStreamSynchronize(stream), "read MTP drafts");
  for (int b = 0; b < batch; ++b) {
    drafts[b].resize(limit);
    for (int d = 0; d < limit; ++d) {
      drafts[b][d] = ids[d * batch + b];
    }
  }
}

}  // namespace mtp
}  // namespace rwkv7_server::modeling
