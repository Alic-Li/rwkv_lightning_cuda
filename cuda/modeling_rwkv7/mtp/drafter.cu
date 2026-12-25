#include "drafter.cuh"
#include "mtp_attention.cuh"
#include "mtp_kernels.cuh"
#include "rwkv7_fast_v4_kernels.cuh"
#include "sparse_ffn.cuh"
#include <algorithm>
#include <cstdlib>

namespace rwkv7_server::modeling::mtp {
namespace {
constexpr float Eps = 1.e-5f;
}  // namespace

Drafter::Drafter(const CudaWeights& main, const MtpWeights& weights, int batch_)
    : m(weights), embedding(reinterpret_cast<const half*>(main.gpu_emb_ln0_f16.p)),
      batch(batch_), max_depth(weights.effective_depth(batch_)), positions(batch) {
  taps.max_width = max_depth + 1;
  const std::size_t rows = std::size_t(batch) * taps.max_width;
  const std::size_t token_bytes = batch * (3 * max_depth + 4) * sizeof(int32_t);
  host.resize(token_bytes);

  // One fixed allocation per decoder. All sizes below count half elements.
  // Only the token array needs padding to keep the next region 256-byte aligned.
  constexpr std::size_t align = 256;
  static_assert(CacheSize * sizeof(half) % align == 0 && C * sizeof(half) % align == 0);
  const auto token_elems = (token_bytes + align - 1) / align * (align / sizeof(half));
  const auto persistent = batch * (2 * CacheSize + 3 * C) + 3 * rows * C + token_elems;
  constexpr int per_row = 20 * C + (3 * H + 2 * KV) * D + ScratchPerRow;
  const auto draft = rows * per_row + batch * (7 * C + DraftVocab);
  const auto shifts = 2 * Layers * rows * C;
  const auto deltas = Layers * rows * (C / HeadSize) * sizeof(Rwkv7WkvDelta) / sizeof(half);
  scratch.allocate(persistent + std::max(draft, shifts + deltas));
  keys = scratch.take(batch * CacheSize, "MTP keys");
  values = scratch.take(batch * CacheSize, "MTP values");
  shift = scratch.take(batch * 2 * C, "MTP shift");
  history_elements = scratch.off;
  check_cuda(cudaMemset(keys, 0, history_elements * sizeof(half)), "zero MTP KV and shift");
  const char* off = std::getenv("RWKV_MTP_DRAFT_GRAPHS");
  record = batch == 1 && !(off && *off == '0');
  hidden = scratch.take(batch * C, "MTP hidden");
  taps.features = scratch.take(3 * rows * C, "MTP features");
  tokens = reinterpret_cast<int32_t*>(scratch.take(token_elems, "MTP tokens"));

  // Prefix replay, drafting and the next verification run in order on the
  // same stream. Keep the graph addresses fixed while reusing the tail.
  scratch_begin = scratch.off;
  taps.shifts = scratch.take(shifts, "MTP shifts");
  taps.deltas = reinterpret_cast<Rwkv7WkvDelta*>(scratch.take(deltas, "MTP WKV deltas"));
  if (m.use_w8) {
    // Ensure scratch_begin is 16-byte aligned for W8A16 vectorized loads.
    scratch_begin = (scratch_begin + 7) & ~std::size_t(7);
    lt_ws.resize(4u << 20, "MTP W8 workspace");
  }
}

Drafter::~Drafter() {
  for (auto& [key, graph] : graphs)
    if (graph) cudaGraphExecDestroy(graph);
}

void Drafter::reset() {
  std::fill(positions.begin(), positions.end(), 0);
  check_cuda(cudaMemset(keys, 0, history_elements * sizeof(half)), "clear MTP KV and shift");
}

void Drafter::run_block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
                        int stride, float* confidence) {
  if (!record) return block(width, depth, input, next, features, stride, confidence);
  const std::uint64_t key = std::uint64_t(width) | std::uint64_t(depth) << 8 | std::uint64_t(stride) << 16 |
                            std::uint64_t(confidence != nullptr) << 40;
  auto [it, fresh] = graphs.try_emplace(key, nullptr);
  if (!it->second) {
    if (fresh) return block(width, depth, input, next, features, stride, confidence);  // first call: run it
    cudaGraph_t graph = nullptr;
    check_cuda(cudaStreamSynchronize(stream), "before recording MTP draft");
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "record MTP draft");
    block(width, depth, input, next, features, stride, confidence);
    check_cuda(cudaStreamEndCapture(stream, &graph), "recorded MTP draft");
    check_cuda(cudaGraphInstantiateWithFlags(&it->second, graph, 0), "prepare MTP draft graph");
    cudaGraphDestroy(graph);
  }
  check_cuda(cudaGraphLaunch(it->second, stream), "launch MTP draft graph");
}

void Drafter::block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
                    int stride, float* confidence) {
  const int n = batch * width;
  auto norm = [&](const MtpWeights::Norm& params, const half* x, half* out, int rows) {
    rwkv7_v3a_layer_norm_f16_launch(stream, rows, C, x, params.weight.p, params.bias.p, out, Eps);
  };
  auto linear = [&](const MtpWeights::Buffer& weight, const MtpWeights::W8Matrix& w8,
                    int rows, int in, int out, const half* x, half* y) {
    if (m.use_w8)
      rwkv7_w8a16_linear_launch(stream, rows, in, out, x, w8.i8.p, w8.scale.p,
                                w8.packed ? W8BLayout::PackedNK : W8BLayout::KN, y,
                                lt_ws.p, lt_ws.n);
    else
      rwkv7_v3a_linear_f16_orig_launch(stream, rows, in, out, x, weight.p, y);
  };
  scratch.off = scratch_begin;
  auto take = [&](int count) { return scratch.take(count, "MTP block"); };
  auto rows = [&](int channels) { return take(n * channels); };
  half* emb = rows(C);
  half* pairs = rows(2 * C);
  half* u = rows(C);
  rwkv7_v4_gather_emb_f16_launch(stream, n, C, input, embedding, emb);
  if (depth == 0) {
    half* planes = rows(3 * C);
    half* fuse = rows(3 * C);
    norm(m.hidden, features, planes, n);
    norm(m.tap0, features + stride * C, planes + n * C, n);
    norm(m.tap1, features + 2 * stride * C, planes + 2 * n * C, n);
    interleave_launch(stream, planes, fuse, n, 3);
    linear(m.fusion, m.fusion_w8, n, 3 * C, C, fuse, u);
  } else {
    norm(m.recurrent, hidden, u, n);
  }
  half* normalized = rows(2 * C);
  check_cuda(cudaMemcpyAsync(normalized, u, n * C * sizeof(half), cudaMemcpyDeviceToDevice, stream),
             "MTP pair");
  norm(m.embedding, emb, normalized + n * C, n);
  interleave_launch(stream, normalized, pairs, n, 2);
  half *proj = rows(C), *biased = rows(C), *x = rows(C), *xl = rows(C);
  linear(m.projection, m.projection_w8, n, 2 * C, C, pairs, proj);
  rwkv7_add_vec_launch(stream, C, proj, m.depth_bias.p + depth * C, biased, n * C);
  norm(m.ln0, biased, x, n);
  norm(m.ln1, x, xl, n);

  half *q = rows(H * D), *k = rows(KV * D), *v = rows(KV * D), *gate = rows(H * D);
  linear(m.q, m.q_w8, n, C, H * D, xl, q);
  linear(m.k, m.k_w8, n, C, KV * D, xl, k);
  linear(m.v, m.v_w8, n, C, KV * D, xl, v);
  linear(m.gate, m.gate_w8, n, C, H * D, xl, gate);
  half* y = rows(H * D);
  mtp::attention(stream, width, depth ? depth - 1 : 0, q, k, v, m.q_norm.p, m.k_norm.p, gate, keys, values, y, scratch,
                 batch, tokens + (depth ? batch : 0));

  half *att = rows(C), *res = rows(C), *ln2 = rows(C), *mixed = rows(C);
  linear(m.out, m.out_w8, n, H * D, C, y, att);
  rwkv7_v3a_add_layer_norm_f16_launch(stream, n, C, x, att, m.ln2.weight.p, m.ln2.bias.p, res, ln2, Eps);
  rwkv7_cmix_mix_launch(stream, batch, width, C, ln2, shift + (depth ? batch * C : 0), m.mix.p, mixed);
  if (width > 1) {
    half *last_mix = take(batch * C), *last_res = take(batch * C);
    select_last_launch(stream, batch, width, tokens + 2 * batch, ln2, mixed, res,
                       shift, last_mix, last_res);
    mixed = last_mix;
    res = last_res;
  }
  half *ff = take(batch * 4 * C), *down = take(batch * C), *logits = take(batch * DraftVocab);
  linear(m.key, m.key_w8, batch, C, 4 * C, mixed, ff);
  if (batch == 1 && m.use_sparse_value) {
    if (m.use_w8)
      rwkv7_cmix_sparse_down_relu_one_i8_launch(stream, C, 4 * C, ff, m.value_w8.i8.p, m.value_w8.scale.p, down);
    else
      rwkv7_cmix_sparse_down_relu_one_launch(stream, C, 4 * C, ff, m.value_kn.p, down);
  } else {
    rwkv7_relu_square_launch(stream, ff, ff, batch * 4 * C);
    linear(m.value, m.value_w8, batch, 4 * C, C, ff, down);
  }
  rwkv7_v3a_add_last_layer_norm_f16_launch(stream, batch, 1, C, res, down, m.output.weight.p,
                                           m.output.bias.p, hidden, Eps);
  linear(m.head, m.head_w8, batch, C, DraftVocab, hidden, logits);
  if (confidence)
    pick_confident_launch(stream, logits, m.ids.p, next, confidence);
  else
    pick_launch(stream, batch, logits, m.ids.p, next);
  check_cuda(cudaGetLastError(), "MTP draft block");
}

void Drafter::propose(cudaStream_t verification_stream, int width,
                      const std::vector<int>& accepted, const std::vector<int64_t>& input,
                      std::vector<std::vector<int64_t>>& drafts, int limit, float min_confidence) {
  stream = verification_stream;
  auto* ids = reinterpret_cast<int32_t*>(host.p);
  // Keep the full tap stride for a rectangular batch. Single-row decoding
  // can skip the padded suffix without gathering the feature planes.
  const int n = batch == 1 ? accepted[0] + 1 : width;
  for (int b = 0; b < batch; ++b) {
    ids[b] = positions[b];
    positions[b] += accepted[b] + 1;
    ids[batch + b] = positions[b];
    ids[2 * batch + b] = accepted[b];
    auto* row = ids + 3 * batch + b * n;
    std::copy_n(drafts[b].begin(), accepted[b], row);
    row[accepted[b]] = input[b];
    std::fill(row + accepted[b] + 1, row + n, 0);
  }
  auto* out = tokens + batch * (max_depth + 4);
  check_cuda(cudaMemcpyAsync(tokens, ids, batch * (3 + n) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream), "MTP tokens");
  const bool adaptive = batch == 1 && min_confidence > 0 && limit > 1;
  auto* confidence = reinterpret_cast<float*>(tokens + batch * (2 * max_depth + 4));
  run_block(n, 0, tokens + 3 * batch, out, taps.features, batch * width, adaptive ? confidence : nullptr);
  if (limit > 1)
    check_cuda(cudaMemcpyAsync(shift + batch * C, shift, batch * C * sizeof(half),
                               cudaMemcpyDeviceToDevice, stream), "MTP shift");
  if (adaptive) {
    // Decide after every token whether the next one is worth its time.
    drafts[0].clear();
    auto* seen = reinterpret_cast<float*>(ids + 1);
    for (float joint = 1; int(drafts[0].size()) < limit && joint >= min_confidence;) {
      const int d = int(drafts[0].size());
      if (d) run_block(1, d, out + d - 1, out + d, nullptr, 0, confidence + d);
      check_cuda(cudaMemcpyAsync(ids, out + d, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "MTP draft");
      check_cuda(cudaMemcpyAsync(seen, confidence + d, sizeof(float), cudaMemcpyDeviceToHost, stream),
                 "MTP confidence");
      check_cuda(cudaStreamSynchronize(stream), "read MTP draft");
      drafts[0].push_back(ids[0]);
      joint *= *seen;
    }
    return;
  }
  for (int d = 1; d < limit; ++d)
    run_block(1, d, out + (d - 1) * batch, out + d * batch, nullptr, 0, nullptr);
  check_cuda(cudaMemcpyAsync(ids, out, batch * limit * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
             "MTP drafts");
  check_cuda(cudaStreamSynchronize(stream), "read MTP drafts");
  for (int b = 0; b < batch; ++b) {
    drafts[b].resize(limit);
    for (int d = 0; d < limit; ++d) drafts[b][d] = ids[d * batch + b];
  }
}
}  // namespace rwkv7_server::modeling::mtp
