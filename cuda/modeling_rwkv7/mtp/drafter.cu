#include "drafter.cuh"
#include "mtp_attention.cuh"
#include "rwkv7_fast_v4_kernels.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace rwkv7_server::modeling::mtp {
namespace {
constexpr float Eps = 1.e-5f;
struct Best {
  float score;
  int index;
};
struct Pick {
  __device__ Best operator()(Best a, Best b) const {
    return (b.score > a.score || (b.score == a.score && b.index < a.index)) ? b : a;
  }
};

__global__ void pick(const half* logits, const int32_t* ids, int32_t* token) {
  logits += blockIdx.x * DraftVocab;
  token += blockIdx.x;
  using Reduce = cub::BlockReduce<Best, 512>;
  __shared__ typename Reduce::TempStorage tmp;
  Best best{-INFINITY, 0};
  for (int i = threadIdx.x; i < DraftVocab; i += 512) best = Pick{}(best, Best{__half2float(logits[i]), i});
  best = Reduce(tmp).Reduce(best, Pick{});
  if (!threadIdx.x) *token = ids[best.index];
}

// Convert [planes, rows, C] into the concatenated inputs of a projection.
__global__ void interleave(const half* src, half* dst, int rows, int planes) {
  int r = blockIdx.x, p = blockIdx.y;
  for (int i = threadIdx.x; i < C; i += blockDim.x)
    dst[(r * planes + p) * C + i] = src[(p * rows + r) * C + i];
}

// Depth zero may have a different committed length in each sequence. Future
// padding is masked in attention and must never become the next shift.
__global__ void select_last(int width, const int* accepted, const half* ln, const half* mixed,
                            const half* res, half* shift, half* last_mix, half* last_res) {
  int b = blockIdx.x, row = b * width + accepted[b];
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    shift[b * C + i] = ln[row * C + i];
    last_mix[b * C + i] = mixed[row * C + i];
    last_res[b * C + i] = res[row * C + i];
  }
}

}  // namespace

Drafter::Drafter(const CudaWeights& main, const MtpWeights& weights, int batch_)
    : m(weights), embedding(reinterpret_cast<const half*>(main.gpu_emb_ln0_f16.p)),
      batch(batch_), positions(batch) {
  taps.max_width = m.depth + 1;
  const std::size_t rows = std::size_t(batch) * taps.max_width;
  const std::size_t token_bytes = batch * (2 * m.depth + 4) * sizeof(int32_t);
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
  check_cuda(cudaMemset(keys, 0, scratch.off * sizeof(half)), "zero MTP KV and shift");
  hidden = scratch.take(batch * C, "MTP hidden");
  taps.features = scratch.take(3 * rows * C, "MTP features");
  tokens = reinterpret_cast<int32_t*>(scratch.take(token_elems, "MTP tokens"));

  // Prefix replay, drafting and the next verification run in order on the
  // same stream. Keep the graph addresses fixed while reusing the tail.
  scratch_begin = scratch.off;
  taps.shifts = scratch.take(shifts, "MTP shifts");
  taps.deltas = reinterpret_cast<Rwkv7WkvDelta*>(scratch.take(deltas, "MTP WKV deltas"));
}

void Drafter::block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
                    int stride) {
  const int n = batch * width;
  auto norm = [&](const MtpWeights::Norm& params, const half* x, half* out, int rows) {
    rwkv7_v3a_layer_norm_f16_launch(stream, rows, C, x, params.weight.p, params.bias.p, out, Eps);
  };
  auto linear = [&](const MtpWeights::Buffer& weight, int rows, int in, int out, const half* x, half* y) {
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
    interleave<<<dim3(n, 3), 256, 0, stream>>>(planes, fuse, n, 3);
    linear(m.fusion, n, 3 * C, C, fuse, u);
  } else {
    norm(m.recurrent, hidden, u, n);
  }
  half* normalized = rows(2 * C);
  check_cuda(cudaMemcpyAsync(normalized, u, n * C * sizeof(half), cudaMemcpyDeviceToDevice, stream),
             "MTP pair");
  norm(m.embedding, emb, normalized + n * C, n);
  interleave<<<dim3(n, 2), 256, 0, stream>>>(normalized, pairs, n, 2);
  half *proj = rows(C), *biased = rows(C), *x = rows(C), *xl = rows(C);
  linear(m.projection, n, 2 * C, C, pairs, proj);
  rwkv7_add_vec_launch(stream, C, proj, m.depth_bias.p + depth * C, biased, n * C);
  norm(m.ln0, biased, x, n);
  norm(m.ln1, x, xl, n);

  half *q = rows(H * D), *k = rows(KV * D), *v = rows(KV * D), *gate = rows(H * D);
  linear(m.q, n, C, H * D, xl, q);
  linear(m.k, n, C, KV * D, xl, k);
  linear(m.v, n, C, KV * D, xl, v);
  linear(m.gate, n, C, H * D, xl, gate);
  half* y = rows(H * D);
  mtp::attention(stream, width, depth ? depth - 1 : 0, q, k, v, m.q_norm.p, m.k_norm.p, gate, keys, values, y, scratch,
                 batch, tokens + (depth ? batch : 0));

  half *att = rows(C), *res = rows(C), *ln2 = rows(C), *mixed = rows(C);
  linear(m.out, n, H * D, C, y, att);
  rwkv7_v3a_add_layer_norm_f16_launch(stream, n, C, x, att, m.ln2.weight.p, m.ln2.bias.p, res, ln2, Eps);
  rwkv7_cmix_mix_launch(stream, batch, width, C, ln2, shift + (depth ? batch * C : 0), m.mix.p, mixed);
  if (width > 1) {
    half *last_mix = take(batch * C), *last_res = take(batch * C);
    select_last<<<batch, 256, 0, stream>>>(width, tokens + 2 * batch, ln2, mixed, res,
                                          shift, last_mix, last_res);
    mixed = last_mix;
    res = last_res;
  }
  half *ff = take(batch * 4 * C), *down = take(batch * C), *logits = take(batch * DraftVocab);
  linear(m.key, batch, C, 4 * C, mixed, ff);
  rwkv7_relu_square_launch(stream, ff, ff, batch * 4 * C);
  linear(m.value, batch, 4 * C, C, ff, down);
  rwkv7_v3a_add_last_layer_norm_f16_launch(stream, batch, 1, C, res, down, m.output.weight.p,
                                           m.output.bias.p, hidden, Eps);
  linear(m.head, batch, C, DraftVocab, hidden, logits);
  pick<<<batch, 512, 0, stream>>>(logits, m.ids.p, next);
  check_cuda(cudaGetLastError(), "MTP draft block");
}

void Drafter::propose(cudaStream_t verification_stream, int width,
                      const std::vector<int>& accepted, const std::vector<int64_t>& input,
                      std::vector<std::vector<int64_t>>& drafts) {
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
  auto* out = tokens + batch * (m.depth + 4);
  check_cuda(cudaMemcpyAsync(tokens, ids, batch * (3 + n) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream), "MTP tokens");
  block(n, 0, tokens + 3 * batch, out, taps.features, batch * width);
  if (m.depth > 1)
    check_cuda(cudaMemcpyAsync(shift + batch * C, shift, batch * C * sizeof(half),
                               cudaMemcpyDeviceToDevice, stream), "MTP shift");
  for (int d = 1; d < m.depth; ++d)
    block(1, d, out + (d - 1) * batch, out + d * batch, nullptr, 0);
  check_cuda(cudaMemcpyAsync(ids, out, batch * m.depth * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
             "MTP drafts");
  check_cuda(cudaStreamSynchronize(stream), "read MTP drafts");
  for (int b = 0; b < batch; ++b) {
    drafts[b].resize(m.depth);
    for (int d = 0; d < m.depth; ++d) drafts[b][d] = ids[d * batch + b];
  }
}
}  // namespace rwkv7_server::modeling::mtp
