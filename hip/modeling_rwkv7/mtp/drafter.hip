#include "drafter.hip.hpp"
#include "mtp_attention.hip.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#include <hipcub/block/block_reduce.hpp>

namespace rwkv7_server::modeling::mtp {
namespace {
constexpr float Eps = 1.e-5f;
// Two wave64s share a row of the 16384 -> 4096 draft FFN down projection.
// The two partials keep the long dot product in FP32 through the final sum.
__global__ void draft_down(const half* x, const half* weight, half* out) {
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int row = blockIdx.x;
  float sum = 0.f;
#pragma unroll 4
  for (int k = threadIdx.x * 8; k < 4 * C; k += 128 * 8) {
    const auto a = *reinterpret_cast<const Half8*>(x + k);
    const auto b = *reinterpret_cast<const Half8*>(weight + row * 4 * C + k);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(float(a[j]), float(b[j]), sum);
  }
#pragma unroll
  for (int d = 32; d; d >>= 1) sum += __shfl_down(sum, d, 64);
  __shared__ float other;
  if (threadIdx.x == 64) other = sum;
  __syncthreads();
  if (threadIdx.x == 0) out[row] = __float2half(sum + other);
}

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
  using Reduce = hipcub::BlockReduce<Best, 512>;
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

Drafter::Drafter(const HipWeights& main, const MtpWeights& weights, int batch_)
    : m(weights), embedding(reinterpret_cast<const half*>(main.gpu_emb_ln0_f16.p)),
      wave64(main.gfx90a), batch(batch_), positions(batch) {
  keys.resize(batch * CacheSize, "MTP keys");
  values.resize(batch * CacheSize, "MTP values");
  shift.resize(batch * 2 * C, "MTP shift");
  hidden.resize(batch * C, "MTP hidden");
  tokens.resize(batch * (2 * m.depth + 4), "MTP tokens");
  host.resize(tokens.n * sizeof(int32_t));
  // Per-row buffers for fusion, projections, attention and ChannelMix.
  constexpr int per_row = 20 * C + (3 * H + 2 * KV) * D + ScratchPerRow;
  scratch.allocate(batch * ((m.depth + 1) * per_row + 7 * C + DraftVocab));
  keys.zero("zero MTP keys");
  values.zero("zero MTP values");
  shift.zero("zero MTP shift");
}

void Drafter::block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
                    int stride) {
  const int n = batch * width;
  auto norm = [&](const MtpWeights::Norm& params, const half* x, half* out, int rows) {
    rwkv7_v3a_layer_norm_f16_launch(stream, rows, C, x, params.weight.p, params.bias.p, out, Eps);
  };
  auto linear = [&](const MtpWeights::Buffer& weight, int rows, int in, int out, const half* x, half* y) {
    if (wave64 && rows == 1)
      rwkv7_v3a_linear_wave64_f16_launch(stream, rows, in, out, x, weight.p, y);
    else
      rwkv7_v3a_linear_f16_orig_launch(stream, rows, in, out, x, weight.p, y);
  };
  scratch.off = 0;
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
    norm(m.recurrent, hidden.p, u, n);
  }
  half* normalized = rows(2 * C);
  check_hip(hipMemcpyAsync(normalized, u, n * C * sizeof(half), hipMemcpyDeviceToDevice, stream),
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
  mtp::attention(stream, width, depth ? depth - 1 : 0, q, k, v, m.q_norm.p, m.k_norm.p, gate, keys.p, values.p, y, scratch,
                 batch, tokens.p + (depth ? batch : 0));

  half *att = rows(C), *res = rows(C), *ln2 = rows(C), *mixed = rows(C);
  linear(m.out, n, H * D, C, y, att);
  rwkv7_v3a_add_layer_norm_f16_launch(stream, n, C, x, att, m.ln2.weight.p, m.ln2.bias.p, res, ln2, Eps);
  rwkv7_cmix_mix_launch(stream, batch, width, C, ln2, shift.p + (depth ? batch * C : 0), m.mix.p, mixed);
  if (width > 1) {
    half *last_mix = take(batch * C), *last_res = take(batch * C);
    select_last<<<batch, 256, 0, stream>>>(width, tokens.p + 2 * batch, ln2, mixed, res,
                                          shift.p, last_mix, last_res);
    mixed = last_mix;
    res = last_res;
  }
  half *ff = take(batch * 4 * C), *down = take(batch * C), *logits = take(batch * DraftVocab);
  linear(m.key, batch, C, 4 * C, mixed, ff);
  rwkv7_relu_square_launch(stream, ff, ff, batch * 4 * C);
  if (wave64 && batch == 1)
    draft_down<<<C, 128, 0, stream>>>(ff, m.value.p, down);
  else
    linear(m.value, batch, 4 * C, C, ff, down);
  rwkv7_v3a_add_last_layer_norm_f16_launch(stream, batch, 1, C, res, down, m.output.weight.p,
                                           m.output.bias.p, hidden.p, Eps);
  linear(m.head, batch, C, DraftVocab, hidden.p, logits);
  pick<<<batch, 512, 0, stream>>>(logits, m.ids.p, next);
  check_hip(hipGetLastError(), "MTP draft block");
}

void Drafter::propose(hipStream_t verification_stream, const half* features, int width,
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
  auto* out = tokens.p + batch * (m.depth + 4);
  check_hip(hipMemcpyAsync(tokens.p, ids, batch * (3 + n) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream), "MTP tokens");
  block(n, 0, tokens.p + 3 * batch, out, features, batch * width);
  if (m.depth > 1)
    check_hip(hipMemcpyAsync(shift.p + batch * C, shift.p, batch * C * sizeof(half),
                               hipMemcpyDeviceToDevice, stream), "MTP shift");
  for (int d = 1; d < m.depth; ++d)
    block(1, d, out + (d - 1) * batch, out + d * batch, nullptr, 0);
  check_hip(hipMemcpyAsync(ids, out, batch * m.depth * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
             "MTP drafts");
  check_hip(hipStreamSynchronize(stream), "read MTP drafts");
  for (int b = 0; b < batch; ++b) {
    drafts[b].resize(m.depth);
    for (int d = 0; d < m.depth; ++d) drafts[b][d] = ids[d * batch + b];
  }
}
}  // namespace rwkv7_server::modeling::mtp
