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
  using Reduce = hipcub::BlockReduce<Best, 512>;
  __shared__ typename Reduce::TempStorage tmp;
  Best best{-INFINITY, 0};
  for (int i = threadIdx.x; i < DraftVocab; i += 512) best = Pick{}(best, Best{__half2float(logits[i]), i});
  best = Reduce(tmp).Reduce(best, Pick{});
  if (!threadIdx.x) *token = ids[best.index];
}

}  // namespace

Drafter::Drafter(const HipWeights& main, const MtpWeights& weights)
    : m(weights), embedding(reinterpret_cast<const half*>(main.gpu_emb_ln0_f16.p)), wave64(main.gfx90a) {
  keys.resize(CacheSize, "MTP keys");
  values.resize(CacheSize, "MTP values");
  shift.resize(2 * C, "MTP shift");
  hidden.resize(C, "MTP hidden");
  tokens.resize(2 * m.depth + 1, "MTP tokens");
  host.resize((m.depth + 1) * sizeof(int32_t));
  // Per-row buffers for fusion, projections, attention and ChannelMix.
  constexpr int per_row = 15 * C + (3 * H + 2 * KV) * D + ScratchPerRow;
  scratch.allocate((m.depth + 1) * per_row + 5 * C + DraftVocab);
  keys.zero("zero MTP keys");
  values.zero("zero MTP values");
  shift.zero("zero MTP shift");
}

void Drafter::block(int n, int depth, int pos, const int32_t* input, int32_t* next, const half* features,
                    int width) {
  auto norm = [&](const MtpWeights::Norm& params, const half* x, half* out, int rows = 1) {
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
    // The tap stride is the full verification width, not the accepted count.
    half* fuse = rows(3 * C);
    for (int i = 0; i < n; ++i) {
      norm(m.hidden, features + i * C, fuse + 3 * i * C);
      norm(m.tap0, features + (width + i) * C, fuse + (3 * i + 1) * C);
      norm(m.tap1, features + (2 * width + i) * C, fuse + (3 * i + 2) * C);
    }
    linear(m.fusion, n, 3 * C, C, fuse, u);
  } else {
    norm(m.recurrent, hidden.p, u);
  }
  for (int i = 0; i < n; ++i) {
    check_hip(
        hipMemcpyAsync(pairs + 2 * i * C, u + i * C, C * sizeof(half), hipMemcpyDeviceToDevice, stream),
        "MTP pair");
    norm(m.embedding, emb + i * C, pairs + (2 * i + 1) * C);
  }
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
  mtp::attention(stream, n, pos, q, k, v, m.q_norm.p, m.k_norm.p, gate, keys.p, values.p, y, scratch);

  half *att = rows(C), *res = rows(C), *ln2 = rows(C), *mixed = rows(C);
  linear(m.out, n, H * D, C, y, att);
  rwkv7_v3a_add_layer_norm_f16_launch(stream, n, C, x, att, m.ln2.weight.p, m.ln2.bias.p, res, ln2, Eps);
  rwkv7_cmix_mix_launch(stream, 1, n, C, ln2, shift.p + (depth ? C : 0), m.mix.p, mixed);
  // Previous committed rows contribute KV and shift only. Only the last
  // row needs the two large channel-mix projections and draft head.
  half *ff = take(4 * C), *down = take(C), *logits = take(DraftVocab);
  linear(m.key, 1, C, 4 * C, mixed + (n - 1) * C, ff);
  rwkv7_relu_square_launch(stream, ff, ff, 4 * C);
  if (wave64)
    draft_down<<<C, 128, 0, stream>>>(ff, m.value.p, down);
  else
    linear(m.value, 1, 4 * C, C, ff, down);
  rwkv7_v3a_add_last_layer_norm_f16_launch(stream, 1, 1, C, res + (n - 1) * C, down, m.output.weight.p,
                                           m.output.bias.p, hidden.p, Eps);
  linear(m.head, 1, C, DraftVocab, hidden.p, logits);
  pick<<<1, 512, 0, stream>>>(logits, m.ids.p, next);
  check_hip(hipGetLastError(), "MTP draft block");
}

void Drafter::propose(hipStream_t verification_stream, const half* features, int width, int accepted,
                      int token, std::vector<int64_t>& drafts) {
  stream = verification_stream;
  auto* ids = reinterpret_cast<int32_t*>(host.p);
  std::copy_n(drafts.begin(), accepted, ids);
  ids[accepted] = token;
  const int n = accepted + 1;
  auto* out = tokens.p + m.depth + 1;
  check_hip(hipMemcpyAsync(tokens.p, ids, n * sizeof(int32_t), hipMemcpyHostToDevice, stream),
             "MTP tokens");
  block(n, 0, position, tokens.p, out, features, width);
  position += n;
  if (m.depth > 1)
    check_hip(hipMemcpyAsync(shift.p + C, shift.p, C * sizeof(half), hipMemcpyDeviceToDevice, stream),
               "MTP shift");
  for (int d = 1; d < m.depth; ++d) block(1, d, position + d - 1, out + d - 1, out + d, nullptr, 0);
  check_hip(hipMemcpyAsync(ids, out, m.depth * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
             "MTP drafts");
  check_hip(hipStreamSynchronize(stream), "read MTP drafts");
  drafts.assign(ids, ids + m.depth);
}
}  // namespace rwkv7_server::modeling::mtp
