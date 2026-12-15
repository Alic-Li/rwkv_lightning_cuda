#include "mtp.hpp"
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace mtp_train {
namespace {
constexpr int Threads = 128;
using Reduce = cub::BlockReduce<float, Threads>;

__device__ float warp_sum(float x) {
  for (int s = 16; s; s /= 2)
    x += __shfl_xor_sync(0xffffffff, x, s);
  return x;
}

// Depth d at anchor t sees depth 0 through t, then the d temporary
// keys belonging to t. No draft can read a different anchor's future.
__device__ int offset(int anchor, int pos, int h) {
  return (min(anchor, pos) * KV + h / Group) * D;
}

template <bool Backward>
__global__ void sliding_attention(int depth, Branch branch, Tensor q,
                                  Tensor gate, Tensor y, float *probs,
                                  const PackedRow *layout) {
  const int t = blockIdx.x / H, h = blockIdx.x % H;
  const int c = threadIdx.x, lane = c % 32, warp = c / 32;
  const int begin = max(layout ? layout[t].begin : 0, t + depth + 1 - Window);
  const int len = t + depth + 1 - begin;
  const int base = blockIdx.x * D;
  probs += blockIdx.x * Window;
  __shared__ float score[Window], dy[D], scalar;
  __shared__ typename Reduce::TempStorage tmp;
  const float sigmoid = 1.f / (1.f + expf(-to_float(gate.x[base + c])));
  if constexpr (Backward) {
    dy[c] = y.g[base + c] * sigmoid;
    __syncthreads();
  }
  // One warp per visible dot product. In backward score holds dP.
  for (int i = warp; i < len; i += Threads / 32) {
    int pos = begin + i, d = max(0, pos - t);
    auto src = Backward ? branch.value[d].x : branch.key[d].x;
    int j = offset(t, pos, h);
    float dot = 0;
#pragma unroll
    for (int k = lane; k < D; k += 32)
      dot +=
          to_float(src[j + k]) * (Backward ? dy[k] : to_float(q.x[base + k]));
    dot = warp_sum(dot);
    if (!lane)
      score[i] = dot;
  }
  __syncthreads();
  if constexpr (!Backward) {
    float mx = -CUDART_INF_F;
    for (int i = c; i < len; i += Threads)
      mx = fmaxf(mx, score[i]);
    mx = Reduce(tmp).Reduce(mx, [](float a, float b) { return fmaxf(a, b); });
    if (!c)
      scalar = mx;
    __syncthreads();
    float den = 0;
    for (int i = c; i < len; i += Threads) {
      score[i] = expf((score[i] - scalar) * rsqrtf(float(D)));
      den += score[i];
    }
    den = Reduce(tmp).Sum(den);
    __syncthreads();
    if (!c)
      scalar = 1.f / den;
    __syncthreads();
    for (int i = c; i < len; i += Threads)
      probs[i] = score[i] * scalar;
  } else {
    float dot = 0;
    for (int i = c; i < len; i += Threads)
      dot += probs[i] * score[i];
    dot = Reduce(tmp).Sum(dot);
    if (!c)
      scalar = dot;
    __syncthreads();
    for (int i = c; i < len; i += Threads)
      score[i] = probs[i] * (score[i] - scalar) * rsqrtf(float(D));
  }
  __syncthreads();
  float out = 0;
  [[maybe_unused]] float dq = 0;
  for (int i = 0; i < len; i++) {
    int pos = begin + i, d = max(0, pos - t), j = offset(t, pos, h) + c;
    float p = probs[i];
    out += p * to_float(branch.value[d].x[j]);
    if constexpr (Backward) {
      dq += score[i] * to_float(branch.key[d].x[j]);
      atomicAdd(branch.key[d].g + j, score[i] * to_float(q.x[base + c]));
      atomicAdd(branch.value[d].g + j, p * dy[c]);
    }
  }
  if constexpr (Backward) {
    q.g[base + c] += dq;
    gate.g[base + c] += out * dy[c] * (1.f - sigmoid);
  } else
    y.x[base + c] = to_bf16(out * sigmoid);
}
} // namespace

void attend(bool backward, int rows, int depth, Branch branch, Tensor query,
            Tensor gate, Tensor output, float *probs, const PackedRow *layout) {
  if (backward)
    sliding_attention<true>
        <<<rows * H, Threads>>>(depth, branch, query, gate, output, probs, layout);
  else
    sliding_attention<false>
        <<<rows * H, Threads>>>(depth, branch, query, gate, output, probs, layout);
}
} // namespace mtp_train
