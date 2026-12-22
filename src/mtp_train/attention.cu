#include "mtp.hpp"
#include <map>
#include <cmath>
#include <stdexcept>

namespace mtp_train {
namespace {

__device__ __forceinline__ float warp_sum32_bcast(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  return v;
}

template <int BlockThreads, int Slot>
__device__ __forceinline__ float block_sum_slot(float v) {
  static_assert(BlockThreads % 32 == 0 && BlockThreads <= 1024);
  constexpr int kWarps = BlockThreads / 32;
  __shared__ float partial[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  float acc = (threadIdx.x < kWarps) ? partial[lane] : 0.f;
  if (warp == 0) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0) partial[0] = acc;
  }
  __syncthreads();
  return partial[0];
}

template <int BlockThreads, int Slot>
__device__ __forceinline__ float block_max_slot(float v) {
  static_assert(BlockThreads % 32 == 0 && BlockThreads <= 1024);
  constexpr int kWarps = BlockThreads / 32;
  __shared__ float partial[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  float acc = (threadIdx.x < kWarps) ? partial[lane] : -INFINITY;
  if (warp == 0) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      acc = fmaxf(acc, __shfl_down_sync(0xffffffffu, acc, offset));
    if (lane == 0) partial[0] = acc;
  }
  __syncthreads();
  return partial[0];
}

float *default_backward_scratch(int rows) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
    throw std::runtime_error("MTP attention query device");
  static thread_local std::map<int, DeviceBuffer<float>> scratch_by_dev;
  auto &buf = scratch_by_dev[dev];
  const size_t need = attend_backward_scratch_elements(rows);
  if (buf.n < need)
    buf.resize(need, "MTP attention backward scratch");
  return buf.p;
}
constexpr int Threads = 128;

// Depth d at anchor t sees depth 0 through t, then the d temporary
// keys belonging to t. No draft can read a different anchor's future.
__device__ __forceinline__ size_t offset(int anchor, int pos, int h) {
  return (static_cast<size_t>(min(anchor, pos)) * KV + h / Group) * D;
}

__global__ void sliding_attention_forward(int depth, Branch branch, Tensor q,
                                          Tensor gate, Tensor y, float *probs,
                                          const PackedRow *layout) {
  const int t = blockIdx.x / H, h = blockIdx.x % H;
  const int c = threadIdx.x, lane = c & 31, warp = c >> 5;
  const int begin = max(layout ? layout[t].begin : 0, t + depth + 1 - Window);
  const int len = t + depth + 1 - begin;
  const size_t base = static_cast<size_t>(blockIdx.x) * D;
  probs += static_cast<size_t>(blockIdx.x) * Window;
  __shared__ float score[Window];
  const float sigmoid = 1.f / (1.f + expf(-to_float(gate.x[base + c])));
  // One warp per visible dot product.
  for (int i = warp; i < len; i += Threads / 32) {
    const int pos = begin + i, d = max(0, pos - t);
    const bf16 *src = branch.key[d].x;
    const size_t j = offset(t, pos, h);
    float dot = 0.f;
#pragma unroll
    for (int k = lane; k < D; k += 32)
      dot += to_float(src[j + k]) * to_float(q.x[base + k]);
    dot = warp_sum32_bcast(dot);
    if (!lane)
      score[i] = dot;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int i = c; i < len; i += Threads)
    mx = fmaxf(mx, score[i]);
  mx = block_max_slot<Threads, 0>(mx);
  float den = 0.f;
  for (int i = c; i < len; i += Threads) {
    score[i] = expf((score[i] - mx) * rsqrtf(float(D)));
    den += score[i];
  }
  const float inv_den = 1.f / block_sum_slot<Threads, 1>(den);
  for (int i = c; i < len; i += Threads)
    probs[i] = score[i] * inv_den;
  __syncthreads();
  float out = 0.f;
  for (int i = 0; i < len; ++i) {
    const int pos = begin + i, d = max(0, pos - t);
    out += probs[i] * to_float(branch.value[d].x[offset(t, pos, h) + c]);
  }
  y.x[base + c] = to_bf16(out * sigmoid);
}

// Pass 1 (per query head/anchor): computes dQ, dGate, scaled dY, and dScore
// with zero global atomics.
__global__ void sliding_attention_backward_q(int depth, Branch branch, Tensor q,
                                             Tensor gate, Tensor y,
                                             const float *__restrict__ probs,
                                             const PackedRow *layout,
                                             float *__restrict__ dscore,
                                             float *__restrict__ dy_scaled) {
  const int t = blockIdx.x / H, h = blockIdx.x % H;
  const int c = threadIdx.x, lane = c & 31, warp = c >> 5;
  const int begin = max(layout ? layout[t].begin : 0, t + depth + 1 - Window);
  const int len = t + depth + 1 - begin;
  const size_t base = static_cast<size_t>(blockIdx.x) * D;
  const float *probs_row = probs + static_cast<size_t>(blockIdx.x) * Window;
  float *dscore_row = dscore + static_cast<size_t>(blockIdx.x) * Window;
  __shared__ float score[Window], dy[D];
  const float sigmoid = 1.f / (1.f + expf(-to_float(gate.x[base + c])));
  const float dy_c = y.g[base + c] * sigmoid;
  dy[c] = dy_c;
  dy_scaled[base + c] = dy_c;
  __syncthreads();
  // One warp per visible dot product: score holds dP.
  for (int i = warp; i < len; i += Threads / 32) {
    const int pos = begin + i, d = max(0, pos - t);
    const bf16 *src = branch.value[d].x;
    const size_t j = offset(t, pos, h);
    float dot = 0.f;
#pragma unroll
    for (int k = lane; k < D; k += 32)
      dot += to_float(src[j + k]) * dy[k];
    dot = warp_sum32_bcast(dot);
    if (!lane)
      score[i] = dot;
  }
  __syncthreads();
  float dot = 0.f;
  for (int i = c; i < len; i += Threads)
    dot += probs_row[i] * score[i];
  dot = block_sum_slot<Threads, 0>(dot);
  const float inv_sqrt_d = rsqrtf(float(D));
  for (int i = c; i < len; i += Threads) {
    const float ds = probs_row[i] * (score[i] - dot) * inv_sqrt_d;
    score[i] = ds;
    dscore_row[i] = ds;
  }
  __syncthreads();
  float out = 0.f, dq = 0.f;
  for (int i = 0; i < len; ++i) {
    const int pos = begin + i, d = max(0, pos - t);
    const size_t j = offset(t, pos, h) + c;
    out += probs_row[i] * to_float(branch.value[d].x[j]);
    dq += score[i] * to_float(branch.key[d].x[j]);
  }
  q.g[base + c] += dq;
  gate.g[base + c] += out * dy_c * (1.f - sigmoid);
}

// Pass 2 (per KV position/head): gathers dK and dV across all attending
// anchors and GQA query heads into registers, eliminating all atomicAdds and
// guaranteeing deterministic accumulation order.
__global__ void sliding_attention_backward_kv(int rows, int depth, Branch branch,
                                              Tensor q,
                                              const float *__restrict__ probs,
                                              const float *__restrict__ dscore,
                                              const float *__restrict__ dy_scaled,
                                              const PackedRow *layout) {
  const int pos = blockIdx.x / KV, kvh = blockIdx.x % KV;
  const int c = threadIdx.x;
  const int doc_begin = layout ? layout[pos].begin : 0;
  const int t_end = min(rows, pos + Window - depth);
  auto accum_kv_heads = [&](int t, int i, float &dk, float &dv) {
#pragma unroll
    for (int g = 0; g < Group; ++g) {
      const size_t q_block = static_cast<size_t>(t) * H + kvh * Group + g;
      const size_t prob_idx = q_block * Window + i;
      const size_t q_off = q_block * D + c;
      dk += dscore[prob_idx] * to_float(q.x[q_off]);
      dv += probs[prob_idx] * dy_scaled[q_off];
    }
  };

  float dk0 = 0.f, dv0 = 0.f;
  for (int t = pos; t < t_end; ++t) {
    if (layout && layout[t].begin != doc_begin)
      break;
    const int begin_t = max(doc_begin, t + depth + 1 - Window);
    accum_kv_heads(t, pos - begin_t, dk0, dv0);
  }
  const size_t kv_off = (static_cast<size_t>(pos) * KV + kvh) * D + c;
  branch.key[0].g[kv_off] += dk0;
  branch.value[0].g[kv_off] += dv0;

  if (depth > 0) {
    const int begin_pos = max(doc_begin, pos + depth + 1 - Window);
    for (int d = 1; d <= depth; ++d) {
      float dkd = 0.f, dvd = 0.f;
      accum_kv_heads(pos, (pos + d) - begin_pos, dkd, dvd);
      branch.key[d].g[kv_off] += dkd;
      branch.value[d].g[kv_off] += dvd;
    }
  }
}
} // namespace

void attend(bool backward, int rows, int depth, Branch branch, Tensor query,
            Tensor gate, Tensor output, float *probs, const PackedRow *layout,
            float *backward_scratch) {
  if (rows <= 0)
    return;
  if (backward) {
    if (!backward_scratch)
      backward_scratch = default_backward_scratch(rows);
    float *dscore = backward_scratch;
    float *dy_scaled =
        backward_scratch + static_cast<size_t>(rows) * H * Window;
    sliding_attention_backward_q<<<rows * H, Threads>>>(
        depth, branch, query, gate, output, probs, layout, dscore, dy_scaled);
    sliding_attention_backward_kv<<<rows * KV, Threads>>>(
        rows, depth, branch, query, probs, dscore, dy_scaled, layout);
  } else {
    sliding_attention_forward<<<rows * H, Threads>>>(
        depth, branch, query, gate, output, probs, layout);
  }
}
} // namespace mtp_train
