#include <hiprand/hiprand_kernel.h>

namespace rwkv_sampling {
using RandomState = hiprandStatePhilox4_32_10_t;

__device__ void init_rng(RandomState* state, unsigned long long seed, int slot) {
  hiprand_init(seed, slot, 0, state);
}

__device__ float uniform(RandomState* state) {
  return hiprand_uniform(state);
}
}  // namespace rwkv_sampling

#include <cfloat>
#include <cmath>
#include <type_traits>
#include "sampling.h"
#include "utils/score_rows.cuh"

// Sampling order and history follow BlinkDL/Albatross, faster3a_2607/app4b.py
// (545dd18), sample_logits_batch_cuda and generate_batch_text.
namespace rwkv_sampling {
namespace {

constexpr int kThreads = 512;
constexpr int kCache = 1024;
using Key = unsigned long long;

// A descending key orders finite floats numerically and breaks ties by lower
// token ID. 24 bits suffice for the supported vocabularies (at most 2^20).
__device__ Key sort_key(float score, int token) {
  unsigned bits = __float_as_uint(score == 0 ? 0.0f : score);
  unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (Key(ordered) << 24) | (0xffffffu - token);
}

__device__ int token_id(Key key) {
  return 0xffffffu - (key & 0xffffffu);
}

__device__ half history_half(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  // Keep the FP32 rounding point before narrowing. gfx90a can otherwise
  // contract a mixed multiply into v_fma_mixlo_f16 and change midpoint ties.
  asm("" : "+v"(x));
#endif
  return __float2half_rn(x);
}

struct BlockData {
  Key best[kThreads];
  double mass[kThreads];
  int ids[kCache];
  int size;
  float draw;
};

template <bool Weighted>
struct Histogram {
  using T = std::conditional_t<Weighted, double, unsigned>;
  static constexpr int stripes = Weighted ? 12 : 16;
  T tree[512];
  Key prefix;
  T bins[256 * stripes];
  T cumulative;
};

// Search the descending sequence without materializing a full vocabulary sort.
// A bucket contributes its size for top-k, or its softmax mass for a CDF
// lookup. The cutoff includes the entire token crossing the requested mass.
template <bool Weighted>
__device__ Key select_key(const float* values, const int* ids, int size,
                          typename Histogram<Weighted>::T target, Histogram<Weighted>& hist,
                          double denominator = 1) {
  using T = typename Histogram<Weighted>::T;
  constexpr int stripes = Histogram<Weighted>::stripes;
  const double inv_mass = 1.0 / denominator;
  const int t = threadIdx.x;
  if (t == 0) {
    hist.prefix = 0;
    hist.cumulative = 0;
  }
  __syncthreads();
  for (int shift = 48; shift >= 0; shift -= 8) {
    // Stripe popular buckets across banks to limit atomic contention.
    for (int i = t; i < 256 * stripes; i += kThreads) hist.bins[i] = 0;
    __syncthreads();
    const Key prefix = hist.prefix;
    for (int i = t; i < size; i += kThreads) {
      const int id = ids ? ids[i] : i;
      const float v = values[id];
      if (Weighted && v == 0) continue;
      const Key key = sort_key(v, id);
      if ((key >> (shift + 8)) == prefix) {
        const int bucket = 255 - ((key >> shift) & 255);
        atomicAdd(&hist.bins[bucket * stripes + t % stripes], Weighted ? T(v) : T(1));
      }
    }
    __syncthreads();
    if (t < 256) {
      T sum = 0;
      for (int j = 0; j < stripes; ++j) sum += hist.bins[t * stripes + j];
      hist.tree[256 + t] = sum;
    }
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
      if (t < stride) {
        const int node = stride + t;
        hist.tree[node] = hist.tree[2 * node] + hist.tree[2 * node + 1];
      }
      __syncthreads();
    }
    if (t == 0) {
      int node = 1;
      while (node < 256) {
        node *= 2;
        const T left = hist.tree[node];
        const T end = hist.cumulative + left;
        const bool below = Weighted ? float(end * inv_mass) < target : end < target;
        if ((left == 0 || below) && hist.tree[node + 1] > 0) {
          hist.cumulative += left;
          ++node;
        }
      }
      hist.prefix = (prefix << 8) | (511 - node);
      if (shift == 0) hist.cumulative += hist.tree[node];
    }
    __syncthreads();
  }
  return hist.prefix;
}

__global__ void setup_kernel(RandomState* states, unsigned long long seed) {
  init_rng(states + blockIdx.x, seed, blockIdx.x);
}

__global__ void sample_kernel(const float* logits, TokenHistory* history,
                              int* outputs, RandomState* states, float* scratch,
                              int steps, int vocab, RowSamplingOptions defaults,
                              const RowSamplingOptions* rows) {
  const int b = blockIdx.x, t = threadIdx.x;
  const RowSamplingOptions opt = rows ? rows[b] : defaults;
  const int slot = opt.slot_index >= 0 ? opt.slot_index : b;
  logits += (static_cast<int64_t>(slot) * steps + steps - 1) * vocab;
  float* values = scratch + static_cast<int64_t>(b) * vocab;
  if (!opt.skip_penalties) history += static_cast<int64_t>(slot) * vocab;
  __shared__ BlockData data;
  // Top-k and CDF passes never overlap. Reuse their shared storage.
  __shared__ union {
    Histogram<false> counts;
    Histogram<true> weights;
  } hist;

  Key best = 0;
  for (int i = t; i < vocab; i += kThreads) {
    float x = logits[i];
    if (isnan(x)) x = 0;
    if (!opt.skip_penalties) {
      const TokenHistory h = history[i];
      // The model exports FP16 head values widened to float. Match the two
      // in-place FP16 subtractions, then round decay before incrementing.
      const float count = __half2float(h.count);
      if (opt.frequency != 0)
        x = __half2float(history_half(fmaf(-opt.frequency, count, x)));
      if (opt.presence != 0)
        x = __half2float(__float2half_rn(x - __half2float(h.presence)));
      history[i].count = history_half(count * opt.decay);
    }
    x = fmaxf(-FLT_MAX, fminf(x, FLT_MAX));
    if (opt.force_reasoning_mask && (i == 111 || i == 754)) x = -FLT_MAX;
    if (opt.allowed && !(opt.allowed[i / 32] & (1u << (i % 32)))) x = -INFINITY;
    if (opt.top_k > 1) values[i] = x;
    const Key key = sort_key(x, i);
    if (key > best) best = key;
  }
  data.best[t] = best;
  __syncthreads();
  for (int d = kThreads / 2; d; d /= 2) {
    if (t < d && data.best[t + d] > data.best[t]) data.best[t] = data.best[t + d];
    __syncthreads();
  }
  int winner = token_id(data.best[0]);
  if (opt.top_k > 1) {
    // Restrict the softmax denominator to the selected top-k. Store weights
    // relative to the maximum, so the most likely token has unit mass.
    const float maximum = values[winner] / opt.temperature;
    const Key cutoff = opt.top_k < vocab
        ? select_key<false>(values, nullptr, vocab, unsigned(opt.top_k), hist.counts) : 0;
    if (t == 0) {
      data.size = 0;
      const float u = uniform(states + slot);
      data.draw = u == 1.0f ? 0.0f : u;  // torch.rand uses [0, 1).
    }
    __syncthreads();
    const bool cache = opt.top_k <= kCache;
    double total = 0;
    for (int i = t; i < vocab; i += kThreads) {
      const float x = values[i];
      float mass = 0;
      if (sort_key(x, i) >= cutoff) {
        mass = expf(x / opt.temperature - maximum);
        if (cache) data.ids[atomicAdd(&data.size, 1)] = i;
        total += mass;
      }
      values[i] = mass;
    }
    data.mass[t] = total;
    __syncthreads();
    for (int d = kThreads / 2; d; d /= 2) {
      if (t < d) data.mass[t] += data.mass[t + d];
      __syncthreads();
    }
    const int* ids = cache ? data.ids : nullptr;
    const int size = cache ? data.size : vocab;
    const double denominator = data.mass[0];
    const float first = float(1.0 / denominator);
    if (opt.top_p > first) {
      float mass = 1.0f;
      if (opt.top_p < 1) {
        select_key<true>(values, ids, size, opt.top_p, hist.weights, denominator);
        mass = float(hist.weights.cumulative / denominator);
        __syncthreads();
      }
      // searchsorted(cdf, rand * cdf[keep]) uses the original CDF.
      const float target = data.draw * mass;
      if (target > first)
        winner = token_id(select_key<true>(values, ids, size, target, hist.weights, denominator));
    }
  }
  if (t == 0) {
    outputs[b] = winner;
    if (!opt.skip_penalties) {
      history[winner].count = __float2half_rn(__half2float(history[winner].count) + 1.0f);
      history[winner].presence = __float2half_rn(opt.presence);
    }
  }
}

cudaError_t launch(const float* logits, TokenHistory* penalties, int* outputs,
                   void* states, float* probs, int batch, int steps, int vocab,
                   RowSamplingOptions defaults, const RowSamplingOptions* rows,
                   cudaStream_t stream) {
  if (batch <= 0 || steps <= 0 || vocab <= 0 || vocab > 1048576)
    throw std::invalid_argument("invalid sampler shape");
  sample_kernel<<<batch, kThreads, 0, stream>>>(logits, penalties, outputs,
      static_cast<RandomState*>(states), probs, steps, vocab, defaults, rows);
  return cudaGetLastError();
}

}  // namespace

std::size_t rand_state_bytes(int batch_size) {
  return batch_size > 0 ? sizeof(RandomState) * batch_size : 0;
}

cudaError_t setup_rand_raw(void* states, std::uint64_t seed, int batch, cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  setup_kernel<<<batch, 1, 0, stream>>>(static_cast<RandomState*>(states), seed);
  return cudaGetLastError();
}

cudaError_t sample_rows_raw(const float* logits, TokenHistory* penalties, int* outputs,
    void* states, float* probs, int batch, int vocab,
    const RowSamplingOptions* rows, cudaStream_t stream) {
  return launch(logits, penalties, outputs, states, probs, batch, 1, vocab, {}, rows, stream);
}

cudaError_t batch_sampling_repetition_temperature_topk_topp_raw(
    const float* logits, TokenHistory* penalties, int* outputs, void* states,
    float* probs, int batch, int steps, int vocab, double presence, double frequency,
    double decay, double temperature, int top_k, double top_p, cudaStream_t stream) {
  const auto opts = sampling_options(vocab, temperature, top_k, top_p, presence, frequency, decay);
  return launch(logits, penalties, outputs, states, probs, batch, steps, vocab, opts, nullptr, stream);
}

cudaError_t batch_sampling_temperature_topk_topp_raw(
    const float* logits, int* outputs, void* states, float* probs, int batch,
    int steps, int vocab, double temperature, int top_k, double top_p, cudaStream_t stream) {
  const auto opts = sampling_options(vocab, temperature, top_k, top_p);
  return launch(logits, nullptr, outputs, states, probs, batch, steps, vocab, opts, nullptr, stream);
}

}  // namespace rwkv_sampling
