// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rwkv_bf16_training {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    x = fmaxf(x, __shfl_down(x, offset, 32));
  }
  return x;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    x += __shfl_down(x, offset, 32);
  }
  return x;
}

__device__ float block_reduce(float value, float *scratch, bool maximum) {
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = maximum ? warp_max(value) : warp_sum(value);
  if (lane == 0)
    scratch[warp] = value;
  __syncthreads();
  value = threadIdx.x < (blockDim.x >> 5) ? scratch[lane]
                                          : (maximum ? -FLT_MAX : 0.0f);
  if (warp == 0)
    value = maximum ? warp_max(value) : warp_sum(value);
  if (threadIdx.x == 0)
    scratch[0] = value;
  __syncthreads();
  return scratch[0];
}

__global__ void xent_kernel(int vocab, const bf16 *__restrict__ logits,
                            const int *__restrict__ targets, int ignore_index,
                            float scale, float *__restrict__ loss,
                            bf16 *__restrict__ d_logits,
                            const float *row_weights, float temperature) {
  const int row = blockIdx.x;
  const int target = targets[row];
  scale *= row_weights ? row_weights[row] : 1.0f;
  const long long base = static_cast<long long>(row) * vocab;
  __shared__ float scratch[8];
  float local_max = -FLT_MAX;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    local_max = fmaxf(local_max, (to_float(logits[base + token]) / temperature));
  }
  const float max_logit = block_reduce(local_max, scratch, true);
  float local_sum = 0.0f;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    local_sum += expf((to_float(logits[base + token]) / temperature) - max_logit);
  }
  const float sum = block_reduce(local_sum, scratch, false);
  const bool ignored = target == ignore_index || scale == 0.0f;
  const float target_logit =
      ignored ? 0.0f : to_float(logits[base + target]);
  if (d_logits == logits)
    __syncthreads();
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    const float probability =
        expf((to_float(logits[base + token]) / temperature) - max_logit) / sum;
    const float gradient =
        ignored ? 0.0f
                : (probability - (token == target ? 1.0f : 0.0f)) * scale / temperature;
    d_logits[base + token] = to_bf16(gradient);
  }
  if (threadIdx.x == 0 && !ignored) {
    atomicAdd(loss, (logf(sum) + max_logit - target_logit / temperature) *
                        scale);
  }
}

struct alignas(16) Bf16x8Tk {
  bf16 v[8];
};
__device__ __forceinline__ Bf16x8Tk ld8_tk(const bf16 *p) {
  Bf16x8Tk out;
  *reinterpret_cast<uint4 *>(&out) = *reinterpret_cast<const uint4 *>(p);
  return out;
}
__device__ __forceinline__ void st8_tk(bf16 *p, Bf16x8Tk val) {
  *reinterpret_cast<uint4 *>(p) = *reinterpret_cast<const uint4 *>(&val);
}
static inline bool aligned16_tk(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15) == 0;
}

struct OnlineSoftmax {
  float m;
  float s;
};
__device__ __forceinline__ OnlineSoftmax online_combine(OnlineSoftmax a,
                                                        OnlineSoftmax b) {
  if (a.m == -FLT_MAX)
    return b;
  if (b.m == -FLT_MAX)
    return a;
  if (a.m >= b.m)
    return {a.m, a.s + b.s * expf(b.m - a.m)};
  return {b.m, b.s + a.s * expf(a.m - b.m)};
}
__device__ __forceinline__ OnlineSoftmax
block_online_softmax_hip(OnlineSoftmax acc, float *sm, float *ss) {
#if defined(__GFX8__) || defined(__GFX9__)
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    const OnlineSoftmax other{__shfl_down(acc.m, offset, 64),
                              __shfl_down(acc.s, offset, 64)};
    acc = online_combine(acc, other);
  }
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  if (lane == 0) {
    sm[wave] = acc.m;
    ss[wave] = acc.s;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    OnlineSoftmax tot{sm[0], ss[0]};
    tot = online_combine(tot, {sm[1], ss[1]});
    tot = online_combine(tot, {sm[2], ss[2]});
    tot = online_combine(tot, {sm[3], ss[3]});
    sm[0] = tot.m;
    ss[0] = tot.s;
  }
  __syncthreads();
  return {sm[0], ss[0]};
#else
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const OnlineSoftmax other{__shfl_down(acc.m, offset, 32),
                              __shfl_down(acc.s, offset, 32)};
    acc = online_combine(acc, other);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    sm[warp] = acc.m;
    ss[warp] = acc.s;
  }
  __syncthreads();
  if (warp == 0) {
    OnlineSoftmax v = (threadIdx.x < (blockDim.x >> 5))
                          ? OnlineSoftmax{sm[lane], ss[lane]}
                          : OnlineSoftmax{-FLT_MAX, 0.0f};
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const OnlineSoftmax other{__shfl_down(v.m, offset, 32),
                                __shfl_down(v.s, offset, 32)};
      v = online_combine(v, other);
    }
    if (threadIdx.x == 0) {
      sm[0] = v.m;
      ss[0] = v.s;
    }
  }
  __syncthreads();
  return {sm[0], ss[0]};
#endif
}

// 2-pass online-softmax Cross-Entropy (fuses max + exp-sum into a single HBM
// read over vocab logits, cutting HBM traffic 25% and block barriers 2x).
__global__ __launch_bounds__(kThreads) void xent_kernel_v8(
    int vocab, const bf16 *__restrict__ logits,
    const int *__restrict__ targets, int ignore_index, float scale,
    float *__restrict__ loss, bf16 *__restrict__ d_logits,
    const float *row_weights, float temperature) {
  const int row = blockIdx.x;
  const int target = targets[row];
  scale *= row_weights ? row_weights[row] : 1.0f;
  const long long base = static_cast<long long>(row) * vocab;
  const int vocab8 = vocab >> 3;
  const bool unit_temp = (temperature == 1.0f);
  const bool ignored = (target == ignore_index || scale == 0.0f);
  __shared__ float scratch_m[8];
  __shared__ float scratch_s[8];

  if (ignored) {
    if (d_logits == logits)
      __syncthreads();
    Bf16x8Tk zeros;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      zeros.v[k] = to_bf16(0.0f);
    for (int t8 = threadIdx.x; t8 < vocab8; t8 += blockDim.x)
      st8_tk(d_logits + base + (static_cast<long long>(t8) << 3), zeros);
    return;
  }

  OnlineSoftmax acc{-FLT_MAX, 0.0f};
  for (int t8 = threadIdx.x; t8 < vocab8; t8 += blockDim.x) {
    const Bf16x8Tk v =
        ld8_tk(logits + base + (static_cast<long long>(t8) << 3));
    float vals[8];
    float m8 = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float lv = to_float(v.v[k]);
      if (!unit_temp)
        lv /= temperature;
      vals[k] = lv;
      m8 = fmaxf(m8, lv);
    }
    float s8 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      s8 += expf(vals[k] - m8);
    acc = online_combine(acc, {m8, s8});
  }
  const OnlineSoftmax tot = block_online_softmax_hip(acc, scratch_m, scratch_s);
  const float max_logit = tot.m;
  const float sum = tot.s;
  const float inv_sum = 1.0f / sum;
  const float target_logit = to_float(logits[base + target]);
  if (d_logits == logits)
    __syncthreads();

  for (int t8 = threadIdx.x; t8 < vocab8; t8 += blockDim.x) {
    const long long tok_base = static_cast<long long>(t8) << 3;
    const Bf16x8Tk v = ld8_tk(logits + base + tok_base);
    Bf16x8Tk out;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float lv = to_float(v.v[k]);
      if (!unit_temp)
        lv /= temperature;
      const float prob = expf(lv - max_logit) * inv_sum;
      const int tok = static_cast<int>(tok_base) + k;
      float g = (prob - (tok == target ? 1.0f : 0.0f)) * scale;
      if (!unit_temp)
        g /= temperature;
      out.v[k] = to_bf16(g);
    }
    st8_tk(d_logits + base + tok_base, out);
  }
  if (threadIdx.x == 0) {
    const float t_scaled =
        unit_temp ? target_logit : (target_logit / temperature);
    atomicAdd(loss, (logf(sum) + max_logit - t_scaled) * scale);
  }
}

// Single-pass online-softmax target logprob (2x less HBM traffic over logits).
__global__ __launch_bounds__(kThreads) void target_logprob_kernel_v8(
    int vocab, const bf16 *__restrict__ logits,
    const int *__restrict__ targets, float *__restrict__ out,
    float temperature) {
  const int row = blockIdx.x;
  const long long base = static_cast<long long>(row) * vocab;
  const int vocab8 = vocab >> 3;
  const bool unit_temp = (temperature == 1.0f);
  __shared__ float scratch_m[8];
  __shared__ float scratch_s[8];

  OnlineSoftmax acc{-FLT_MAX, 0.0f};
  for (int t8 = threadIdx.x; t8 < vocab8; t8 += blockDim.x) {
    const Bf16x8Tk v =
        ld8_tk(logits + base + (static_cast<long long>(t8) << 3));
    float vals[8];
    float m8 = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float lv = to_float(v.v[k]);
      if (!unit_temp)
        lv /= temperature;
      vals[k] = lv;
      m8 = fmaxf(m8, lv);
    }
    float s8 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      s8 += expf(vals[k] - m8);
    acc = online_combine(acc, {m8, s8});
  }
  const OnlineSoftmax tot = block_online_softmax_hip(acc, scratch_m, scratch_s);
  if (threadIdx.x == 0) {
    const float tl = to_float(logits[base + targets[row]]);
    out[row] = (unit_temp ? tl : (tl / temperature)) - tot.m - logf(tot.s);
  }
}

__global__ __launch_bounds__(kThreads) void gradient_norm_check_kernel(
    const float *__restrict__ grad, std::size_t elements,
    double *__restrict__ norm_sq, int *__restrict__ bad_flag) {
  __shared__ double s_sq[kThreads];
  __shared__ int s_bad;
  if (threadIdx.x == 0)
    s_bad = 0;
  __syncthreads();
  double local_sq = 0.0;
  int local_bad = 0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if ((reinterpret_cast<std::uintptr_t>(grad) & 15u) == 0) {
    const std::size_t n4 = elements >> 2;
    const float4 *g4 = reinterpret_cast<const float4 *>(grad);
    for (std::size_t i4 = tid; i4 < n4; i4 += stride) {
      const float4 v = g4[i4];
      const float arr[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float x = arr[k];
        if (!isfinite(x) || fabsf(x) > 1.0e18f)
          local_bad = 1;
        else
          local_sq += static_cast<double>(x) * static_cast<double>(x);
      }
    }
    const std::size_t tail = n4 << 2;
    if (tid < elements - tail) {
      const float x = grad[tail + tid];
      if (!isfinite(x) || fabsf(x) > 1.0e18f)
        local_bad = 1;
      else
        local_sq += static_cast<double>(x) * static_cast<double>(x);
    }
  } else {
    for (std::size_t i = tid; i < elements; i += stride) {
      const float x = grad[i];
      if (!isfinite(x) || fabsf(x) > 1.0e18f)
        local_bad = 1;
      else
        local_sq += static_cast<double>(x) * static_cast<double>(x);
    }
  }
  if (local_bad)
    atomicExch(&s_bad, 1);
  s_sq[threadIdx.x] = local_sq;
  __syncthreads();
  for (int half = kThreads / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half)
      s_sq[threadIdx.x] += s_sq[threadIdx.x + half];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(norm_sq, s_sq[0]);
    if (s_bad)
      atomicExch(bad_flag, 1);
  }
}

// Per-row log softmax(logits / temperature)[target], with the same reductions
// as xent_kernel so a score is exactly the negated unweighted CE row loss.
__global__ void target_logprob_kernel(int vocab, const bf16 *__restrict__ logits,
                                      const int *__restrict__ targets,
                                      float *__restrict__ out,
                                      float temperature) {
  const int row = blockIdx.x;
  const long long base = static_cast<long long>(row) * vocab;
  __shared__ float scratch[8];
  float local_max = -FLT_MAX;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    local_max = fmaxf(local_max, (to_float(logits[base + token]) / temperature));
  }
  const float max_logit = block_reduce(local_max, scratch, true);
  float local_sum = 0.0f;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    local_sum += expf((to_float(logits[base + token]) / temperature) - max_logit);
  }
  const float sum = block_reduce(local_sum, scratch, false);
  if (threadIdx.x == 0)
    out[row] = to_float(logits[base + targets[row]]) / temperature - max_logit -
               logf(sum);
}

__global__ __launch_bounds__(kThreads) void reduce_state_kernel_v4(
    int B, std::size_t lane4, const float4 *__restrict__ source4,
    float4 *__restrict__ destination4, bool accumulate) {
  const std::size_t i4 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= lane4)
    return;
  float4 acc = accumulate ? destination4[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int batch = 0; batch < B; ++batch) {
    const float4 v = source4[static_cast<std::size_t>(batch) * lane4 + i4];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  destination4[i4] = acc;
}

__global__ void reduce_state_kernel(int B, std::size_t lane,
                                    const float *__restrict__ source,
                                    float *__restrict__ destination,
                                    bool accumulate) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= lane)
    return;
  float value = accumulate ? destination[i] : 0.0f;
  for (int batch = 0; batch < B; ++batch) {
    value += source[static_cast<std::size_t>(batch) * lane + i];
  }
  destination[i] = value;
}

__global__ __launch_bounds__(kThreads) void adam_kernel_v4(
    float4 *__restrict__ parameter4, float4 *__restrict__ gradient4,
    float4 *__restrict__ moment14, float4 *__restrict__ moment24,
    std::size_t elements4, float lr, float beta1, float beta2, float inv_bias1,
    float inv_bias2, float epsilon, float weight_decay, bool zero_gradient) {
  const std::size_t i4 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= elements4)
    return;
  float4 p = parameter4[i4];
  float4 g = gradient4[i4];
  float4 m = moment14[i4];
  float4 v = moment24[i4];
  const float one_m_b1 = 1.0f - beta1;
  const float one_m_b2 = 1.0f - beta2;
  auto step1 = [&](float &pi, float gi, float &mi, float &vi) {
    if (weight_decay != 0.0f)
      gi += weight_decay * pi;
    mi = beta1 * mi + one_m_b1 * gi;
    vi = beta2 * vi + one_m_b2 * gi * gi;
    pi -= lr * (mi * inv_bias1) / (sqrtf(vi * inv_bias2) + epsilon);
  };
  step1(p.x, g.x, m.x, v.x);
  step1(p.y, g.y, m.y, v.y);
  step1(p.z, g.z, m.z, v.z);
  step1(p.w, g.w, m.w, v.w);
  moment14[i4] = m;
  moment24[i4] = v;
  parameter4[i4] = p;
  if (zero_gradient)
    gradient4[i4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__global__ void adam_kernel(float *__restrict__ parameter,
                            float *__restrict__ gradient,
                            float *__restrict__ moment1,
                            float *__restrict__ moment2, std::size_t elements,
                            float lr, float beta1, float beta2, float inv_bias1,
                            float inv_bias2, float epsilon, float weight_decay,
                            bool zero_gradient) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  float g = gradient[i];
  if (weight_decay != 0.0f)
    g += weight_decay * parameter[i];
  const float m = beta1 * moment1[i] + (1.0f - beta1) * g;
  const float v = beta2 * moment2[i] + (1.0f - beta2) * g * g;
  moment1[i] = m;
  moment2[i] = v;
  parameter[i] -= lr * (m * inv_bias1) / (sqrtf(v * inv_bias2) + epsilon);
  if (zero_gradient)
    gradient[i] = 0.0f;
}

// FP32 implementation of KellerJordan/Muon's momentum and quintic
// Newton-Schulz update: https://github.com/KellerJordan/Muon.
// One block per square state matrix; square matrices need no aspect scaling.
__global__ void muon_kernel(float *parameter, float *gradient, float *momentum,
                            MuonConfig config, bool zero_gradient) {
  __shared__ float x[4096], a[4096], scratch[8];
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * 4096;
  float maximum = 0.0f;
  for (int i = threadIdx.x; i < 4096; i += kThreads) {
    const float g = gradient[base + i];
    const float m =
        config.momentum * momentum[base + i] + (1.0f - config.momentum) * g;
    momentum[base + i] = m;
    x[i] = config.nesterov ? (1.0f - config.momentum) * g + config.momentum * m
                           : m;
    maximum = fmaxf(maximum, fabsf(x[i]));
  }
  // Scaled Frobenius norm avoids overflow for large finite gradients.
  maximum = block_reduce(maximum, scratch, true);
  float sum = 0.0f;
  for (int i = threadIdx.x; i < 4096; i += kThreads) {
    x[i] = maximum > 0.0f ? x[i] / maximum : 0.0f;
    sum += x[i] * x[i];
  }
  sum = block_reduce(sum, scratch, false);
  const float denominator =
      sqrtf(sum) + (maximum > 0.0f ? 1e-7f / maximum : 1.0f);
  for (int i = threadIdx.x; i < 4096; i += kThreads)
    x[i] /= denominator;
  __syncthreads();
  for (int step = 0; step < config.ns_steps; ++step) {
    for (int i = threadIdx.x; i < 4096; i += kThreads) {
      float dot = 0.0f;
      for (int k = 0; k < 64; ++k)
        dot += x[(i / 64) * 64 + k] * x[(i % 64) * 64 + k];
      a[i] = dot;
    }
    __syncthreads();
    float next[16];
    for (int j = 0; j < 16; ++j) {
      const int i = threadIdx.x + j * kThreads;
      float dot = 0.0f;
      for (int k = 0; k < 64; ++k)
        dot += a[(i / 64) * 64 + k] * a[k * 64 + i % 64];
      next[j] = -4.7750f * a[i] + 2.0315f * dot;
    }
    __syncthreads();
    for (int j = 0; j < 16; ++j)
      a[threadIdx.x + j * kThreads] = next[j];
    __syncthreads();
    for (int j = 0; j < 16; ++j) {
      const int i = threadIdx.x + j * kThreads;
      float dot = 0.0f;
      for (int k = 0; k < 64; ++k)
        dot += a[(i / 64) * 64 + k] * x[k * 64 + i % 64];
      next[j] = 3.4445f * x[i] + dot;
    }
    __syncthreads();
    for (int j = 0; j < 16; ++j)
      x[threadIdx.x + j * kThreads] = next[j];
    __syncthreads();
  }
  for (int i = threadIdx.x; i < 4096; i += kThreads) {
    parameter[base + i] =
        parameter[base + i] *
            (1.0f - config.learning_rate * config.weight_decay) -
        config.learning_rate * x[i];
    if (zero_gradient)
      gradient[base + i] = 0.0f;
  }
}

int blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

} // namespace

void cross_entropy_forward_backward_bf16(hipStream_t stream, int rows,
                                         int vocab, const bf16 *logits,
                                         const int *targets, int ignore_index,
                                         float *loss, bf16 *d_logits,
                                         float gradient_scale,
                                         const float *row_weights,
                                         float temperature,
                                         bool accumulate_loss) {
  if (rows <= 0 || vocab <= 0 || !logits || !targets || !loss || !d_logits ||
      !std::isfinite(gradient_scale) || gradient_scale <= 0 ||
      !std::isfinite(temperature) || temperature <= 0) {
    throw std::invalid_argument("invalid cross entropy arguments");
  }
  if (!accumulate_loss) {
    const hipError_t error = hipMemsetAsync(loss, 0, sizeof(float), stream);
    if (error != hipSuccess)
      throw std::runtime_error(hipGetErrorString(error));
  }
  if ((vocab & 7) == 0 && aligned16_tk(logits) && aligned16_tk(d_logits)) {
    xent_kernel_v8<<<rows, kThreads, 0, stream>>>(
        vocab, logits, targets, ignore_index, gradient_scale / rows, loss,
        d_logits, row_weights, temperature);
    return;
  }
  xent_kernel<<<rows, kThreads, 0, stream>>>(
      vocab, logits, targets, ignore_index, gradient_scale / rows, loss,
      d_logits, row_weights, temperature);
}

void gradient_norm_and_check_f32(hipStream_t stream, const float *gradient,
                                 std::size_t elements, double *out_norm_sq,
                                 int *out_bad_flag) {
  if (!gradient || elements == 0 || !out_norm_sq || !out_bad_flag) {
    throw std::invalid_argument("invalid gradient norm check arguments");
  }
  gpu_check(hipMemsetAsync(out_norm_sq, 0, sizeof(double), stream),
            "zero gradient norm_sq");
  gpu_check(hipMemsetAsync(out_bad_flag, 0, sizeof(int), stream),
            "zero gradient bad_flag");
  const int grid = std::min(1024, blocks(elements));
  gradient_norm_check_kernel<<<grid, kThreads, 0, stream>>>(
      gradient, elements, out_norm_sq, out_bad_flag);
}

void target_logprobs_bf16(hipStream_t stream, int rows, int vocab,
                          const bf16 *logits, const int *targets, float *out,
                          float temperature) {
  if (rows <= 0 || vocab <= 0 || !logits || !targets || !out ||
      !std::isfinite(temperature) || temperature <= 0) {
    throw std::invalid_argument("invalid target log-probability arguments");
  }
  if ((vocab & 7) == 0 && aligned16_tk(logits)) {
    target_logprob_kernel_v8<<<rows, kThreads, 0, stream>>>(
        vocab, logits, targets, out, temperature);
    return;
  }
  target_logprob_kernel<<<rows, kThreads, 0, stream>>>(vocab, logits, targets,
                                                       out, temperature);
}

void reduce_state_gradient_f32(hipStream_t stream, int batch, int heads,
                               int head_size, const float *per_batch_gradient,
                               float *state_gradient, bool accumulate) {
  if (batch <= 0 || heads <= 0 || head_size <= 0 || !per_batch_gradient ||
      !state_gradient) {
    throw std::invalid_argument("invalid state gradient reduction arguments");
  }
  const std::size_t lane =
      static_cast<std::size_t>(heads) * head_size * head_size;
  if ((lane & 3) == 0 && aligned16_tk(per_batch_gradient) &&
      aligned16_tk(state_gradient)) {
    const std::size_t lane4 = lane >> 2;
    reduce_state_kernel_v4<<<blocks(lane4), kThreads, 0, stream>>>(
        batch, lane4, reinterpret_cast<const float4 *>(per_batch_gradient),
        reinterpret_cast<float4 *>(state_gradient), accumulate);
    return;
  }
  reduce_state_kernel<<<blocks(lane), kThreads, 0, stream>>>(
      batch, lane, per_batch_gradient, state_gradient, accumulate);
}

void muon_update_state_f32(hipStream_t stream, float *time_state,
                           float *gradient, float *momentum,
                           std::size_t elements, const MuonConfig &config,
                           bool zero_gradient) {
  if (!time_state || !gradient || !momentum || elements == 0 ||
      elements % 4096 != 0 || elements / 4096 > 2147483647ULL ||
      !std::isfinite(config.learning_rate) || config.learning_rate <= 0.0f ||
      !std::isfinite(config.momentum) || config.momentum < 0.0f ||
      config.momentum >= 1.0f || config.ns_steps <= 0 ||
      !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f)
    throw std::invalid_argument("invalid state Muon arguments");
  muon_kernel<<<static_cast<int>(elements / 4096), kThreads, 0, stream>>>(
      time_state, gradient, momentum, config, zero_gradient);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

void adam_update_state_f32(hipStream_t stream, float *time_state,
                           float *gradient, float *moment1, float *moment2,
                           std::size_t elements, std::uint64_t step,
                           const AdamConfig &config, bool zero_gradient) {
  if (!time_state || !gradient || !moment1 || !moment2 || elements == 0 ||
      step == 0 || config.learning_rate <= 0.0f || config.beta1 < 0.0f ||
      config.beta1 >= 1.0f || config.beta2 < 0.0f || config.beta2 >= 1.0f ||
      config.epsilon <= 0.0f) {
    throw std::invalid_argument("invalid state Adam arguments");
  }
  const float inv_bias1 =
      1.0f / (1.0f - std::pow(config.beta1, static_cast<float>(step)));
  const float inv_bias2 =
      1.0f / (1.0f - std::pow(config.beta2, static_cast<float>(step)));
  if ((elements & 3) == 0 && aligned16_tk(time_state) &&
      aligned16_tk(gradient) && aligned16_tk(moment1) &&
      aligned16_tk(moment2)) {
    const std::size_t elements4 = elements >> 2;
    adam_kernel_v4<<<blocks(elements4), kThreads, 0, stream>>>(
        reinterpret_cast<float4 *>(time_state),
        reinterpret_cast<float4 *>(gradient),
        reinterpret_cast<float4 *>(moment1),
        reinterpret_cast<float4 *>(moment2), elements4, config.learning_rate,
        config.beta1, config.beta2, inv_bias1, inv_bias2, config.epsilon,
        config.weight_decay, zero_gradient);
    return;
  }
  adam_kernel<<<blocks(elements), kThreads, 0, stream>>>(
      time_state, gradient, moment1, moment2, elements, config.learning_rate,
      config.beta1, config.beta2, inv_bias1, inv_bias2, config.epsilon,
      config.weight_decay, zero_gradient);
}

} // namespace rwkv_bf16_training
