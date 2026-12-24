// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <algorithm>
#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>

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

__global__ void multi_span_logprob_kernel(
    int vocab, const bf16 *__restrict__ logits,
    const int *__restrict__ targets, int ignore_index,
    const float *__restrict__ row_weights,
    const float *__restrict__ teacher_logprobs, const int *__restrict__ span_len,
    float *__restrict__ out, float temperature) {
  const int row = blockIdx.x;
  if (span_len[row] <= 1)
    return;
  const int target = targets[row];
  const float rw = row_weights ? row_weights[row] : 1.0f;
  const float raw_teacher_lp = teacher_logprobs[row];
  if (target == ignore_index || rw == 0.0f || isnan(raw_teacher_lp)) {
    if (threadIdx.x == 0)
      out[row] = 0.0f;
    return;
  }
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
  if (threadIdx.x == 0) {
    out[row] = to_float(logits[base + target]) / temperature - max_logit -
               logf(sum);
  }
}

struct RlKernelConfig {
  const float *behavior_logprobs = nullptr;
  const float *ref_logprobs = nullptr;
  float ppo_clip_low = 0.0f;
  float ppo_clip_high = 0.0f;
  float ppo_dual_clip = 3.0f;
  float tis_cap = 0.0f;
  float kl_beta = 0.0f;
  float kl_exp_cap = 10.0f;
  float *rl_metrics_out = nullptr;
};

__device__ __forceinline__ void compute_rl_row_terms(
    int row, float student_lp, float rw, float base_scale,
    const RlKernelConfig &rl, float &eff_scale, float &row_loss,
    bool record_metrics) {
  const bool has_beh =
      rl.behavior_logprobs != nullptr && !isnan(rl.behavior_logprobs[row]);
  const bool has_ref =
      rl.kl_beta > 0.0f && rl.ref_logprobs != nullptr &&
      !isnan(rl.ref_logprobs[row]);
  float pg_scale = 0.0f;
  float pg_loss = 0.0f;
  if (rw != 0.0f) {
    if (has_beh) {
      const float old_lp = rl.behavior_logprobs[row];
      const float log_r = fminf(fmaxf(student_lp - old_lp, -20.0f), 20.0f);
      const float ratio = expf(log_r);
      const bool use_ppo =
          (rl.ppo_clip_low > 0.0f || rl.ppo_clip_high > 0.0f);
      bool clipped = false;
      bool tis_capped = false;
      float eff_ratio = ratio;
      if (rl.tis_cap > 0.0f && ratio > rl.tis_cap) {
        eff_ratio = rl.tis_cap;
        tis_capped = true;
      }
      if (use_ppo) {
        const float lo =
            1.0f - (rl.ppo_clip_low > 0.0f ? rl.ppo_clip_low
                                           : rl.ppo_clip_high);
        const float hi =
            1.0f + (rl.ppo_clip_high > 0.0f ? rl.ppo_clip_high
                                            : rl.ppo_clip_low);
        const bool dual_clipped =
            (rl.ppo_dual_clip > 1.0f && rw < 0.0f &&
             eff_ratio > rl.ppo_dual_clip);
        clipped = (rw > 0.0f && ratio > hi) || (rw < 0.0f && eff_ratio < lo) ||
                  dual_clipped;
        const float clamped_r = fminf(fmaxf(eff_ratio, lo), hi);
        float surr = fminf(eff_ratio * rw, clamped_r * rw);
        if (rl.ppo_dual_clip > 1.0f && rw < 0.0f)
          surr = fmaxf(surr, rl.ppo_dual_clip * rw);
        pg_loss = -base_scale * surr;
        pg_scale = clipped ? 0.0f : (base_scale * rw * eff_ratio);
      } else if (rl.tis_cap > 0.0f) {
        pg_scale = base_scale * rw * eff_ratio;
        pg_loss = (-student_lp) * pg_scale;
      } else {
        pg_scale = base_scale * rw * ratio;
        pg_loss = -base_scale * rw * ratio;
      }
      if (record_metrics && rl.rl_metrics_out) {
        atomicAdd(rl.rl_metrics_out + 1, ratio);
        atomicAdd(rl.rl_metrics_out + 2, 1.0f);
        if (clipped)
          atomicAdd(rl.rl_metrics_out + 4, 1.0f);
        if (tis_capped)
          atomicAdd(rl.rl_metrics_out + 5, 1.0f);
      }
    } else {
      pg_scale = base_scale * rw;
      pg_loss = (-student_lp) * pg_scale;
    }
  }
  float kl_scale = 0.0f;
  float kl_loss = 0.0f;
  if (has_ref) {
    const float max_delta = logf(fmaxf(rl.kl_exp_cap, 1.0f));
    const float delta =
        fminf(fmaxf(rl.ref_logprobs[row] - student_lp, -20.0f), max_delta);
    const float exp_delta = expf(delta);
    const float k3 = fmaxf(0.0f, exp_delta - delta - 1.0f);
    // Analytic gradient of k3(ref, pi) = exp(ref - log_pi) - (ref - log_pi) - 1
    // wrt (-log_pi) is (exp(ref - log_pi) - 1), matching xent's sign convention.
    kl_scale = base_scale * rl.kl_beta * (exp_delta - 1.0f);
    kl_loss = base_scale * rl.kl_beta * k3;
    if (record_metrics && rl.rl_metrics_out) {
      atomicAdd(rl.rl_metrics_out + 0, k3);
      atomicAdd(rl.rl_metrics_out + 3, 1.0f);
    }
  }
  eff_scale = pg_scale + kl_scale;
  row_loss = pg_loss + kl_loss;
}

__global__ void xent_kernel(int vocab, const bf16 *__restrict__ logits,
                            const int *__restrict__ targets, int ignore_index,
                            float base_scale, float *__restrict__ loss,
                            float *__restrict__ row_losses,
                            bool accumulate_loss,
                            bf16 *__restrict__ d_logits,
                            const float *row_weights, float temperature,
                            bool soft_unlikelihood,
                            const float *teacher_logprobs,
                            const int *span_start, const int *span_len,
                            const float *student_logprobs_scratch,
                            float rkl_clip, RlKernelConfig rl) {
  const int row = blockIdx.x;
  const int target = targets[row];
  const float rw = row_weights ? row_weights[row] : 1.0f;
  const bool has_kl_active =
      rl.kl_beta > 0.0f && rl.ref_logprobs != nullptr &&
      !isnan(rl.ref_logprobs[row]);
  const bool ignored =
      target == ignore_index || base_scale == 0.0f ||
      (rw == 0.0f && !has_kl_active);
  const bool has_t = !ignored && teacher_logprobs != nullptr;
  const float raw_teacher_lp = has_t ? teacher_logprobs[row] : 0.0f;
  const bool rkl_mode = has_t && !isnan(raw_teacher_lp);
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
  const float target_logit =
      ignored ? 0.0f : to_float(logits[base + target]);
  const float student_lp =
      ignored ? 0.0f : (target_logit / temperature - max_logit - logf(sum));
  float eff_scale = 0.0f;
  float row_loss = 0.0f;
  if (!ignored) {
    if (rkl_mode) {
      float diff = raw_teacher_lp - student_lp;
      if (span_len && span_start && student_logprobs_scratch) {
        const int m = span_len[row];
        if (m > 1) {
          const int s0 = span_start[row];
          float span_student_lp = 0.0f;
          for (int j = 0; j < m; ++j)
            span_student_lp += student_logprobs_scratch[s0 + j];
          diff = (raw_teacher_lp - span_student_lp) / static_cast<float>(m);
        }
      }
      const float adv = fmaxf(-rkl_clip, fminf(rkl_clip, diff));
      const float damped_adv = (adv < 0.0f) ? (adv * expf(student_lp)) : adv;
      eff_scale = base_scale * rw * damped_adv;
      row_loss = (-student_lp) * (base_scale * rw);
    } else if ((rl.behavior_logprobs != nullptr &&
                !isnan(rl.behavior_logprobs[row])) ||
               has_kl_active) {
      compute_rl_row_terms(row, student_lp, rw, base_scale, rl, eff_scale,
                           row_loss, threadIdx.x == 0);
    } else if (soft_unlikelihood && rw < 0.0f) {
      const float target_prob = expf(student_lp);
      eff_scale = base_scale * rw * target_prob;
      row_loss = (-rw) * target_prob * base_scale;
    } else {
      eff_scale = base_scale * rw;
      row_loss = (-student_lp) * eff_scale;
    }
  }
  if (d_logits == logits)
    __syncthreads();
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    const float probability =
        expf((to_float(logits[base + token]) / temperature) - max_logit) / sum;
    const float gradient =
        ignored ? 0.0f
                : (probability - (token == target ? 1.0f : 0.0f)) * eff_scale /
                      temperature;
    d_logits[base + token] = to_bf16(gradient);
  }
  if (threadIdx.x == 0) {
    const float v = ignored ? 0.0f : row_loss;
    if (row_losses) {
      row_losses[row] = v;
    } else if (gridDim.x == 1) {
      *loss = accumulate_loss ? (*loss + v) : v;
    } else if (!ignored) {
      atomicAdd(loss, row_loss);
    }
  }
}

__global__ void reduce_row_losses_kernel(const float *__restrict__ row_losses,
                                         int rows, float *__restrict__ loss,
                                         bool accumulate_loss) {
  double local = 0.0;
  for (int r = threadIdx.x; r < rows; r += kThreads)
    local += static_cast<double>(row_losses[r]);
  __shared__ double partial[kThreads];
  partial[threadIdx.x] = local;
  __syncthreads();
  for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float total = static_cast<float>(partial[0]);
    *loss = accumulate_loss ? (*loss + total) : total;
  }
}

float *try_row_loss_scratch(hipStream_t stream, int rows) {
  if (rows <= 1)
    return nullptr;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
      status != hipStreamCaptureStatusNone) {
    (void)hipGetLastError();
    return nullptr;
  }
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0)
    return nullptr;
  using Key = std::pair<int, std::uintptr_t>;
  static thread_local std::map<Key, DeviceBuffer<float>> bufs;
  auto &buf = bufs[{dev, reinterpret_cast<std::uintptr_t>(stream)}];
  const std::size_t need = static_cast<std::size_t>(rows);
  if (buf.n < need) {
    const std::size_t alloc_n = std::max<std::size_t>(need, 4096);
    float *p = nullptr;
    if (hipMalloc(&p, alloc_n * sizeof(float)) != hipSuccess) {
      (void)hipGetLastError();
      return nullptr;
    }
    if (buf.p) {
      (void)hipStreamSynchronize(stream);
      (void)hipFree(buf.p);
    }
    buf.p = p;
    buf.n = alloc_n;
  }
  return buf.p;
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
    const int *__restrict__ targets, int ignore_index, float base_scale,
    float *__restrict__ loss, float *__restrict__ row_losses,
    bool accumulate_loss, bf16 *__restrict__ d_logits,
    const float *row_weights, float temperature, bool soft_unlikelihood,
    const float *teacher_logprobs, const int *span_start, const int *span_len,
    const float *student_logprobs_scratch, float rkl_clip, RlKernelConfig rl) {
  const int row = blockIdx.x;
  const int target = targets[row];
  const float rw = row_weights ? row_weights[row] : 1.0f;
  const bool has_kl_active =
      rl.kl_beta > 0.0f && rl.ref_logprobs != nullptr &&
      !isnan(rl.ref_logprobs[row]);
  const bool ignored =
      target == ignore_index || base_scale == 0.0f ||
      (rw == 0.0f && !has_kl_active);
  const long long base = static_cast<long long>(row) * vocab;
  const int vocab8 = vocab >> 3;
  const bool unit_temp = (temperature == 1.0f);
  const float inv_temp = 1.0f / temperature;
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
    if (threadIdx.x == 0) {
      if (row_losses) {
        row_losses[row] = 0.0f;
      } else if (gridDim.x == 1 && !accumulate_loss) {
        *loss = 0.0f;
      }
    }
    return;
  }

  const bool has_t = teacher_logprobs != nullptr;
  const float raw_teacher_lp = has_t ? teacher_logprobs[row] : 0.0f;
  const bool rkl_mode = has_t && !isnan(raw_teacher_lp);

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
        lv *= inv_temp;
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
  const float t_scaled = unit_temp ? target_logit : (target_logit * inv_temp);
  const float student_lp = t_scaled - max_logit - logf(sum);

  float eff_scale = 0.0f;
  float row_loss = 0.0f;
  if (rkl_mode) {
    float diff = raw_teacher_lp - student_lp;
    if (span_len && span_start && student_logprobs_scratch) {
      const int m = span_len[row];
      if (m > 1) {
        const int s0 = span_start[row];
        float span_student_lp = 0.0f;
        for (int j = 0; j < m; ++j)
          span_student_lp += student_logprobs_scratch[s0 + j];
        diff = (raw_teacher_lp - span_student_lp) / static_cast<float>(m);
      }
    }
    const float adv = fmaxf(-rkl_clip, fminf(rkl_clip, diff));
    const float damped_adv = (adv < 0.0f) ? (adv * expf(student_lp)) : adv;
    eff_scale = base_scale * rw * damped_adv;
    row_loss = (-student_lp) * (base_scale * rw);
  } else if ((rl.behavior_logprobs != nullptr &&
              !isnan(rl.behavior_logprobs[row])) ||
             has_kl_active) {
    compute_rl_row_terms(row, student_lp, rw, base_scale, rl, eff_scale,
                         row_loss, threadIdx.x == 0);
  } else if (soft_unlikelihood && rw < 0.0f) {
    const float target_prob = expf(student_lp);
    eff_scale = base_scale * rw * target_prob;
    row_loss = (-rw) * target_prob * base_scale;
  } else {
    eff_scale = base_scale * rw;
    row_loss = (-student_lp) * eff_scale;
  }

  if (d_logits == logits)
    __syncthreads();
  const float grad_mul = unit_temp ? eff_scale : (eff_scale * inv_temp);
  const int target_vec = target >> 3;
  const int target_lane = target & 7;

  for (int t8 = threadIdx.x; t8 < vocab8; t8 += blockDim.x) {
    const long long tok_base = static_cast<long long>(t8) << 3;
    const Bf16x8Tk v = ld8_tk(logits + base + tok_base);
    Bf16x8Tk out;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float lv = to_float(v.v[k]);
      if (!unit_temp)
        lv *= inv_temp;
      float g = expf(lv - max_logit) * inv_sum;
      if (t8 == target_vec && k == target_lane)
        g -= 1.0f;
      out.v[k] = to_bf16(g * grad_mul);
    }
    st8_tk(d_logits + base + tok_base, out);
  }
  if (threadIdx.x == 0) {
    if (row_losses) {
      row_losses[row] = row_loss;
    } else if (gridDim.x == 1) {
      *loss = accumulate_loss ? (*loss + row_loss) : row_loss;
    } else {
      atomicAdd(loss, row_loss);
    }
  }
}

__device__ __forceinline__ float sample_value(bf16 x) { return to_float(x); }
__device__ __forceinline__ float sample_value(float x) { return x; }
struct alignas(16) Float8Tk { float v[8]; };
__device__ __forceinline__ Float8Tk ld8_tk(const float *p) {
  Float8Tk out;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    out.v[i] = p[i];
  return out;
}

__global__ void import_shift(int channels, int stride, int row,
                             const bf16 *src, half *dst, int elapsed,
                             int *time) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int l = blockIdx.y;
  if (c < channels)
    dst[(size_t(l) * stride + row) * channels + c] =
        __float2half(to_float(src[l * channels + c]));
  if (!c && !l)
    time[row] = elapsed;
}

// Wave64/Wave32-portable fused GPU online-softmax inverse-CDF sampler.
template <typename T>
__global__ __launch_bounds__(kThreads) void sample_logits_kernel_v8(
    int vocab, const T *__restrict__ logits,
    const float *__restrict__ inv_temperature_ptr,
    const float *__restrict__ u01_ptr, int *__restrict__ out_tokens,
    float *__restrict__ out_logprobs, int *__restrict__ bad_flag) {
#if defined(__GFX8__) || defined(__GFX9__)
  constexpr int kWave = 64;
#else
  constexpr int kWave = 32;
#endif
  constexpr int kNumWaves = kThreads / kWave;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const int vocab8 = vocab >> 3;
  const long long base = static_cast<long long>(row) * vocab;
  const float inv_temp = inv_temperature_ptr[0];

  __shared__ float sm[8], ss[8];
  __shared__ int s_bad;
  if (tid == 0)
    s_bad = 0;
  __syncthreads();

  // Pass 1: 128-bit coalesced online softmax + non-finite check
  OnlineSoftmax acc{-FLT_MAX, 0.0f};
  int local_bad = 0;
  for (int v = tid; v < vocab8; v += kThreads) {
    const auto pack =
        ld8_tk(logits + base + (static_cast<long long>(v) << 3));
    float vals[8];
    float m8 = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float x = sample_value(pack.v[k]) * inv_temp;
      if (!isfinite(x))
        local_bad = 1;
      vals[k] = x;
      m8 = fmaxf(m8, x);
    }
    float s8 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      s8 += expf(vals[k] - m8);
    acc = online_combine(acc, {m8, s8});
  }
  if (local_bad)
    atomicExch(&s_bad, 1);
  const OnlineSoftmax tot = block_online_softmax_hip(acc, sm, ss);
  const float max_logit = tot.m;
  const float sum_exp = tot.s;
  if (s_bad || !isfinite(max_logit) || !isfinite(sum_exp) || sum_exp <= 0.0f) {
    if (tid == 0) {
      atomicExch(bad_flag, 1);
      out_tokens[row] = 0;
      out_logprobs[row] = 0.0f;
    }
    return;
  }

  // Pass 2: block-wide prefix scan in 2,048-token chunks with early exit
  const float u = fminf(fmaxf(u01_ptr[row], 0.0f), 0.99999994f);
  const float threshold = u * sum_exp;
  float running_sum = 0.0f;
  __shared__ float wave_sums[kNumWaves];
  __shared__ int found_tok;
  __shared__ int last_pos_tok;
  if (tid == 0) {
    found_tok = vocab;
    last_pos_tok = -1;
  }
  __syncthreads();
  int local_last_pos = -1;

  for (int chunk_base = 0; chunk_base < vocab8; chunk_base += kThreads) {
    const int v = chunk_base + tid;
    float p[8];
    float t_sum = 0.0f;
    int last_k = -1;
    if (v < vocab8) {
      const auto pack =
          ld8_tk(logits + base + (static_cast<long long>(v) << 3));
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        p[k] = expf(sample_value(pack.v[k]) * inv_temp - max_logit);
        t_sum += p[k];
        if (p[k] > 0.0f)
          last_k = k;
      }
      if (last_k >= 0)
        local_last_pos = (v << 3) + last_k;
    }
    float w_inc = t_sum;
#pragma unroll
    for (int offset = 1; offset < kWave; offset <<= 1) {
      const float prev = __shfl_up(w_inc, offset, kWave);
      if (lane >= offset)
        w_inc += prev;
    }
    const float lane_excl = w_inc - t_sum;
    if (lane == kWave - 1)
      wave_sums[wave] = w_inc;
    __syncthreads();
    if (tid == 0) {
      float run = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWaves; ++w) {
        run += wave_sums[w];
        wave_sums[w] = run;
      }
    }
    __syncthreads();
    const float wave_excl = (wave > 0) ? wave_sums[wave - 1] : 0.0f;
    const float chunk_total = wave_sums[kNumWaves - 1];
    if (chunk_total > 0.0f && running_sum + chunk_total >= threshold) {
      const float t_end = running_sum + (wave_excl + w_inc);
      if (v < vocab8 && last_k >= 0 && t_end >= threshold) {
        const float prefix = wave_excl + lane_excl;
        float acc_p = 0.0f;
        int picked = (v << 3) + last_k;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc_p += p[k];
          if (p[k] > 0.0f && running_sum + (prefix + acc_p) >= threshold) {
            picked = (v << 3) + k;
            break;
          }
        }
        atomicMin(&found_tok, picked);
      }
      __syncthreads();
      break;
    }
    running_sum += chunk_total;
    __syncthreads();
  }

  if (found_tok >= vocab) {
    if (local_last_pos >= 0)
      atomicMax(&last_pos_tok, local_last_pos);
    __syncthreads();
  }
  if (tid == 0) {
    const int tok = (found_tok < vocab)
                        ? found_tok
                        : (last_pos_tok >= 0 ? last_pos_tok : 0);
    out_tokens[row] = tok;
    out_logprobs[row] =
        sample_value(logits[base + tok]) * inv_temp - max_logit - logf(sum_exp);
  }
}

__global__ __launch_bounds__(kThreads) void sample_logits_bf16_kernel_scalar(
    int vocab, const bf16 *__restrict__ logits,
    const float *__restrict__ inv_temperature_ptr,
    const float *__restrict__ u01_ptr, int *__restrict__ out_tokens,
    float *__restrict__ out_logprobs, int *__restrict__ bad_flag) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const long long base = static_cast<long long>(row) * vocab;
  const float inv_temp = inv_temperature_ptr[0];
  __shared__ float sm[8], ss[8];
  __shared__ int s_bad;
  if (tid == 0)
    s_bad = 0;
  __syncthreads();
  OnlineSoftmax acc{-FLT_MAX, 0.0f};
  int local_bad = 0;
  for (int t = tid; t < vocab; t += kThreads) {
    const float x = to_float(logits[base + t]) * inv_temp;
    if (!isfinite(x))
      local_bad = 1;
    acc = online_combine(acc, {x, 1.0f});
  }
  if (local_bad)
    atomicExch(&s_bad, 1);
  const OnlineSoftmax tot = block_online_softmax_hip(acc, sm, ss);
  if (s_bad || !isfinite(tot.m) || !isfinite(tot.s) || tot.s <= 0.0f) {
    if (tid == 0) {
      atomicExch(bad_flag, 1);
      out_tokens[row] = 0;
      out_logprobs[row] = 0.0f;
    }
    return;
  }
#if defined(__GFX8__) || defined(__GFX9__)
  constexpr int kWave = 64;
#else
  constexpr int kWave = 32;
#endif
  constexpr int kNumWaves = kThreads / kWave;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const float u = fminf(fmaxf(u01_ptr[row], 0.0f), 0.99999994f);
  const float threshold = u * tot.s;
  float running_sum = 0.0f;
  __shared__ float wave_sums[kNumWaves];
  __shared__ int found_tok;
  __shared__ int last_pos_tok;
  if (tid == 0) {
    found_tok = vocab;
    last_pos_tok = -1;
  }
  __syncthreads();
  int local_last_pos = -1;
  for (int chunk_base = 0; chunk_base < vocab; chunk_base += kThreads) {
    const int t = chunk_base + tid;
    const float p =
        (t < vocab) ? expf(to_float(logits[base + t]) * inv_temp - tot.m)
                    : 0.0f;
    if (t < vocab && p > 0.0f)
      local_last_pos = t;
    float w_inc = p;
#pragma unroll
    for (int offset = 1; offset < kWave; offset <<= 1) {
      const float prev = __shfl_up(w_inc, offset, kWave);
      if (lane >= offset)
        w_inc += prev;
    }
    if (lane == kWave - 1)
      wave_sums[wave] = w_inc;
    __syncthreads();
    if (tid == 0) {
      float run = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWaves; ++w) {
        run += wave_sums[w];
        wave_sums[w] = run;
      }
    }
    __syncthreads();
    const float wave_excl = (wave > 0) ? wave_sums[wave - 1] : 0.0f;
    const float chunk_total = wave_sums[kNumWaves - 1];
    if (chunk_total > 0.0f && running_sum + chunk_total >= threshold) {
      const float t_end = running_sum + (wave_excl + w_inc);
      if (t < vocab && p > 0.0f && t_end >= threshold)
        atomicMin(&found_tok, t);
      __syncthreads();
      break;
    }
    running_sum += chunk_total;
    __syncthreads();
  }
  if (found_tok >= vocab) {
    if (local_last_pos >= 0)
      atomicMax(&last_pos_tok, local_last_pos);
    __syncthreads();
  }
  if (tid == 0) {
    const int tok = (found_tok < vocab)
                        ? found_tok
                        : (last_pos_tok >= 0 ? last_pos_tok : 0);
    out_tokens[row] = tok;
    out_logprobs[row] =
        to_float(logits[base + tok]) * inv_temp - tot.m - logf(tot.s);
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

__global__ __launch_bounds__(kThreads) void gradient_norm_check_grouped_kernel(
    const float *__restrict__ grad,
    const GradNormSegment *__restrict__ segments,
    double *__restrict__ norm_sq_groups, int *__restrict__ bad_flag) {
  __shared__ double s_sq[kThreads];
  __shared__ int s_bad;
  if (threadIdx.x == 0)
    s_bad = 0;
  __syncthreads();
  const GradNormSegment seg = segments[blockIdx.x];
  double local_sq = 0.0;
  int local_bad = 0;
  for (std::uint64_t i = threadIdx.x; i < seg.count; i += blockDim.x) {
    const float x = grad[seg.offset + i];
    if (!isfinite(x) || fabsf(x) > 1.0e18f)
      local_bad = 1;
    else
      local_sq += static_cast<double>(x) * static_cast<double>(x);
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
    atomicAdd(norm_sq_groups + seg.group, s_sq[0]);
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
    float inv_bias2, float epsilon, float weight_decay, float grad_scale,
    bool zero_gradient) {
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
    gi *= grad_scale;
    mi = beta1 * mi + one_m_b1 * gi;
    vi = beta2 * vi + one_m_b2 * gi * gi;
    // Decoupled AdamW weight decay (does not pollute first/second moments).
    if (weight_decay != 0.0f)
      pi *= (1.0f - lr * weight_decay);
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
                            float grad_scale, bool zero_gradient) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const float g = gradient[i] * grad_scale;
  const float m = beta1 * moment1[i] + (1.0f - beta1) * g;
  const float v = beta2 * moment2[i] + (1.0f - beta2) * g * g;
  moment1[i] = m;
  moment2[i] = v;
  // Decoupled AdamW weight decay (does not pollute first/second moments).
  float p = parameter[i];
  if (weight_decay != 0.0f)
    p *= (1.0f - lr * weight_decay);
  parameter[i] = p - lr * (m * inv_bias1) / (sqrtf(v * inv_bias2) + epsilon);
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
    const float g = gradient[base + i] * config.grad_scale;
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

void cross_entropy_forward_backward_bf16(
    hipStream_t stream, int rows, int vocab, const bf16 *logits,
    const int *targets, int ignore_index, float *loss, bf16 *d_logits,
    float gradient_scale, const float *row_weights, float temperature,
    bool accumulate_loss, const CrossEntropyOptions &options) {
  if (rows <= 0 || vocab <= 0 || !logits || !targets || !loss || !d_logits ||
      !std::isfinite(gradient_scale) || gradient_scale <= 0 ||
      !std::isfinite(temperature) || temperature <= 0 ||
      !std::isfinite(options.rkl_clip) || options.rkl_clip <= 0.0f ||
      !std::isfinite(options.ppo_clip_low) || options.ppo_clip_low < 0.0f ||
      options.ppo_clip_low >= 1.0f ||
      !std::isfinite(options.ppo_clip_high) || options.ppo_clip_high < 0.0f ||
      !std::isfinite(options.ppo_dual_clip) ||
      (options.ppo_dual_clip != 0.0f && options.ppo_dual_clip <= 1.0f) ||
      !std::isfinite(options.tis_cap) || options.tis_cap < 0.0f ||
      !std::isfinite(options.kl_beta) || options.kl_beta < 0.0f ||
      !std::isfinite(options.kl_exp_cap) || options.kl_exp_cap < 1.0f ||
      (options.span_start != nullptr) != (options.span_len != nullptr)) {
    throw std::invalid_argument("invalid cross entropy arguments");
  }
  RlKernelConfig rl_cfg;
  rl_cfg.behavior_logprobs = options.behavior_logprobs;
  rl_cfg.ref_logprobs = options.ref_logprobs;
  rl_cfg.ppo_clip_low = options.ppo_clip_low;
  rl_cfg.ppo_clip_high = options.ppo_clip_high;
  rl_cfg.ppo_dual_clip = options.ppo_dual_clip;
  rl_cfg.tis_cap = options.tis_cap;
  rl_cfg.kl_beta = options.kl_beta;
  rl_cfg.kl_exp_cap = options.kl_exp_cap;
  rl_cfg.rl_metrics_out = options.rl_metrics_out;
  if (options.has_multi_token_rkl_spans &&
      (!options.teacher_logprobs || !options.span_start || !options.span_len ||
       !options.student_logprobs_scratch)) {
    throw std::invalid_argument(
        "multi-token RKL spans require teacher_logprobs, span_start, span_len, "
        "and student_logprobs_scratch");
  }
  float *row_losses = try_row_loss_scratch(stream, rows);
  if (!accumulate_loss && rows > 1 && row_losses == nullptr) {
    const hipError_t error = hipMemsetAsync(loss, 0, sizeof(float), stream);
    if (error != hipSuccess)
      throw std::runtime_error(hipGetErrorString(error));
  }
  if (options.has_multi_token_rkl_spans) {
    multi_span_logprob_kernel<<<rows, kThreads, 0, stream>>>(
        vocab, logits, targets, ignore_index, row_weights,
        options.teacher_logprobs, options.span_len,
        options.student_logprobs_scratch, temperature);
  }
  if ((vocab & 7) == 0 && aligned16_tk(logits) && aligned16_tk(d_logits)) {
    xent_kernel_v8<<<rows, kThreads, 0, stream>>>(
        vocab, logits, targets, ignore_index, gradient_scale / rows, loss,
        row_losses, accumulate_loss, d_logits, row_weights, temperature,
        options.soft_unlikelihood, options.teacher_logprobs, options.span_start,
        options.span_len,
        options.has_multi_token_rkl_spans ? options.student_logprobs_scratch
                                          : nullptr,
        options.rkl_clip, rl_cfg);
  } else {
    xent_kernel<<<rows, kThreads, 0, stream>>>(
        vocab, logits, targets, ignore_index, gradient_scale / rows, loss,
        row_losses, accumulate_loss, d_logits, row_weights, temperature,
        options.soft_unlikelihood, options.teacher_logprobs, options.span_start,
        options.span_len,
        options.has_multi_token_rkl_spans ? options.student_logprobs_scratch
                                          : nullptr,
        options.rkl_clip, rl_cfg);
  }
  if (row_losses != nullptr) {
    reduce_row_losses_kernel<<<1, kThreads, 0, stream>>>(
        row_losses, rows, loss, accumulate_loss);
  }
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

void gradient_norm_and_check_grouped_f32(
    hipStream_t stream, const float *gradient,
    const GradNormSegment *segments, int num_segments,
    double *out_norm_sq_groups, int num_groups, int *out_bad_flag) {
  if (!gradient || !segments || num_segments <= 0 || !out_norm_sq_groups ||
      num_groups <= 0 || !out_bad_flag) {
    throw std::invalid_argument("invalid grouped gradient norm arguments");
  }
  gpu_check(hipMemsetAsync(out_norm_sq_groups, 0,
                           static_cast<std::size_t>(num_groups) * sizeof(double),
                           stream),
            "zero grouped gradient norm_sq");
  gpu_check(hipMemsetAsync(out_bad_flag, 0, sizeof(int), stream),
            "zero grouped gradient bad_flag");
  gradient_norm_check_grouped_kernel<<<num_segments, kThreads, 0, stream>>>(
      gradient, segments, out_norm_sq_groups, out_bad_flag);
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

void import_decode_shift(hipStream_t stream, int layers, int channels, int stride,
                         int row, const bf16 *src, void *dst, int elapsed, int *time) {
  import_shift<<<dim3((channels + 255) / 256, 2 * layers), 256, 0, stream>>>(
      channels, stride, row, src, static_cast<half *>(dst), elapsed, time);
  gpu_check(hipGetLastError(), "import decode shifts");
}

void sample_logits_f32(hipStream_t stream, int rows, int vocab,
                       const float *logits, const float *inv_temperature,
                       const float *u01, int *tokens, float *lp, int *bad) {
  if (rows <= 0 || vocab <= 0 || vocab % 8 || !logits || !inv_temperature ||
      !u01 || !tokens || !lp || !bad)
    throw std::invalid_argument("invalid FP32 sampling arguments");
  gpu_check(hipMemsetAsync(bad, 0, sizeof(int), stream), "clear bad logits");
  sample_logits_kernel_v8<float><<<rows, kThreads, 0, stream>>>(
      vocab, logits, inv_temperature, u01, tokens, lp, bad);
  gpu_check(hipGetLastError(), "sample FP32 decode logits");
}

void sample_logits_bf16(hipStream_t stream, int rows, int vocab,
                        const bf16 *logits, const float *inv_temperature,
                        const float *u01, int *out_tokens, float *out_logprobs,
                        int *bad_flag) {
  if (rows <= 0 || vocab <= 0 || !logits || !inv_temperature || !u01 ||
      !out_tokens || !out_logprobs || !bad_flag) {
    throw std::invalid_argument("invalid GPU sampling arguments");
  }
  gpu_check(hipMemsetAsync(bad_flag, 0, sizeof(int), stream),
            "zero sample bad_flag");
  if ((vocab & 7) == 0 && aligned16_tk(logits)) {
    sample_logits_kernel_v8<bf16><<<rows, kThreads, 0, stream>>>(
        vocab, logits, inv_temperature, u01, out_tokens, out_logprobs,
        bad_flag);
  } else {
    sample_logits_bf16_kernel_scalar<<<rows, kThreads, 0, stream>>>(
        vocab, logits, inv_temperature, u01, out_tokens, out_logprobs,
        bad_flag);
  }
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
      !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
      config.learning_rate * config.weight_decay >= 1.0f ||
      !std::isfinite(config.grad_scale) || config.grad_scale <= 0.0f)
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
      step == 0 || !std::isfinite(config.learning_rate) ||
      config.learning_rate <= 0.0f || config.beta1 < 0.0f ||
      config.beta1 >= 1.0f || config.beta2 < 0.0f || config.beta2 >= 1.0f ||
      !std::isfinite(config.epsilon) || config.epsilon <= 0.0f ||
      !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
      config.learning_rate * config.weight_decay >= 1.0f ||
      !std::isfinite(config.grad_scale) || config.grad_scale <= 0.0f) {
    throw std::invalid_argument("invalid state Adam arguments");
  }
  const double b1 = static_cast<double>(config.beta1);
  const double b2 = static_cast<double>(config.beta2);
  const double s = static_cast<double>(step);
  const float inv_bias1 =
      static_cast<float>(1.0 / (1.0 - std::pow(b1, s)));
  const float inv_bias2 =
      static_cast<float>(1.0 / (1.0 - std::pow(b2, s)));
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
        config.weight_decay, config.grad_scale, zero_gradient);
    return;
  }
  adam_kernel<<<blocks(elements), kThreads, 0, stream>>>(
      time_state, gradient, moment1, moment2, elements, config.learning_rate,
      config.beta1, config.beta2, inv_bias1, inv_bias2, config.epsilon,
      config.weight_decay, config.grad_scale, zero_gradient);
}

} // namespace rwkv_bf16_training
