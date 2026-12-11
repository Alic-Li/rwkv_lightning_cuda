#include "layer_norm.cuh"
#include <cassert>
#include <stdexcept>
#include "tensor_kernel_utils.hpp"

namespace {

using dtype = half;
using namespace rwkv7_tensor;

__global__ void layer_norm_f16_kernel(
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * C;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
    sum += v;
  }
  sum = block_sum_t<LN_THREADS>(sum);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  float sum_var = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<LN_THREADS>(sum_var);
  const float var = sum_var * inv_c;
  const float rstd = rsqrtf(var + eps);
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
    const float w = __half2float(*reinterpret_cast<const __half*>(weight + c));
    const float b = __half2float(*reinterpret_cast<const __half*>(bias + c));
    *reinterpret_cast<__half*>(y + base + c) = __float2half_rn((v - mean) * rstd * w + b);
  }
}

__global__ void add_layer_norm_f16_kernel(
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ x_out,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * C;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    sum += v;
  }
  sum = block_sum_t<LN_THREADS>(sum);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  float sum_var = 0.0f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<LN_THREADS>(sum_var);
  const float rstd = rsqrtf(sum_var * inv_c + eps);
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float w = __half2float(*reinterpret_cast<const __half*>(weight + c));
    const float b = __half2float(*reinterpret_cast<const __half*>(bias + c));
    *reinterpret_cast<__half*>(x_out + base + c) = __float2half_rn(v);
    *reinterpret_cast<__half*>(y + base + c) = __float2half_rn((v - mean) * rstd * w + b);
  }
}

template <int Threads, bool VecStats, bool VecOut>
__global__ __launch_bounds__(Threads, 1) void layer_norm_f16_small_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * LN_SMALL_C;
  float sum = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 v = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      sum += v.x + v.y;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
      sum += v;
    }
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 v = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      const float dx = v.x - mean;
      const float dy = v.y - mean;
      sum_var += dx * dx + dy * dy;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
      const float d = v - mean;
      sum_var += d * d;
    }
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
  if constexpr (VecOut) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 v = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[idx]);
      const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[idx]);
      reinterpret_cast<__half2*>(y + base)[idx] = __floats2half2_rn(
          (v.x - mean) * rstd * w.x + b.x,
          (v.y - mean) * rstd * w.y + b.y);
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c));
      const float w = __half2float(*reinterpret_cast<const __half*>(weight + c));
      const float b = __half2float(*reinterpret_cast<const __half*>(bias + c));
      *reinterpret_cast<__half*>(y + base + c) = __float2half_rn((v - mean) * rstd * w + b);
    }
  }
}

template <int Threads, bool VecStats, bool VecOut>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_f16_small_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ x_out,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * LN_SMALL_C;
  float sum = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + base)[idx]);
      sum += xv.x + rv.x + xv.y + rv.y;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + base + c));
      sum += v;
    }
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + base)[idx]);
      const float dx = xv.x + rv.x - mean;
      const float dy = xv.y + rv.y - mean;
      sum_var += dx * dx + dy * dy;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + base + c));
      const float d = v - mean;
      sum_var += d * d;
    }
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
  if constexpr (VecOut) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + base)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + base)[idx]);
      const float sx = xv.x + rv.x;
      const float sy = xv.y + rv.y;
      const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[idx]);
      const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[idx]);
      reinterpret_cast<__half2*>(x_out + base)[idx] = __floats2half2_rn(sx, sy);
      reinterpret_cast<__half2*>(y + base)[idx] = __floats2half2_rn(
          (sx - mean) * rstd * w.x + b.x,
          (sy - mean) * rstd * w.y + b.y);
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + base + c));
      const float w = __half2float(*reinterpret_cast<const __half*>(weight + c));
      const float b = __half2float(*reinterpret_cast<const __half*>(bias + c));
      *reinterpret_cast<__half*>(x_out + base + c) = __float2half_rn(v);
      *reinterpret_cast<__half*>(y + base + c) = __float2half_rn((v - mean) * rstd * w + b);
    }
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_cmix_mix_f16_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ x_out,
    dtype* __restrict__ mixed,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * LN_SMALL_C;
  float sum = 0.0f;
  const int64_t base2 = base >> 1;
  constexpr int pairs = LN_SMALL_C >> 1;
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    sum += xv.x + rv.x + xv.y + rv.y;
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const float d0 = x0 - mean;
    const float d1 = x1 - mean;
    sum_var += d0 * d0 + d1 * d1;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float2 prev = __half22float2(reinterpret_cast<const __half2*>(shift_state)[base2 + p]);
    const float2 mix = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(mixed)[base2 + p] =
        __floats2half2_rn(yv.x + (prev.x - yv.x) * mix.x, yv.y + (prev.y - yv.y) * mix.y);
    reinterpret_cast<__half2*>(shift_state)[base2 + p] = y2;
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_cmix_mix_f16_scalar_stats_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ x_out,
    dtype* __restrict__ mixed,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * LN_SMALL_C;
  const int64_t base2 = base >> 1;
  constexpr int pairs = LN_SMALL_C >> 1;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
    const int c = threadIdx.x + k * Threads;
    sum += __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
           __half2float(*reinterpret_cast<const __half*>(residual + base + c));
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
    const int c = threadIdx.x + k * Threads;
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float2 prev = __half22float2(reinterpret_cast<const __half2*>(shift_state)[base2 + p]);
    const float2 mix = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(mixed)[base2 + p] =
        __floats2half2_rn(yv.x + (prev.x - yv.x) * mix.x, yv.y + (prev.y - yv.y) * mix.y);
    reinterpret_cast<__half2*>(shift_state)[base2 + p] = y2;
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_tmix_mix6_f16_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ x_out,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base2 = row * (LN_SMALL_C >> 1);
  constexpr int pairs = LN_SMALL_C >> 1;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    sum += xv.x + rv.x + xv.y + rv.y;
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const float d0 = x0 - mean;
    const float d1 = x1 - mean;
    sum_var += d0 * d0 + d1 * d1;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float2 prev = __half22float2(reinterpret_cast<const __half2*>(shift_state)[base2 + p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    const float dx0 = prev.x - yv.x;
    const float dx1 = prev.y - yv.y;
    const float2 mr = __half22float2(reinterpret_cast<const __half2*>(x_r)[p]);
    const float2 mw = __half22float2(reinterpret_cast<const __half2*>(x_w)[p]);
    const float2 mk = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float2 mv = __half22float2(reinterpret_cast<const __half2*>(x_v)[p]);
    const float2 ma = __half22float2(reinterpret_cast<const __half2*>(x_a)[p]);
    const float2 mg = __half22float2(reinterpret_cast<const __half2*>(x_g)[p]);
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(out_r)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mr.x, yv.y + dx1 * mr.y);
    reinterpret_cast<__half2*>(out_w)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mw.x, yv.y + dx1 * mw.y);
    reinterpret_cast<__half2*>(out_k)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mk.x, yv.y + dx1 * mk.y);
    reinterpret_cast<__half2*>(out_v)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mv.x, yv.y + dx1 * mv.y);
    reinterpret_cast<__half2*>(out_a)[base2 + p] = __floats2half2_rn(yv.x + dx0 * ma.x, yv.y + dx1 * ma.y);
    reinterpret_cast<__half2*>(out_g)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mg.x, yv.y + dx1 * mg.y);
    reinterpret_cast<__half2*>(shift_state)[base2 + p] = y2;
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_tmix_mix6_f16_scalar_stats_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ x_out,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t rows,
    float eps) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * LN_SMALL_C;
  const int64_t base2 = row * (LN_SMALL_C >> 1);
  constexpr int pairs = LN_SMALL_C >> 1;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
    const int c = threadIdx.x + k * Threads;
    sum += __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
           __half2float(*reinterpret_cast<const __half*>(residual + base + c));
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
    const int c = threadIdx.x + k * Threads;
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
#pragma unroll
  for (int k = 0; k < pairs / Threads; ++k) {
    const int p = threadIdx.x + k * Threads;
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float2 prev = __half22float2(reinterpret_cast<const __half2*>(shift_state)[base2 + p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    const float dx0 = prev.x - yv.x;
    const float dx1 = prev.y - yv.y;
    const float2 mr = __half22float2(reinterpret_cast<const __half2*>(x_r)[p]);
    const float2 mw = __half22float2(reinterpret_cast<const __half2*>(x_w)[p]);
    const float2 mk = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float2 mv = __half22float2(reinterpret_cast<const __half2*>(x_v)[p]);
    const float2 ma = __half22float2(reinterpret_cast<const __half2*>(x_a)[p]);
    const float2 mg = __half22float2(reinterpret_cast<const __half2*>(x_g)[p]);
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(out_r)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mr.x, yv.y + dx1 * mr.y);
    reinterpret_cast<__half2*>(out_w)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mw.x, yv.y + dx1 * mw.y);
    reinterpret_cast<__half2*>(out_k)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mk.x, yv.y + dx1 * mk.y);
    reinterpret_cast<__half2*>(out_v)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mv.x, yv.y + dx1 * mv.y);
    reinterpret_cast<__half2*>(out_a)[base2 + p] = __floats2half2_rn(yv.x + dx0 * ma.x, yv.y + dx1 * ma.y);
    reinterpret_cast<__half2*>(out_g)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mg.x, yv.y + dx1 * mg.y);
    reinterpret_cast<__half2*>(shift_state)[base2 + p] = y2;
  }
}

template <int Threads, bool VecStats, bool VecOut>
__global__ __launch_bounds__(Threads, 1) void add_last_layer_norm_f16_small_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t B,
    int64_t T,
    float eps) {
  const int64_t bidx = blockIdx.x;
  if (bidx >= B) {
    return;
  }
  const int64_t src = (bidx * T + (T - 1)) * LN_SMALL_C;
  const int64_t dst = bidx * LN_SMALL_C;
  float sum = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + src)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + src)[idx]);
      sum += xv.x + rv.x + xv.y + rv.y;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + src + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + src + c));
      sum += v;
    }
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum * (1.0f / static_cast<float>(LN_SMALL_C));
  float sum_var = 0.0f;
  if constexpr (VecStats) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + src)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + src)[idx]);
      const float dx = xv.x + rv.x - mean;
      const float dy = xv.y + rv.y - mean;
      sum_var += dx * dx + dy * dy;
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + src + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + src + c));
      const float d = v - mean;
      sum_var += d * d;
    }
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var * (1.0f / static_cast<float>(LN_SMALL_C)) + eps);
  if constexpr (VecOut) {
#pragma unroll
    for (int k = 0; k < (LN_SMALL_C / 2) / Threads; ++k) {
      const int idx = threadIdx.x + k * Threads;
      const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + src)[idx]);
      const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + src)[idx]);
      const float sx = xv.x + rv.x;
      const float sy = xv.y + rv.y;
      const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[idx]);
      const float2 bb = __half22float2(reinterpret_cast<const __half2*>(bias)[idx]);
      reinterpret_cast<__half2*>(y + dst)[idx] = __floats2half2_rn(
          (sx - mean) * rstd * w.x + bb.x,
          (sy - mean) * rstd * w.y + bb.y);
    }
  } else {
#pragma unroll
    for (int k = 0; k < LN_SMALL_C / Threads; ++k) {
      const int c = threadIdx.x + k * Threads;
      const float v = __half2float(*reinterpret_cast<const __half*>(x + src + c)) +
                      __half2float(*reinterpret_cast<const __half*>(residual + src + c));
      const float w = __half2float(*reinterpret_cast<const __half*>(weight + c));
      const float bb = __half2float(*reinterpret_cast<const __half*>(bias + c));
      *reinterpret_cast<__half*>(y + dst + c) = __float2half_rn((v - mean) * rstd * w + bb);
    }
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_last_layer_norm_f16_generic_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t B,
    int64_t T,
    int C,
    float eps,
    const int32_t* __restrict__ output_tok_indices = nullptr) {
  const int64_t bidx = blockIdx.x;
  if (bidx >= B) {
    return;
  }
  const int64_t src_row = output_tok_indices
      ? static_cast<int64_t>(output_tok_indices[bidx])
      : (bidx * T + (T - 1));
  const int64_t src = src_row * static_cast<int64_t>(C);
  const int64_t dst = bidx * static_cast<int64_t>(C);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    sum += __half2float(*reinterpret_cast<const __half*>(x + src + c)) +
           __half2float(*reinterpret_cast<const __half*>(residual + src + c));
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum / static_cast<float>(C);
  float sum_var = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + src + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + src + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var / static_cast<float>(C) + eps);
  const int pairs = C >> 1;
  for (int p = threadIdx.x; p < pairs; p += Threads) {
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x + src)[p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual + src)[p]);
    const float sx = xv.x + rv.x;
    const float sy = xv.y + rv.y;
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 bb = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    reinterpret_cast<__half2*>(y + dst)[p] = __floats2half2_rn(
        (sx - mean) * rstd * w.x + bb.x,
        (sy - mean) * rstd * w.y + bb.y);
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_cmix_mix_f16_generic_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ x_out,
    dtype* __restrict__ mixed,
    int64_t rows,
    int C,
    float eps,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int slot = slot_indices ? slot_indices[row] : static_cast<int>(row);
  const int64_t base = row * static_cast<int64_t>(C);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    sum += __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
           __half2float(*reinterpret_cast<const __half*>(residual + base + c));
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum / static_cast<float>(C);
  float sum_var = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var / static_cast<float>(C) + eps);
  const int pairs = C >> 1;
  const int64_t base2 = base >> 1;
  const int64_t shift_base2 = (slot >= 0) ? (static_cast<int64_t>(slot) * pairs) : 0;
  for (int p = threadIdx.x; p < pairs; p += Threads) {
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float2 mix = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    const float2 prev = (slot >= 0)
        ? __half22float2(reinterpret_cast<const __half2*>(shift_state)[shift_base2 + p])
        : yv;
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(mixed)[base2 + p] =
        __floats2half2_rn(yv.x + (prev.x - yv.x) * mix.x, yv.y + (prev.y - yv.y) * mix.y);
    if (slot >= 0) {
      reinterpret_cast<__half2*>(shift_state)[shift_base2 + p] = y2;
    }
  }
}

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void add_layer_norm_tmix_mix6_f16_generic_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ x_out,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t rows,
    int C,
    float eps,
    const int32_t* __restrict__ slot_indices = nullptr) {
  const int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int slot = slot_indices ? slot_indices[row] : static_cast<int>(row);
  const int64_t base = row * static_cast<int64_t>(C);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    sum += __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
           __half2float(*reinterpret_cast<const __half*>(residual + base + c));
  }
  sum = block_sum_t<Threads>(sum);
  const float mean = sum / static_cast<float>(C);
  float sum_var = 0.0f;
  for (int c = threadIdx.x; c < C; c += Threads) {
    const float v = __half2float(*reinterpret_cast<const __half*>(x + base + c)) +
                    __half2float(*reinterpret_cast<const __half*>(residual + base + c));
    const float d = v - mean;
    sum_var += d * d;
  }
  sum_var = block_sum_t<Threads>(sum_var);
  const float rstd = rsqrtf(sum_var / static_cast<float>(C) + eps);
  const int pairs = C >> 1;
  const int64_t base2 = base >> 1;
  const int64_t shift_base2 = (slot >= 0) ? (static_cast<int64_t>(slot) * pairs) : 0;
  for (int p = threadIdx.x; p < pairs; p += Threads) {
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    const float2 prev = (slot >= 0)
        ? __half22float2(reinterpret_cast<const __half2*>(shift_state)[shift_base2 + p])
        : yv;
    const float dx0 = prev.x - yv.x;
    const float dx1 = prev.y - yv.y;
    const float2 mr = __half22float2(reinterpret_cast<const __half2*>(x_r)[p]);
    const float2 mw = __half22float2(reinterpret_cast<const __half2*>(x_w)[p]);
    const float2 mk = __half22float2(reinterpret_cast<const __half2*>(x_k)[p]);
    const float2 mv = __half22float2(reinterpret_cast<const __half2*>(x_v)[p]);
    const float2 ma = __half22float2(reinterpret_cast<const __half2*>(x_a)[p]);
    const float2 mg = __half22float2(reinterpret_cast<const __half2*>(x_g)[p]);
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(out_r)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mr.x, yv.y + dx1 * mr.y);
    reinterpret_cast<__half2*>(out_w)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mw.x, yv.y + dx1 * mw.y);
    reinterpret_cast<__half2*>(out_k)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mk.x, yv.y + dx1 * mk.y);
    reinterpret_cast<__half2*>(out_v)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mv.x, yv.y + dx1 * mv.y);
    reinterpret_cast<__half2*>(out_a)[base2 + p] = __floats2half2_rn(yv.x + dx0 * ma.x, yv.y + dx1 * ma.y);
    reinterpret_cast<__half2*>(out_g)[base2 + p] = __floats2half2_rn(yv.x + dx0 * mg.x, yv.y + dx1 * mg.y);
    if (slot >= 0) {
      reinterpret_cast<__half2*>(shift_state)[shift_base2 + p] = y2;
    }
  }
}

__device__ __forceinline__ void unpack_u4_to_f8(uint4 q, float out[8]) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y;
  out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f8_to_u4(const float in[8]) {
  uint4 q;
  const __half2 h0 = __floats2half2_rn(in[0], in[1]);
  const __half2 h1 = __floats2half2_rn(in[2], in[3]);
  const __half2 h2 = __floats2half2_rn(in[4], in[5]);
  const __half2 h3 = __floats2half2_rn(in[6], in[7]);
  q.x = *reinterpret_cast<const unsigned int*>(&h0);
  q.y = *reinterpret_cast<const unsigned int*>(&h1);
  q.z = *reinterpret_cast<const unsigned int*>(&h2);
  q.w = *reinterpret_cast<const unsigned int*>(&h3);
  return q;
}

// Single-pass register-cached 16B uint4 LayerNorm kernels for C = Threads * 8
// (covers C=1024/128t, C=2048/256t, C=2560/320t, C=4096/512t).
// Eliminates 2 redundant global reads of x/residual, scalar 2B loads on C=2560,
// and the Block=1024 1-block/SM wave tail on C=4096 while keeping exact 2-pass FP32 variance.
template <int CVal, int Threads>
__global__ __launch_bounds__(Threads, kNormMinBlocks<Threads>) void layer_norm_f16_fast_u4_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  static_assert(CVal == Threads * 8, "CVal must equal Threads * 8");
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int64_t base8 = row * Threads + tid;
  float v[8];
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(x)[base8], v);
  float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
  const float mean = block_sum_t<Threads>(sum) * (1.0f / static_cast<float>(CVal));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    sum_var = fmaf(d, d, sum_var);
  }
  const float rstd = rsqrtf(block_sum_t<Threads>(sum_var) * (1.0f / static_cast<float>(CVal)) + eps);
  float w[8], b[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(weight) + tid), w);
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(bias) + tid), b);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf((v[k] - mean) * rstd, w[k], b[k]);
  }
  reinterpret_cast<uint4*>(y)[base8] = pack_f8_to_u4(v);
}

template <int CVal, int Threads>
__global__ __launch_bounds__(Threads, kNormMinBlocks<Threads>) void add_layer_norm_f16_fast_u4_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ x_out,
    dtype* __restrict__ y,
    int64_t rows,
    float eps) {
  static_assert(CVal == Threads * 8, "CVal must equal Threads * 8");
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int64_t base8 = row * Threads + tid;
  float v[8], r[8];
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(x)[base8], v);
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(residual)[base8], r);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] += r[k];
    sum += v[k];
  }
  const float mean = block_sum_t<Threads>(sum) * (1.0f / static_cast<float>(CVal));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    sum_var = fmaf(d, d, sum_var);
  }
  const float rstd = rsqrtf(block_sum_t<Threads>(sum_var) * (1.0f / static_cast<float>(CVal)) + eps);
  reinterpret_cast<uint4*>(x_out)[base8] = pack_f8_to_u4(v);
  float w[8], b[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(weight) + tid), w);
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(bias) + tid), b);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf((v[k] - mean) * rstd, w[k], b[k]);
  }
  reinterpret_cast<uint4*>(y)[base8] = pack_f8_to_u4(v);
}

template <int CVal, int Threads>
__global__ __launch_bounds__(Threads, kNormMinBlocks<Threads>) void add_last_layer_norm_f16_fast_u4_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    dtype* __restrict__ y,
    int64_t B,
    int64_t T,
    float eps,
    const int32_t* __restrict__ output_tok_indices = nullptr) {
  static_assert(CVal == Threads * 8, "CVal must equal Threads * 8");
  const int64_t bidx = blockIdx.x;
  if (bidx >= B) return;
  const int tid = threadIdx.x;
  const int64_t src_row = output_tok_indices
      ? static_cast<int64_t>(output_tok_indices[bidx])
      : (bidx * T + (T - 1));
  const int64_t src8 = src_row * Threads + tid;
  const int64_t dst8 = bidx * Threads + tid;
  float v[8], r[8];
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(x)[src8], v);
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(residual)[src8], r);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] += r[k];
    sum += v[k];
  }
  const float mean = block_sum_t<Threads>(sum) * (1.0f / static_cast<float>(CVal));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    sum_var = fmaf(d, d, sum_var);
  }
  const float rstd = rsqrtf(block_sum_t<Threads>(sum_var) * (1.0f / static_cast<float>(CVal)) + eps);
  float w[8], b[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(weight) + tid), w);
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(bias) + tid), b);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf((v[k] - mean) * rstd, w[k], b[k]);
  }
  reinterpret_cast<uint4*>(y)[dst8] = pack_f8_to_u4(v);
}

template <int CVal, int Threads>
__global__ __launch_bounds__(Threads, kNormMinBlocks<Threads>) void add_layer_norm_cmix_mix_f16_fast_u4_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_k,
    dtype* __restrict__ x_out,
    dtype* __restrict__ mixed,
    int64_t rows,
    float eps,
    const int32_t* __restrict__ slot_indices = nullptr) {
  static_assert(CVal == Threads * 8, "CVal must equal Threads * 8");
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int slot = slot_indices ? slot_indices[row] : static_cast<int>(row);
  const int tid = threadIdx.x;
  const int64_t base8 = row * Threads + tid;
  float v[8], r[8];
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(x)[base8], v);
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(residual)[base8], r);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] += r[k];
    sum += v[k];
  }
  const float mean = block_sum_t<Threads>(sum) * (1.0f / static_cast<float>(CVal));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    sum_var = fmaf(d, d, sum_var);
  }
  const float rstd = rsqrtf(block_sum_t<Threads>(sum_var) * (1.0f / static_cast<float>(CVal)) + eps);
  reinterpret_cast<uint4*>(x_out)[base8] = pack_f8_to_u4(v);
  float w[8], b[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(weight) + tid), w);
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(bias) + tid), b);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf((v[k] - mean) * rstd, w[k], b[k]);
  }
  const uint4 y_u4 = pack_f8_to_u4(v);
  float prev[8], mix[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(x_k) + tid), mix);
  if (slot >= 0) {
    const int64_t shift8 = static_cast<int64_t>(slot) * Threads + tid;
    unpack_u4_to_f8(reinterpret_cast<const uint4*>(shift_state)[shift8], prev);
    reinterpret_cast<uint4*>(shift_state)[shift8] = y_u4;
  } else {
    unpack_u4_to_f8(y_u4, prev);
  }
  unpack_u4_to_f8(y_u4, v);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf(prev[k] - v[k], mix[k], v[k]);
  }
  reinterpret_cast<uint4*>(mixed)[base8] = pack_f8_to_u4(v);
}

template <int CVal, int Threads>
__global__ __launch_bounds__(Threads, kNormMinBlocks<Threads>) void add_layer_norm_tmix_mix6_f16_fast_u4_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ residual,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ weight,
    const dtype* __restrict__ bias,
    const dtype* __restrict__ x_r,
    const dtype* __restrict__ x_w,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ x_v,
    const dtype* __restrict__ x_a,
    const dtype* __restrict__ x_g,
    dtype* __restrict__ x_out,
    dtype* __restrict__ out_r,
    dtype* __restrict__ out_w,
    dtype* __restrict__ out_k,
    dtype* __restrict__ out_v,
    dtype* __restrict__ out_a,
    dtype* __restrict__ out_g,
    int64_t rows,
    float eps,
    const int32_t* __restrict__ slot_indices = nullptr) {
  static_assert(CVal == Threads * 8, "CVal must equal Threads * 8");
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int slot = slot_indices ? slot_indices[row] : static_cast<int>(row);
  const int tid = threadIdx.x;
  const int64_t base8 = row * Threads + tid;
  float v[8], r[8];
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(x)[base8], v);
  unpack_u4_to_f8(reinterpret_cast<const uint4*>(residual)[base8], r);
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] += r[k];
    sum += v[k];
  }
  const float mean = block_sum_t<Threads>(sum) * (1.0f / static_cast<float>(CVal));
  float sum_var = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    sum_var = fmaf(d, d, sum_var);
  }
  const float rstd = rsqrtf(block_sum_t<Threads>(sum_var) * (1.0f / static_cast<float>(CVal)) + eps);
  reinterpret_cast<uint4*>(x_out)[base8] = pack_f8_to_u4(v);
  float w[8], b[8];
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(weight) + tid), w);
  unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(bias) + tid), b);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = fmaf((v[k] - mean) * rstd, w[k], b[k]);
  }
  const uint4 y_u4 = pack_f8_to_u4(v);
  float dx[8];
  if (slot >= 0) {
    const int64_t shift8 = static_cast<int64_t>(slot) * Threads + tid;
    unpack_u4_to_f8(reinterpret_cast<const uint4*>(shift_state)[shift8], dx);
    reinterpret_cast<uint4*>(shift_state)[shift8] = y_u4;
  } else {
    unpack_u4_to_f8(y_u4, dx);
  }
  unpack_u4_to_f8(y_u4, v);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    dx[k] -= v[k];
  }
  auto emit_mix = [&](const dtype* mix_ptr, dtype* dst_ptr) {
    float m[8], o[8];
    unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(mix_ptr) + tid), m);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k] = fmaf(dx[k], m[k], v[k]);
    }
    reinterpret_cast<uint4*>(dst_ptr)[base8] = pack_f8_to_u4(o);
  };
  emit_mix(x_r, out_r);
  emit_mix(x_w, out_w);
  emit_mix(x_k, out_k);
  emit_mix(x_v, out_v);
  emit_mix(x_a, out_a);
  emit_mix(x_g, out_g);
}

inline bool aligned16_ptrs(std::uintptr_t mask) {
  return (mask & 15u) == 0u;
}

}  // namespace

void rwkv7_v3a_layer_norm_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* weight, const half* bias, half* y, float eps) {
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight) |
      reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(y);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      layer_norm_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(x, weight, bias, y, rows, eps);
      return;
    }
    if (C == 2560) {
      layer_norm_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(x, weight, bias, y, rows, eps);
      return;
    }
    if (C == 2048) {
      layer_norm_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(x, weight, bias, y, rows, eps);
      return;
    }
    if (C == 1024) {
      layer_norm_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(x, weight, bias, y, rows, eps);
      return;
    }
  }
  if (C == LN_SMALL_C) {
    if (rows >= 1024) {
      layer_norm_f16_small_kernel<LN_SMALL512_THREADS, true, true><<<rows, LN_SMALL512_THREADS, 0, stream>>>(
          x, weight, bias, y, rows, eps);
    } else if (rows >= 512) {
      layer_norm_f16_small_kernel<LN_SMALL512_THREADS, false, false><<<rows, LN_SMALL512_THREADS, 0, stream>>>(
          x, weight, bias, y, rows, eps);
    } else {
      layer_norm_f16_small_kernel<LN_SMALL_THREADS, false, false><<<rows, LN_SMALL_THREADS, 0, stream>>>(
          x, weight, bias, y, rows, eps);
    }
    return;
  }
  layer_norm_f16_kernel<<<rows, LN_THREADS, 0, stream>>>(C, x, weight, bias, y, rows, eps);
}

void rwkv7_v3a_add_layer_norm_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* x_out, half* y, float eps) {
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(bias) |
      reinterpret_cast<std::uintptr_t>(x_out) | reinterpret_cast<std::uintptr_t>(y);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_layer_norm_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
      return;
    }
    if (C == 2560) {
      add_layer_norm_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
      return;
    }
    if (C == 2048) {
      add_layer_norm_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
      return;
    }
    if (C == 1024) {
      add_layer_norm_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
      return;
    }
  }
  if (C == LN_SMALL_C) {
    if (rows >= 1024) {
      add_layer_norm_f16_small_kernel<LN_SMALL512_THREADS, true, true><<<rows, LN_SMALL512_THREADS, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
    } else if (rows >= 512) {
      add_layer_norm_f16_small_kernel<LN_SMALL512_THREADS, false, false><<<rows, LN_SMALL512_THREADS, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
    } else {
      add_layer_norm_f16_small_kernel<LN_SMALL_THREADS, false, false><<<rows, LN_SMALL_THREADS, 0, stream>>>(
          x, residual, weight, bias, x_out, y, rows, eps);
    }
    return;
  }
  add_layer_norm_f16_kernel<<<rows, LN_THREADS, 0, stream>>>(
      C, x, residual, weight, bias, x_out, y, rows, eps);
}

void rwkv7_v3a_add_last_layer_norm_f16_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* y, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(bias) |
      reinterpret_cast<std::uintptr_t>(y);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_last_layer_norm_f16_fast_u4_kernel<4096, 512><<<B, 512, 0, stream>>>(
          x, residual, weight, bias, y, B, T, eps);
      return;
    }
    if (C == 2560) {
      add_last_layer_norm_f16_fast_u4_kernel<2560, 320><<<B, 320, 0, stream>>>(
          x, residual, weight, bias, y, B, T, eps);
      return;
    }
    if (C == 2048) {
      add_last_layer_norm_f16_fast_u4_kernel<2048, 256><<<B, 256, 0, stream>>>(
          x, residual, weight, bias, y, B, T, eps);
      return;
    }
    if (C == 1024) {
      add_last_layer_norm_f16_fast_u4_kernel<1024, 128><<<B, 128, 0, stream>>>(
          x, residual, weight, bias, y, B, T, eps);
      return;
    }
  }
  if (C != LN_SMALL_C) {
    add_last_layer_norm_f16_generic_kernel<LN_THREADS><<<B, LN_THREADS, 0, stream>>>(
        x, residual, weight, bias, y, B, T, C, eps);
    return;
  }
  if (B >= 1024) {
    add_last_layer_norm_f16_small_kernel<LN_SMALL512_THREADS, true, true><<<B, LN_SMALL512_THREADS, 0, stream>>>(
        x, residual, weight, bias, y, B, T, eps);
  } else if (B >= 512) {
    add_last_layer_norm_f16_small_kernel<LN_SMALL512_THREADS, false, false><<<B, LN_SMALL512_THREADS, 0, stream>>>(
        x, residual, weight, bias, y, B, T, eps);
  } else {
    add_last_layer_norm_f16_small_kernel<LN_SMALL_THREADS, false, false><<<B, LN_SMALL_THREADS, 0, stream>>>(
        x, residual, weight, bias, y, B, T, eps);
  }
}

void rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(shift_state) | reinterpret_cast<std::uintptr_t>(weight) |
      reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(x_k) |
      reinterpret_cast<std::uintptr_t>(x_out) | reinterpret_cast<std::uintptr_t>(mixed);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps);
      return;
    }
    if (C == 2560) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps);
      return;
    }
    if (C == 2048) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps);
      return;
    }
    if (C == 1024) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps);
      return;
    }
  }
  if (C == LN_SMALL_C) {
    add_layer_norm_cmix_mix_f16_scalar_stats_kernel<LN_SMALL_THREADS><<<rows, LN_SMALL_THREADS, 0, stream>>>(
        x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps);
  } else {
    add_layer_norm_cmix_mix_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
        x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps);
  }
}

void rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(shift_state) | reinterpret_cast<std::uintptr_t>(weight) |
      reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(x_r) |
      reinterpret_cast<std::uintptr_t>(x_w) | reinterpret_cast<std::uintptr_t>(x_k) |
      reinterpret_cast<std::uintptr_t>(x_v) | reinterpret_cast<std::uintptr_t>(x_a) |
      reinterpret_cast<std::uintptr_t>(x_g) | reinterpret_cast<std::uintptr_t>(x_out) |
      reinterpret_cast<std::uintptr_t>(out_r) | reinterpret_cast<std::uintptr_t>(out_w) |
      reinterpret_cast<std::uintptr_t>(out_k) | reinterpret_cast<std::uintptr_t>(out_v) |
      reinterpret_cast<std::uintptr_t>(out_a) | reinterpret_cast<std::uintptr_t>(out_g);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps);
      return;
    }
    if (C == 2560) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps);
      return;
    }
    if (C == 2048) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps);
      return;
    }
    if (C == 1024) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps);
      return;
    }
  }
  if (C == LN_SMALL_C) {
    add_layer_norm_tmix_mix6_f16_scalar_stats_kernel<LN_SMALL_THREADS><<<rows, LN_SMALL_THREADS, 0, stream>>>(
        x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
        x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps);
  } else {
    add_layer_norm_tmix_mix6_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
        x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
        x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps);
  }
}

void rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
    cudaStream_t stream, int num_outputs, int C,
    const half* x, const half* residual, const int32_t* output_tok_indices,
    const half* weight, const half* bias, half* y, float eps) {
  if (num_outputs <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(bias) |
      reinterpret_cast<std::uintptr_t>(y);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_last_layer_norm_f16_fast_u4_kernel<4096, 512><<<num_outputs, 512, 0, stream>>>(
          x, residual, weight, bias, y, num_outputs, 1, eps, output_tok_indices);
      return;
    }
    if (C == 2560) {
      add_last_layer_norm_f16_fast_u4_kernel<2560, 320><<<num_outputs, 320, 0, stream>>>(
          x, residual, weight, bias, y, num_outputs, 1, eps, output_tok_indices);
      return;
    }
    if (C == 2048) {
      add_last_layer_norm_f16_fast_u4_kernel<2048, 256><<<num_outputs, 256, 0, stream>>>(
          x, residual, weight, bias, y, num_outputs, 1, eps, output_tok_indices);
      return;
    }
    if (C == 1024) {
      add_last_layer_norm_f16_fast_u4_kernel<1024, 128><<<num_outputs, 128, 0, stream>>>(
          x, residual, weight, bias, y, num_outputs, 1, eps, output_tok_indices);
      return;
    }
  }
  add_last_layer_norm_f16_generic_kernel<LN_THREADS><<<num_outputs, LN_THREADS, 0, stream>>>(
      x, residual, weight, bias, y, num_outputs, 1, C, eps, output_tok_indices);
}

void rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(shift_state) | reinterpret_cast<std::uintptr_t>(weight) |
      reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(x_k) |
      reinterpret_cast<std::uintptr_t>(x_out) | reinterpret_cast<std::uintptr_t>(mixed);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps, slot_indices);
      return;
    }
    if (C == 2560) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps, slot_indices);
      return;
    }
    if (C == 2048) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps, slot_indices);
      return;
    }
    if (C == 1024) {
      add_layer_norm_cmix_mix_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, eps, slot_indices);
      return;
    }
  }
  add_layer_norm_cmix_mix_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
      x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps, slot_indices);
}

void rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
    cudaStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(residual) |
      reinterpret_cast<std::uintptr_t>(shift_state) | reinterpret_cast<std::uintptr_t>(weight) |
      reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(x_r) |
      reinterpret_cast<std::uintptr_t>(x_w) | reinterpret_cast<std::uintptr_t>(x_k) |
      reinterpret_cast<std::uintptr_t>(x_v) | reinterpret_cast<std::uintptr_t>(x_a) |
      reinterpret_cast<std::uintptr_t>(x_g) | reinterpret_cast<std::uintptr_t>(x_out) |
      reinterpret_cast<std::uintptr_t>(out_r) | reinterpret_cast<std::uintptr_t>(out_w) |
      reinterpret_cast<std::uintptr_t>(out_k) | reinterpret_cast<std::uintptr_t>(out_v) |
      reinterpret_cast<std::uintptr_t>(out_a) | reinterpret_cast<std::uintptr_t>(out_g);
  if (aligned16_ptrs(align_mask)) {
    if (C == 4096) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<4096, 512><<<rows, 512, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps, slot_indices);
      return;
    }
    if (C == 2560) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<2560, 320><<<rows, 320, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps, slot_indices);
      return;
    }
    if (C == 2048) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<2048, 256><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps, slot_indices);
      return;
    }
    if (C == 1024) {
      add_layer_norm_tmix_mix6_f16_fast_u4_kernel<1024, 128><<<rows, 128, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, eps, slot_indices);
      return;
    }
  }
  add_layer_norm_tmix_mix6_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
      x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
      x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps, slot_indices);
}
