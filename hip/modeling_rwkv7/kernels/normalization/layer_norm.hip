#include "layer_norm.hip.hpp"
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
  const int64_t src_tok = output_tok_indices
      ? static_cast<int64_t>(output_tok_indices[bidx])
      : (bidx * T + (T - 1));
  const int64_t src = src_tok * static_cast<int64_t>(C);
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
  const int64_t slot = slot_indices ? static_cast<int64_t>(slot_indices[row]) : row;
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
  const int64_t slot2 = slot * static_cast<int64_t>(pairs);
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
    const float2 prev = (slot >= 0) ? __half22float2(reinterpret_cast<const __half2*>(shift_state)[slot2 + p]) : yv;
    reinterpret_cast<__half2*>(x_out)[base2 + p] = __floats2half2_rn(x0, x1);
    reinterpret_cast<__half2*>(mixed)[base2 + p] =
        __floats2half2_rn(yv.x + (prev.x - yv.x) * mix.x, yv.y + (prev.y - yv.y) * mix.y);
    if (slot >= 0) {
      reinterpret_cast<__half2*>(shift_state)[slot2 + p] = y2;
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
  const int64_t slot = slot_indices ? static_cast<int64_t>(slot_indices[row]) : row;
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
  const int64_t slot2 = slot * static_cast<int64_t>(pairs);
  for (int p = threadIdx.x; p < pairs; p += Threads) {
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[base2 + p]);
    const float2 rv = __half22float2(reinterpret_cast<const __half2*>(residual)[base2 + p]);
    const float2 w = __half22float2(reinterpret_cast<const __half2*>(weight)[p]);
    const float2 b = __half22float2(reinterpret_cast<const __half2*>(bias)[p]);
    const float x0 = xv.x + rv.x;
    const float x1 = xv.y + rv.y;
    const __half2 y2 = __floats2half2_rn((x0 - mean) * rstd * w.x + b.x, (x1 - mean) * rstd * w.y + b.y);
    const float2 yv = __half22float2(y2);
    const float2 prev = (slot >= 0) ? __half22float2(reinterpret_cast<const __half2*>(shift_state)[slot2 + p]) : yv;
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
      reinterpret_cast<__half2*>(shift_state)[slot2 + p] = y2;
    }
  }
}

template <int Threads>
__device__ __forceinline__ float fast_block_sum(float x) {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
  static_assert(Threads % 64 == 0 && Threads <= 1024);
  constexpr int kWaves = Threads / 64;
  __shared__ float partial[kWaves];
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    x += __shfl_down(x, offset, 64);
  }
  if (lane == 0) partial[wave] = x;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) total += partial[w];
  __syncthreads();
  return total;
#else
  return block_sum_t<Threads>(x);
#endif
}

// Single-read vectorized LayerNorm + residual + CMix shift/mix for C % 8 == 0 && C <= MaxIters * 2048.
template <int MaxIters>
__global__ __launch_bounds__(256, 2) void add_layer_norm_cmix_mix_f16_vec8_kernel(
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
  if (row >= rows) return;
  const int64_t slot = slot_indices ? static_cast<int64_t>(slot_indices[row]) : row;
  const int C8 = C >> 3;
  const auto* x8 = reinterpret_cast<const uint4*>(x) + row * C8;
  const auto* r8 = reinterpret_cast<const uint4*>(residual) + row * C8;

  float vals[MaxIters][8];
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
      const uint4 xv_u = x8[idx];
      const uint4 rv_u = r8[idx];
      const auto* xh = reinterpret_cast<const __half2*>(&xv_u);
      const auto* rh = reinterpret_cast<const __half2*>(&rv_u);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __half22float2(xh[p]);
        const float2 rf = __half22float2(rh[p]);
        const float s0 = xf.x + rf.x;
        const float s1 = xf.y + rf.y;
        vals[it][p * 2 + 0] = s0;
        vals[it][p * 2 + 1] = s1;
        sum += s0 + s1;
      }
    }
  }
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = fast_block_sum<256>(sum) * inv_c;

  float sum_var = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = vals[it][j] - mean;
        sum_var += d * d;
      }
    }
  }
  const float rstd = rsqrtf(fast_block_sum<256>(sum_var) * inv_c + eps);

  const auto* w8 = reinterpret_cast<const uint4*>(weight);
  const auto* b8 = reinterpret_cast<const uint4*>(bias);
  const auto* xk8 = reinterpret_cast<const uint4*>(x_k);
  auto* xo8 = reinterpret_cast<uint4*>(x_out) + row * C8;
  auto* mo8 = reinterpret_cast<uint4*>(mixed) + row * C8;
  auto* sh8 = (slot >= 0) ? (reinterpret_cast<uint4*>(shift_state) + slot * C8) : nullptr;

#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
      const uint4 wu = w8[idx];
      const uint4 bu = b8[idx];
      const uint4 mu = xk8[idx];
      const uint4 pu = sh8 ? sh8[idx] : uint4{0, 0, 0, 0};
      const auto* wh = reinterpret_cast<const __half2*>(&wu);
      const auto* bh = reinterpret_cast<const __half2*>(&bu);
      const auto* mh = reinterpret_cast<const __half2*>(&mu);
      const auto* ph = reinterpret_cast<const __half2*>(&pu);
      uint4 xo_u, mo_u, y_u;
      auto* xoh = reinterpret_cast<__half2*>(&xo_u);
      auto* moh = reinterpret_cast<__half2*>(&mo_u);
      auto* yh = reinterpret_cast<__half2*>(&y_u);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float s0 = vals[it][p * 2 + 0];
        const float s1 = vals[it][p * 2 + 1];
        const float2 wf = __half22float2(wh[p]);
        const float2 bf = __half22float2(bh[p]);
        const float2 mf = __half22float2(mh[p]);
        const __half2 y2 = __floats2half2_rn((s0 - mean) * rstd * wf.x + bf.x,
                                             (s1 - mean) * rstd * wf.y + bf.y);
        const float2 yv = __half22float2(y2);
        const float2 pv = sh8 ? __half22float2(ph[p]) : yv;
        xoh[p] = __floats2half2_rn(s0, s1);
        moh[p] = __floats2half2_rn(yv.x + (pv.x - yv.x) * mf.x,
                                   yv.y + (pv.y - yv.y) * mf.y);
        yh[p] = y2;
      }
      xo8[idx] = xo_u;
      mo8[idx] = mo_u;
      if (sh8) sh8[idx] = y_u;
    }
  }
}

template <int MaxIters>
__global__ __launch_bounds__(256, 2) void add_layer_norm_tmix_mix6_f16_vec8_kernel(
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
  if (row >= rows) return;
  const int64_t slot = slot_indices ? static_cast<int64_t>(slot_indices[row]) : row;
  const int C8 = C >> 3;
  const auto* x8 = reinterpret_cast<const uint4*>(x) + row * C8;
  const auto* r8 = reinterpret_cast<const uint4*>(residual) + row * C8;

  float vals[MaxIters][8];
  float sum = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
      const uint4 xv_u = x8[idx];
      const uint4 rv_u = r8[idx];
      const auto* xh = reinterpret_cast<const __half2*>(&xv_u);
      const auto* rh = reinterpret_cast<const __half2*>(&rv_u);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __half22float2(xh[p]);
        const float2 rf = __half22float2(rh[p]);
        const float s0 = xf.x + rf.x;
        const float s1 = xf.y + rf.y;
        vals[it][p * 2 + 0] = s0;
        vals[it][p * 2 + 1] = s1;
        sum += s0 + s1;
      }
    }
  }
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = fast_block_sum<256>(sum) * inv_c;

  float sum_var = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = vals[it][j] - mean;
        sum_var += d * d;
      }
    }
  }
  const float rstd = rsqrtf(fast_block_sum<256>(sum_var) * inv_c + eps);

  const auto* w8 = reinterpret_cast<const uint4*>(weight);
  const auto* b8 = reinterpret_cast<const uint4*>(bias);
  const auto* xr8 = reinterpret_cast<const uint4*>(x_r);
  const auto* xw8 = reinterpret_cast<const uint4*>(x_w);
  const auto* xk8 = reinterpret_cast<const uint4*>(x_k);
  const auto* xv8 = reinterpret_cast<const uint4*>(x_v);
  const auto* xa8 = reinterpret_cast<const uint4*>(x_a);
  const auto* xg8 = reinterpret_cast<const uint4*>(x_g);
  auto* xo8 = reinterpret_cast<uint4*>(x_out) + row * C8;
  auto* or8 = reinterpret_cast<uint4*>(out_r) + row * C8;
  auto* ow8 = reinterpret_cast<uint4*>(out_w) + row * C8;
  auto* ok8 = reinterpret_cast<uint4*>(out_k) + row * C8;
  auto* ov8 = reinterpret_cast<uint4*>(out_v) + row * C8;
  auto* oa8 = reinterpret_cast<uint4*>(out_a) + row * C8;
  auto* og8 = reinterpret_cast<uint4*>(out_g) + row * C8;
  auto* sh8 = (slot >= 0) ? (reinterpret_cast<uint4*>(shift_state) + slot * C8) : nullptr;

#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int idx = threadIdx.x + it * 256;
    if (idx < C8) {
      const uint4 wu = w8[idx];
      const uint4 bu = b8[idx];
      const uint4 pu = sh8 ? sh8[idx] : uint4{0, 0, 0, 0};
      const uint4 mru = xr8[idx], mwu = xw8[idx], mku = xk8[idx];
      const uint4 mvu = xv8[idx], mau = xa8[idx], mgu = xg8[idx];
      const auto* wh = reinterpret_cast<const __half2*>(&wu);
      const auto* bh = reinterpret_cast<const __half2*>(&bu);
      const auto* ph = reinterpret_cast<const __half2*>(&pu);
      const auto* mrh = reinterpret_cast<const __half2*>(&mru);
      const auto* mwh = reinterpret_cast<const __half2*>(&mwu);
      const auto* mkh = reinterpret_cast<const __half2*>(&mku);
      const auto* mvh = reinterpret_cast<const __half2*>(&mvu);
      const auto* mah = reinterpret_cast<const __half2*>(&mau);
      const auto* mgh = reinterpret_cast<const __half2*>(&mgu);
      uint4 xo_u, y_u, or_u, ow_u, ok_u, ov_u, oa_u, og_u;
      auto* xoh = reinterpret_cast<__half2*>(&xo_u);
      auto* yh = reinterpret_cast<__half2*>(&y_u);
      auto* orh = reinterpret_cast<__half2*>(&or_u);
      auto* owh = reinterpret_cast<__half2*>(&ow_u);
      auto* okh = reinterpret_cast<__half2*>(&ok_u);
      auto* ovh = reinterpret_cast<__half2*>(&ov_u);
      auto* oah = reinterpret_cast<__half2*>(&oa_u);
      auto* ogh = reinterpret_cast<__half2*>(&og_u);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float s0 = vals[it][p * 2 + 0];
        const float s1 = vals[it][p * 2 + 1];
        const float2 wf = __half22float2(wh[p]);
        const float2 bf = __half22float2(bh[p]);
        const __half2 y2 = __floats2half2_rn((s0 - mean) * rstd * wf.x + bf.x,
                                             (s1 - mean) * rstd * wf.y + bf.y);
        const float2 yv = __half22float2(y2);
        const float2 pv = sh8 ? __half22float2(ph[p]) : yv;
        const float dx0 = pv.x - yv.x;
        const float dx1 = pv.y - yv.y;
        const float2 mr = __half22float2(mrh[p]);
        const float2 mw = __half22float2(mwh[p]);
        const float2 mk = __half22float2(mkh[p]);
        const float2 mv = __half22float2(mvh[p]);
        const float2 ma = __half22float2(mah[p]);
        const float2 mg = __half22float2(mgh[p]);
        xoh[p] = __floats2half2_rn(s0, s1);
        orh[p] = __floats2half2_rn(yv.x + dx0 * mr.x, yv.y + dx1 * mr.y);
        owh[p] = __floats2half2_rn(yv.x + dx0 * mw.x, yv.y + dx1 * mw.y);
        okh[p] = __floats2half2_rn(yv.x + dx0 * mk.x, yv.y + dx1 * mk.y);
        ovh[p] = __floats2half2_rn(yv.x + dx0 * mv.x, yv.y + dx1 * mv.y);
        oah[p] = __floats2half2_rn(yv.x + dx0 * ma.x, yv.y + dx1 * ma.y);
        ogh[p] = __floats2half2_rn(yv.x + dx0 * mg.x, yv.y + dx1 * mg.y);
        yh[p] = y2;
      }
      xo8[idx] = xo_u;
      or8[idx] = or_u;
      ow8[idx] = ow_u;
      ok8[idx] = ok_u;
      ov8[idx] = ov_u;
      oa8[idx] = oa_u;
      og8[idx] = og_u;
      if (sh8) sh8[idx] = y_u;
    }
  }
}

inline bool ptr_aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

void rwkv7_v3a_layer_norm_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* weight, const half* bias, half* y, float eps) {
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
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* x_out, half* y, float eps) {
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
    hipStream_t stream, int B, int T, int C,
    const half* x, const half* residual, const half* weight, const half* bias,
    half* y, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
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
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  if ((C & 7) == 0 && C <= 8192 &&
      ptr_aligned16(x) && ptr_aligned16(residual) && ptr_aligned16(shift_state) &&
      ptr_aligned16(weight) && ptr_aligned16(bias) && ptr_aligned16(x_k) &&
      ptr_aligned16(x_out) && ptr_aligned16(mixed)) {
    if (C <= 2048) {
      add_layer_norm_cmix_mix_f16_vec8_kernel<1><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps);
    } else if (C <= 4096) {
      add_layer_norm_cmix_mix_f16_vec8_kernel<2><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps);
    } else {
      add_layer_norm_cmix_mix_f16_vec8_kernel<4><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps);
    }
    return;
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
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps) {
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  if ((C & 7) == 0 && C <= 8192 &&
      ptr_aligned16(x) && ptr_aligned16(residual) && ptr_aligned16(shift_state) &&
      ptr_aligned16(weight) && ptr_aligned16(bias) && ptr_aligned16(x_r) &&
      ptr_aligned16(x_w) && ptr_aligned16(x_k) && ptr_aligned16(x_v) &&
      ptr_aligned16(x_a) && ptr_aligned16(x_g) && ptr_aligned16(x_out) &&
      ptr_aligned16(out_r) && ptr_aligned16(out_w) && ptr_aligned16(out_k) &&
      ptr_aligned16(out_v) && ptr_aligned16(out_a) && ptr_aligned16(out_g)) {
    if (C <= 2048) {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<1><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps);
    } else if (C <= 4096) {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<2><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps);
    } else {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<4><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps);
    }
    return;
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
    hipStream_t stream, int num_outputs, int C,
    const half* x, const half* residual, const int32_t* output_tok_indices,
    const half* weight, const half* bias, half* y, float eps) {
  if (num_outputs <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  add_last_layer_norm_f16_generic_kernel<LN_THREADS><<<num_outputs, LN_THREADS, 0, stream>>>(
      x, residual, weight, bias, y, num_outputs, 1, C, eps, output_tok_indices);
}

void rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias, const half* x_k,
    half* x_out, half* mixed, float eps) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  if ((C & 7) == 0 && C <= 8192 &&
      ptr_aligned16(x) && ptr_aligned16(residual) && ptr_aligned16(shift_state) &&
      ptr_aligned16(weight) && ptr_aligned16(bias) && ptr_aligned16(x_k) &&
      ptr_aligned16(x_out) && ptr_aligned16(mixed)) {
    if (C <= 2048) {
      add_layer_norm_cmix_mix_f16_vec8_kernel<1><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps, slot_indices);
    } else if (C <= 4096) {
      add_layer_norm_cmix_mix_f16_vec8_kernel<2><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps, slot_indices);
    } else {
      add_layer_norm_cmix_mix_f16_vec8_kernel<4><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps, slot_indices);
    }
    return;
  }
  add_layer_norm_cmix_mix_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
      x, residual, shift_state, weight, bias, x_k, x_out, mixed, rows, C, eps, slot_indices);
}

void rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
    hipStream_t stream, int rows, int C,
    const half* x, const half* residual, half* shift_state, const int32_t* slot_indices,
    const half* weight, const half* bias,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* x_out, half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, float eps) {
  if (rows <= 0) return;
  if (C <= 0 || (C & 1)) throw std::invalid_argument("fused norm requires positive even channels");
  if ((C & 7) == 0 && C <= 8192 &&
      ptr_aligned16(x) && ptr_aligned16(residual) && ptr_aligned16(shift_state) &&
      ptr_aligned16(weight) && ptr_aligned16(bias) && ptr_aligned16(x_r) &&
      ptr_aligned16(x_w) && ptr_aligned16(x_k) && ptr_aligned16(x_v) &&
      ptr_aligned16(x_a) && ptr_aligned16(x_g) && ptr_aligned16(x_out) &&
      ptr_aligned16(out_r) && ptr_aligned16(out_w) && ptr_aligned16(out_k) &&
      ptr_aligned16(out_v) && ptr_aligned16(out_a) && ptr_aligned16(out_g)) {
    if (C <= 2048) {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<1><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps, slot_indices);
    } else if (C <= 4096) {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<2><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps, slot_indices);
    } else {
      add_layer_norm_tmix_mix6_f16_vec8_kernel<4><<<rows, 256, 0, stream>>>(
          x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
          x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps, slot_indices);
    }
    return;
  }
  add_layer_norm_tmix_mix6_f16_generic_kernel<LN_THREADS><<<rows, LN_THREADS, 0, stream>>>(
      x, residual, shift_state, weight, bias, x_r, x_w, x_k, x_v, x_a, x_g,
      x_out, out_r, out_w, out_k, out_v, out_a, out_g, rows, C, eps, slot_indices);
}
