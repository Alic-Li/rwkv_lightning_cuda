#pragma once

#include "mixing_kernel_utils.hpp"
#include <stdexcept>

namespace {

using namespace rwkv7_mixing;

// Scalar fallback for odd extents; the vector path retains its even-size ABI.
template<int Op>
__global__ void element_scalar_kernel(const half* x, const half* vec, half* out,
                                      int C, int64_t elems) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  const float v = __half2float(x[i]);
  float result;
  if constexpr (Op == 0) { const float r = fmaxf(v, 0.0f); result = r*r; }
  else if constexpr (Op == 1) result = tanhf(v);
  else if constexpr (Op == 2) result = sigmoid_fast(v);
  else result = v + __half2float(vec[i % C]);
  out[i] = __float2half_rn(result);
}

__global__ void relu_square_kernel(
    const dtype* __restrict__ x,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }
  const int64_t idx = pair_idx * 2;
  const float2 v = __half22float2(load_h2(x + idx));
  const float x0 = fmaxf(v.x, 0.0f);
  const float x1 = fmaxf(v.y, 0.0f);
  store_h2(out + idx, x0 * x0, x1 * x1);
}

__global__ void act_tanh_kernel(
    const dtype* __restrict__ x,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }
  const int64_t idx = pair_idx * 2;
  const float2 v = __half22float2(load_h2(x + idx));
  store_h2(out + idx, tanhf(v.x), tanhf(v.y));
}

__global__ void act_sigmoid_kernel(
    const dtype* __restrict__ x,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }
  const int64_t idx = pair_idx * 2;
  const float2 v = __half22float2(load_h2(x + idx));
  store_h2(out + idx, sigmoid_fast(v.x), sigmoid_fast(v.y));
}

__global__ void add_vec_kernel(
    int C,
    const dtype* __restrict__ x,
    const dtype* __restrict__ vec,
    dtype* __restrict__ out,
    int64_t total_pairs) {
  const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair_idx >= total_pairs) {
    return;
  }
  const int c = static_cast<int>((pair_idx % (C >> 1)) << 1);
  const int64_t idx = pair_idx * 2;
  const float2 xv = __half22float2(load_h2(x + idx));
  const float2 vv = __half22float2(load_h2(vec + c));
  store_h2(out + idx, xv.x + vv.x, xv.y + vv.y);
}

__global__ void f16_to_f32_kernel(const dtype* __restrict__ src, float* __restrict__ dst, int64_t elems) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elems) {
    return;
  }
  dst[idx] = load_h1(src + idx);
}

__global__ void f16_to_f32_vec8_kernel(const dtype* __restrict__ src, float* __restrict__ dst, int64_t elems) {
  const int64_t vec_count = elems >> 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < vec_count) {
    const uint4 packed = reinterpret_cast<const uint4*>(src)[idx];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&packed.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&packed.w));
    float4* dst4 = reinterpret_cast<float4*>(dst);
    dst4[idx * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    dst4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
  }
  if (idx == 0) {
    for (int64_t t = vec_count << 3; t < elems; ++t) {
      dst[t] = load_h1(src + t);
    }
  }
}

__global__ void f16_to_f32_indexed_vec8_kernel(
    int V,
    const dtype* __restrict__ src,
    float* __restrict__ dst_pool,
    const int32_t* __restrict__ output_slots) {
  const int row = static_cast<int>(blockIdx.y);
  const int slot = output_slots[row];
  if (slot < 0) return;
  const int v8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v8 >= (V >> 3)) return;
  const uint4 packed = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(row) * V)[v8];
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&packed.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&packed.w));
  float4* dst4 = reinterpret_cast<float4*>(dst_pool + static_cast<int64_t>(slot) * V);
  dst4[v8 * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
  dst4[v8 * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void f16_to_f32_indexed_kernel(
    int V,
    const dtype* __restrict__ src,
    float* __restrict__ dst_pool,
    const int32_t* __restrict__ output_slots) {
  const int row = static_cast<int>(blockIdx.y);
  const int slot = output_slots[row];
  if (slot < 0) return;
  const int v2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int v = v2 << 1;
  if (v + 1 < V) {
    const float2 fv = __half22float2(load_h2(src + static_cast<int64_t>(row) * V + v));
    *reinterpret_cast<float2*>(dst_pool + static_cast<int64_t>(slot) * V + v) = fv;
  } else if (v < V) {
    dst_pool[static_cast<int64_t>(slot) * V + v] = load_h1(src + static_cast<int64_t>(row) * V + v);
  }
}

}  // namespace

void rwkv7_relu_square_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  if (elems <= 0) return;
  if ((elems & 1)) {
    element_scalar_kernel<0><<<static_cast<int>(ceil_div(elems, 256)), 256, 0, stream>>>(
        x, nullptr, out, 1, elems);
    return;
  }
  constexpr int threads = 256;
  const int64_t total_pairs = elems / 2;
  relu_square_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      x, out, total_pairs);
}

void rwkv7_act_tanh_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  if (elems <= 0) return;
  if ((elems & 1)) {
    element_scalar_kernel<1><<<static_cast<int>(ceil_div(elems, 256)), 256, 0, stream>>>(
        x, nullptr, out, 1, elems);
    return;
  }
  constexpr int threads = 256;
  const int64_t total_pairs = elems / 2;
  act_tanh_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      x, out, total_pairs);
}

void rwkv7_act_sigmoid_launch(cudaStream_t stream, const half* x, half* out, long long elems) {
  if (elems <= 0) return;
  if ((elems & 1)) {
    element_scalar_kernel<2><<<static_cast<int>(ceil_div(elems, 256)), 256, 0, stream>>>(
        x, nullptr, out, 1, elems);
    return;
  }
  constexpr int threads = 256;
  const int64_t total_pairs = elems / 2;
  act_sigmoid_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      x, out, total_pairs);
}

void rwkv7_add_vec_launch(
    cudaStream_t stream, int C, const half* x, const half* vec, half* out, long long elems) {
  if (elems <= 0) return;
  if (C <= 0) throw std::invalid_argument("add_vec requires positive channels");
  if (((elems & 1) || (C & 1))) {
    element_scalar_kernel<3><<<static_cast<int>(ceil_div(elems, 256)), 256, 0, stream>>>(
        x, vec, out, C, elems);
    return;
  }
  constexpr int threads = 256;
  const int64_t total_pairs = elems / 2;
  add_vec_kernel<<<static_cast<int>(ceil_div(total_pairs, threads)), threads, 0, stream>>>(
      C, x, vec, out, total_pairs);
}

void rwkv7_v4_f16_to_f32_launch(
    cudaStream_t stream, const half* src_f16, float* dst_f32, long long elems) {
  if (elems <= 0) return;
  constexpr int threads = 256;
  const bool aligned16 = is_aligned16(src_f16) && is_aligned16(dst_f32);
  if (aligned16 && elems >= 8) {
    const int64_t vec_count = static_cast<int64_t>(elems) >> 3;
    f16_to_f32_vec8_kernel<<<static_cast<int>(ceil_div(vec_count, static_cast<int64_t>(threads))), threads, 0, stream>>>(
        src_f16, dst_f32, elems);
    return;
  }
  f16_to_f32_kernel<<<static_cast<int>(ceil_div(elems, static_cast<int64_t>(threads))), threads, 0, stream>>>(
      src_f16, dst_f32, elems);
}

void rwkv7_v4_f16_to_f32_indexed_launch(
    cudaStream_t stream, int num_outputs, int V,
    const half* src_f16, float* dst_f32_pool, const int32_t* output_slots) {
  if (num_outputs <= 0 || V <= 0) return;
  constexpr int threads = 256;
  const bool aligned16 = ((V & 7) == 0) && is_aligned16(src_f16) && is_aligned16(dst_f32_pool);
  if (aligned16) {
    const int vec8 = V >> 3;
    const dim3 grid(static_cast<unsigned>(ceil_div(vec8, threads)),
                    static_cast<unsigned>(num_outputs), 1);
    f16_to_f32_indexed_vec8_kernel<<<grid, threads, 0, stream>>>(V, src_f16, dst_f32_pool, output_slots);
    return;
  }
  const int pairs = (V + 1) >> 1;
  const dim3 grid(static_cast<unsigned>(ceil_div(pairs, threads)),
                  static_cast<unsigned>(num_outputs), 1);
  f16_to_f32_indexed_kernel<<<grid, threads, 0, stream>>>(V, src_f16, dst_f32_pool, output_slots);
}
