#include "transform.cuh"
#include <stdexcept>
#include "tensor_kernel_utils.hpp"

namespace {

using dtype = half;
using namespace rwkv7_tensor;

__device__ __forceinline__ float bf16_bits_to_float_dev(uint16_t bits) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = static_cast<uint32_t>(bits) << 16;
  return v.f;
}

__global__ void bf16_to_f16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const half h = __float2half_rn(bf16_bits_to_float_dev(src[i]));
    dst[i] = *reinterpret_cast<const uint16_t*>(&h);
  }
}

__global__ void bf16_to_f16_transpose_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int rows,
    int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < rows && c < cols) {
    const half h = __float2half_rn(bf16_bits_to_float_dev(src[static_cast<int64_t>(r) * cols + c]));
    dst[static_cast<int64_t>(c) * rows + r] = *reinterpret_cast<const uint16_t*>(&h);
  }
}

__global__ void bf16_to_f16_transpose_rows_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int chunk_rows,
    int cols,
    int total_rows,
    int row_offset) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < chunk_rows && c < cols) {
    const half h = __float2half_rn(
        bf16_bits_to_float_dev(src[static_cast<int64_t>(r) * cols + c]));
    dst[static_cast<int64_t>(c) * total_rows + row_offset + r] =
        *reinterpret_cast<const uint16_t*>(&h);
  }
}

__global__ void f16_transpose_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int rows,
    int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < rows && c < cols) {
    dst[static_cast<int64_t>(c) * rows + r] = src[static_cast<int64_t>(r) * cols + c];
  }
}

__global__ void i8_transpose_kernel(
    const std::int8_t* __restrict__ src,
    std::int8_t* __restrict__ dst,
    int rows,
    int cols) {
  __shared__ std::int8_t tile[32][33];
  const int c = static_cast<int>(blockIdx.x) * 32 + threadIdx.x;
  const int r = static_cast<int>(blockIdx.y) * 32 + threadIdx.y;
  if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = src[static_cast<std::int64_t>(r) * cols + c];
  __syncthreads();
  const int out_c = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
  const int out_r = static_cast<int>(blockIdx.x) * 32 + threadIdx.y;
  if (out_c < rows && out_r < cols) {
    dst[static_cast<std::int64_t>(out_r) * rows + out_c] = tile[threadIdx.x][threadIdx.y];
  }
}

__global__ void emb_ln0_bf16_to_f16_kernel(
    int V,
    int C,
    const uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    float eps) {
  // Two-pass stats: bf16 inputs are converted to fp32 for mean, then reread for variance.
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  if (tok >= V) {
    return;
  }
  const uint16_t* er = emb + static_cast<int64_t>(tok) * C;
  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    sum += bf16_bits_to_float_dev(er[c]);
  }
  const float mean = block_sum_t<256>(sum) / static_cast<float>(C);
  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = bf16_bits_to_float_dev(er[c]) - mean;
    var += d * d;
  }
  const float rstd = rsqrtf(block_sum_t<256>(var) / static_cast<float>(C) + eps);
  uint16_t* yr = out + static_cast<int64_t>(tok) * C;
  for (int c = tid; c < C; c += blockDim.x) {
    const float x = bf16_bits_to_float_dev(er[c]);
    const float w = bf16_bits_to_float_dev(weight[c]);
    const float b = bf16_bits_to_float_dev(bias[c]);
    const half y = __float2half_rn((x - mean) * rstd * w + b);
    yr[c] = *reinterpret_cast<const uint16_t*>(&y);
  }
}

__global__ void add_f16_kernel(
    const dtype* __restrict__ x,
    const dtype* __restrict__ y,
    dtype* __restrict__ out,
    int64_t n_pairs) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_pairs) {
    const float2 xv = __half22float2(reinterpret_cast<const __half2*>(x)[i]);
    const float2 yv = __half22float2(reinterpret_cast<const __half2*>(y)[i]);
    reinterpret_cast<__half2*>(out)[i] = __floats2half2_rn(xv.x + yv.x, xv.y + yv.y);
  }
}

__global__ void advance_i32_kernel(int* __restrict__ x, int amount, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] += amount;
  }
}

}  // namespace

void rwkv7_v4_bf16_to_f16_launch(
    cudaStream_t stream, const uint16_t* src_bf16, uint16_t* dst_f16, long long elems) {
  constexpr int threads = 256;
  bf16_to_f16_kernel<<<static_cast<int>(ceil_div(elems, threads)), threads, 0, stream>>>(
      src_bf16, dst_f16, elems);
}

void rwkv7_v4_bf16_to_f16_transpose_launch(
    cudaStream_t stream, const uint16_t* src_bf16, uint16_t* dst_f16, int rows, int cols) {
  dim3 block(16, 16);
  dim3 grid(static_cast<unsigned>(ceil_div(cols, block.x)), static_cast<unsigned>(ceil_div(rows, block.y)));
  bf16_to_f16_transpose_kernel<<<grid, block, 0, stream>>>(src_bf16, dst_f16, rows, cols);
}

void rwkv7_v4_bf16_to_f16_transpose_rows_launch(
    cudaStream_t stream,
    const uint16_t* src_bf16,
    uint16_t* dst_f16,
    int chunk_rows,
    int cols,
    int total_rows,
    int row_offset) {
  dim3 block(16, 16);
  dim3 grid(
      static_cast<unsigned>(ceil_div(cols, block.x)),
      static_cast<unsigned>(ceil_div(chunk_rows, block.y)));
  bf16_to_f16_transpose_rows_kernel<<<grid, block, 0, stream>>>(
      src_bf16, dst_f16, chunk_rows, cols, total_rows, row_offset);
}

void rwkv7_v4_f16_transpose_launch(
    cudaStream_t stream, const uint16_t* src_f16, uint16_t* dst_f16, int rows, int cols) {
  dim3 block(16, 16);
  dim3 grid(static_cast<unsigned>(ceil_div(cols, block.x)), static_cast<unsigned>(ceil_div(rows, block.y)));
  f16_transpose_kernel<<<grid, block, 0, stream>>>(src_f16, dst_f16, rows, cols);
}

void rwkv7_v4_i8_transpose_launch(
    cudaStream_t stream, const std::int8_t* src_i8, std::int8_t* dst_i8, int rows, int cols) {
  const dim3 block(32, 32);
  const dim3 grid(static_cast<unsigned>(ceil_div(cols, 32)), static_cast<unsigned>(ceil_div(rows, 32)));
  i8_transpose_kernel<<<grid, block, 0, stream>>>(src_i8, dst_i8, rows, cols);
}

void rwkv7_v4_emb_ln0_bf16_to_f16_launch(
    cudaStream_t stream, int V, int C,
    const uint16_t* emb_bf16, const uint16_t* weight_bf16, const uint16_t* bias_bf16,
    uint16_t* out_f16, float eps) {
  emb_ln0_bf16_to_f16_kernel<<<V, 256, 0, stream>>>(
      V, C, emb_bf16, weight_bf16, bias_bf16, out_f16, eps);
}

void rwkv7_v3a_add_f16_launch(cudaStream_t stream, const half* x, const half* y, half* out, long long elems) {
  if (elems <= 0) return;
  if (elems & 1) throw std::invalid_argument("add_f16 requires an even element count");
  constexpr int threads = 256;
  const int64_t pairs = elems >> 1;
  add_f16_kernel<<<static_cast<int>(ceil_div(pairs, threads)), threads, 0, stream>>>(
      x, y, out, pairs);
}

void rwkv7_v3a_advance_i32_launch(cudaStream_t stream, int* x, int amount, long long elems) {
  constexpr int threads = 256;
  advance_i32_kernel<<<static_cast<int>(ceil_div(elems, threads)), threads, 0, stream>>>(
      x, amount, elems);
}
