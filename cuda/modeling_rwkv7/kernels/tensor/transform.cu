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

__global__ void advance_i32_indexed_kernel(
    int* __restrict__ x, const int32_t* __restrict__ slot_indices, int amount, int count) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const int slot = slot_indices[i];
    if (slot >= 0) x[slot] += amount;
  }
}

__global__ void advance_i32_varlen_kernel(
    int* __restrict__ x,
    const int32_t* __restrict__ slot_indices,
    const int32_t* __restrict__ cu_seqlens,
    int num_seqs) {
  const int s = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s < num_seqs) {
    const int slot = slot_indices[s];
    if (slot >= 0) x[slot] += (cu_seqlens[s + 1] - cu_seqlens[s]);
  }
}

__global__ void gather_emb_f16_vec_kernel(
    int rows,
    int c_vec,
    const int32_t* __restrict__ token_ids,
    const uint4* __restrict__ emb,
    uint4* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tok = token_ids[row];
  const uint4* src = emb + static_cast<int64_t>(tok) * c_vec;
  uint4* dst = out + static_cast<int64_t>(row) * c_vec;
  for (int i = static_cast<int>(threadIdx.x); i < c_vec; i += static_cast<int>(blockDim.x)) {
    dst[i] = src[i];
  }
}

__global__ void gather_emb_f16_scalar_kernel(
    int rows,
    int C,
    const int32_t* __restrict__ token_ids,
    const half* __restrict__ emb,
    half* __restrict__ out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tok = token_ids[row];
  const half* src = emb + static_cast<int64_t>(tok) * C;
  half* dst = out + static_cast<int64_t>(row) * C;
  for (int i = static_cast<int>(threadIdx.x); i < C; i += static_cast<int>(blockDim.x)) {
    dst[i] = src[i];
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

void rwkv7_v3a_advance_i32_indexed_launch(
    cudaStream_t stream, int* x, const int32_t* slot_indices, int amount, int count) {
  if (count <= 0) return;
  constexpr int threads = 256;
  advance_i32_indexed_kernel<<<static_cast<int>(ceil_div(count, threads)), threads, 0, stream>>>(
      x, slot_indices, amount, count);
}

void rwkv7_v3a_advance_i32_varlen_launch(
    cudaStream_t stream, int* x, const int32_t* slot_indices, const int32_t* cu_seqlens, int num_seqs) {
  if (num_seqs <= 0) return;
  constexpr int threads = 256;
  advance_i32_varlen_kernel<<<static_cast<int>(ceil_div(num_seqs, threads)), threads, 0, stream>>>(
      x, slot_indices, cu_seqlens, num_seqs);
}

void rwkv7_v4_gather_emb_f16_launch(
    cudaStream_t stream, int rows, int C, const int32_t* token_ids,
    const half* gpu_emb_ln0, half* out_x) {
  if (rows <= 0 || C <= 0) return;
  const bool vec_ok = ((C & 7) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(gpu_emb_ln0) & 15u) == 0u) &&
                      ((reinterpret_cast<std::uintptr_t>(out_x) & 15u) == 0u);
  if (vec_ok) {
    const int c_vec = C >> 3;
    const int threads = c_vec >= 256 ? 256 : (c_vec >= 128 ? 128 : 64);
    gather_emb_f16_vec_kernel<<<rows, threads, 0, stream>>>(
        rows, c_vec, token_ids,
        reinterpret_cast<const uint4*>(gpu_emb_ln0),
        reinterpret_cast<uint4*>(out_x));
    return;
  }
  gather_emb_f16_scalar_kernel<<<rows, 256, 0, stream>>>(rows, C, token_ids, gpu_emb_ln0, out_x);
}
