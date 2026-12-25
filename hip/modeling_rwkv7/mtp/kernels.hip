#include "mtp_kernels.hip.hpp"
#include <cmath>
#include <hipcub/block/block_reduce.hpp>

namespace rwkv7_server::modeling::mtp {
namespace {

struct Best {
  float score;
  int index;
};

struct Pick {
  __device__ Best operator()(Best a, Best b) const {
    return (b.score > a.score || (b.score == a.score && b.index < a.index)) ? b : a;
  }
};

// Two wave64s share a row of the 16384 -> 4096 draft FFN down projection.
// The two partials keep the long dot product in FP32 through the final sum.
__global__ void draft_down_kernel(const half* x, const half* weight, half* out) {
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int row = blockIdx.x;
  float sum = 0.f;
#pragma unroll 4
  for (int k = threadIdx.x * 8; k < 4 * C; k += 128 * 8) {
    const auto a = *reinterpret_cast<const Half8*>(x + k);
    const auto b = *reinterpret_cast<const Half8*>(weight + row * 4 * C + k);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(float(a[j]), float(b[j]), sum);
  }
#pragma unroll
  for (int d = 32; d; d >>= 1) sum += __shfl_down(sum, d, 64);
  __shared__ float other;
  if (threadIdx.x == 64) other = sum;
  __syncthreads();
  if (threadIdx.x == 0) out[row] = __float2half(sum + other);
}

// HIP stores signed W8A16 rows in NK order with one scale per vocabulary ID.
__global__ void gather_head_f16_kernel(const int32_t* ids, const int8_t* bytes, const half* scale,
                                       half* out) {
  const int row = ids[blockIdx.x];
  const float factor = __half2float(scale[row]);
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    out[static_cast<std::size_t>(blockIdx.x) * C + c] =
        __float2half(bytes[static_cast<std::size_t>(row) * C + c] * factor);
}

__global__ void gather_head_i8_nk_kernel(const int32_t* ids, const int8_t* bytes,
                                         const half* src_scale, int8_t* dst_nk, half* dst_scale) {
  const int out_row = blockIdx.x;
  const int row = ids[out_row];
  if (!threadIdx.x) dst_scale[out_row] = src_scale[row];
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    dst_nk[static_cast<std::size_t>(out_row) * C + c] =
        bytes[static_cast<std::size_t>(row) * C + c];
}

// Pure wave64 per-row symmetric absmax quantization: src [N, K] -> int8 NK [N, K] + half scale [N].
__global__ void quantize_f16_to_i8_nk_kernel(int N, int K, const half* __restrict__ src,
                                             int8_t* __restrict__ dst, half* __restrict__ scale) {
  constexpr int Threads = 256;
  constexpr int Warps = Threads / 64;
  __shared__ float warp_max[Warps];
  __shared__ float inv_scale;
  const int row = blockIdx.x;
  if (row >= N) return;
  const half* row_src = src + static_cast<std::size_t>(row) * K;
  int8_t* row_dst = dst + static_cast<std::size_t>(row) * K;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int warp = tid >> 6;
  float local_max = 0.0f;
  for (int k = tid; k < K; k += Threads)
    local_max = fmaxf(local_max, fabsf(__half2float(row_src[k])));
#pragma unroll
  for (int d = 32; d; d >>= 1) local_max = fmaxf(local_max, __shfl_down(local_max, d, 64));
  if (lane == 0) warp_max[warp] = local_max;
  __syncthreads();
  if (tid == 0) {
    float row_max = warp_max[0];
    for (int w = 1; w < Warps; ++w) row_max = fmaxf(row_max, warp_max[w]);
    const float s = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const half sh = __float2half_rn(s);
    const float sf = __half2float(sh);
    scale[row] = sh;
    inv_scale = sf > 0.0f ? (1.0f / sf) : 0.0f;
  }
  __syncthreads();
  const float inv = inv_scale;
  for (int k = tid; k < K; k += Threads) {
    int q = __float2int_rn(__half2float(row_src[k]) * inv);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    row_dst[k] = static_cast<int8_t>(q);
  }
}

template <typename T>
__global__ void transpose_2d_kernel(int rows, int cols, const T* __restrict__ src,
                                    T* __restrict__ dst) {
  __shared__ T tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < cols && y < rows)
    tile[threadIdx.y][threadIdx.x] = src[static_cast<std::size_t>(y) * cols + x];
  __syncthreads();
  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
  if (x < rows && y < cols)
    dst[static_cast<std::size_t>(y) * rows + x] = tile[threadIdx.x][threadIdx.y];
}

__global__ void pick_kernel(const half* logits, const int32_t* ids, int32_t* token) {
  logits += blockIdx.x * DraftVocab;
  token += blockIdx.x;
  using Reduce = hipcub::BlockReduce<Best, 512>;
  __shared__ typename Reduce::TempStorage tmp;
  Best best{-INFINITY, 0};
  for (int i = threadIdx.x; i < DraftVocab; i += 512)
    best = Pick{}(best, Best{__half2float(logits[i]), i});
  best = Reduce(tmp).Reduce(best, Pick{});
  if (!threadIdx.x) *token = ids[best.index];
}

// Pure wave64 reduction avoids hipCUB union temp-storage aliasing issues on ROCm.
__global__ void pick_confident_kernel(const half* logits, const int32_t* ids, int32_t* token,
                                      float* confidence) {
  constexpr int Threads = 512;
  constexpr int Warps = Threads / 64;
  __shared__ float warp_score[Warps];
  __shared__ int warp_index[Warps];
  __shared__ float warp_sum[Warps];
  __shared__ float top;

  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int warp = tid >> 6;

  Best best{-INFINITY, 0};
  for (int i = tid; i < DraftVocab; i += Threads)
    best = Pick{}(best, Best{__half2float(logits[i]), i});
#pragma unroll
  for (int d = 32; d; d >>= 1) {
    Best other{__shfl_down(best.score, d, 64), __shfl_down(best.index, d, 64)};
    best = Pick{}(best, other);
  }
  if (lane == 0) {
    warp_score[warp] = best.score;
    warp_index[warp] = best.index;
  }
  __syncthreads();
  if (tid == 0) {
    Best final_best{warp_score[0], warp_index[0]};
    for (int w = 1; w < Warps; ++w)
      final_best = Pick{}(final_best, Best{warp_score[w], warp_index[w]});
    *token = ids[final_best.index];
    top = final_best.score;
  }
  __syncthreads();
  float sum = 0.0f;
  const float max_s = top;
  for (int i = tid; i < DraftVocab; i += Threads)
    sum += expf(__half2float(logits[i]) - max_s);
#pragma unroll
  for (int d = 32; d; d >>= 1) sum += __shfl_down(sum, d, 64);
  if (lane == 0) warp_sum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
    for (int w = 0; w < Warps; ++w) total += warp_sum[w];
    *confidence = total > 0.0f ? (1.0f / total) : 0.0f;
  }
}

__global__ void interleave_kernel(const half* src, half* dst, int rows, int planes) {
  const int r = blockIdx.x, p = blockIdx.y;
  for (int i = threadIdx.x; i < C; i += blockDim.x)
    dst[(r * planes + p) * C + i] = src[(p * rows + r) * C + i];
}

__global__ void select_last_kernel(int width, const int* accepted, const half* ln,
                                   const half* mixed, const half* res, half* shift,
                                   half* last_mix, half* last_res) {
  const int b = blockIdx.x, row = b * width + accepted[b];
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    shift[b * C + i] = ln[row * C + i];
    last_mix[b * C + i] = mixed[row * C + i];
    last_res[b * C + i] = res[row * C + i];
  }
}

}  // namespace

void draft_down_launch(hipStream_t stream, const half* x, const half* weight, half* out) {
  draft_down_kernel<<<C, 128, 0, stream>>>(x, weight, out);
}

void gather_head_f16_launch(hipStream_t stream, const int32_t* ids, const int8_t* bytes,
                            const half* scale, half* out) {
  gather_head_f16_kernel<<<DraftVocab, 256, 0, stream>>>(ids, bytes, scale, out);
}

void gather_head_i8_nk_launch(hipStream_t stream, const int32_t* ids, const int8_t* bytes,
                              const half* src_scale, int8_t* dst_nk, half* dst_scale) {
  gather_head_i8_nk_kernel<<<DraftVocab, 256, 0, stream>>>(ids, bytes, src_scale, dst_nk,
                                                           dst_scale);
}

void quantize_f16_to_i8_nk_launch(hipStream_t stream, int N, int K, const half* src,
                                  int8_t* dst, half* scale) {
  quantize_f16_to_i8_nk_kernel<<<N, 256, 0, stream>>>(N, K, src, dst, scale);
}

void transpose_f16_launch(hipStream_t stream, int rows, int cols, const half* src, half* dst) {
  const dim3 block(32, 32), grid((cols + 31) / 32, (rows + 31) / 32);
  transpose_2d_kernel<half><<<grid, block, 0, stream>>>(rows, cols, src, dst);
}

void pick_launch(hipStream_t stream, int batch, const half* logits, const int32_t* ids,
                 int32_t* token) {
  pick_kernel<<<batch, 512, 0, stream>>>(logits, ids, token);
}

void pick_confident_launch(hipStream_t stream, const half* logits, const int32_t* ids,
                           int32_t* token, float* confidence) {
  pick_confident_kernel<<<1, 512, 0, stream>>>(logits, ids, token, confidence);
}

void interleave_launch(hipStream_t stream, const half* src, half* dst, int rows, int planes) {
  interleave_kernel<<<dim3(rows, planes), 256, 0, stream>>>(src, dst, rows, planes);
}

void select_last_launch(hipStream_t stream, int batch, int width, const int* accepted,
                        const half* ln, const half* mixed, const half* res,
                        half* shift, half* last_mix, half* last_res) {
  select_last_kernel<<<batch, 256, 0, stream>>>(width, accepted, ln, mixed, res,
                                                shift, last_mix, last_res);
}

}  // namespace rwkv7_server::modeling::mtp
