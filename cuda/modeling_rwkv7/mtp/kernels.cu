#include "mtp_kernels.cuh"
#include <cmath>
#include <cub/block/block_reduce.cuh>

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

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Gather only the selected vocabulary, inverting i8_pack_kernel's tile
// permutation when the main head uses the packed W8A16 representation.
__global__ void gather_head_f16_kernel(const int32_t* ids, const int8_t* bytes, bool packed,
                                       const half* scale, half* out) {
  const int row = ids[blockIdx.x];
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    int q;
    if (packed) {
      const int word = ((row / 64 * (C / 16) + c / 16) * 64 + row % 64) * 4 + c % 8 / 2;
      q = reinterpret_cast<const uint8_t*>(bytes)[word * 4 + c % 16 / 8 * 2 + c % 2] - 128;
    } else {
      q = bytes[row * C + c];
    }
    out[static_cast<std::size_t>(blockIdx.x) * C + c] = __float2half(q * __half2float(scale[row]));
  }
}

__global__ void gather_head_i8_nk_kernel(const int32_t* ids, const int8_t* bytes, bool packed,
                                         const half* src_scale, int8_t* dst_nk, half* dst_scale) {
  const int out_row = blockIdx.x;
  const int row = ids[out_row];
  if (!threadIdx.x) dst_scale[out_row] = src_scale[row];
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    int q;
    if (packed) {
      const int word = ((row / 64 * (C / 16) + c / 16) * 64 + row % 64) * 4 + c % 8 / 2;
      q = reinterpret_cast<const uint8_t*>(bytes)[word * 4 + c % 16 / 8 * 2 + c % 2] - 128;
    } else {
      q = bytes[row * C + c];
    }
    dst_nk[static_cast<std::size_t>(out_row) * C + c] = static_cast<int8_t>(q);
  }
}

__global__ void quantize_f16_to_i8_nk_kernel(int N, int K, const half* __restrict__ src,
                                             int8_t* __restrict__ dst, half* __restrict__ scale) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const half* row_src = src + static_cast<std::size_t>(row) * K;
  int8_t* row_dst = dst + static_cast<std::size_t>(row) * K;
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float inv_scale;
  float local_max = 0.0f;
  for (int k = threadIdx.x; k < K; k += 256)
    local_max = fmaxf(local_max, fabsf(__half2float(row_src[k])));
  const float row_max = Reduce(tmp).Reduce(local_max, MaxOp{});
  if (!threadIdx.x) {
    const float s = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const half sh = __float2half_rn(s);
    const float sf = __half2float(sh);
    scale[row] = sh;
    inv_scale = sf > 0.0f ? (1.0f / sf) : 0.0f;
  }
  __syncthreads();
  const float inv = inv_scale;
  for (int k = threadIdx.x; k < K; k += 256) {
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
  using Reduce = cub::BlockReduce<Best, 512>;
  __shared__ typename Reduce::TempStorage tmp;
  Best best{-INFINITY, 0};
  for (int i = threadIdx.x; i < DraftVocab; i += 512)
    best = Pick{}(best, Best{__half2float(logits[i]), i});
  best = Reduce(tmp).Reduce(best, Pick{});
  if (!threadIdx.x) *token = ids[best.index];
}

__global__ void pick_confident_kernel(const half* logits, const int32_t* ids, int32_t* token,
                                      float* confidence) {
  using Reduce = cub::BlockReduce<Best, 512>;
  using Total = cub::BlockReduce<float, 512>;
  __shared__ union {
    typename Reduce::TempStorage best;
    typename Total::TempStorage total;
  } tmp;
  __shared__ float top;
  Best best{-INFINITY, 0};
  for (int i = threadIdx.x; i < DraftVocab; i += 512)
    best = Pick{}(best, Best{__half2float(logits[i]), i});
  best = Reduce(tmp.best).Reduce(best, Pick{});
  if (!threadIdx.x) {
    *token = ids[best.index];
    top = best.score;
  }
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < DraftVocab; i += 512) sum += expf(__half2float(logits[i]) - top);
  sum = Total(tmp.total).Sum(sum);
  if (!threadIdx.x) *confidence = 1.f / sum;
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

void gather_head_f16_launch(cudaStream_t stream, const int32_t* ids, const int8_t* bytes,
                            bool packed, const half* scale, half* out) {
  gather_head_f16_kernel<<<DraftVocab, 256, 0, stream>>>(ids, bytes, packed, scale, out);
}

void gather_head_i8_nk_launch(cudaStream_t stream, const int32_t* ids, const int8_t* bytes,
                              bool packed, const half* src_scale, int8_t* dst_nk, half* dst_scale) {
  gather_head_i8_nk_kernel<<<DraftVocab, 256, 0, stream>>>(ids, bytes, packed, src_scale, dst_nk,
                                                           dst_scale);
}

void quantize_f16_to_i8_nk_launch(cudaStream_t stream, int N, int K, const half* src,
                                  int8_t* dst, half* scale) {
  quantize_f16_to_i8_nk_kernel<<<N, 256, 0, stream>>>(N, K, src, dst, scale);
}

void transpose_f16_launch(cudaStream_t stream, int rows, int cols, const half* src, half* dst) {
  const dim3 block(32, 32), grid((cols + 31) / 32, (rows + 31) / 32);
  transpose_2d_kernel<half><<<grid, block, 0, stream>>>(rows, cols, src, dst);
}

void transpose_i8_launch(cudaStream_t stream, int rows, int cols, const int8_t* src, int8_t* dst) {
  const dim3 block(32, 32), grid((cols + 31) / 32, (rows + 31) / 32);
  transpose_2d_kernel<int8_t><<<grid, block, 0, stream>>>(rows, cols, src, dst);
}

void pick_launch(cudaStream_t stream, int batch, const half* logits, const int32_t* ids,
                 int32_t* token) {
  pick_kernel<<<batch, 512, 0, stream>>>(logits, ids, token);
}

void pick_confident_launch(cudaStream_t stream, const half* logits, const int32_t* ids,
                           int32_t* token, float* confidence) {
  pick_confident_kernel<<<1, 512, 0, stream>>>(logits, ids, token, confidence);
}

void interleave_launch(cudaStream_t stream, const half* src, half* dst, int rows, int planes) {
  interleave_kernel<<<dim3(rows, planes), 256, 0, stream>>>(src, dst, rows, planes);
}

void select_last_launch(cudaStream_t stream, int batch, int width, const int* accepted,
                        const half* ln, const half* mixed, const half* res,
                        half* shift, half* last_mix, half* last_res) {
  select_last_kernel<<<batch, 256, 0, stream>>>(width, accepted, ln, mixed, res,
                                                shift, last_mix, last_res);
}

}  // namespace rwkv7_server::modeling::mtp
