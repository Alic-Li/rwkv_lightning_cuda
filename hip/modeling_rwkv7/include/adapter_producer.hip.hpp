#pragma once
#include "adapter_projection.hpp"
namespace rwkv7_server::modeling {
// One block owns one compact FP32 rank. All reads share the base input.
template <bool Relu2>
__device__ void write_adapter_rank(ProjectionAdapter cell, int rank, int size, const half *x) {
  const int slot = cell.row_slot ? cell.row_slot[0] : 0;
  if (slot < 0)
    return;
  const auto w = cell.table[slot];
  if (!w.d || !w.scale || rank >= w.rank)
    return;
  float sum = 0;
  for (int k = threadIdx.x * 8; k < size; k += blockDim.x * 8) {
    uint4 xv = *reinterpret_cast<const uint4 *>(x + k), av{};
    const half *a = w.packed_a ? w.packed_a : w.a;
    if (a)
      av = *reinterpret_cast<const uint4 *>(a + size_t(rank) * size + k);
    const half *vx = reinterpret_cast<const half *>(&xv);
    const half *va = reinterpret_cast<const half *>(&av);
    for (int e = 0; e < 8; ++e) {
      float v = __half2float(vx[e]);
      if (Relu2)
        v = v > 0 ? v * v : 0;
      float weight = a      ? __half2float(va[e])
                     : w.at ? __half2float(w.at[size_t(k + e) * w.rank + rank])
                            : float((k + e) % w.rank == rank);
      sum = fmaf(v, weight, sum);
    }
  }
  for (int off = 32; off; off /= 2)
    sum += __shfl_down(sum, off, 64);
  __shared__ float parts[4];
  if (threadIdx.x % 64 == 0)
    parts[threadIdx.x / 64] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float value = 0;
    for (int i = 0; i < blockDim.x / 64; ++i)
      value += parts[i];
    cell.latent[rank] = value;
  }
}
// Four lanes cooperate on one output channel. Packed D follows the same
// fragment ordering as the batched FP32 matrix instruction.
__device__ float compact_delta(const rwkv7_miss::Linear &w, const float *latent, int tile) {
  const int lane = threadIdx.x % 64, col = lane % 16, group = lane / 16;
  using Fragment = _Float16 __attribute__((ext_vector_type(4)));
  Fragment b[4]{};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (w.packed_d)
      b[k] =
          *reinterpret_cast<const Fragment *>(w.packed_d + ((size_t(tile) * 4 + k) * 64 + lane) * 4);
    else
      for (int e = 0; e < 4; ++e) {
        int q = k * 16 + 4 * e + group;
        if (q < w.rank)
          b[k][e] = (_Float16)__half2float(w.d[(size_t(tile) * 16 + col) * w.rank + q]);
      }
  }
  float part[4]{};
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      if (k * 16 + 4 * e + group < w.rank)
        part[k] = fmaf(float(b[k][e]), latent[k * 16 + 4 * e + group], part[k]);
  float dot = (part[0] + part[1]) + (part[2] + part[3]);
  dot += __shfl_down(dot, 32, 64);
  dot += __shfl_down(dot, 16, 64);
  return dot;
}
__device__ void add_compact_output(const rwkv7_miss::Linear &w, const float *latent, int tile,
                                   half *out) {
  float dot = compact_delta(w, latent, tile);
  if (threadIdx.x % 64 < 16) {
    half *y = out + tile * 16 + threadIdx.x % 16;
    *y = __float2half_rn(fmaf(w.scale, dot, __half2float(*y)));
  }
}

} // namespace rwkv7_server::modeling
