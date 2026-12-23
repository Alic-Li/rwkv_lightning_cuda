#include "rwkv/hip/runtime_compat.hpp"
#include "rwkv/runtime/adapter_options.hpp"
#include "adapter_producer.hip.hpp"
#include "adapter_merge.hpp"
#include "rwkv/runtime/rwkv_miss.hpp"
#include "rwkv/runtime/rwkv_nora.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
namespace rwkv7_miss {
namespace {
constexpr int threads = 256;
__device__ __forceinline__ float subwarp32_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down(v, offset, 32);
  return v;
}
__global__ void reduce(int rows, int in, int rank, const half *x, float *s) {
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= rows * rank)
    return;
  float sum = 0;
  for (int k = q % rank; k < in; k += rank)
    sum += __half2float(x[(q / rank) * (size_t)in + k]);
  s[q] = sum;
}
// Coalesced MiSS reduction of one row into s[0..rank-1] for rank <= threads.
__device__ __forceinline__ void reduce_row_to_smem(int in, int rank,
                                                   const half *x_row,
                                                   float *s, float *partial) {
  const int groups = threads / rank;
  const int j = threadIdx.x % rank, group = threadIdx.x / rank;
  float sum = 0.0f;
  if (group < groups) {
    for (int k = j + group * rank; k < in; k += groups * rank)
      sum += __half2float(x_row[k]);
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.x < rank) {
    sum = 0.0f;
    for (int g = 0; g < groups; ++g)
      sum += partial[g * rank + threadIdx.x];
    s[threadIdx.x] = sum;
  }
}
// Multi-row fused MiSS forward: each CTA owns up to RowTile rows and a slice
// of outputs, reading x once per row-group and reusing each D weight load
// across RowTile rows in registers.
template <int RowTile>
__global__ void project_multirow(int rows, int in, int out, int rank,
                                 float scale, const half *__restrict__ x,
                                 float *__restrict__ saved, bool read_saved,
                                 const half *__restrict__ d,
                                 half *__restrict__ y) {
  extern __shared__ float s[];
  __shared__ float partial[threads];
  const int row0 = blockIdx.y * RowTile;
  const int active_rows = min(RowTile, rows - row0);
  for (int r = 0; r < active_rows; ++r) {
    const int row = row0 + r;
    float *sr = s + r * rank;
    if (read_saved) {
      for (int j = threadIdx.x; j < rank; j += threads)
        sr[j] = saved[row * (size_t)rank + j];
    } else {
      reduce_row_to_smem(in, rank, x + row * (size_t)in, sr, partial);
      if (saved && blockIdx.x == 0 && threadIdx.x < rank)
        saved[row * (size_t)rank + threadIdx.x] = sr[threadIdx.x];
    }
    if (r + 1 < active_rows && !read_saved)
      __syncthreads();
  }
  __syncthreads();

  const bool d_vec8 = (rank & 7) == 0 &&
                      (reinterpret_cast<uintptr_t>(d) & 15) == 0;
  const bool d_vec2 = !d_vec8 && (rank & 1) == 0 &&
                      (reinterpret_cast<uintptr_t>(d) & 3) == 0;
  const int out_stride = gridDim.x * threads;
  for (int o = blockIdx.x * threads + threadIdx.x; o < out; o += out_stride) {
    float delta[RowTile];
#pragma unroll
    for (int r = 0; r < RowTile; ++r)
      delta[r] = 0.0f;
    const half *d_row = d + o * (size_t)rank;
    if (d_vec8) {
      for (int j = 0; j < rank; j += 8) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(d_row + j);
        const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 dv = __half22float2(h2[e]);
          const int jj = j + 2 * e;
#pragma unroll
          for (int r = 0; r < RowTile; ++r) {
            if (r < active_rows) {
              delta[r] = fmaf(s[r * rank + jj], dv.x, delta[r]);
              delta[r] = fmaf(s[r * rank + jj + 1], dv.y, delta[r]);
            }
          }
        }
      }
    } else if (d_vec2) {
      const __half2 *d2 = reinterpret_cast<const __half2 *>(d_row);
      for (int j = 0; j < rank; j += 2) {
        const float2 dv = __half22float2(d2[j >> 1]);
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          if (r < active_rows) {
            delta[r] = fmaf(s[r * rank + j], dv.x, delta[r]);
            delta[r] = fmaf(s[r * rank + j + 1], dv.y, delta[r]);
          }
        }
      }
    } else {
      for (int j = 0; j < rank; ++j) {
        const float dv = __half2float(d_row[j]);
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          if (r < active_rows)
            delta[r] = fmaf(s[r * rank + j], dv, delta[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      if (r < active_rows) {
        const size_t i = (row0 + r) * (size_t)out + o;
        y[i] = __float2half_rn(fmaf(scale, delta[r], __half2float(y[i])));
      }
    }
  }
}
// A CTA shares the reduced input across 256 output channels. Inference needs
// no global scratch, including decode. FP32 accumulation, one FP16 rounding.
__global__ void project(int in, int out, int rank, float scale, const half *x,
                        float *saved, bool read_saved, const half *d, half *y) {
  extern __shared__ float s[];
  const int row = blockIdx.y;
  if (!read_saved && rank <= threads) {
    // Distribute the input reduction across the entire CTA, not just rank
    // lanes. This matters for small-rank decode with wide inputs.
    __shared__ float partial[threads];
    const int groups = threads / rank;
    const int j = threadIdx.x % rank, group = threadIdx.x / rank;
    float sum = 0;
    if (group < groups)
      for (int k = j + group * rank; k < in; k += groups * rank)
        sum += __half2float(x[row * (size_t)in + k]);
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < rank) {
      sum = 0;
      for (int g = 0; g < groups; ++g)
        sum += partial[g * rank + threadIdx.x];
      s[threadIdx.x] = sum;
      if (saved && blockIdx.x == 0)
        saved[row * (size_t)rank + threadIdx.x] = sum;
    }
  } else {
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
      float sum = 0;
      if (saved && read_saved)
        sum = saved[row * (size_t)rank + j];
      else
        for (int k = j; k < in; k += rank)
          sum += __half2float(x[row * (size_t)in + k]);
      s[j] = sum;
      if (saved && !read_saved && blockIdx.x == 0)
        saved[row * (size_t)rank + j] = sum;
    }
  }
  __syncthreads();
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out)
    return;
  float delta = 0;
  const half *d_row = d + o * (size_t)rank;
  if ((rank & 1) == 0 && (reinterpret_cast<size_t>(d_row) & 3) == 0) {
    const __half2 *d2 = reinterpret_cast<const __half2 *>(d_row);
    for (int j = 0; j < rank; j += 2) {
      const float2 dv = __half22float2(d2[j >> 1]);
      delta = fmaf(s[j], dv.x, delta);
      delta = fmaf(s[j + 1], dv.y, delta);
    }
  } else {
    for (int j = 0; j < rank; ++j)
      delta = fmaf(s[j], __half2float(d_row[j]), delta);
  }
  const size_t i = row * (size_t)out + o;
  y[i] = __float2half_rn(fmaf(scale, delta, __half2float(y[i])));
}
template <bool Relu2> __device__ __forceinline__ float load(half v) {
  float f = __half2float(v);
  if (Relu2)
    f = f > 0.0f ? f * f : 0.0f;
  return f;
}
// One CTA owns 256 outputs of one row, like project/fused. Base rows and rows
// whose adapter lacks this target exit before any barrier (CTA-uniform).
// Packed decode is split in two so the latent of each row is computed once,
// not once per 256-output tile (a NoRA FFN key would otherwise re-read A for
// all 32 tiles of every row). Stage 1 splits the input into fixed chunks, so
// each row's result is independent of its batch neighbours and deterministic.
// Decode launches only a handful of CTAs, so both stages are latency bound:
// every global load a thread needs is issued before its first use.
// 512 keeps the expand stage latent re-read small; decode parallelism is
// raised by splitting each chunk rank range across several CTAs instead.
constexpr int latent_chunk = 512;
static_assert(latent_chunk == ::rwkv7_miss::kLatentChunk,
              "latent chunk must match the epilogue-reduction stride");
// Stage 1 body, shared by the per-target and the merged launches. Writes
// out[0..rank) for one (row, chunk); out is global scratch (per-target launch)
// or the merged kernel's per-row staging slot.
template <bool Relu2>
__device__ __forceinline__ void latent_chunk_body(int in, int rank, int k0,
                                                  int n, const Linear &w,
                                                  const half *xr, float *out) {
  __shared__ float xs[latent_chunk];
  // Double-buffered 32-lane sub-warp reductions: 1 barrier per 16-rank tile
  // instead of 4, portable across RDNA Wave32 and CDNA Wave64.
  __shared__ float warp_red[2][16][threads >> 5];
  // NoRA: thread t owns inputs 2t and 2t+1 for sixteen coordinates. The first
  // tile of A does not depend on x, so its loads are in flight while the
  // chunk is staged below (one DRAM round trip instead of two).
  const int k = 2 * threadIdx.x;
  const bool nora = w.a || w.at;
  const bool pair = w.a && k + 1 < n && ((in | k0) & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(w.a) & 3) == 0;
  float2 av[16];
  // A^T rows are contiguous: two inputs x sixteen coordinates are four
  // 16-byte loads per thread and the CTA reads one contiguous span.
  const bool at_vec = w.at && (rank & 7) == 0 &&
                      (reinterpret_cast<uintptr_t>(w.at) & 15) == 0;
  const auto load_a = [&](int start) {
    const int count = min(16, rank - start);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      av[j] = make_float2(0.0f, 0.0f);
    if (at_vec && count == 16) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        if (k + e >= n)
          continue;
        const uint4 *p = reinterpret_cast<const uint4 *>(
            w.at + size_t(k0 + k + e) * rank + start);
        const uint4 v[2] = {p[0], p[1]};
        const __half2 *h = reinterpret_cast<const __half2 *>(v);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float2 f = __half22float2(h[q]);
          (e ? av[2 * q].y : av[2 * q].x) = f.x;
          (e ? av[2 * q + 1].y : av[2 * q + 1].x) = f.y;
        }
      }
      return;
    }
    if (w.at) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        if (k + e >= n)
          continue;
        const half *row = w.at + size_t(k0 + k + e) * rank + start;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (j < count)
            (e ? av[j].y : av[j].x) = __half2float(row[j]);
      }
      return;
    }
    const half *a = w.a + size_t(start) * in + k0 + k;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (j < count) {
        if (pair)
          av[j] = __half22float2(
              *reinterpret_cast<const __half2 *>(a + size_t(j) * in));
        else {
          if (k < n)
            av[j].x = __half2float(a[size_t(j) * in]);
          if (k + 1 < n)
            av[j].y = __half2float(a[size_t(j) * in + 1]);
        }
      }
    }
  };
  if (nora)
    load_a(0);
  // One coalesced pass stages the chunk (relu^2 applied once per element).
  for (int i = threadIdx.x; i < n; i += threads)
    xs[i] = load<Relu2>(xr[i]);
  __syncthreads();
  if (nora) {
    const float x0 = k < n ? xs[k] : 0.0f, x1 = k + 1 < n ? xs[k + 1] : 0.0f;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int start = 0; start < rank; start += 16) {
      const int count = min(16, rank - start);
      const int buf = (start >> 4) & 1;
      if (start)
        load_a(start);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float v = subwarp32_sum(fmaf(x1, av[j].y, x0 * av[j].x));
        if (lane == 0)
          warp_red[buf][j][warp] = v;
      }
      __syncthreads();
      if (threadIdx.x < count) {
        float sum = 0.0f;
#pragma unroll
        for (int wi = 0; wi < (threads >> 5); ++wi)
          sum += warp_red[buf][threadIdx.x][wi];
        out[start + threadIdx.x] = sum;
      }
    }
  } else {
    // MiSS modulo-rank sum restricted to this chunk, read from shared.
    for (int j = threadIdx.x; j < rank; j += threads) {
      float sum = 0.0f;
      for (int k = (j - k0 % rank + rank) % rank; k < n; k += rank)
        sum += xs[k];
      out[j] = sum;
    }
  }
}
template <bool Relu2>
__global__ void latent_kernel(int in, int chunks, int max_rank,
                              const int *row_slot, const Linear *table,
                              const half *x, float *latent) {
  const int row = blockIdx.y, chunk = blockIdx.x;
  const int slot = row_slot ? row_slot[row] : 0;
  if (slot < 0)
    return;
  const Linear w = table[slot];
  if (!w.d || w.scale == 0.0f)
    return;
  const int k0 = chunk * latent_chunk, n = min(in - k0, latent_chunk);
  const half *xr = x + row * (size_t)in + k0;
  float *out = latent + (size_t(row) * chunks + chunk) * max_rank;
  latent_chunk_body<Relu2>(in, w.rank, k0, n, w, xr, out);
}
// Stage 2 helpers: y += scale * D s, one CTA per 256 outputs of one row.
__device__ __forceinline__ void expand_latent_sum(const float *lat, int chunks,
                                                  int max_rank, int rank,
                                                  float *s) {
  for (int j = threadIdx.x; j < rank; j += blockDim.x) {
    float sum = 0.0f;
#pragma unroll 4
    for (int c = 0; c < chunks; ++c)
      sum += lat[size_t(c) * max_rank + j];
    s[j] = sum;
  }
}
// Issue the output load before waiting on the latent.
__device__ __forceinline__ float expand_base(const half *y, int row, int out,
                                             int o) {
  return o < out ? __half2float(y[row * (size_t)out + o]) : 0.0f;
}
__device__ __forceinline__ void expand_output(int out, int rank, float scale,
                                              const half *d_all, int row, int o,
                                              float base, const float *s,
                                              half *y) {
  if (o >= out)
    return;
  const half *d = d_all + o * (size_t)rank;
  float delta = 0;
  if ((rank & 7) == 0 && (reinterpret_cast<uintptr_t>(d) & 15) == 0) {
    for (int j = 0; j < rank; j += 16) {
      uint4 v[2];
      v[0] = *reinterpret_cast<const uint4 *>(d + j);
      v[1] = j + 8 < rank ? *reinterpret_cast<const uint4 *>(d + j + 8)
                          : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const __half2 *h = reinterpret_cast<const __half2 *>(&v[q]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(h[e]);
          const int jj = j + q * 8 + 2 * e;
          if (jj < rank) {
            delta = fmaf(s[jj], f.x, delta);
            delta = fmaf(s[jj + 1], f.y, delta);
          }
        }
      }
    }
  } else {
    for (int j = 0; j < rank; ++j)
      delta = fmaf(s[j], __half2float(d[j]), delta);
  }
  const size_t i = row * (size_t)out + o;
  y[i] = __float2half_rn(fmaf(scale, delta, base));
}
__global__ void expand_kernel(int out, int chunks, int max_rank, const int *row_slot,
                              const Linear *table, const float *latent, half *y) {
  extern __shared__ float s[];
  const int row = blockIdx.y;
  const int slot = row_slot ? row_slot[row] : 0;
  if (slot < 0)
    return;
  const Linear w = table[slot];
  if (!w.d || w.scale == 0.0f)
    return;
  const int rank = w.rank;
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  const float base = expand_base(y, row, out, o);
  expand_latent_sum(latent + size_t(row) * chunks * max_rank, chunks, max_rank, rank, s);
  __syncthreads();
  expand_output(out, rank, w.scale, w.d, row, o, base, s, y);
}
// Merged launches: one launch pair for a dependency point's targets. The
// flattened block index selects (job, chunk) resp. (job, output tile) through
// per-job prefix sums, so unequal in/out dims cost no empty CTAs.
constexpr int merge_job_max = ::rwkv7_miss::kMergeJobMax;
struct MergeJobDev {
  const half *x;
  half *y;
  const Linear *table;
  int in;
  int out;
};
struct MergePlan {
  MergeJobDev job[merge_job_max];
  int chunk_off[merge_job_max + 1];
  int tile_off[merge_job_max + 1];
  int count;
};
__device__ __forceinline__ int merge_job_at(const MergePlan &plan, const int *off, int block) {
  int j = 0;
  while (j + 1 < plan.count && block >= off[j + 1])
    ++j;
  return j;
}

template <bool Relu2, int R>
__global__ void packed_lat(MergePlan plan, int rows, const int *slots, float *lat) {
  int lane = threadIdx.x % 64, rank = (blockIdx.x % 16) * 4 + threadIdx.x / 64,
      chunk = blockIdx.x / 16;
  int j = merge_job_at(plan, plan.chunk_off, chunk);
  const auto job = plan.job[j];
  int k0 = (chunk - plan.chunk_off[j]) * 512 + lane * 8;
  int row0 = blockIdx.y * R;
  int ids[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    ids[r] = row0 + r >= rows ? -1 : (slots ? slots[row0 + r] : 0);
  for (int r = 0; r < R; ++r) {
    if (ids[r] < 0)
      continue;
    bool seen = false;
    for (int i = 0; i < r; ++i)
      seen |= ids[i] == ids[r];
    if (seen)
      continue;
    auto w = job.table[ids[r]];
    if (!w.d || !w.scale || rank >= w.rank)
      continue;
    uint4 weight{};
    if (w.packed_a)
      weight = *reinterpret_cast<const uint4 *>(w.packed_a + size_t(rank) * job.in + k0);
    else {
      auto *dst = reinterpret_cast<half *>(&weight);
      for (int e = 0; e < 8; ++e)
        dst[e] = w.at  ? w.at[size_t(k0 + e) * w.rank + rank]
                 : w.a ? w.a[size_t(rank) * job.in + k0 + e]
                       : __float2half(float((k0 + e) % w.rank == rank));
    }
    const half *a = reinterpret_cast<const half *>(&weight);
    for (int i = r; i < R; ++i) {
      if (ids[i] != ids[r])
        continue;
      uint4 x = *reinterpret_cast<const uint4 *>(job.x + size_t(row0 + i) * job.in + k0);
      const half *v = reinterpret_cast<const half *>(&x);
      float sum = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum = fmaf(__half2float(a[k]), load<Relu2>(v[k]), sum);
      for (int off = 32; off; off /= 2)
        sum += __shfl_down(sum, off, 64);
      if (!lane)
        lat[(size_t(row0 + i) * plan.chunk_off[plan.count] + chunk) * 64 + rank] = sum;
    }
  }
}
template <int R>
__global__ void packed_expand(MergePlan plan, int rows, const int *slots, float *lat) {
  int j = merge_job_at(plan, plan.tile_off, blockIdx.x);
  auto job = plan.job[j];
  int tile = blockIdx.x - plan.tile_off[j];
  int row0 = blockIdx.y * R;
  __shared__ float s[R][64];
  int ids[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    int row = row0 + r;
    ids[r] = row < rows ? (slots ? slots[row] : 0) : -1;
    if (ids[r] >= 0) {
      float sum = 0;
      for (int k = plan.chunk_off[j]; k < plan.chunk_off[j + 1]; ++k)
        sum += lat[(size_t(row) * plan.chunk_off[plan.count] + k) * 64 + threadIdx.x];
      s[r][threadIdx.x] = sum;
    }
  }
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    if (ids[r] < 0)
      continue;
    bool seen = false;
    for (int i = 0; i < r; ++i)
      seen |= ids[i] == ids[r];
    if (seen)
      continue;
    auto w = job.table[ids[r]];
    if (!w.d || !w.scale)
      continue;
    float sum[R] = {};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      uint4 weight{};
      if (w.packed_d) {
        const int o = tile * 64 + threadIdx.x;
        const half *src = w.packed_d + ((size_t(o / 16) * 4 + q / 2) * 64 + o % 16) * 4;
        auto *dst = reinterpret_cast<half *>(&weight);
        for (int e = 0; e < 8; ++e)
          dst[e] = src[(e % 4) * 64 + (q % 2) * 2 + e / 4];
      } else {
        auto *dst = reinterpret_cast<half *>(&weight);
        for (int e = 0; e < 8; ++e)
          if (q * 8 + e < w.rank)
            dst[e] = w.d[(size_t(tile) * 64 + threadIdx.x) * w.rank + q * 8 + e];
      }
      auto *v = reinterpret_cast<const half *>(&weight);
#pragma unroll
      for (int i = 0; i < R; ++i)
        if (ids[i] == ids[r]) {
#pragma unroll
          for (int e = 0; e < 8; ++e)
            if (q * 8 + e < w.rank)
              sum[i] = fmaf(__half2float(v[e]), s[i][q * 8 + e], sum[i]);
        }
    }
    for (int i = r; i < R; ++i)
      if (ids[i] == ids[r]) {
        half *y = job.y + size_t(row0 + i) * job.out + tile * 64 + threadIdx.x;
        *y = __float2half_rn(fmaf(w.scale, sum[i], __half2float(*y)));
      }
  }
}

template <int R> __global__ void compact64(MergePlan plan, int rows, const int *slots, float *lat) {
#if defined(__HIP_DEVICE_COMPILE__) && !RWKV_HIP_CDNA_MFMA
  // Host dispatch selects this wave64 instruction path only on MI250.
  __builtin_trap();
#else
  int rank = blockIdx.x % 64, j = blockIdx.x / 64, row0 = blockIdx.y * R, tid = threadIdx.x;
  auto job = plan.job[j];
  int ids[R];
  for (int i = 0; i < R; ++i)
    ids[i] = row0 + i < rows ? (slots ? slots[row0 + i] : 0) : -1;
  float sum[R] = {};
  bool shared = ids[0] >= 0;
  for (int i = 1; i < R; ++i)
    shared &= ids[i] == ids[0];
  const auto common = shared ? job.table[ids[0]] : Linear{};
  if (shared && common.packed_a && common.d && common.scale && rank < common.rank) {
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    for (int k = tid * 8; k < job.in; k += blockDim.x * 8) {
      uint4 w = *reinterpret_cast<const uint4 *>(common.packed_a + size_t(rank) * job.in + k);
      const auto *a = reinterpret_cast<const Pair *>(&w);
#pragma unroll
      for (int i = 0; i < R; ++i) {
        uint4 v = *reinterpret_cast<const uint4 *>(job.x + size_t(row0 + i) * job.in + k);
        const auto *x = reinterpret_cast<const Pair *>(&v);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          sum[i] = __builtin_amdgcn_fdot2(a[e], x[e], sum[i], false);
      }
    }
  } else
    for (int r = 0; r < R; ++r) {
      if (ids[r] < 0)
        continue;
      bool seen = false;
      for (int i = 0; i < r; ++i)
        seen |= ids[i] == ids[r];
      if (seen)
        continue;
      auto w = job.table[ids[r]];
      if (!w.d || !w.scale || rank >= w.rank)
        continue;
      for (int k = tid * 8; k < job.in; k += blockDim.x * 8) {
        uint4 aw{};
        if (w.packed_a)
          aw = *reinterpret_cast<const uint4 *>(w.packed_a + size_t(rank) * job.in + k);
        else {
          auto *dst = reinterpret_cast<half *>(&aw);
          for (int e = 0; e < 8; ++e)
            dst[e] = w.at  ? w.at[size_t(k + e) * w.rank + rank]
                     : w.a ? w.a[size_t(rank) * job.in + k + e]
                           : __float2half(float((k + e) % w.rank == rank));
        }
        auto *a = reinterpret_cast<const half *>(&aw);
        for (int i = r; i < R; ++i)
          if (ids[i] == ids[r]) {
            uint4 xw = *reinterpret_cast<const uint4 *>(job.x + size_t(row0 + i) * job.in + k);
            auto *x = reinterpret_cast<const half *>(&xw);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              sum[i] = fmaf(__half2float(a[e]), __half2float(x[e]), sum[i]);
          }
      }
    }
  __shared__ float part[R][4];
  for (int i = 0; i < R; ++i) {
    for (int off = 32; off; off /= 2)
      sum[i] += __shfl_down(sum[i], off, 64);
    if (tid % 64 == 0)
      part[i][tid / 64] = sum[i];
  }
  __syncthreads();
  if (tid < R && row0 + tid < rows) {
    const int row = row0 + tid;
    const size_t tile = size_t(j) * ((rows + 15) / 16) + row / 16;
    const size_t frag =
        ((tile * 4 + rank / 16) * 64 + (rank % 4) * 16 + row % 16) * 4 + (rank % 16) / 4;
    lat[frag] = (part[tid][0] + part[tid][1]) + (part[tid][2] + part[tid][3]);
  }
#endif
}
using CompactFragment = _Float16 __attribute__((ext_vector_type(4)));
using CompactResult = float __attribute__((ext_vector_type(4)));
struct DirectJob {
  const half *x, *a, *d;
  half *y;
  float scale;
};
struct DirectPlan {
  DirectJob jobs[3];
};
template <bool Chunked> __global__ void direct_one(DirectPlan plan, float *lat, int out) {
  int j = blockIdx.x / (out / 64), tile = (blockIdx.x % (out / 64)) * 4 + threadIdx.x / 64;
  const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
  auto job = plan.jobs[j];
  __shared__ float partial[4][64];
  float *cur = lat + j * (Chunked ? 4096 : 64);
  if constexpr (Chunked) {
    float sum = 0;
#pragma unroll
    for (int p = 0; p < 16; p++)
      sum += cur[(wave * 16 + p) * 64 + lane];
    partial[wave][lane] = sum;
    __syncthreads();
    if (!wave)
      partial[0][lane] = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
    __syncthreads();
    cur = partial[0];
  }
  int col = lane % 16, group = lane / 16;
  float acc[4]{};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    auto b =
        *reinterpret_cast<const CompactFragment *>(job.d + ((size_t(tile) * 4 + k) * 64 + lane) * 4);
#pragma unroll
    for (int e = 0; e < 4; e++)
      acc[k] = fmaf(float(b[e]), cur[k * 16 + 4 * e + group], acc[k]);
  }
  float dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  dot += __shfl_down(dot, 32, 64);
  dot += __shfl_down(dot, 16, 64);
  if (!group) {
    half *y = job.y + tile * 16 + col;
    *y = __float2half_rn(fmaf(job.scale, dot, __half2float(*y)));
  }
}
template <int K, int O, int R, int Q> __global__ void direct_latent(DirectPlan plan, float *lat) {
#if defined(__HIP_DEVICE_COMPILE__) && !RWKV_HIP_CDNA_MFMA
  // Host dispatch selects this wave64 instruction path only on MI250.
  __builtin_trap();
#else
  constexpr int waves = 4;
  int j = blockIdx.x / (64 / Q), base = (blockIdx.x % (64 / Q)) * Q, r0 = blockIdx.y * R,
      tid = threadIdx.x;
  const auto job = plan.jobs[j];
  using P = _Float16 __attribute__((ext_vector_type(2)));
  float sum[Q][R]{};
#pragma unroll
  for (int k = tid * 8; k < K; k += 256 * 8) {
    uint4 values[R];
#pragma unroll
    for (int r = 0; r < R; r++)
      values[r] = *reinterpret_cast<const uint4 *>(job.x + size_t(r0 + r) * K + k);
#pragma unroll
    for (int q = 0; q < Q; q++) {
      uint4 w = *reinterpret_cast<const uint4 *>(job.a + size_t(base + q) * K + k);
#pragma unroll
      for (int r = 0; r < R; r++)
        for (int e = 0; e < 4; e++)
          sum[q][r] =
              __builtin_amdgcn_fdot2(reinterpret_cast<const P *>(&w)[e],
                                     reinterpret_cast<const P *>(&values[r])[e], sum[q][r], false);
    }
  }
  __shared__ float part[Q][R][waves];
#pragma unroll
  for (int q = 0; q < Q; q++)
    for (int r = 0; r < R; r++) {
      float v = sum[q][r];
      for (int off = 32; off; off /= 2)
        v += __shfl_down(v, off, 64);
      if (tid % 64 == 0)
        part[q][r][tid / 64] = v;
    }
  __syncthreads();
  if (tid < Q * R) {
    int q = tid / R, r = tid % R, row = r0 + r, rank = base + q;
    auto p = part[q][r];
    float a = (p[0] + p[1]) + (p[2] + p[3]);
    lat[(((j * 2 + row / 16) * 4 + rank / 16) * 64 + (rank % 4) * 16 + row % 16) * 4 +
        (rank % 16) / 4] = a;
  }
#endif
}
template <int O, int Waves, bool Relu = false>
__global__ void direct_expand(DirectPlan plan, float *lat) {
#if defined(__HIP_DEVICE_COMPILE__) && !RWKV_HIP_CDNA_MFMA
  // Host dispatch selects this wave64 instruction path only on MI250.
  __builtin_trap();
#else
  int wave = blockIdx.x * Waves + threadIdx.x / 64;
  int j = wave / (O / 16), tile = wave % (O / 16), lane = threadIdx.x % 64;
  const auto job = plan.jobs[j];
  CompactResult acc0{}, acc1{};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    auto b =
        *reinterpret_cast<const CompactFragment *>(job.d + ((size_t(tile) * 4 + k) * 64 + lane) * 4);
    auto a0 = *reinterpret_cast<const float4 *>(lat + ((size_t(j) * 8 + k) * 64 + lane) * 4);
    auto a1 = *reinterpret_cast<const float4 *>(lat + ((size_t(j) * 8 + 4 + k) * 64 + lane) * 4);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float weight = float(b[e]);
      acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(reinterpret_cast<float *>(&a0)[e], weight, acc0, 0,
                                                  0, 0);
      acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(reinterpret_cast<float *>(&a1)[e], weight, acc1, 0,
                                                  0, 0);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    half *y = job.y + size_t(4 * (lane / 16) + i) * O + tile * 16 + lane % 16;
    half first = __float2half_rn(fmaf(job.scale, acc0[i], __half2float(*y)));
    if constexpr (Relu) {
      float v = fmaxf(__half2float(first), 0.0f);
      first = __float2half_rn(v * v);
    }
    *y = first;
    y += 16 * O;
    half second = __float2half_rn(fmaf(job.scale, acc1[i], __half2float(*y)));
    if constexpr (Relu) {
      float v = fmaxf(__half2float(second), 0.0f);
      second = __float2half_rn(v * v);
    }
    *y = second;
  }
#endif
}
__global__ void compact_expand64(MergePlan plan, int rows, const int *slots, const float *lat) {
#if defined(__HIP_DEVICE_COMPILE__) && !RWKV_HIP_CDNA_MFMA
  // Host dispatch selects this wave64 instruction path only on MI250.
  __builtin_trap();
#else
  const int lane = threadIdx.x, col = lane % 16, group = lane / 16;
  int j = merge_job_at(plan, plan.tile_off, blockIdx.x);
  auto job = plan.job[j];
  int tile = blockIdx.x - plan.tile_off[j], o = tile * 16 + col;
  int first = blockIdx.y * 16, row = first + col, slot = row < rows ? (slots ? slots[row] : 0) : -1;
  // A full two-tile batch can issue both MFMA accumulations with one weight load.
  if (rows == 32) {
    int id = slots ? slots[0] : 0;
    const bool same = !slots || __all(slots[lane % 32] == id);
    if (same && id >= 0) {
      const auto w = job.table[id];
      if (w.packed_d && w.rank == 64) {
        if (blockIdx.y != 0)
          return;
        CompactResult acc0{}, acc1{};
        for (int k = 0; k < 4; ++k) {
          auto b = *reinterpret_cast<const CompactFragment *>(
              w.packed_d + ((size_t(tile) * 4 + k) * 64 + lane) * 4);
          const float *p = lat + ((size_t(j) * 8 + k) * 64 + lane) * 4;
          float4 a = *reinterpret_cast<const float4 *>(p),
                 a1 = *reinterpret_cast<const float4 *>(p + 4 * 64 * 4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float weight = float(b[e]);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(reinterpret_cast<float *>(&a)[e], weight, acc0,
                                                        0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(reinterpret_cast<float *>(&a1)[e], weight,
                                                        acc1, 0, 0, 0);
          }
        }
        for (int i = 0; i < 4; ++i) {
          half *y = job.y + size_t(4 * group + i) * job.out + o;
          *y = __float2half_rn(fmaf(w.scale, acc0[i], __half2float(*y)));
          y += 16 * job.out;
          *y = __float2half_rn(fmaf(w.scale, acc1[i], __half2float(*y)));
        }
        return;
      }
    }
  }
  unsigned live = (unsigned)__ballot(slot >= 0) & 65535u;
  while (live) {
    int id = __shfl(slot, __ffs(live) - 1, 64);
    unsigned mask = (unsigned)__ballot(slot == id) & 65535u;
    live &= ~mask;
    const auto w = job.table[id];
    if (!w.d || !w.scale)
      continue;
    CompactResult acc{};
    const size_t input_tile = size_t(j) * ((rows + 15) / 16) + blockIdx.y;
    float4 inputs[4]{};
    CompactFragment weights[4]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (slot == id)
        inputs[k] = *reinterpret_cast<const float4 *>(lat + ((input_tile * 4 + k) * 64 + lane) * 4);
      if (w.packed_d)
        weights[k] = *reinterpret_cast<const CompactFragment *>(
            w.packed_d + ((size_t(tile) * 4 + k) * 64 + lane) * 4);
      else
        for (int e = 0; e < 4; ++e) {
          int q = k * 16 + 4 * e + group;
          if (q < w.rank)
            weights[k][e] = (_Float16)__half2float(w.d[size_t(o) * w.rank + q]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const auto &a = inputs[k];
      const auto &b = weights[k];
      acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a.x, float(b[0]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a.y, float(b[1]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a.z, float(b[2]), acc, 0, 0, 0);
      acc = __builtin_amdgcn_mfma_f32_16x16x4f32(a.w, float(b[3]), acc, 0, 0, 0);
    }
    for (int i = 0; i < 4; ++i) {
      int rr = 4 * group + i;
      if (!(mask & (1 << rr)))
        continue;
      half *y = job.y + size_t(first + rr) * job.out + o;
      *y = __float2half_rn(fmaf(w.scale, acc[i], __half2float(*y)));
    }
  }
#endif
}

__global__ void expand_produced(MergePlan plan, const int *slots, float *lat, int chunks) {
  int j = merge_job_at(plan, plan.tile_off, blockIdx.x);
  auto job = plan.job[j];
  const int slot = slots ? slots[0] : 0;
  if (slot < 0)
    return;
  auto w = job.table[slot];
  if (!w.d || !w.scale)
    return;
  __shared__ float sums[64];
  const float *s = lat + size_t(j) * chunks * 64;
  if (chunks > 1) {
    if (threadIdx.x < 64) {
      float x = 0;
      for (int c = 0; c < chunks; ++c)
        x += s[c * 64 + threadIdx.x];
      sums[threadIdx.x] = x;
    }
    __syncthreads();
    s = sums;
  }
  rwkv7_server::modeling::add_compact_output(
      w, s, (blockIdx.x - plan.tile_off[j]) * 4 + threadIdx.x / 64, job.y);
}
// Decode-specialised latent stage for NoRA (A^T present) and MiSS adapters.
// One CTA handles one (job, chunk, 16-rank slice): a chunk is 512 inputs, so a
// single CTA per chunk leaves most CUs idle while A is read. Splitting rank
// into 16-wide slices multiplies resident CTAs without duplicating A bytes.
// Reduction is one warp-shuffle pass plus one CTA barrier.
constexpr int fast_rank_tile = 8;
template <bool Relu2>
__global__ void latent_fast_kernel(MergePlan plan, int max_rank, const int *row_slot, float *latent) {
  const int row = blockIdx.y;
  const int slot = row_slot ? row_slot[row] : 0;
  if (slot < 0)
    return;
  const int total_chunks = plan.chunk_off[plan.count];
  const int chunk_block = blockIdx.x % total_chunks;
  const int rg = blockIdx.x / total_chunks;
  const int j = merge_job_at(plan, plan.chunk_off, chunk_block);
  const MergeJobDev &jb = plan.job[j];
  const Linear w = jb.table[slot];
  if (!w.d || w.scale == 0.0f)
    return;
  const int rank = w.rank;
  const int j0 = rg * fast_rank_tile;
  if (j0 >= rank)
    return;
  const int count = min(fast_rank_tile, rank - j0);
  const int k0 = (chunk_block - plan.chunk_off[j]) * latent_chunk;
  const int n = min(jb.in - k0, latent_chunk);
  const int k = 2 * threadIdx.x;
  float acc[fast_rank_tile];
#pragma unroll
  for (int q = 0; q < fast_rank_tile; ++q)
    acc[q] = 0.0f;
  const half *base = jb.x + (size_t)row * jb.in + k0;
  if (k < n) {
    const float x0 = load<Relu2>(base[k]);
    const float x1 = (k + 1 < n) ? load<Relu2>(base[k + 1]) : 0.0f;
    if (w.at) {
      const half *a0 = w.at + (size_t)(k0 + k) * rank + j0;
      const half *a1 = a0 + rank;
      const bool vec =
          count == fast_rank_tile && (rank & 7) == 0 && (reinterpret_cast<uintptr_t>(a0) & 15) == 0;
      if (vec) {
        // Issue both input rows before the first use (one DRAM round trip).
        const uint4 u0 = *reinterpret_cast<const uint4 *>(a0);
        uint4 u1 = make_uint4(0, 0, 0, 0);
        if (k + 1 < n)
          u1 = *reinterpret_cast<const uint4 *>(a1);
        const __half2 *h0 = reinterpret_cast<const __half2 *>(&u0);
        const __half2 *h1 = reinterpret_cast<const __half2 *>(&u1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f0 = __half22float2(h0[q]);
          const float2 f1 = __half22float2(h1[q]);
          acc[2 * q] = fmaf(x0, f0.x, fmaf(x1, f1.x, acc[2 * q]));
          acc[2 * q + 1] = fmaf(x0, f0.y, fmaf(x1, f1.y, acc[2 * q + 1]));
        }
      } else {
#pragma unroll
        for (int q = 0; q < fast_rank_tile; ++q)
          if (q < count)
            acc[q] = fmaf(x0, __half2float(a0[q]), acc[q]);
        if (k + 1 < n)
#pragma unroll
          for (int q = 0; q < fast_rank_tile; ++q)
            if (q < count)
              acc[q] = fmaf(x1, __half2float(a1[q]), acc[q]);
      }
    } else if (w.a) {
      for (int q = 0; q < count; ++q) {
        const half *a = w.a + size_t(j0 + q) * jb.in + k0 + k;
        acc[q] = x0 * __half2float(a[0]);
        if (k + 1 < n)
          acc[q] = fmaf(x1, __half2float(a[1]), acc[q]);
      }
    } else {
      const int jj0 = (k0 + k) % rank;
      if (jj0 >= j0 && jj0 < j0 + count)
        acc[jj0 - j0] += x0;
      if (k + 1 < n) {
        const int jj1 = (k0 + k + 1) % rank;
        if (jj1 >= j0 && jj1 < j0 + count)
          acc[jj1 - j0] += x1;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
#pragma unroll
    for (int q = 0; q < fast_rank_tile; ++q)
      acc[q] += __shfl_down(acc[q], off, 32);
  __shared__ float warp_sum[8][fast_rank_tile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0)
#pragma unroll
    for (int q = 0; q < fast_rank_tile; ++q)
      warp_sum[warp][q] = acc[q];
  __syncthreads();
  if (threadIdx.x < count) {
    float sum = 0.0f;
#pragma unroll
    for (int wgi = 0; wgi < 8; ++wgi)
      sum += warp_sum[wgi][threadIdx.x];
    latent[(size_t)row * total_chunks * max_rank + (size_t)chunk_block * max_rank + j0 + threadIdx.x] =
        sum;
  }
}

template <bool Relu2>
__global__ void latent_merged_kernel(MergePlan plan, int max_rank, const int *row_slot,
                                     float *latent) {
  const int row = blockIdx.y;
  const int slot = row_slot ? row_slot[row] : 0;
  if (slot < 0)
    return;
  const int block = blockIdx.x;
  const int j = merge_job_at(plan, plan.chunk_off, block);
  const MergeJobDev &jb = plan.job[j];
  const Linear w = jb.table[slot];
  if (!w.d || w.scale == 0.0f)
    return;
  const int k0 = (block - plan.chunk_off[j]) * latent_chunk;
  const int n = min(jb.in - k0, latent_chunk);
  const half *xr = jb.x + (size_t)row * jb.in + k0;
  float *out = latent + (size_t(row) * plan.chunk_off[plan.count] + block) * max_rank;
  latent_chunk_body<Relu2>(jb.in, w.rank, k0, n, w, xr, out);
}
__global__ void expand_merged_kernel(MergePlan plan, int max_rank, const int *row_slot,
                                     const float *latent) {
  extern __shared__ float s[];
  const int row = blockIdx.y;
  const int slot = row_slot ? row_slot[row] : 0;
  if (slot < 0)
    return;
  const int block = blockIdx.x;
  const int j = merge_job_at(plan, plan.tile_off, block);
  const MergeJobDev &jb = plan.job[j];
  const Linear w = jb.table[slot];
  if (!w.d || w.scale == 0.0f)
    return;
  const int o = (block - plan.tile_off[j]) * blockDim.x + threadIdx.x;
  const float base = expand_base(jb.y, row, jb.out, o);
  const float *lat =
      latent + (size_t(row) * plan.chunk_off[plan.count] + plan.chunk_off[j]) * max_rank;
  expand_latent_sum(lat, plan.chunk_off[j + 1] - plan.chunk_off[j], max_rank, w.rank, s);
  __syncthreads();
  expand_output(jb.out, w.rank, w.scale, w.d, row, o, base, s, jb.y);
}

// ---------------------------------------------------------------------------
// Row-shared decode path (rows >= 2): one CTA covers up to 8 rows so the
// adapter weights are read once per CTA instead of once per row. Rows that use
// different adapter slots are processed slot-group by slot-group; the shared
// tile is reloaded between groups, which keeps mixed batches correct.
// ---------------------------------------------------------------------------
constexpr int rows_per_block = 8;

template <bool Relu2>
__global__ void latent_rows_kernel(MergePlan plan, int max_rank, int rows, const int *row_slot,
                                   float *latent) {
  const int total_chunks = plan.chunk_off[plan.count];
  const int rgroups = (max_rank + fast_rank_tile - 1) / fast_rank_tile;
  // Rank groups vary fastest so sibling CTAs cover one full A cacheline.
  const int rg = blockIdx.x % rgroups;
  const int chunk_block = blockIdx.x / rgroups;
  const int j = merge_job_at(plan, plan.chunk_off, chunk_block);
  const MergeJobDev &jb = plan.job[j];
  const int j0 = rg * fast_rank_tile;
  const int k0 = (chunk_block - plan.chunk_off[j]) * latent_chunk;
  const int n = min(jb.in - k0, latent_chunk);
  const int row0 = blockIdx.y * rows_per_block;
  const int tid = threadIdx.x;

  __shared__ half a_shared[latent_chunk * fast_rank_tile];
  __shared__ int row_slots[rows_per_block];
  if (tid < rows_per_block) {
    const int row = row0 + tid;
    row_slots[tid] = row < rows ? (row_slot ? row_slot[row] : 0) : -2;
    if (row_slots[tid] < 0)
      row_slots[tid] = -2;
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = row0 + warp;

  while (true) {
    int slot = -3;
    for (int r = 0; r < rows_per_block; ++r)
      if (row_slots[r] != -2) {
        slot = row_slots[r];
        break;
      }
    if (slot == -3)
      break;

    const Linear w = jb.table[slot];
    const int rank = w.rank;
    const int count = min(fast_rank_tile, rank - j0);
    const bool vec = w.at && count == fast_rank_tile && (rank & 7) == 0 &&
                     (reinterpret_cast<uintptr_t>(w.at) & 15) == 0;
    if ((w.at || w.a) && j0 < rank) {
      for (int i = tid; i < n; i += blockDim.x) {
        const half *src_a = w.at ? w.at + size_t(k0 + i) * rank + j0 : nullptr;
        if (vec) {
          *reinterpret_cast<uint4 *>(&a_shared[i * fast_rank_tile]) =
              *reinterpret_cast<const uint4 *>(src_a);
        } else {
          for (int q = 0; q < fast_rank_tile; ++q)
            a_shared[i * fast_rank_tile + q] =
                (q < count) ? (src_a ? src_a[q] : w.a[size_t(j0 + q) * jb.in + k0 + i])
                            : __float2half(0.f);
        }
      }
    }
    __syncthreads();

    if (row < rows && row_slots[warp] == slot && j0 < rank && w.d && w.scale != 0.0f) {
      float acc[fast_rank_tile];
#pragma unroll
      for (int q = 0; q < fast_rank_tile; ++q)
        acc[q] = 0.0f;
      const half *xr = jb.x + (size_t)row * jb.in + k0;
      if (w.at || w.a) {
        for (int base = 4 * lane; base < n; base += 128) {
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int k = base + i2;
            if (k < n) {
              const float xv = load<Relu2>(xr[k]);
              const half *ar = &a_shared[k * fast_rank_tile];
#pragma unroll
              for (int q = 0; q < fast_rank_tile; ++q)
                acc[q] = fmaf(xv, __half2float(ar[q]), acc[q]);
            }
          }
        }
      } else {
        for (int base = 4 * lane; base < n; base += 128) {
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int k = base + i2;
            if (k < n) {
              const int jj = (k0 + k) % rank;
              if (jj >= j0 && jj < j0 + count)
                acc[jj - j0] += load<Relu2>(xr[k]);
            }
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int q = 0; q < fast_rank_tile; ++q)
          acc[q] += __shfl_down(acc[q], off, 32);
      if (lane == 0)
        for (int q = 0; q < count; ++q)
          latent[(size_t)row * total_chunks * max_rank + (size_t)chunk_block * max_rank + j0 + q] =
              acc[q];
    }
    __syncthreads();
    if (tid == 0)
      for (int r = 0; r < rows_per_block; ++r)
        if (row_slots[r] == slot)
          row_slots[r] = -2;
    __syncthreads();
  }
}

__global__ void expand_rows_kernel(MergePlan plan, int max_rank, int rows, const int *row_slot,
                                   const float *latent) {
  const int total_chunks = plan.chunk_off[plan.count];
  const int block = blockIdx.x;
  const int j = merge_job_at(plan, plan.tile_off, block);
  const MergeJobDev &jb = plan.job[j];
  const int o0 = (block - plan.tile_off[j]) * blockDim.x;
  const int row0 = blockIdx.y * rows_per_block;
  const int tid = threadIdx.x;

  extern __shared__ float smem[];
  float *ls = smem;
  // Pad to a 16-byte boundary so uint4 vector writes into bs stay aligned even
  // when a mixed-rank batch has max_rank % 4 != 0.
  const int ls_stride = (max_rank + 3) & ~3;
  half *bs = reinterpret_cast<half *>(smem + ls_stride);
  __shared__ int row_slots[rows_per_block];
  if (tid < rows_per_block) {
    const int row = row0 + tid;
    row_slots[tid] = row < rows ? (row_slot ? row_slot[row] : 0) : -2;
    if (row_slots[tid] < 0)
      row_slots[tid] = -2;
  }
  __syncthreads();

  while (true) {
    int slot = -3;
    for (int r = 0; r < rows_per_block; ++r)
      if (row_slots[r] != -2) {
        slot = row_slots[r];
        break;
      }
    if (slot == -3)
      break;
    const Linear w = jb.table[slot];
    const int rank = w.rank;
    const std::size_t chunk_base = plan.chunk_off[j];
    const int chunks = plan.chunk_off[j + 1] - plan.chunk_off[j];

    // One B tile per slot; every row in the group reuses it.
    for (int idx = tid; idx < blockDim.x; idx += blockDim.x) {
      const int o = o0 + idx;
      half *dst = bs + (size_t)idx * rank;
      if (o < jb.out && w.d) {
        const half *src = w.d + (size_t)o * rank;
        if ((rank & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0) {
          for (int q = 0; q < rank; q += 8)
            *reinterpret_cast<uint4 *>(dst + q) = *reinterpret_cast<const uint4 *>(src + q);
        } else {
          for (int q = 0; q < rank; ++q)
            dst[q] = src[q];
        }
      }
    }
    __syncthreads();

    for (int rr = 0; rr < rows_per_block; ++rr) {
      const int row = row0 + rr;
      if (row >= rows || row_slots[rr] != slot)
        continue;
      if (!w.d || w.scale == 0.0f)
        continue;
      const float *lat_row = latent + ((size_t)row * total_chunks + chunk_base) * max_rank;
      for (int jj = tid; jj < rank; jj += blockDim.x) {
        float sum = 0.0f;
#pragma unroll 4
        for (int c = 0; c < chunks; ++c)
          sum += lat_row[(size_t)c * max_rank + jj];
        ls[jj] = sum;
      }
      __syncthreads();
      const int o = o0 + tid;
      if (o < jb.out) {
        const half *brow = bs + (size_t)tid * rank;
        float delta = 0.0f;
#pragma unroll 4
        for (int jj = 0; jj < rank; ++jj)
          delta = fmaf(__half2float(brow[jj]), ls[jj], delta);
        const size_t i = (size_t)row * jb.out + o;
        jb.y[i] = __float2half_rn(fmaf(w.scale, delta, __half2float(jb.y[i])));
      }
      __syncthreads();
    }
    __syncthreads();
    if (tid == 0)
      for (int r = 0; r < rows_per_block; ++r)
        if (row_slots[r] == slot)
          row_slots[r] = -2;
    __syncthreads();
  }
}

void validate(int rows, const Linear &w) {
  if (rows <= 0 || rows > 65535 || w.in <= 0 || w.out <= 0 || w.rank <= 0 ||
      w.rank > 1024 || !std::isfinite(w.scale))
    throw std::invalid_argument("invalid MiSS shape/scale (rank <= 1024)");
}
void checked() {
  auto e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
// Row-shared decode kernels are opt-in until the A/B validation passes; the
// default keeps the previous per-row kernels.
bool adapter_rowshare_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_ADAPTER_ROWSHARE");
  return enabled;
}
// Stage 2 (uniform single-adapter prefill): reuse each D weight vector across
// RowTile rows in registers when row_slot is null.
template <int RowTile>
__global__ void expand_uniform_kernel(int rows, int out, int chunks,
                                      int max_rank, const Linear *table,
                                      const float *latent, half *y) {
  extern __shared__ float s[];
  const Linear w = table[0];
  if (!w.d || w.scale == 0.0f)
    return;
  const int rank = w.rank;
  const int row0 = blockIdx.y * RowTile;
  const int active_rows = min(RowTile, rows - row0);
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_lat = active_rows * rank;
  for (int idx = threadIdx.x; idx < total_lat; idx += threads) {
    const int r = idx / rank;
    const int j = idx % rank;
    const float *lat = latent + size_t(row0 + r) * chunks * max_rank;
    float sum = 0.0f;
#pragma unroll 4
    for (int c = 0; c < chunks; ++c)
      sum += lat[size_t(c) * max_rank + j];
    s[idx] = sum;
  }
  __syncthreads();
  if (o >= out)
    return;
  const half *d = w.d + o * (size_t)rank;
  float delta[RowTile];
#pragma unroll
  for (int r = 0; r < RowTile; ++r)
    delta[r] = 0.0f;
  if ((rank & 7) == 0 && (reinterpret_cast<uintptr_t>(d) & 15) == 0) {
    for (int j = 0; j < rank; j += 8) {
      const uint4 v = *reinterpret_cast<const uint4 *>(d + j);
      const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __half22float2(h[e]);
        const int jj = j + 2 * e;
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          if (r < active_rows) {
            delta[r] = fmaf(s[r * rank + jj], f.x, delta[r]);
            delta[r] = fmaf(s[r * rank + jj + 1], f.y, delta[r]);
          }
        }
      }
    }
  } else {
    for (int j = 0; j < rank; ++j) {
      const float dv = __half2float(d[j]);
#pragma unroll
      for (int r = 0; r < RowTile; ++r) {
        if (r < active_rows)
          delta[r] = fmaf(s[r * rank + j], dv, delta[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
    if (r < active_rows) {
      const size_t i = (row0 + r) * (size_t)out + o;
      y[i] = __float2half_rn(fmaf(w.scale, delta[r], __half2float(y[i])));
    }
  }
}
} // namespace
std::size_t forward_rows_scratch(int rows, int in, int max_rank) {
  return size_t(rows) * ((in + latent_chunk - 1) / latent_chunk) * max_rank;
}
std::size_t adapter_latent_scratch_bound(int rows, int max_rank, int in_max) {
  if (rows <= 0 || max_rank <= 0 || in_max <= 0)
    return 0;
  const std::size_t chunks = static_cast<std::size_t>(
      (in_max + latent_chunk - 1) / latent_chunk);
  return static_cast<std::size_t>(rows) * kMergeJobMax * chunks *
         static_cast<std::size_t>(max_rank);
}
void forward_rows(hipStream_t stream, int rows, int in, int out, int max_rank,
                  const int *row_slot, const Linear *table, const half *x,
                  half *y, float *latent, bool relu2_input) {
  if (rows <= 0)
    return;
  if (in <= 0 || out <= 0 || max_rank <= 0 || max_rank > 1024 || !table ||
      !x || !y || !latent)
    throw std::invalid_argument("invalid packed adapter forward arguments");
  const int chunks = (in + latent_chunk - 1) / latent_chunk;
  // grid.y is limited to 65535; large prefill batches run in row slices.
  constexpr int max_grid_rows = 65535;
  for (int r0 = 0; r0 < rows; r0 += max_grid_rows) {
    const int n = std::min(max_grid_rows, rows - r0);
    const int *slots = row_slot ? row_slot + r0 : nullptr;
    const half *xs = x + size_t(r0) * in;
    half *ys = y + size_t(r0) * out;
    float *lat = latent + size_t(r0) * chunks * max_rank;
    if (relu2_input)
      latent_kernel<true><<<dim3(chunks, n), threads, 0, stream>>>(
          in, chunks, max_rank, slots, table, xs, lat);
    else
      latent_kernel<false><<<dim3(chunks, n), threads, 0, stream>>>(
          in, chunks, max_rank, slots, table, xs, lat);
    if (!slots && n > 8 && max_rank <= 256) {
      constexpr int RowTile = 4;
      expand_uniform_kernel<RowTile>
          <<<dim3((out + threads - 1) / threads, (n + RowTile - 1) / RowTile),
             threads, size_t(RowTile) * max_rank * sizeof(float), stream>>>(
              n, out, chunks, max_rank, table, lat, ys);
    } else {
      const int et = (n <= 8) ? 64 : threads;
      expand_kernel<<<dim3((out + et - 1) / et, n), et,
                      size_t(max_rank) * sizeof(float), stream>>>(
          out, chunks, max_rank, slots, table, lat, ys);
    }
  }
  checked();
}
std::size_t forward_rows_merged_scratch(int rows, const MergeJob *jobs, int njobs, int max_rank) {
  if (rows <= 0 || njobs <= 0 || max_rank <= 0)
    return 0;
  std::size_t chunks = 0;
  for (int j = 0; j < njobs; ++j) {
    if (jobs[j].in <= 0)
      throw std::invalid_argument("invalid merged adapter job shape");
    chunks += static_cast<std::size_t>((jobs[j].in + latent_chunk - 1) / latent_chunk);
  }
  return static_cast<std::size_t>(rows) * chunks * static_cast<std::size_t>(max_rank);
}

void forward_rows_merged(cudaStream_t stream, int rows, const MergeJob *jobs, int njobs, int max_rank,
                         const int *row_slot, float *latent, bool relu2_input, int compact_chunks,
                         hipGraphNode_t before_base, bool gfx90a) {
  if (rows <= 0 || njobs <= 0)
    return;
  if (njobs > kMergeJobMax || max_rank <= 0 || max_rank > 1024 || !jobs || !latent)
    throw std::invalid_argument("invalid fused adapter forward arguments");
  MergePlan plan{};
  plan.count = njobs;
  const int et = (rows <= 8) ? 64 : threads;
  int chunks_total = 0, tiles_total = 0;
  for (int j = 0; j < njobs; ++j) {
    const MergeJob &job = jobs[j];
    if (job.in <= 0 || job.out <= 0 || !job.x || !job.y || !job.table)
      throw std::invalid_argument("invalid merged adapter job");
    plan.job[j] = MergeJobDev{job.x, job.y, job.table, job.in, job.out};
    plan.chunk_off[j] = chunks_total;
    chunks_total += (job.in + latent_chunk - 1) / latent_chunk;
    plan.tile_off[j] = tiles_total;
    tiles_total += (job.out + et - 1) / et;
  }
  plan.chunk_off[njobs] = chunks_total;
  plan.tile_off[njobs] = tiles_total;
  hipGraphNode_t base_tail = nullptr;
  auto fork_latent = [&] {
    if (!before_base)
      return;
    hipStreamCaptureStatus status;
    const hipGraphNode_t *deps = nullptr;
    size_t count = 0;
    if (hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count) != hipSuccess ||
        count != 1)
      return;
    base_tail = deps[0];
    if (hipStreamUpdateCaptureDependencies(stream, &before_base, 1, hipStreamSetCaptureDependencies) !=
        hipSuccess)
      throw std::runtime_error("failed to fork adapter latent");
  };
  auto join_base = [&] {
    if (base_tail && hipStreamUpdateCaptureDependencies(stream, &base_tail, 1,
                                                        hipStreamAddCaptureDependencies) != hipSuccess)
      throw std::runtime_error("failed to join adapter projection");
  };
  static const bool pack64 = rwkv_adapter::enabled("RWKV_HIP_PACK64");
  if (compact_chunks) {
    if (njobs <= 3 && (compact_chunks == 64 || compact_chunks == 1) &&
        std::all_of(jobs, jobs + njobs, [&](const MergeJob &j) {
          return j.out == jobs[0].out && j.direct && j.direct->rank == 64 && j.direct->packed_d;
        })) {
      DirectPlan d{};
      for (int j = 0; j < njobs; j++)
        d.jobs[j] = {jobs[j].x, jobs[j].direct->packed_a, jobs[j].direct->packed_d, jobs[j].y,
                     jobs[j].direct->scale};
      if (compact_chunks == 64)
        direct_one<true><<<njobs * jobs[0].out / 64, 256, 0, stream>>>(d, latent, jobs[0].out);
      else
        direct_one<false><<<njobs * jobs[0].out / 64, 256, 0, stream>>>(d, latent, jobs[0].out);
      checked();
      return;
    }
    int tiles = 0;
    for (int j = 0; j < njobs; ++j) {
      plan.chunk_off[j] = j;
      plan.tile_off[j] = tiles;
      tiles += jobs[j].out / 64;
    }
    plan.chunk_off[njobs] = njobs;
    plan.tile_off[njobs] = tiles;
    expand_produced<<<tiles, 256, 0, stream>>>(plan, row_slot, latent, compact_chunks);
    checked();
    return;
  }
  if (gfx90a && pack64 && rows >= 8 && rows <= 64 && !relu2_input && max_rank == 64 &&
      std::all_of(jobs, jobs + njobs, [](const MergeJob &job) {
        return job.in >= 1024 && job.in % 512 == 0 && job.out % 64 == 0;
      })) {
    fork_latent();
    if (rows == 32 && njobs <= 3 && std::all_of(jobs, jobs + njobs, [&](const MergeJob &j) {
          return j.in == jobs[0].in && j.out == jobs[0].out && j.direct && j.direct->packed_a &&
                 j.direct->packed_d && j.direct->rank == 64;
        })) {
      DirectPlan d{};
      for (int j = 0; j < njobs; j++)
        d.jobs[j] = {jobs[j].x, jobs[j].direct->packed_a, jobs[j].direct->packed_d, jobs[j].y,
                     jobs[j].direct->scale};
      if (jobs[0].in == 4096 && jobs[0].out == 4096) {
        direct_latent<4096, 4096, 4, 2><<<dim3(njobs * 32, 8), 256, 0, stream>>>(d, latent);
        join_base();
        direct_expand<4096, 2><<<njobs * 128, 128, 0, stream>>>(d, latent);
        checked();
        return;
      }
      if (jobs[0].in == 4096 && jobs[0].out == 16384) {
        direct_latent<4096, 16384, 4, 2><<<dim3(njobs * 32, 8), 256, 0, stream>>>(d, latent);
        join_base();
        if (jobs[0].relu_out)
          direct_expand<16384, 2, true><<<njobs * 512, 128, 0, stream>>>(d, latent);
        else
          direct_expand<16384, 2><<<njobs * 512, 128, 0, stream>>>(d, latent);
        checked();
        return;
      }
      if (jobs[0].in == 16384 && jobs[0].out == 4096) {
        direct_latent<16384, 4096, 4, 2><<<dim3(njobs * 32, 8), 256, 0, stream>>>(d, latent);
        join_base();
        direct_expand<4096, 2><<<njobs * 128, 128, 0, stream>>>(d, latent);
        checked();
        return;
      }
    }
    int tiles = 0;
    for (int j = 0; j < njobs; ++j) {
      plan.tile_off[j] = tiles;
      tiles += jobs[j].out / 16;
    }
    if (rows < 16)
      compact64<1><<<dim3(njobs * 64, rows), 256, 0, stream>>>(plan, rows, row_slot, latent);
    else
      compact64<4><<<dim3(njobs * 64, (rows + 3) / 4), 256, 0, stream>>>(plan, rows, row_slot, latent);
    join_base();
    compact_expand64<<<dim3(tiles, (rows + 15) / 16), 64, 0, stream>>>(plan, rows, row_slot, latent);
    checked();
    return;
  }
  if (gfx90a && pack64 && rows == 1 && max_rank == 64 &&
      std::all_of(jobs, jobs + njobs,
                  [](const MergeJob &job) { return job.in % 512 == 0 && job.out % 64 == 0; })) {
    int tiles = 0;
    for (int j = 0; j < njobs; ++j) {
      plan.tile_off[j] = tiles;
      tiles += jobs[j].out / 64;
    }
    plan.tile_off[njobs] = tiles;
    if (relu2_input)
      packed_lat<true, 1><<<chunks_total * 16, 256, 0, stream>>>(plan, rows, row_slot, latent);
    else
      packed_lat<false, 1><<<chunks_total * 16, 256, 0, stream>>>(plan, rows, row_slot, latent);
    packed_expand<1><<<tiles, 64, 0, stream>>>(plan, rows, row_slot, latent);
    checked();
    return;
  }
  // grid.y is limited to 65535; large batches run in row slices.
  constexpr int max_grid_rows = 65535;
  for (int r0 = 0; r0 < rows; r0 += max_grid_rows) {
    const int n = std::min(max_grid_rows, rows - r0);
    MergePlan slice = plan;
    for (int j = 0; j < njobs; ++j) {
      slice.job[j].x = plan.job[j].x + size_t(r0) * plan.job[j].in;
      slice.job[j].y = plan.job[j].y + size_t(r0) * plan.job[j].out;
    }
    const int *slots = row_slot ? row_slot + r0 : nullptr;
    float *lat = latent + size_t(r0) * chunks_total * max_rank;
    if (n == 1) {
      const int rgroups = (max_rank + fast_rank_tile - 1) / fast_rank_tile;
      if (relu2_input)
        latent_fast_kernel<true>
            <<<dim3(chunks_total * rgroups, n), threads, 0, stream>>>(slice, max_rank, slots, lat);
      else
        latent_fast_kernel<false>
            <<<dim3(chunks_total * rgroups, n), threads, 0, stream>>>(slice, max_rank, slots, lat);
      expand_merged_kernel<<<dim3(tiles_total, n), et, size_t(max_rank) * sizeof(float), stream>>>(
          slice, max_rank, slots, lat);
    } else if (n >= 16 && max_rank <= 64 && adapter_rowshare_enabled()) {
      const int rgroups = (max_rank + fast_rank_tile - 1) / fast_rank_tile;
      const int row_blocks = (n + rows_per_block - 1) / rows_per_block;
      if (relu2_input)
        latent_rows_kernel<true><<<dim3(chunks_total * rgroups, row_blocks), threads, 0, stream>>>(
            slice, max_rank, n, slots, lat);
      else
        latent_rows_kernel<false><<<dim3(chunks_total * rgroups, row_blocks), threads, 0, stream>>>(
            slice, max_rank, n, slots, lat);
      const int et_rows = 128;
      MergePlan row_plan = slice;
      int tiles_rows = 0;
      for (int j2 = 0; j2 < njobs; ++j2) {
        row_plan.tile_off[j2] = tiles_rows;
        tiles_rows += (jobs[j2].out + et_rows - 1) / et_rows;
      }
      row_plan.tile_off[njobs] = tiles_rows;
      const int ls_stride = (max_rank + 3) & ~3;
      const std::size_t shmem =
          size_t(ls_stride) * sizeof(float) + size_t(et_rows) * size_t(max_rank) * sizeof(half);
      expand_rows_kernel<<<dim3(tiles_rows, row_blocks), et_rows, shmem, stream>>>(row_plan, max_rank,
                                                                                   n, slots, lat);
    } else {
      if (relu2_input)
        latent_merged_kernel<true>
            <<<dim3(chunks_total, n), threads, 0, stream>>>(slice, max_rank, slots, lat);
      else
        latent_merged_kernel<false>
            <<<dim3(chunks_total, n), threads, 0, stream>>>(slice, max_rank, slots, lat);
      expand_merged_kernel<<<dim3(tiles_total, n), et, size_t(max_rank) * sizeof(float), stream>>>(
          slice, max_rank, slots, lat);
    }
  }
  checked();
}
void forward(hipStream_t stream, int rows, const Linear &w, const half *x,
             half *y, float *s) {
  if (w.a)
    return rwkv7_nora::forward(stream, rows, w, x, y, s);
  if (w.at)
    throw std::invalid_argument("transposed-only NoRA requires forward_rows");
  if (!w.d)
    return;
  validate(rows, w);
  if (!x || !y)
    throw std::invalid_argument("null MiSS forward input");
  const int out_tiles = (w.out + threads - 1) / threads;
  if (rows >= 4 && w.rank <= threads) {
    // HIP CDNA GPUs (104-110 CUs/GCD) need more CTAs to saturate medium row counts.
    constexpr int kTargetBlocks = 512;
    const int row_tile = (rows >= 512 && w.rank <= 128) ? 4 : 2;
    const int row_blocks = (rows + row_tile - 1) / row_tile;
    const int out_blocks =
        std::min(out_tiles, std::max(1, (kTargetBlocks + row_blocks - 1) / row_blocks));
    const bool separate = s && out_blocks > 1;
    if (separate)
      reduce<<<(rows * w.rank + threads - 1) / threads, threads, 0, stream>>>(
          rows, w.in, w.rank, x, s);
    const size_t smem = size_t(row_tile) * w.rank * sizeof(float);
    if (row_tile == 4) {
      project_multirow<4><<<dim3(out_blocks, row_blocks), threads, smem,
                            stream>>>(rows, w.in, w.out, w.rank, w.scale, x, s,
                                      separate, w.d, y);
    } else {
      project_multirow<2><<<dim3(out_blocks, row_blocks), threads, smem,
                            stream>>>(rows, w.in, w.out, w.rank, w.scale, x, s,
                                      separate, w.d, y);
    }
    checked();
    return;
  }
  const bool separate = s && w.out > threads;
  if (separate)
    reduce<<<(rows * w.rank + threads - 1) / threads, threads, 0, stream>>>(
        rows, w.in, w.rank, x, s);
  project<<<dim3(out_tiles, rows), threads, w.rank * sizeof(float), stream>>>(
      w.in, w.out, w.rank, w.scale, x, s, separate, w.d, y);
  checked();
}
} // namespace rwkv7_miss
