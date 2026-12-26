#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/bf16_training/training.hpp"

#include <algorithm>
#include <cublas_v2.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rwkv_bf16_training {
namespace {

constexpr int kThreads = 256;

inline int grid_blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

inline bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *s) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0)
    s[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < 8 ? s[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0)
      s[0] = t;
  }
  __syncthreads();
  return s[0];
}

__global__ void gather_emb_ln0_cached_kernel(
    int C, int V, const int *__restrict__ tokens,
    const bf16 *__restrict__ emb_w, const bf16 *__restrict__ ln0_w,
    const bf16 *__restrict__ ln0_b, bf16 *__restrict__ out_ln0,
    bf16 *__restrict__ out_raw) {
  const int row = blockIdx.x;
  const int tok = tokens[row];
  const int safe_tok = (tok >= 0 && tok < V) ? tok : 0;
  const bf16 *src = emb_w + static_cast<std::size_t>(safe_tok) * C;
  const std::size_t dst_off = static_cast<std::size_t>(row) * C;
  __shared__ float s_mean[8], s_var[8];
  float reg[32];
  float v = 0.0f;
  int n = 0;
  for (int i = threadIdx.x; i < C; i += kThreads, ++n) {
    const bf16 raw = src[i];
    if (out_raw)
      out_raw[dst_off + i] = raw;
    const float fv = to_float(raw);
    reg[n] = fv;
    v += fv;
  }
  const float mean = block_sum_256(v, s_mean) / C;
  v = 0.0f;
  for (int k = 0; k < n; ++k) {
    const float d = reg[k] - mean;
    v += d * d;
  }
  const float inv = rsqrtf(block_sum_256(v, s_var) / C + 1.0e-5f);
  n = 0;
  for (int i = threadIdx.x; i < C; i += kThreads, ++n) {
    out_ln0[dst_off + i] = to_bf16((reg[n] - mean) * inv * to_float(ln0_w[i]) +
                                   to_float(ln0_b[i]));
  }
}

__global__ void gather_emb_ln0_general_kernel(
    int C, int V, const int *__restrict__ tokens,
    const bf16 *__restrict__ emb_w, const bf16 *__restrict__ ln0_w,
    const bf16 *__restrict__ ln0_b, bf16 *__restrict__ out_ln0,
    bf16 *__restrict__ out_raw) {
  const int row = blockIdx.x;
  const int tok = tokens[row];
  const int safe_tok = (tok >= 0 && tok < V) ? tok : 0;
  const bf16 *src = emb_w + static_cast<std::size_t>(safe_tok) * C;
  const std::size_t dst_off = static_cast<std::size_t>(row) * C;
  __shared__ float s_mean[8], s_var[8];
  float v = 0.0f;
  for (int i = threadIdx.x; i < C; i += kThreads) {
    const bf16 raw = src[i];
    if (out_raw)
      out_raw[dst_off + i] = raw;
    v += to_float(raw);
  }
  const float mean = block_sum_256(v, s_mean) / C;
  v = 0.0f;
  for (int i = threadIdx.x; i < C; i += kThreads) {
    const float d = to_float(src[i]) - mean;
    v += d * d;
  }
  const float inv = rsqrtf(block_sum_256(v, s_var) / C + 1.0e-5f);
  for (int i = threadIdx.x; i < C; i += kThreads) {
    out_ln0[dst_off + i] = to_bf16(
        (to_float(src[i]) - mean) * inv * to_float(ln0_w[i]) + to_float(ln0_b[i]));
  }
}

__global__ void gather_raw_emb_kernel(int C, int V,
                                      const int *__restrict__ tokens,
                                      const bf16 *__restrict__ emb_w,
                                      bf16 *__restrict__ out_raw) {
  const int row = blockIdx.x;
  const int tok = tokens[row];
  const int safe_tok = (tok >= 0 && tok < V) ? tok : 0;
  const bf16 *src = emb_w + static_cast<std::size_t>(safe_tok) * C;
  bf16 *dst = out_raw + static_cast<std::size_t>(row) * C;
  for (int i = threadIdx.x; i < C; i += kThreads)
    dst[i] = src[i];
}

__global__ void scatter_add_emb_grad_kernel(int rows, int C, int V,
                                            const int *__restrict__ tokens,
                                            const bf16 *__restrict__ d_raw,
                                            float *__restrict__ d_emb_f32) {
  const int row = blockIdx.y;
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (row >= rows || c >= C)
    return;
  const int tok = tokens[row];
  if (tok < 0 || tok >= V)
    return;
  const float g = to_float(d_raw[static_cast<std::size_t>(row) * C + c]);
  if (g != 0.0f)
    atomicAdd(d_emb_f32 + static_cast<std::size_t>(tok) * C + c, g);
}

__global__ void ln_stats_kernel(int C, const bf16 *__restrict__ x, float eps,
                                float *__restrict__ mean_out,
                                float *__restrict__ rstd_out) {
  const int row = blockIdx.x;
  const std::size_t off = static_cast<std::size_t>(row) * C;
  __shared__ float s_mean[8], s_var[8];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < C; i += kThreads)
    sum += to_float(x[off + i]);
  const float mean = block_sum_256(sum, s_mean) / C;
  float var = 0.0f;
  for (int i = threadIdx.x; i < C; i += kThreads) {
    const float d = to_float(x[off + i]) - mean;
    var += d * d;
  }
  const float rstd = rsqrtf(block_sum_256(var, s_var) / C + eps);
  if (threadIdx.x == 0) {
    mean_out[row] = mean;
    rstd_out[row] = rstd;
  }
}

inline int row_tile_count(int rows) {
  return (rows > 256) ? std::min(32, (rows + 127) / 128) : 1;
}

__global__ void ln_param_grad_col_kernel(int rows, int C,
                                         const bf16 *__restrict__ x,
                                         const bf16 *__restrict__ dy,
                                         const float *__restrict__ mean,
                                         const float *__restrict__ rstd,
                                         float *__restrict__ d_weight,
                                         float *__restrict__ d_bias) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C)
    return;
  const int r_begin =
      (rows * static_cast<int>(blockIdx.y)) / static_cast<int>(gridDim.y);
  const int r_end =
      (rows * static_cast<int>(blockIdx.y + 1)) / static_cast<int>(gridDim.y);
  if (r_begin >= r_end)
    return;
  float dw = 0.0f;
  float db = 0.0f;
  for (int r = r_begin; r < r_end; ++r) {
    const std::size_t idx = static_cast<std::size_t>(r) * C + c;
    const float dyv = to_float(dy[idx]);
    const float xhat = (to_float(x[idx]) - mean[r]) * rstd[r];
    dw += dyv * xhat;
    db += dyv;
  }
  if (gridDim.y == 1) {
    if (d_weight)
      d_weight[c] += dw;
    if (d_bias)
      d_bias[c] += db;
  } else {
    if (d_weight)
      atomicAdd(d_weight + c, dw);
    if (d_bias)
      atomicAdd(d_bias + c, db);
  }
}

__global__ void row_sum_col_kernel(int rows, int C,
                                   const bf16 *__restrict__ src,
                                   float *__restrict__ dst_f32) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C)
    return;
  const int r_begin =
      (rows * static_cast<int>(blockIdx.y)) / static_cast<int>(gridDim.y);
  const int r_end =
      (rows * static_cast<int>(blockIdx.y + 1)) / static_cast<int>(gridDim.y);
  if (r_begin >= r_end)
    return;
  float acc = 0.0f;
  for (int r = r_begin; r < r_end; ++r)
    acc += to_float(src[static_cast<std::size_t>(r) * C + c]);
  if (gridDim.y == 1)
    dst_f32[c] += acc;
  else
    atomicAdd(dst_f32 + c, acc);
}

struct SixConstBf16 {
  const bf16 *p[6];
};
struct SixFloatOut {
  float *p[6];
};

__global__ void time_mix_param_grad_col_kernel(
    int B, int T, int C, int total_rows, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *__restrict__ x,
    const bf16 *__restrict__ shift, int branches, SixConstBf16 grads,
    SixFloatOut d_mix) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= C)
    return;
  const int r_begin =
      (total_rows * static_cast<int>(blockIdx.y)) / static_cast<int>(gridDim.y);
  const int r_end = (total_rows * static_cast<int>(blockIdx.y + 1)) /
                    static_cast<int>(gridDim.y);
  if (r_begin >= r_end)
    return;
  float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int r = r_begin; r < r_end; ++r) {
    const LaneRow at = lane_row(offsets, B, T, r);
    const float prev =
        (doc_start && doc_start[r])
            ? 0.0f
            : (!at.first
                   ? to_float(x[static_cast<std::size_t>(r - 1) * C + c])
                   : (shift ? to_float(
                                  shift[static_cast<std::size_t>(at.lane) * C +
                                        c])
                            : 0.0f));
    const std::size_t idx = static_cast<std::size_t>(r) * C + c;
    const float xv = to_float(x[idx]);
    const float diff = prev - xv;
#pragma unroll
    for (int br = 0; br < 6; ++br) {
      if (br < branches && grads.p[br] && d_mix.p[br])
        acc[br] += to_float(grads.p[br][idx]) * diff;
    }
  }
#pragma unroll
  for (int br = 0; br < 6; ++br) {
    if (br < branches && d_mix.p[br]) {
      if (gridDim.y == 1)
        d_mix.p[br][c] += acc[br];
      else
        atomicAdd(d_mix.p[br] + c, acc[br]);
    }
  }
}

__global__ void replay_mix_row_scalar_full(int lanes, int time, int C,
                                           const int *offsets,
                                           const std::uint8_t *doc_start,
                                           const bf16 *x, const bf16 *shift,
                                           const bf16 *mix, bf16 *y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const auto at = lane_row(offsets, lanes, time, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first
                        ? (x + static_cast<std::size_t>(row - 1) * C)
                        : (shift ? (shift + static_cast<std::size_t>(at.lane) * C)
                                 : nullptr));
  }
  __syncthreads();
  const bf16 *x_row = x + static_cast<std::size_t>(row) * C;
  const bf16 *p_row = s_prev;
  bf16 *y_row = y + static_cast<std::size_t>(row) * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = to_float(x_row[c]);
    const float p = p_row ? to_float(p_row[c]) : 0.0f;
    y_row[c] = to_bf16(v + (p - v) * to_float(mix[c]));
  }
}

__global__ void replay_mix_row_vec8_full(int lanes, int time, int C, int C8,
                                         const int *__restrict__ offsets,
                                         const std::uint8_t *__restrict__ doc_start,
                                         const bf16 *x, const bf16 *shift,
                                         const bf16 *__restrict__ mix,
                                         bf16 *__restrict__ y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const auto at = lane_row(offsets, lanes, time, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first
                        ? (x + static_cast<std::size_t>(row - 1) * C)
                        : (shift ? (shift + static_cast<std::size_t>(at.lane) * C)
                                 : nullptr));
  }
  __syncthreads();
  const std::size_t row_off8 = static_cast<std::size_t>(row) * C8;
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x) + row_off8;
  const uint4 *p4 = reinterpret_cast<const uint4 *>(s_prev);
  const uint4 *m4 = reinterpret_cast<const uint4 *>(mix);
  uint4 *y4 = reinterpret_cast<uint4 *>(y) + row_off8;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    const uint4 xu = x4[c];
    const uint4 pu = p4 ? p4[c] : uint4{0, 0, 0, 0};
    const uint4 mu = m4[c];
    const bf16 *xp = reinterpret_cast<const bf16 *>(&xu);
    const bf16 *pp = reinterpret_cast<const bf16 *>(&pu);
    const bf16 *mp = reinterpret_cast<const bf16 *>(&mu);
    uint4 yu;
    bf16 *yp = reinterpret_cast<bf16 *>(&yu);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v = to_float(xp[k]);
      const float p = to_float(pp[k]);
      yp[k] = to_bf16(v + (p - v) * to_float(mp[k]));
    }
    y4[c] = yu;
  }
}

__global__ void add_f32_to_bf16_and_zero_kernel(float *__restrict__ src_f32,
                                                bf16 *__restrict__ dst_bf16,
                                                std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  dst_bf16[i] = to_bf16(to_float(dst_bf16[i]) + src_f32[i]);
  src_f32[i] = 0.0f;
}

struct FullBlas {
  cublasHandle_t h = nullptr;
  DeviceBuffer<std::uint8_t> ws;
  DeviceBuffer<float> ln_mean, ln_rstd;
  cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~std::uintptr_t(0));

  FullBlas() {
    ws.resize(32ULL * 1024ULL * 1024ULL, "full-param cuBLAS workspace");
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("full-param cublasCreate failed");
    if (cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
        CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(h);
      throw std::runtime_error("full-param cublasSetMathMode failed");
    }
  }
  ~FullBlas() {
    if (h)
      cublasDestroy(h);
  }
  void bind(cudaStream_t stream) {
    if (last_stream != stream) {
      if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS ||
          cublasSetWorkspace(h, ws.p, ws.n) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("full-param cublasSetStream/Workspace failed");
      last_stream = stream;
    }
  }
  void ensure_ln_scratch(int rows) {
    if (ln_mean.n < static_cast<std::size_t>(rows)) {
      const std::size_t cap = std::max<std::size_t>(rows, 4096);
      ln_mean.resize(cap, "full-param LN mean scratch");
      ln_rstd.resize(cap, "full-param LN rstd scratch");
    }
  }
};

FullBlas &full_blas(cudaStream_t stream) {
  static thread_local FullBlas b;
  b.bind(stream);
  return b;
}

} // namespace

void full_gather_emb_ln0_bf16(cudaStream_t stream, int rows, int channels,
                              int vocab, const int *tokens_dev,
                              const bf16 *emb_w, const bf16 *ln0_w,
                              const bf16 *ln0_b, bf16 *out_ln0,
                              bf16 *out_raw_opt) {
  if (rows <= 0 || channels <= 0 || vocab <= 0 || !tokens_dev || !emb_w ||
      !ln0_w || !ln0_b || !out_ln0)
    throw std::invalid_argument("invalid full_gather_emb_ln0_bf16 arguments");
  if (channels <= 8192) {
    gather_emb_ln0_cached_kernel<<<rows, kThreads, 0, stream>>>(
        channels, vocab, tokens_dev, emb_w, ln0_w, ln0_b, out_ln0, out_raw_opt);
  } else {
    gather_emb_ln0_general_kernel<<<rows, kThreads, 0, stream>>>(
        channels, vocab, tokens_dev, emb_w, ln0_w, ln0_b, out_ln0, out_raw_opt);
  }
  gpu_check(cudaGetLastError(), "full_gather_emb_ln0_bf16");
}

void full_emb_ln0_backward_bf16(cudaStream_t stream, int rows, int channels,
                                int vocab, const int *tokens_dev,
                                const bf16 *emb_w, const bf16 *ln0_w,
                                const bf16 *d_ln0_out, float *d_ln0_w_f32,
                                float *d_ln0_b_f32, float *d_emb_f32,
                                bf16 *scratch_raw_emb, bf16 *scratch_d_raw) {
  if (rows <= 0 || channels <= 0 || vocab <= 0 || !tokens_dev || !emb_w ||
      !ln0_w || !d_ln0_out || !scratch_raw_emb || !scratch_d_raw)
    throw std::invalid_argument("invalid full_emb_ln0_backward_bf16 arguments");
  gather_raw_emb_kernel<<<rows, kThreads, 0, stream>>>(
      channels, vocab, tokens_dev, emb_w, scratch_raw_emb);
  gpu_check(cudaGetLastError(), "gather_raw_emb_kernel");
  if (d_ln0_w_f32 || d_ln0_b_f32) {
    full_layer_norm_param_grad_bf16(stream, rows, channels, scratch_raw_emb,
                                    d_ln0_out, d_ln0_w_f32, d_ln0_b_f32,
                                    1.0e-5f);
  }
  if (d_emb_f32) {
    layer_norm_backward_input_bf16(stream, rows, channels, scratch_raw_emb,
                                   ln0_w, d_ln0_out, scratch_d_raw, 1.0e-5f,
                                   nullptr);
    dim3 grid(grid_blocks(channels), rows);
    scatter_add_emb_grad_kernel<<<grid, kThreads, 0, stream>>>(
        rows, channels, vocab, tokens_dev, scratch_d_raw, d_emb_f32);
    gpu_check(cudaGetLastError(), "scatter_add_emb_grad_kernel");
  }
}

void full_gemm_grad_w_bf16_to_f32(cudaStream_t stream, int M, int N, int K,
                                  const bf16 *A_km, const bf16 *B_kn,
                                  float *C_mn_f32) {
  if (M <= 0 || N <= 0 || K <= 0 || !A_km || !B_kn || !C_mn_f32)
    throw std::invalid_argument("invalid full_gemm_grad_w_bf16_to_f32 args");
  auto &b = full_blas(stream);
  const float alpha = 1.0f;
  const float beta = 1.0f;
  // Row-major C[M,N] += A[K,M]^T * B[K,N]  <=>  Col-major C^T[N,M] += B^T[N,K] * A[K,M]
  const cublasStatus_t st = cublasGemmEx(
      b.h, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha, B_kn, CUDA_R_16BF, N,
      A_km, CUDA_R_16BF, M, &beta, C_mn_f32, CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("full_gemm_grad_w_bf16_to_f32 cublasGemmEx failed: " +
                             std::to_string(static_cast<int>(st)));
}

void full_layer_norm_param_grad_bf16(cudaStream_t stream, int rows,
                                     int channels, const bf16 *x,
                                     const bf16 *dy, float *d_weight_f32,
                                     float *d_bias_f32, float eps) {
  if (!d_weight_f32 && !d_bias_f32)
    return;
  if (rows <= 0 || channels <= 0 || !x || !dy)
    throw std::invalid_argument("invalid full_layer_norm_param_grad_bf16 args");
  auto &b = full_blas(stream);
  b.ensure_ln_scratch(rows);
  ln_stats_kernel<<<rows, kThreads, 0, stream>>>(channels, x, eps, b.ln_mean.p,
                                                 b.ln_rstd.p);
  const dim3 ln_grid(grid_blocks(channels), row_tile_count(rows));
  ln_param_grad_col_kernel<<<ln_grid, kThreads, 0, stream>>>(
      rows, channels, x, dy, b.ln_mean.p, b.ln_rstd.p, d_weight_f32,
      d_bias_f32);
  gpu_check(cudaGetLastError(), "full_layer_norm_param_grad_bf16");
}

void full_row_sum_bf16_to_f32(cudaStream_t stream, int rows, int channels,
                              const bf16 *src, float *dst_f32) {
  if (!dst_f32)
    return;
  if (rows <= 0 || channels <= 0 || !src)
    throw std::invalid_argument("invalid full_row_sum_bf16_to_f32 args");
  const dim3 sum_grid(grid_blocks(channels), row_tile_count(rows));
  row_sum_col_kernel<<<sum_grid, kThreads, 0, stream>>>(
      rows, channels, src, dst_f32);
  gpu_check(cudaGetLastError(), "full_row_sum_bf16_to_f32");
}

void full_time_mix_param_grad_bf16(cudaStream_t stream, int batch, int time,
                                   int channels, const int *offsets,
                                   const std::uint8_t *doc_start,
                                   const bf16 *x, const bf16 *shift,
                                   int branches,
                                   const bf16 *const *branch_grads,
                                   float *const *d_mix_f32) {
  if (batch <= 0 || time <= 0 || channels <= 0 || branches <= 0 ||
      branches > 6 || !x || !branch_grads || !d_mix_f32)
    throw std::invalid_argument("invalid full_time_mix_param_grad_bf16 args");
  SixConstBf16 g{};
  SixFloatOut d{};
  bool any = false;
  for (int i = 0; i < branches; ++i) {
    g.p[i] = branch_grads[i];
    d.p[i] = d_mix_f32[i];
    any |= (g.p[i] != nullptr && d.p[i] != nullptr);
  }
  if (!any)
    return;
  const int total_rows = offsets ? time : (batch * time);
  const dim3 tm_grid(grid_blocks(channels), row_tile_count(total_rows));
  time_mix_param_grad_col_kernel<<<tm_grid, kThreads, 0, stream>>>(
      batch, time, channels, total_rows, offsets, doc_start, x, shift, branches,
      g, d);
  gpu_check(cudaGetLastError(), "full_time_mix_param_grad_bf16");
}

const bf16 *full_resolve_target_input_bf16(cudaStream_t stream,
                                           const FrozenBlockWeights &w,
                                           const BlockTapeView &tape,
                                           int target) {
  const bf16 *cached = target == 0   ? tape.xr
                       : target == 1 ? tape.xk
                       : target == 2 ? tape.xv
                       : target == 3 ? tape.att_post
                       : target == 4 ? tape.ffn_mixed
                       : target == 5 ? tape.ffn_act
                                     : nullptr;
  if (cached)
    return cached;
  if (!tape.nora_input)
    throw std::invalid_argument("missing full-param replay scratch (nora_input)");
  const int rows = tape_rows(tape);
  const int C = w.channels;
  bf16 *x = tape.nora_input;
  if (target == 5) {
    rwkv7_relu_square_launch(stream, tape.ffn_hid, x,
                             static_cast<std::size_t>(rows) * w.ffn);
  } else if (target == 3) {
    rwkv7_tmix_lnx_rkvres_xg_launch(
        stream, 1, rows, C, w.heads, tape.wkv_y, tape.r, tape.wkv_k, tape.v,
        w.r_k, w.att_group_norm_weight, w.att_group_norm_bias, tape.att_gate,
        x);
  } else {
    const bf16 *mix = target == 0   ? w.mix_r
                      : target == 1 ? w.mix_k
                      : target == 2 ? w.mix_v
                                    : w.ffn_mix;
    const bf16 *shift = target == 4 ? tape.nora_ffn_shift : tape.nora_att_shift;
    const bf16 *src = target == 4 ? tape.ln2 : tape.ln1;
    if ((C & 7) == 0 && src != x && shift != x && is_aligned16(src) &&
        (!shift || is_aligned16(shift)) && is_aligned16(mix) &&
        is_aligned16(x)) {
      replay_mix_row_vec8_full<<<rows, kThreads, 0, stream>>>(
          tape.batch, tape.time, C, C >> 3, tape.offsets, tape.doc_start, src,
          shift, mix, x);
    } else {
      replay_mix_row_scalar_full<<<rows, kThreads, 0, stream>>>(
          tape.batch, tape.time, C, tape.offsets, tape.doc_start, src, shift,
          mix, x);
    }
    gpu_check(cudaGetLastError(), "full_resolve_target_input_bf16");
  }
  return x;
}

void full_add_f32_to_bf16_and_zero(cudaStream_t stream, float *src_f32,
                                   bf16 *dst_bf16, std::size_t elements) {
  if (!elements)
    return;
  add_f32_to_bf16_and_zero_kernel<<<grid_blocks(elements), kThreads, 0, stream>>>(
      src_f32, dst_bf16, elements);
  gpu_check(cudaGetLastError(), "full_add_f32_to_bf16_and_zero");
}

} // namespace rwkv_bf16_training
