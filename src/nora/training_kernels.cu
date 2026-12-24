#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/runtime/nora_gemm.cuh"
#include "training_gemm.cuh"
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <cublas_v2.h>
namespace rwkv_bf16_nora {
namespace {
thread_local bool fast_bf16_mode = false;
thread_local std::uint64_t g_scratch_generation = 0;
void validate(int rows, const rwkv_bf16_miss::Linear &w) {
  if (!w.a || !w.d || rows < 1 || rows > 65535 || w.in < 1 || w.out < 1 ||
      w.rank < 1 || w.rank > 1024 || !std::isfinite(w.scale))
    throw std::invalid_argument("invalid NoRA shape/weights");
}
void checked() {
  rwkv_bf16_training::gpu_check(cudaGetLastError(), "NoRA kernel");
}
// Tensor-core path, used when the thread's GEMM policy is not consistent
// (--gemm-mode auto): cuBLAS BF16 products with FP32 accumulation instead of
// the FP32 SIMT kernels. An FP32 latent (or its adjoint) enters a product as
// the exact BF16 pair hi + lo, about 16 mantissa bits, so results stay within
// ~1e-5 of the FP32 kernels. Where the latent is the reduced (rank) operand,
// [hi|lo] is one 2*rank-wide operand against a weight repeated twice, giving
// one product and one BF16 rounding of y or dx. Consistent policies keep the
// FP32 kernels, whose rows do not depend on the packed row count.
__global__ void split_latent(size_t n, int rank, const float *x, bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t row = i / rank, j = i % rank;
  const bf16 hi = to_bf16(x[i]);
  y[row * 2 * rank + j] = hi;
  y[row * 2 * rank + rank + j] = to_bf16(x[i] - to_float(hi));
}
__global__ void repeat_weight_kernel(size_t total, int r, int c, bool side,
                                     const bf16 *__restrict__ w,
                                     bf16 *__restrict__ y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  if (side) {
    const size_t row = i / (2 * size_t(c));
    const size_t col = i % size_t(c);
    y[i] = w[row * size_t(c) + col];
  } else {
    y[i] = w[i % (size_t(r) * c)];
  }
}
__global__ void accum_grad_b_pair(int out, int rank, const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(out) * rank;
  if (i >= total)
    return;
  const size_t row = i / rank, j = i % rank;
  dst[i] += gp[row * 2 * rank + j] + gp[row * 2 * rank + rank + j];
}
__global__ void accum_grad_a_pair(int rank, int in, const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(rank) * in;
  if (i >= total)
    return;
  dst[i] += gp[i] + gp[total + i];
}
struct Blas {
  cublasHandle_t h = nullptr;
  rwkv_bf16_training::DeviceBuffer<uint8_t> ws;
  rwkv_bf16_training::DeviceBuffer<float> latent, grad_pair;
  rwkv_bf16_training::DeviceBuffer<bf16> pair, twice;
  Blas() {
    ws.resize(32 * 1024 * 1024, "NoRA cuBLAS workspace");
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA cublasCreate");
    // Keep split-K partial sums in FP32 before rounding the latent adjoint.
    // A reduced-precision reduction here also perturbs dA = ds^T x.
    if (cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
        CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(h);
      throw std::runtime_error("NoRA cublasSetMathMode");
    }
    // blas() binds the workspace after setting the stream on first use.
  }
  ~Blas() { cublasDestroy(h); }
  cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~uintptr_t(0));
  template <class T>
  T *grow(rwkv_bf16_training::DeviceBuffer<T> &b, size_t n) {
    if (b.n < n) {
      b.resize(n, "NoRA tensor-core scratch");
      ++g_scratch_generation;
    }
    return b.p;
  }
};
Blas &blas(cudaStream_t stream) {
  static thread_local Blas b;
  if (b.last_stream != stream) {
    if (cublasSetStream(b.h, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(b.h, b.ws.p, b.ws.n) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA cublasSetStream/Workspace");
    b.last_stream = stream;
  }
  return b;
}
bool tensor_cores(const rwkv_bf16_miss::Linear &w) {
  return !rwkv_bf16_training::consistent_forward_enabled() && w.in >= 64 &&
         (w.in & 63) == 0 && w.out >= 64 && (w.out & 63) == 0 &&
         (w.rank & 7) == 0;
}
// Row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (leading dimensions
// lda, ldb in elements), on column-major cuBLAS as C^T = op(B)^T op(A)^T.
template <class C>
void product(cublasHandle_t h, bool ta, bool tb, int M, int N, int K,
             float alpha, const bf16 *a, int lda, const bf16 *b, int ldb,
             float beta, C *c) {
  const auto type = std::is_same_v<C, float> ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasGemmEx(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                   ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, b,
                   CUDA_R_16BF, ldb, a, CUDA_R_16BF, lda, &beta, c, type, N,
                   CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("NoRA cublasGemmEx");
}
// [hi|lo] rows x 2*rank.
const bf16 *pair(cudaStream_t stream, Blas &b, const float *x, int rows,
                 int rank) {
  const size_t n = size_t(rows) * rank;
  bf16 *y = b.grow(b.pair, 2 * n);
  split_latent<<<(n + 255) / 256, 256, 0, stream>>>(n, rank, x, y);
  return y;
}
// Row-major w[r, c] copied as [w|w] (r x 2c) when side, else [w;w] (2r x c).
const bf16 *twice(cudaStream_t stream, Blas &b, const bf16 *w, int r, int c,
                  bool side) {
  const size_t total = 2 * size_t(r) * c;
  bf16 *y = b.grow(b.twice, total);
  repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(total, r, c,
                                                                side, w, y);
  return y;
}
// s = x A^T (FP32; the tape when s is given); y += scale s B^T.
void forward_tensor(cudaStream_t stream, int rows,
                    const rwkv_bf16_miss::Linear &w, const bf16 *x, bf16 *y,
                    float *s) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    if (!s) {
      if (!y)
        return;
      bf16 *s_bf16 = b.grow(b.pair, n);
      product(b.h, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f,
              s_bf16);
      product(b.h, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d, r, 1.f,
              y);
      return;
    }
    product(b.h, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f, s);
    if (!y)
      return;
    bf16 *s_bf16 = b.grow(b.pair, n);
    rwkv_bf16_training::cast_f32_to_bf16(stream, s, s_bf16, n);
    product(b.h, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d, r, 1.f,
            y);
    return;
  }
  if (!s)
    s = b.grow(b.latent, size_t(rows) * r);
  product(b.h, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f, s);
  if (!y)
    return;
  const bf16 *d_rep =
      w.d_twice ? w.d_twice : twice(stream, b, w.d, w.out, r, true);
  product(b.h, false, true, rows, w.out, 2 * r, w.scale,
          pair(stream, b, s, rows, r), 2 * r, d_rep, 2 * r, 1.f, y);
}
// dB += scale g^T s; ds = scale g B; dA += ds^T x; dx += ds A.
void backward_tensor(cudaStream_t stream, int rows,
                     const rwkv_bf16_miss::Linear &w, const bf16 *x,
                     const float *s, const bf16 *g, bf16 *dx, float *ds) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    bf16 *buf = b.grow(b.pair, n);
    if (w.gradient) {
      rwkv_bf16_training::cast_f32_to_bf16(stream, s, buf, n);
      product(b.h, true, false, w.out, r, rows, w.scale, g, w.out, buf, r, 1.f,
              w.gradient);
    }
    product(b.h, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r, 0.f,
            buf);
    if (w.gradient_a) {
      product(b.h, true, false, r, w.in, rows, 1.f, buf, r, x, w.in, 1.f,
              w.gradient_a);
    }
    if (dx) {
      product(b.h, false, false, rows, w.in, r, 1.f, buf, r, w.a, w.in, 1.f,
              dx);
    }
    return;
  }
  if (w.gradient) {
    const bf16 *sp = pair(stream, b, s, rows, r);
    float *gp = b.grow(b.grad_pair, size_t(w.out) * 2 * r);
    product(b.h, true, false, w.out, 2 * r, rows, w.scale, g, w.out, sp, 2 * r,
            0.f, gp);
    const size_t total_b = size_t(w.out) * r;
    accum_grad_b_pair<<<(total_b + 255) / 256, 256, 0, stream>>>(
        w.out, r, gp, w.gradient);
  }
  product(b.h, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r, 0.f,
          ds);
  const bf16 *dp = pair(stream, b, ds, rows, r);
  if (w.gradient_a) {
    float *gp = b.grow(b.grad_pair, 2 * size_t(r) * w.in);
    product(b.h, true, false, 2 * r, w.in, rows, 1.f, dp, 2 * r, x, w.in, 0.f,
            gp);
    const size_t total_a = size_t(r) * w.in;
    accum_grad_a_pair<<<(total_a + 255) / 256, 256, 0, stream>>>(
        r, w.in, gp, w.gradient_a);
  }
  if (dx) {
    const bf16 *a_rep =
        w.a_twice ? w.a_twice : twice(stream, b, w.a, r, w.in, false);
    product(b.h, false, false, rows, w.in, 2 * r, 1.f, dp, 2 * r, a_rep, w.in,
            1.f, dx);
  }
}
inline bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}
__global__ void replay_mix_row_scalar(int lanes, int time, int C,
                                      const int *offsets,
                                      const std::uint8_t *doc_start,
                                      const bf16 *x, const bf16 *shift,
                                      const bf16 *mix, bf16 *y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const bf16 *x_row = x + static_cast<size_t>(row) * C;
  const bf16 *p_row = s_prev;
  bf16 *y_row = y + static_cast<size_t>(row) * C;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float v = to_float(x_row[c]);
    const float p = p_row ? to_float(p_row[c]) : 0.0f;
    y_row[c] = to_bf16(v + (p - v) * to_float(mix[c]));
  }
}
__global__ void replay_mix_row_vec8(int lanes, int time, int C, int C8,
                                    const int *__restrict__ offsets,
                                    const std::uint8_t *__restrict__ doc_start,
                                    const bf16 *x, const bf16 *shift,
                                    const bf16 *__restrict__ mix,
                                    bf16 *__restrict__ y) {
  const long long row = blockIdx.x;
  __shared__ const bf16 *s_prev;
  if (threadIdx.x == 0) {
    const auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
    s_prev = (doc_start && doc_start[row])
                 ? nullptr
                 : (!at.first ? (x + static_cast<size_t>(row - 1) * C)
                              : (shift + static_cast<size_t>(at.lane) * C));
  }
  __syncthreads();
  const size_t row_off8 = static_cast<size_t>(row) * C8;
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
} // namespace
void set_fast_bf16(bool enabled) { fast_bf16_mode = enabled; }
bool fast_bf16_enabled() { return fast_bf16_mode; }
std::uint64_t scratch_generation() { return g_scratch_generation; }
void forward(cudaStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
             const bf16 *x, bf16 *y, float *s) {
  validate(rows, w);
  if (!x || (!y && !s))
    throw std::invalid_argument("null NoRA forward input");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    forward_tensor(stream, rows, w, x, y, s);
    checked();
    return;
  }
  if (s) {
    detail::projection<true>(stream, rows, w.rank, w.in, x, w.a, s);
    if (y)
      detail::expansion<true>(stream, rows, w.out, w.rank, s, w.d, y, w.scale);
  } else {
    fused<<<dim3((w.out + 255) / 256, rows), 256, w.rank * sizeof(float),
            stream>>>(w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  }
  checked();
}
void backward(cudaStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
              const bf16 *x, const float *s, const bf16 *g, bf16 *dx,
              float *ds) {
  validate(rows, w);
  if (!g || !ds || (w.gradient && !s) || (w.gradient_a && !x))
    throw std::invalid_argument("null NoRA backward input/tape");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    backward_tensor(stream, rows, w, x, s, g, dx, ds);
    checked();
    return;
  }
  if (w.gradient)
    detail::grad_weight(stream, w.out, w.rank, rows, g, s, w.gradient, w.scale);
  detail::projection<false>(stream, rows, w.rank, w.out, g, w.d, ds, w.scale);
  if (w.gradient_a)
    detail::grad_weight(stream, w.rank, w.in, rows, ds, x, w.gradient_a);
  if (dx)
    detail::expansion<false>(stream, rows, w.in, w.rank, ds, w.a, dx);
  checked();
}
void refresh_weight_twice(cudaStream_t stream, int rows, int cols, bool side,
                          const bf16 *src, bf16 *dst) {
  if (!src || !dst || rows < 1 || cols < 1)
    throw std::invalid_argument("invalid NoRA repeated weight buffer");
  const size_t total = 2 * size_t(rows) * cols;
  repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      total, rows, cols, side, src, dst);
  checked();
}
// Native matrices are [in, out]. Replay X once and accumulate X^T dH and H^T dY.
void gate_backward(cudaStream_t stream, const rwkv_bf16_training::BlockTapeView &t,
                   int C, int r, const bf16 *mix, const bf16 *first,
                   const bf16 *hidden, const bf16 *dh, const bf16 *dy,
                   bf16 *scratch, float *grad) {
  using namespace rwkv_bf16_training;
  const int rows = tape_rows(t);
  if (!t.nora_input || !t.nora_att_shift || !grad)
    throw std::invalid_argument("missing native gate scratch");
  auto *x = t.nora_input;
  if ((C & 7) == 0 && t.ln1 != x && t.nora_att_shift != x &&
      is_aligned16(t.ln1) && is_aligned16(t.nora_att_shift) &&
      is_aligned16(mix) && is_aligned16(x)) {
    replay_mix_row_vec8<<<rows, 256, 0, stream>>>(
        t.batch, t.time, C, C >> 3, t.offsets, t.doc_start, t.ln1,
        t.nora_att_shift, mix, x);
  } else {
    replay_mix_row_scalar<<<rows, 256, 0, stream>>>(
        t.batch, t.time, C, t.offsets, t.doc_start, t.ln1, t.nora_att_shift,
        mix, x);
  }
  checked();
  if (!hidden) {
    rwkv7_v3a_linear_bf16_launch(stream, rows, C, r, x, first, scratch);
    hidden = scratch;
  }
  if (rwkv_bf16_training::consistent_forward_enabled()) {
    detail::grad_weight(stream, C, r, rows, x, dh, grad);
    detail::grad_weight(stream, r, C, rows, hidden, dy, grad + size_t(C) * r);
    checked();
  } else {
    product(blas(stream).h, true, false, C, r, rows, 1.f, x, C, dh, r, 1.f,
            grad);
    product(blas(stream).h, true, false, r, C, rows, 1.f, hidden, r, dy, C, 1.f,
            grad + size_t(C) * r);
  }
}

void backward_target(cudaStream_t stream,
                     const rwkv_bf16_training::FrozenBlockWeights &w,
                     const rwkv_bf16_training::BlockTapeView &t, int target,
                     const bf16 *g, bf16 *dx) {
  const auto &a = w.miss[target];
  if (!a.a) {
    rwkv_bf16_miss::backward(stream, rwkv_bf16_training::tape_rows(t), a,
                             t.miss_reduced[target], g, dx);
    return;
  }
  int rows = rwkv_bf16_training::tape_rows(t), C = w.channels;
  const bf16 *cached_in = target == 0   ? t.xr
                          : target == 1 ? t.xk
                          : target == 2 ? t.xv
                          : target == 3 ? t.att_post
                          : target == 4 ? t.ffn_mixed
                          : target == 5 ? t.ffn_act
                                        : nullptr;
  const bf16 *x_in = cached_in;
  if (!t.nora_ds || (a.gradient_a && !x_in && !t.nora_input))
    throw std::invalid_argument("missing NoRA replay scratch");
  if (a.gradient_a && !x_in) {
    bf16 *x = t.nora_input;
    using namespace rwkv_bf16_training;
    if (target == 5)
      rwkv7_relu_square_launch(stream, t.ffn_hid, x, size_t(rows) * w.ffn);
    else if (target == 3)
      rwkv7_tmix_lnx_rkvres_xg_launch(
          stream, 1, rows, C, w.heads, t.wkv_y, t.r, t.wkv_k, t.v,
          w.r_k, w.att_group_norm_weight, w.att_group_norm_bias, t.att_gate, x);
    else {
      const bf16 *mix = target == 0   ? w.mix_r
                        : target == 1 ? w.mix_k
                        : target == 2 ? w.mix_v
                                      : w.ffn_mix;
      const bf16 *shift = target == 4 ? t.nora_ffn_shift : t.nora_att_shift;
      if (!shift)
        throw std::invalid_argument("missing NoRA incoming shift");
      const bf16 *src = target == 4 ? t.ln2 : t.ln1;
      if ((C & 7) == 0 && src != x && shift != x && is_aligned16(src) &&
          is_aligned16(shift) && is_aligned16(mix) && is_aligned16(x)) {
        replay_mix_row_vec8<<<rows, 256, 0, stream>>>(
            t.batch, t.time, C, C >> 3, t.offsets, t.doc_start, src, shift,
            mix, x);
      } else {
        replay_mix_row_scalar<<<rows, 256, 0, stream>>>(
            t.batch, t.time, C, t.offsets, t.doc_start, src, shift, mix, x);
      }
    }
    x_in = x;
  }
  backward(stream, rows, a, x_in, t.miss_reduced[target], g, dx, t.nora_ds);
}
} // namespace rwkv_bf16_nora
