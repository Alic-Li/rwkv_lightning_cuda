#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/nora_gemm.hpp"
#include "training_gemm.hpp"
#include <cmath>
#include <stdexcept>
#include <type_traits>
namespace rwkv_bf16_nora {
namespace {
void validate(int rows, const rwkv_bf16_miss::Linear &w) {
  if (!w.a || !w.d || rows < 1 || rows > 65535 || w.in < 1 || w.out < 1 ||
      w.rank < 1 || w.rank > 1024 || !std::isfinite(w.scale))
    throw std::invalid_argument("invalid NoRA shape/weights");
}
void checked() {
  rwkv_bf16_training::gpu_check(hipGetLastError(), "NoRA kernel");
}
__global__ void replay_mix(int lanes, int time, int C, int rows,
                           const int *offsets, const std::uint8_t *doc_start,
                           const bf16 *x, const bf16 *shift, const bf16 *mix,
                           bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * C)
    return;
  int c = i % C;
  long long row = static_cast<long long>(i / C);
  auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
  float v = to_float(x[i]),
        p = (doc_start && doc_start[row])
                ? 0.0f
                : to_float(!at.first ? x[i - C] : shift[at.lane * C + c]);
  y[i] = to_bf16(v + (p - v) * to_float(mix[c]));
}
} // namespace
void forward(hipStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
             const bf16 *x, bf16 *y, float *s) {
  validate(rows, w);
  if (!x || (!y && !s))
    throw std::invalid_argument("null NoRA forward input");
  using namespace rwkv_nora_detail;
  if (s) {
    detail::projection<true>(stream, rows, w.rank, w.in, x, w.a, s);
    if (y)
      detail::expansion<true>(stream, rows, w.out, w.rank, s, w.d, y, w.scale);
  } else if (rows >= 512 && w.rank == 16 && w.out >= 2048) {
    // Long prefills have enough independent rows to reuse the same FP32
    // projection across eight output tiles without changing either reduction.
    constexpr int threads = 256, tiles = 8;
    fused<bf16, tiles><<<dim3((w.out + threads * tiles - 1) / (threads * tiles),
                              rows), threads, w.rank * sizeof(float), stream>>>(
        w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  } else {
    fused<<<dim3((w.out + 255) / 256, rows), 256, w.rank * sizeof(float),
            stream>>>(w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  }
  checked();
}
void backward(hipStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
              const bf16 *x, const float *s, const bf16 *g, bf16 *dx,
              float *ds) {
  validate(rows, w);
  if (!g || !ds || (w.gradient && !s) || (w.gradient_a && !x))
    throw std::invalid_argument("null NoRA backward input/tape");
  using namespace rwkv_nora_detail;
  if (w.gradient)
    detail::grad_weight(stream, w.out, w.rank, rows, g, s, w.gradient, w.scale);
  detail::projection<false>(stream, rows, w.rank, w.out, g, w.d, ds, w.scale);
  if (w.gradient_a)
    detail::grad_weight(stream, w.rank, w.in, rows, ds, x, w.gradient_a);
  if (dx)
    detail::expansion<false>(stream, rows, w.in, w.rank, ds, w.a, dx);
  checked();
}
void refresh_weight_twice(hipStream_t stream, int rows, int cols, bool side,
                          const bf16 *src, bf16 *dst) {
  if (!src || !dst || rows < 1 || cols < 1)
    throw std::invalid_argument("invalid NoRA repeated weight buffer");
  (void)stream;
  (void)side;
}
void backward_target(hipStream_t stream,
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
      replay_mix<<<(size_t(rows) * C + 255) / 256, 256, 0, stream>>>(
          t.batch, t.time, C, rows, t.offsets, t.doc_start,
          target == 4 ? t.ln2 : t.ln1, shift, mix, x);
    }
    x_in = x;
  }
  backward(stream, rows, a, x_in, t.miss_reduced[target], g, dx, t.nora_ds);
}
} // namespace rwkv_bf16_nora
