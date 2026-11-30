#pragma once
#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/hip/nora_gemm.hpp"

namespace rwkv_bf16_nora {
namespace detail {

template <class L, class R>
void grad_weight(hipStream_t stream, int m, int n, int rows, const L *left,
                 const R *right, float *out, float scale = 1) {
  rwkv_nora_detail::gemm<true, false, true>(stream, m, n, rows, left, right,
                                            out, scale);
}

template <bool TR>
void projection(hipStream_t stream, int rows, int rank, int width,
                const bf16 *x, const bf16 *weight, float *out,
                float scale = 1) {
  rwkv_nora_detail::gemm<false, TR, false>(stream, rows, rank, width, x, weight,
                                           out, scale);
}
template <bool TR>
void expansion(hipStream_t stream, int rows, int cols, int rank,
               const float *x, const bf16 *weight, bf16 *out, float scale = 1) {
  rwkv_nora_detail::gemm<false, TR, true>(stream, rows, cols, rank, x, weight,
                                          out, scale);
}
} // namespace detail
} // namespace rwkv_bf16_nora
