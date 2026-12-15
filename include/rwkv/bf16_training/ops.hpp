#pragma once
#include "rwkv/bf16_training/runtime.hpp"
#include <cstdint>
namespace rwkv_bf16_training {
// Thread-local GEMM policy. enabled makes every output row independent of the
// GEMM row count (pinned per-shape algorithm on CUDA, 32-row tiles on HIP)
// with FP32 reductions; tensor_cores selects BF16 Tensor Cores, otherwise
// pedantic FP32 accumulation (strict, bitwise comparison mode). Disabled, the
// default policy, lets cuBLAS choose a kernel per call. pin_rows is the row
// count each shape's kernel is chosen for: the default is 64, the online RL
// server uses 512 and offline tuning uses 2048. Compare GEMMs only under
// the same pin_rows.
void set_consistent_forward(bool enabled, bool tensor_cores = false,
                            int pin_rows = 64);
// The calling thread's policy as set above (default: not consistent).
bool consistent_forward_enabled();
// Token-shift mixes. With device offsets[B + 1], B is the lane count, T the
// packed row count, and shift_state holds one row per lane.
void rwkv7_tmix_mix6_launch(cudaStream_t stream, int B, int T, int C,
                            const bf16 *x, bf16 *shift_state, const bf16 *x_r,
                            const bf16 *x_w, const bf16 *x_k, const bf16 *x_v,
                            const bf16 *x_a, const bf16 *x_g, bf16 *out_r,
                            bf16 *out_w, bf16 *out_k, bf16 *out_v, bf16 *out_a,
                            bf16 *out_g, const int *offsets = nullptr,
                            const std::uint8_t *doc_start = nullptr);
void rwkv7_tmix_kk_a_gate_launch(cudaStream_t stream, int B, int T, int C,
                                 int H, const bf16 *k, const bf16 *k_k,
                                 const bf16 *a0, const bf16 *a12,
                                 const bf16 *k_a, bf16 *new_k, bf16 *neg_kk,
                                 bf16 *kka, bf16 *alpha_out = nullptr);
void rwkv7_tmix_lnx_rkvres_xg_launch(cudaStream_t stream, int B, int T, int C,
                                     int H, const bf16 *x, const bf16 *r,
                                     const bf16 *k, const bf16 *v,
                                     const bf16 *r_k, const bf16 *weight,
                                     const bf16 *bias, const bf16 *g,
                                     bf16 *out, bf16 *gn_out = nullptr);
void rwkv7_cmix_mix_launch(cudaStream_t stream, int B, int T, int C,
                           const bf16 *x, bf16 *shift_state, const bf16 *x_k,
                           bf16 *out, const int *offsets = nullptr,
                           const std::uint8_t *doc_start = nullptr);
void rwkv7_relu_square_launch(cudaStream_t stream, const bf16 *x, bf16 *out,
                              long long elems);
// Sparse BF16 FFN down-projection: out = relu(preact)^2 * value_fc
// where preact is [rows, F] BF16, value_fc is [F, C] row-major BF16, out is
// [rows, C] BF16, and fp32_scratch has at least rows * C FP32 elements.
void rwkv7_cmix_sparse_down_relu_bf16_launch(cudaStream_t stream, int rows,
                                             int C, int F, const bf16 *preact,
                                             const bf16 *value_fc, bf16 *out,
                                             float *fp32_scratch);
// Max decode batch size for BF16 sparse FFN in BatchDecoder (0 disables;
// controlled by RWKV_RL_CMIX_SPARSE_MAX_B, default 12).
int rl_cmix_sparse_max_rows();
void rwkv7_act_tanh_launch(cudaStream_t stream, const bf16 *x, bf16 *out,
                           long long elems);
void rwkv7_act_sigmoid_launch(cudaStream_t stream, const bf16 *x, bf16 *out,
                              long long elems);
void rwkv7_add_vec_launch(cudaStream_t stream, int C, const bf16 *x,
                          const bf16 *vec, bf16 *out, long long elems);
void rwkv7_v3a_add_bf16_launch(cudaStream_t stream, const bf16 *x,
                               const bf16 *y, bf16 *out, long long elems);
void rwkv7_v3a_layer_norm_bf16_launch(cudaStream_t stream, int rows, int C,
                                      const bf16 *x, const bf16 *weight,
                                      const bf16 *bias, bf16 *y, float eps);
void rwkv7_add_layer_norm_bf16_launch(cudaStream_t stream, int rows, int C,
                                      const bf16 *a, const bf16 *b,
                                      bf16 *sum_out, const bf16 *weight,
                                      const bf16 *bias, bf16 *y, float eps);
#ifndef RWKV_USE_HIP
// CUDA packed backward: dx += dy @ W, BF16 inputs and FP32 accumulation.
// Pin the reduction algorithm independently of the packed row count.
void linear_backward_input_accumulate_pinned(cudaStream_t stream, int rows,
                                             int in, int out, const bf16 *dy,
                                             const bf16 *weight, float *dx);
#endif
void rwkv7_v3a_linear_bf16_launch(cudaStream_t stream, int M, int K, int N,
                                  const bf16 *x, const bf16 *weight, bf16 *y);
void rwkv7_v3a_linear_bf16_accumulate_launch(cudaStream_t stream, int M, int K,
                                             int N, const bf16 *x,
                                             const bf16 *weight, bf16 *y);
void rwkv7_v3a_linear_bf16_orig_launch(cudaStream_t stream, int M, int K, int N,
                                       const bf16 *x, const bf16 *weight_orig,
                                       bf16 *y);
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(cudaStream_t stream, int M,
                                                  int K, int N, const bf16 *x,
                                                  const bf16 *weight_orig,
                                                  bf16 *y);
void rwkv7_gather_rows_bf16_launch(cudaStream_t stream, int active_rows, int C,
                                   const bf16 *src, const int *row_indices,
                                   bf16 *dst);
void rwkv7_scatter_rows_bf16_launch(cudaStream_t stream, int total_rows,
                                    int active_rows, int C, const bf16 *src,
                                    const int *row_indices, bf16 *dst);
void cast_f32_to_bf16(cudaStream_t stream, const float *src, bf16 *dst,
                      std::size_t elements);
void cast_bf16_to_f32(cudaStream_t stream, const bf16 *src, float *dst,
                      std::size_t elements);
} // namespace rwkv_bf16_training
