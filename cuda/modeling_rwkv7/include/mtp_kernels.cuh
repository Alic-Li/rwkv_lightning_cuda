#pragma once

#include "mtp_config.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include <cstdint>

namespace rwkv7_server::modeling::mtp {

// Gather shortlisted rows from a W8A16 main head into FP16 or raw NK int8.
void gather_head_f16_launch(cudaStream_t stream, const int32_t* ids, const int8_t* bytes,
                            bool packed, const half* scale, half* out);
void gather_head_i8_nk_launch(cudaStream_t stream, const int32_t* ids, const int8_t* bytes,
                              bool packed, const half* src_scale, int8_t* dst_nk, half* dst_scale);

// Per-output-row symmetric absmax quantization [N, K] -> int8 NK [N, K] + half scale [N].
void quantize_f16_to_i8_nk_launch(cudaStream_t stream, int N, int K, const half* src,
                                  int8_t* dst, half* scale);

// Tiled 2D transposes used to build KN layouts for sparse FFN and W8 KN projections.
void transpose_f16_launch(cudaStream_t stream, int rows, int cols, const half* src, half* dst);
void transpose_i8_launch(cudaStream_t stream, int rows, int cols, const int8_t* src, int8_t* dst);

// Drafter block helper kernels.
void pick_launch(cudaStream_t stream, int batch, const half* logits, const int32_t* ids,
                 int32_t* token);
void pick_confident_launch(cudaStream_t stream, const half* logits, const int32_t* ids,
                           int32_t* token, float* confidence);
void interleave_launch(cudaStream_t stream, const half* src, half* dst, int rows, int planes);
void select_last_launch(cudaStream_t stream, int batch, int width, const int* accepted,
                        const half* ln, const half* mixed, const half* res,
                        half* shift, half* last_mix, half* last_res);

}  // namespace rwkv7_server::modeling::mtp
