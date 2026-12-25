#pragma once

#include "mtp_config.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include <cstdint>

namespace rwkv7_server::modeling::mtp {

// Wave64 dense FFN down-projection for single-row FP16 draft fallback.
void draft_down_launch(hipStream_t stream, const half* x, const half* weight, half* out);

// Gather shortlisted rows from a raw NK W8A16 main head into FP16 or raw NK int8.
void gather_head_f16_launch(hipStream_t stream, const int32_t* ids, const int8_t* bytes,
                            const half* scale, half* out);
void gather_head_i8_nk_launch(hipStream_t stream, const int32_t* ids, const int8_t* bytes,
                              const half* src_scale, int8_t* dst_nk, half* dst_scale);

// Wave64 per-output-row symmetric absmax quantization [N, K] -> int8 NK [N, K] + half scale [N].
void quantize_f16_to_i8_nk_launch(hipStream_t stream, int N, int K, const half* src,
                                  int8_t* dst, half* scale);

// Tiled 2D transpose used to build KN layout for gfx90a sparse FFN.
void transpose_f16_launch(hipStream_t stream, int rows, int cols, const half* src, half* dst);

// Drafter block helper kernels.
void pick_launch(hipStream_t stream, int batch, const half* logits, const int32_t* ids,
                 int32_t* token);
void pick_confident_launch(hipStream_t stream, const half* logits, const int32_t* ids,
                           int32_t* token, float* confidence);
void interleave_launch(hipStream_t stream, const half* src, half* dst, int rows, int planes);
void select_last_launch(hipStream_t stream, int batch, int width, const int* accepted,
                        const half* ln, const half* mixed, const half* res,
                        half* shift, half* last_mix, half* last_res);

}  // namespace rwkv7_server::modeling::mtp
