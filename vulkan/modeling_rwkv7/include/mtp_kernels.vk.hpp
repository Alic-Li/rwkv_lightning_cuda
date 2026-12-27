#pragma once

#include "mtp_config.hpp"
#include "rwkv/runtime/rwkv_gpu_runtime.hpp"
#include <cstdint>

namespace rwkv7_server::modeling::mtp {

void draft_down_launch(cudaStream_t stream, const half* x, const half* weight, half* out);

void gather_head_f16_launch(
    cudaStream_t stream, const std::int32_t* ids, const std::int8_t* bytes,
    const half* scale, half* out);

void gather_head_i8_nk_launch(
    cudaStream_t stream, const std::int32_t* ids, const std::int8_t* bytes,
    const half* src_scale, std::int8_t* dst_nk, half* dst_scale);

void quantize_f16_to_i8_nk_launch(
    cudaStream_t stream, int N, int K, const half* src,
    std::int8_t* dst, half* scale);

void transpose_f16_launch(
    cudaStream_t stream, int rows, int cols, const half* src, half* dst);

void pick_launch(
    cudaStream_t stream, int batch, const half* logits, const std::int32_t* ids,
    std::int32_t* token);

void pick_confident_launch(
    cudaStream_t stream, const half* logits, const std::int32_t* ids,
    std::int32_t* token, float* confidence);

void interleave_launch(
    cudaStream_t stream, const half* src, half* dst, int rows, int planes);

void select_last_launch(
    cudaStream_t stream, int batch, int width, const int* accepted,
    const half* ln, const half* mixed, const half* res,
    half* shift, half* last_mix, half* last_res);

}  // namespace rwkv7_server::modeling::mtp
