#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstddef>

void rwkv7_relu_square_launch(hipStream_t stream, const half* x, half* out, long long elems);

void rwkv7_act_tanh_launch(hipStream_t stream, const half* x, half* out, long long elems);

void rwkv7_act_sigmoid_launch(hipStream_t stream, const half* x, half* out, long long elems);

void rwkv7_add_vec_launch(
    hipStream_t stream, int C, const half* x, const half* vec, half* out, long long elems);

void rwkv7_v4_f16_to_f32_launch(
    hipStream_t stream, const half* src_f16, float* dst_f32, long long elems);

void rwkv7_v4_f16_to_f32_indexed_launch(
    hipStream_t stream, int num_outputs, int V,
    const half* src_f16, float* dst_f32_pool, const int32_t* output_slots);
