#pragma once

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

void rwkv7_relu_square_launch(cudaStream_t stream, const half* x, half* out, long long elems);

void rwkv7_act_tanh_launch(cudaStream_t stream, const half* x, half* out, long long elems);

void rwkv7_act_sigmoid_launch(cudaStream_t stream, const half* x, half* out, long long elems);

void rwkv7_add_vec_launch(
    cudaStream_t stream, int C, const half* x, const half* vec, half* out, long long elems);

void rwkv7_v4_f16_to_f32_launch(
    cudaStream_t stream, const half* src_f16, float* dst_f32, long long elems);

void rwkv7_v4_f16_to_f32_indexed_launch(
    cudaStream_t stream, int num_outputs, int V,
    const half* src_f16, float* dst_f32_pool, const std::int32_t* output_slots);
