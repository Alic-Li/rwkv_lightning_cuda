#pragma once

#include "adapter_projection.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

void rwkv7_cmix_sparse_one_launch(
    cudaStream_t stream, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

void rwkv7_cmix_sparse_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out);

void rwkv7_cmix_sparse_multi_launch(
    cudaStream_t stream, int rows, int C, int F,
    const half* preact, const half* weight, half* out, half* partials);

void rwkv7_cmix_sparse_down_relu_one_launch(
    cudaStream_t stream, int C, int F, const half* preact, const half* value_fc,
    half* out, bool coop_f16,
    const rwkv7_server::modeling::ProjectionAdapter* producer = nullptr,
    half* partials = nullptr);

void rwkv7_cmix_sparse_down_relu_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);

void rwkv7_cmix_sparse_down_relu_rows_t512_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out);

// Single-pass Tier 3 kernel. Returns false without dispatching if unsupported.
bool rwkv7_cmix_sparse_w8_rows(
    cudaStream_t stream, int rows, int C, int F, const half* x,
    const std::int8_t* weight_kn, const half* scales, half* out, bool activated);

void rwkv7_cmix_sparse_w8_launch(
    cudaStream_t stream, int rows, int C, int F, const half* preact,
    const std::int8_t* weight_kn, const half* scales, half* out,
    rwkv7_fast_v4::DeviceBuffer<unsigned char>& workspace);
