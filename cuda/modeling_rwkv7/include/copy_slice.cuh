#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

void rwkv7_v4_copy_state_slice_launch(
    cudaStream_t stream,
    int layers,
    int src_batch,
    int src_offset,
    int dst_batch,
    int dst_offset,
    int count,
    std::size_t shift_lane_elems,
    std::size_t wkv_lane_elems,
    const half* src_shift,
    half* dst_shift,
    const half* src_wkv16,
    half* dst_wkv16,
    const float* src_wkv32,
    float* dst_wkv32,
    const int* src_elapsed,
    int* dst_elapsed);
