#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstddef>
#include <cstdint>

void rwkv7_v4_i8_pack_launch(
    cudaStream_t stream, const std::int8_t* src_nk, std::int8_t* dst_packed, int N, int K);
