#pragma once

#include "rwkv/bf16_training/span_rkl.hpp"
#include <cstddef>

namespace rwkv_bf16_training::executor_detail {

void profile_window(int stride, int steps, std::size_t rows);
void profile_rkl_tile(const RklTileSummary &tile);

} // namespace rwkv_bf16_training::executor_detail
