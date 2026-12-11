#pragma once

#include "weights.hpp"

namespace rwkv7_server::modeling {

void configure_w8a16_tuning(
    CudaWeights& weights,
    const std::string& model_path,
    const std::string& requested_cache,
    const std::string& default_cache_directory,
    bool retune);

}  // namespace rwkv7_server::modeling
