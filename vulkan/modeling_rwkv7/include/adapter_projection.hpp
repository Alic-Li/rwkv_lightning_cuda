#pragma once

#include "rwkv/runtime/rwkv_miss.hpp"

namespace rwkv7_server::modeling {

struct ProjectionAdapter {
  const rwkv7_miss::Linear* table = nullptr;
  const int* row_slot = nullptr;
  int max_rank = 0;
  float* latent = nullptr;
};

}  // namespace rwkv7_server::modeling
