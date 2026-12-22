#pragma once

#include "rwkv/runtime/rwkv_gpu_runtime.hpp"

namespace rwkv_sampling {

// Albatross stores both histories in the head's FP16 dtype. Zero initialization
// means "never generated". Presence survives even when count reaches zero.
struct TokenHistory {
  half presence;
  half count;
};
static_assert(sizeof(TokenHistory) == sizeof(float));

}  // namespace rwkv_sampling
