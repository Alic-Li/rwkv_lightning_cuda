#pragma once

#include <cstdint>

// The caller requests a reduction width. A nonzero address returned by
// the projection replaces its FP16 output until the next add + norm.
// The planes are contiguous FP32 arrays in the shared linear workspace.
struct SplitKResidual {
  std::uint64_t address = 0;
  std::uint32_t planes = 4;
};
