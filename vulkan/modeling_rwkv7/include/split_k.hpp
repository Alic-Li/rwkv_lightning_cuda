#pragma once

#include <cstdint>

// The caller requests a reduction width. A nonzero address returned by
// the projection replaces its FP16 output until the next add + norm.
// The planes are contiguous FP32 arrays in the shared linear workspace.
struct SplitKResidual {
  std::uint64_t address = 0;
  // Zero accepts any supported decode reduction. The projection fills
  // in the actual plane count when returning a nonzero address.
  std::uint32_t planes = 4;
};
