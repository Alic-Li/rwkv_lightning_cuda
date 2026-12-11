#pragma once
// HIP-only: merge the adapter (MiSS/NoRA) corrections of one model layer into
// fewer launches. See hip/modeling_rwkv7/adapters/miss/miss_kernels.hip.
#include "rwkv/runtime/rwkv_miss.hpp"

namespace rwkv7_miss {
// One fused launch pair serves at most six targets (one layer's worth).
constexpr int kMergeJobMax = 6;
// Must match latent_chunk in miss_kernels.hip (static_assert there).
constexpr int kLatentChunk = 512;

// A single (layer, target) correction: y += scale * table[slot] applied to the
// already-materialised GEMV output y. Shapes differ per target, so every job
// carries its own dimensions; table already points at this target's slot array
// (packed) or at its single entry (uniform adapter, row_slot == nullptr).
struct MergeJob {
  const half *x = nullptr;       // GEMV input the latent is reduced from
  half *y = nullptr;             // GEMV output the adapter adds into
  const Linear *table = nullptr; // slot table base for this target
  int in = 0;
  int out = 0;
  const Linear *direct = nullptr;
  bool relu_out = false;
};

// Fused counterpart of a sequence of forward_rows() calls with the same
// row_slot/max_rank: stage 1 (latent) is one launch for every job, stage 2
// (expand) is one launch for every job. relu2_input applies to all jobs.
std::size_t forward_rows_merged_scratch(int rows, const MergeJob *jobs,
                                        int njobs, int max_rank);
void forward_rows_merged(cudaStream_t stream, int rows, const MergeJob *jobs,
                         int njobs, int max_rank, const int *row_slot,
                         float *latent, bool relu2_input = false, int compact_chunks = 0,
                         hipGraphNode_t before_base = nullptr, bool gfx90a = false);

// Upper bound (in floats) of the latent scratch any single flush can need for
// this shape. Decode graphs bake the scratch pointer, so the workspace sizes it
// with this bound before the first capture; the bound covers both the per-target
// and the merged launcher (at most kMergeJobMax jobs of at most in_max inputs).
std::size_t adapter_latent_scratch_bound(int rows, int max_rank, int in_max);
} // namespace rwkv7_miss
