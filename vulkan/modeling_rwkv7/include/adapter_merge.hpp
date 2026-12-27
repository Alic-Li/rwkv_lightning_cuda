#pragma once

#include "rwkv/runtime/rwkv_miss.hpp"

namespace rwkv7_miss {

constexpr int kMergeJobMax = 6;
constexpr int kLatentChunk = 512;

struct MergeJob {
  const half* x = nullptr;
  half* y = nullptr;
  const Linear* table = nullptr;
  int in = 0;
  int out = 0;
  const Linear* direct = nullptr;
  bool relu_out = false;
};

std::size_t forward_rows_merged_scratch(
    int rows, const MergeJob* jobs, int njobs, int max_rank);

void forward_rows_merged(
    cudaStream_t stream, int rows, const MergeJob* jobs, int njobs,
    int max_rank, const int* row_slot, float* latent,
    bool relu2_input = false, int compact_chunks = 0,
    void* before_base = nullptr, bool coop_f16 = false);

std::size_t adapter_latent_scratch_bound(int rows, int max_rank, int in_max);

}  // namespace rwkv7_miss
