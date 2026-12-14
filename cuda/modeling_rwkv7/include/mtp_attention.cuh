#pragma once

#include "mtp_config.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling::mtp {
// Spare slots protect the oldest visible key during a multi-row write or
// speculative extension. Rejected slots are masked until overwritten.
constexpr int Ring = Window + MaxDepth;
constexpr int CacheSize = KV * Ring * D;
constexpr int ScratchPerRow = H * (Ring + 2 * D);

// Input and output are [rows, heads, D], caches are [KV, Ring, D].
// Appending at a previous position discards the speculative suffix.
void attention(cudaStream_t stream, int rows, int pos, const half* q, const half* k,
               const half* v, const half* qw, const half* kw, const half* gate,
               half* keys, half* values, half* out, rwkv7_fast_v4::HalfArena& scratch);
}  // namespace rwkv7_server::modeling::mtp
