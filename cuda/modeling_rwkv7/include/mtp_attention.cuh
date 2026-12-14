#pragma once

#include "mtp_config.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling::mtp {
// Spare slots protect the oldest visible key during a multi-row write or
// speculative extension. Rejected slots are masked until overwritten.
constexpr int Ring = Window + MaxDepth;
constexpr int CacheSize = KV * Ring * D;
constexpr int ScratchPerRow = H * (Ring + 2 * D);

// Q and output are [batch, rows, heads, D], caches are [batch, KV, Ring, D].
// positions supplies each sequence base, pos is a shared relative offset.
// Appending at a previous position discards the speculative suffix.
void attention(cudaStream_t stream, int rows, int pos, const half* q, const half* k,
               const half* v, const half* qw, const half* kw, const half* gate,
               half* keys, half* values, half* out, rwkv7_fast_v4::HalfArena& scratch,
               int batch = 1, const int* positions = nullptr);
}  // namespace rwkv7_server::modeling::mtp
