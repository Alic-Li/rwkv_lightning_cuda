#pragma once

#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

namespace rwkv7_server::modeling {

using rwkv7_fast_v4::ModelDims;

void validate_adapter_dims(const rwkv7_miss::AdapterHandle& adapter, const ModelDims& dims);

void build_adapter_table(const std::vector<std::pair<const rwkv7_miss::GpuLease*, float>>& keys,
                         const ModelDims& dims, std::vector<rwkv7_miss::Linear>& table,
                         std::vector<std::uint8_t>& present, int& max_rank);

void refresh_row_adapters(RowAdapters& rows, int batch, const ModelDims& dims, hipStream_t stream);

// Decode-graph epoch of the device adapter tables. Every rebuild that changes a
// table's *structure* (device pointer, slot count, ranks, target presence)
// bumps it, and each workspace evicts its graphs when it observes a newer epoch.
// Table contents may change without a bump: they are re-uploaded eagerly before
// any replay, which is what lets one graph serve several adapters of the same
// shape.
std::uint64_t adapter_graph_epoch();
std::uint64_t bump_adapter_graph_epoch();

inline std::uint64_t adapter_mix(std::uint64_t h, std::uint64_t v) {
  return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

inline std::uint32_t adapter_float_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

// Bitmap of the (layer, target) corrections an adapter set provides. The capture
// body takes host branches on it, so it is part of a graph's identity.
inline std::uint64_t adapter_present_signature(const std::vector<std::uint8_t>& present) {
  std::uint64_t h = 0x452821e638d01377ULL;
  for (std::size_t i = 0; i < present.size(); ++i) {
    if (present[i] != 0) h = adapter_mix(h, static_cast<std::uint64_t>(i) + 1);
  }
  return h;
}

// Structure of the packed [layer][target][slot] table: table pointer, row-slot
// pointer, slot count, ranks and presence. Deliberately excludes the (lease,
// scale) set and the row map values, whose contents are refreshed before replay.
inline std::uint64_t packed_adapter_signature(const RowAdapters& rows) {
  std::uint64_t h = 0x243f6a8885a308d3ULL;
  h = adapter_mix(h, static_cast<std::uint64_t>(rows.slots));
  h = adapter_mix(h, static_cast<std::uint64_t>(rows.max_rank));
  h = adapter_mix(h, reinterpret_cast<std::uint64_t>(rows.table.p));
  h = adapter_mix(h, reinterpret_cast<std::uint64_t>(rows.row_slot.p));
  return adapter_mix(h, adapter_present_signature(rows.present));
}

// Structure of the single-adapter (uniform) table: every row reads slot 0.
inline std::uint64_t uniform_adapter_signature(const std::vector<std::uint8_t>& present,
                                               int max_rank) {
  std::uint64_t h = 0x13198a2e03707344ULL;
  h = adapter_mix(h, static_cast<std::uint64_t>(max_rank));
  return adapter_mix(h, adapter_present_signature(present));
}

// Content hash of a host adapter table. Used to decide whether the workspace's
// uniform table must be re-uploaded; the padding of Linear is not deterministic,
// so the fields are hashed one by one.
inline std::uint64_t adapter_table_content_signature(
    const std::vector<rwkv7_miss::Linear>& table) {
  std::uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (const auto& w : table) {
    h = adapter_mix(h, static_cast<std::uint64_t>(w.in));
    h = adapter_mix(h, static_cast<std::uint64_t>(w.out));
    h = adapter_mix(h, static_cast<std::uint64_t>(w.rank));
    h = adapter_mix(h, adapter_float_bits(w.scale));
    h = adapter_mix(h, reinterpret_cast<std::uint64_t>(w.d));
    h = adapter_mix(h, reinterpret_cast<std::uint64_t>(w.a));
    h = adapter_mix(h, reinterpret_cast<std::uint64_t>(w.at));
    h = adapter_mix(h, reinterpret_cast<std::uint64_t>(w.packed_a));
    h = adapter_mix(h, reinterpret_cast<std::uint64_t>(w.packed_d));
  }
  return h;
}

}  // namespace rwkv7_server::modeling
