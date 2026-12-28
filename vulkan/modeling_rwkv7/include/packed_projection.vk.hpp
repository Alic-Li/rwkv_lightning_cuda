#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rwkv7_server::modeling {

// Row layout has one fallback flag per column. Fragment layout groups
// 16 columns by the device's native cooperative matrix element order.
enum class PackedLayout { Row, Fragment };
struct PackedProjection {
  static constexpr std::size_t kPayloadWords = 4096 * 12 / 32;
  static std::size_t words(std::size_t columns, PackedLayout layout) {
    return columns * kPayloadWords + (layout == PackedLayout::Row ? columns : columns / 16);
  }
  PackedLayout layout = PackedLayout::Row;
  rwkv7_fast_v4::DeviceBuffer<std::uint32_t> data;
  const half* source = nullptr;
  int columns = 0;
};

struct PackedLayer {
  std::array<PackedProjection, 3> rkv;
  PackedProjection output;
  PackedProjection key;
};

struct PackedCache {
  std::vector<PackedLayer> layers;
  PackedProjection head;
  std::size_t bytes() const;
};

enum class PackedOutput : std::uint32_t { Half, ReluSquare, Float, Partial4 };

bool packed_projection_supported(PackedLayout layout = PackedLayout::Row);
void pack_projection_f16(PackedProjection& dst, const half* source, int columns,
                         PackedLayout layout = PackedLayout::Row);
// Both launches read 4096 half values per input row. Fragment layout
// requires room for 16 input rows. Only the requested output rows are
// written. Partial4 writes four consecutive FP32 planes of rows * columns.
void packed_projection_launch(cudaStream_t stream, int rows, const half* x, const PackedProjection& weight, void* y,
                              PackedOutput output = PackedOutput::Half);
void packed_rkv_launch(cudaStream_t stream, int rows, const half* xr, const half* xk, const half* xv,
                       const std::array<PackedProjection, 3>& weights, half* r, half* k, half* v, bool defer_barrier);

}  // namespace rwkv7_server::modeling
