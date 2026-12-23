#include "copy_slice.cuh"
#include "mixing_kernel_utils.hpp"
#include <algorithm>
#include <stdexcept>

namespace {

using namespace rwkv7_mixing;

template <typename ShiftT, typename Wkv16T, typename Wkv32T>
__global__ void copy_state_slice_kernel(
    int src_batch,
    int src_offset,
    int dst_batch,
    int dst_offset,
    int count,
    std::size_t shift_lane_units,
    std::size_t wkv_lane_units,
    const ShiftT* __restrict__ src_shift,
    ShiftT* __restrict__ dst_shift,
    const Wkv16T* __restrict__ src_wkv16,
    Wkv16T* __restrict__ dst_wkv16,
    const Wkv32T* __restrict__ src_wkv32,
    Wkv32T* __restrict__ dst_wkv32,
    const int* __restrict__ src_elapsed,
    int* __restrict__ dst_elapsed) {
  const std::size_t layer = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t shift_slice_units = static_cast<std::size_t>(count) * shift_lane_units;
  if (idx < shift_slice_units) {
    const std::size_t src_base0 = (layer * 2 * src_batch + src_offset) * shift_lane_units;
    const std::size_t src_base1 = ((layer * 2 + 1) * src_batch + src_offset) * shift_lane_units;
    const std::size_t dst_base0 = (layer * 2 * dst_batch + dst_offset) * shift_lane_units;
    const std::size_t dst_base1 = ((layer * 2 + 1) * dst_batch + dst_offset) * shift_lane_units;
    dst_shift[dst_base0 + idx] = src_shift[src_base0 + idx];
    dst_shift[dst_base1 + idx] = src_shift[src_base1 + idx];
  }
  const std::size_t wkv_slice_units = static_cast<std::size_t>(count) * wkv_lane_units;
  if (idx < wkv_slice_units) {
    const std::size_t src_wkv_base = (layer * src_batch + src_offset) * wkv_lane_units;
    const std::size_t dst_wkv_base = (layer * dst_batch + dst_offset) * wkv_lane_units;
    if (src_wkv32 != nullptr) {
      dst_wkv32[dst_wkv_base + idx] = src_wkv32[src_wkv_base + idx];
    } else {
      dst_wkv16[dst_wkv_base + idx] = src_wkv16[src_wkv_base + idx];
    }
  }
  if (layer == 0 && idx < static_cast<std::size_t>(count)) {
    dst_elapsed[dst_offset + idx] = src_elapsed[src_offset + idx];
  }
}

}  // namespace

void rwkv7_v4_copy_state_slice_launch(
    cudaStream_t stream,
    int layers,
    int src_batch,
    int src_offset,
    int dst_batch,
    int dst_offset,
    int count,
    std::size_t shift_lane_elems,
    std::size_t wkv_lane_elems,
    const half* src_shift,
    half* dst_shift,
    const half* src_wkv16,
    half* dst_wkv16,
    const float* src_wkv32,
    float* dst_wkv32,
    const int* src_elapsed,
    int* dst_elapsed) {
  if (layers <= 0 || count <= 0) return;
  constexpr int threads = 256;
  const bool use_wkv32 = (src_wkv32 != nullptr);
  const std::size_t wkv_vec_div = use_wkv32 ? 4 : 8;
  if ((shift_lane_elems & 7) == 0 && (wkv_lane_elems % wkv_vec_div) == 0) {
    const std::size_t shift_lane_vec = shift_lane_elems >> 3;
    const std::size_t wkv_lane_vec = wkv_lane_elems / wkv_vec_div;
    const std::size_t max_vec = std::max(
        static_cast<std::size_t>(count),
        static_cast<std::size_t>(count) * std::max(shift_lane_vec, wkv_lane_vec));
    const dim3 grid(static_cast<unsigned int>((max_vec + threads - 1) / threads),
                    static_cast<unsigned int>(layers), 1);
    copy_state_slice_kernel<uint4, uint4, float4><<<grid, threads, 0, stream>>>(
        src_batch, src_offset, dst_batch, dst_offset, count,
        shift_lane_vec, wkv_lane_vec,
        reinterpret_cast<const uint4*>(src_shift),
        reinterpret_cast<uint4*>(dst_shift),
        reinterpret_cast<const uint4*>(src_wkv16),
        reinterpret_cast<uint4*>(dst_wkv16),
        reinterpret_cast<const float4*>(src_wkv32),
        reinterpret_cast<float4*>(dst_wkv32),
        src_elapsed, dst_elapsed);
    return;
  }
  const std::size_t max_elems = std::max(
      static_cast<std::size_t>(count),
      static_cast<std::size_t>(count) * std::max(shift_lane_elems, wkv_lane_elems));
  const dim3 grid(static_cast<unsigned int>((max_elems + threads - 1) / threads),
                  static_cast<unsigned int>(layers), 1);
  copy_state_slice_kernel<dtype, dtype, float><<<grid, threads, 0, stream>>>(
      src_batch, src_offset, dst_batch, dst_offset, count,
      shift_lane_elems, wkv_lane_elems,
      src_shift, dst_shift, src_wkv16, dst_wkv16, src_wkv32, dst_wkv32,
      src_elapsed, dst_elapsed);
}
