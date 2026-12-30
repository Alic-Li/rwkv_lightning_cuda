#include "rwkv_asym_a16.vk.hpp"

#include "rwkv/runtime/quantized_workspace.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace rwkv::vk {
namespace {

static const std::uint32_t kAsymGatherRowsSpv[] = {
#include "asym_gather_rows.spv.inc"
};

static const std::uint32_t kAsymLinearSpv[] = {
#include "asym_linear.spv.inc"
};

static const std::uint32_t kAsymGemmCoopSpv[] = {
#include "asym_gemm_coop.spv.inc"
};

static const std::uint32_t kQuantReduceSpv[] = {
#include "quant_reduce.spv.inc"
};

struct AsymGatherPC {
  std::uint64_t ids;
  std::uint64_t q;
  std::uint64_t sm;
  std::uint64_t out_;
  std::uint32_t K;
  std::uint32_t rows;
};
static_assert(sizeof(AsymGatherPC) == 40 && sizeof(AsymGatherPC) <= 128,
              "AsymGatherPC must fit in push constants");

struct AsymLinearPC {
  std::uint64_t x;
  std::uint64_t q;
  std::uint64_t sm;
  std::uint64_t y;
  std::uint64_t partial;
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
  std::uint32_t splits;
  std::uint32_t round_w;
  std::uint32_t pad;
};
static_assert(sizeof(AsymLinearPC) == 64 && sizeof(AsymLinearPC) <= 128,
              "AsymLinearPC must fit in push constants");

struct QuantReducePC {
  std::uint64_t partial;
  std::uint64_t y;
  std::uint64_t count;
  std::uint32_t splits;
  std::uint32_t pad;
};
static_assert(sizeof(QuantReducePC) == 32 && sizeof(QuantReducePC) <= 128,
              "QuantReducePC must fit in push constants");

inline std::uint32_t grid_1d(std::uint64_t items, std::uint32_t block_size) {
  const std::uint64_t blocks = (items + block_size - 1) / block_size;
  const std::uint32_t max_gx = caps().max_wg_count[0];
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(blocks, max_gx));
}

struct AsymPipeCache {
  int device = -1;
  PipelineHandle gather[2]{};        // [bits==6]
  PipelineHandle linear[2][4]{};     // [bits==6][rows_idx: 1,2,4,8]
  PipelineHandle gemm_coop[2]{};     // [bits==6]
  PipelineHandle reduce{};
};

AsymPipeCache& pipe_cache() {
  static AsymPipeCache cache;
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (cache.device != dev) {
    cache = AsymPipeCache{};
    cache.device = dev;
  }
  return cache;
}

PipelineHandle get_gather_pipe(int bits) {
  auto& slot = pipe_cache().gather[bits == 6 ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const std::int32_t spec_bits = bits;
    const VkSpecializationMapEntry entry{0, 0, sizeof(std::int32_t)};
    const VkSpecializationInfo spec{1, &entry, sizeof(std::int32_t), &spec_bits};
    slot = get_pipeline(
        bits == 4 ? "asym_gather_rows_w4" : "asym_gather_rows_w6",
        kAsymGatherRowsSpv,
        sizeof(kAsymGatherRowsSpv) / sizeof(std::uint32_t),
        sizeof(AsymGatherPC),
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

PipelineHandle get_linear_pipe(int bits, int rows) {
  const int ridx = (rows == 1) ? 0 : (rows == 2) ? 1 : (rows == 4) ? 2 : 3;
  auto& slot = pipe_cache().linear[bits == 6 ? 1 : 0][ridx];
  if (slot.pipeline == VK_NULL_HANDLE) {
    struct SpecData {
      std::int32_t bits;
      std::int32_t rows;
    } data{bits, rows};
    const VkSpecializationMapEntry entries[2] = {
        {0, 0, sizeof(std::int32_t)},
        {1, sizeof(std::int32_t), sizeof(std::int32_t)},
    };
    const VkSpecializationInfo spec{2, entries, sizeof(data), &data};
    static const char* kNames[2][4] = {
        {"asym_linear_w4_r1", "asym_linear_w4_r2", "asym_linear_w4_r4", "asym_linear_w4_r8"},
        {"asym_linear_w6_r1", "asym_linear_w6_r2", "asym_linear_w6_r4", "asym_linear_w6_r8"},
    };
    slot = get_pipeline(
        kNames[bits == 6 ? 1 : 0][ridx],
        kAsymLinearSpv,
        sizeof(kAsymLinearSpv) / sizeof(std::uint32_t),
        sizeof(AsymLinearPC),
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

PipelineHandle get_gemm_coop_pipe(int bits) {
  auto& slot = pipe_cache().gemm_coop[bits == 6 ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const std::int32_t spec_bits = bits;
    const VkSpecializationMapEntry entry{0, 0, sizeof(std::int32_t)};
    const VkSpecializationInfo spec{1, &entry, sizeof(std::int32_t), &spec_bits};
    slot = get_pipeline(
        bits == 4 ? "asym_gemm_coop_w4" : "asym_gemm_coop_w6",
        kAsymGemmCoopSpv,
        sizeof(kAsymGemmCoopSpv) / sizeof(std::uint32_t),
        sizeof(AsymLinearPC),
        /*require_subgroup_32=*/true,
        &spec);
  }
  return slot;
}

PipelineHandle get_reduce_pipe() {
  auto& slot = pipe_cache().reduce;
  if (slot.pipeline == VK_NULL_HANDLE) {
    slot = get_pipeline(
        "quant_reduce",
        kQuantReduceSpv,
        sizeof(kQuantReduceSpv) / sizeof(std::uint32_t),
        sizeof(QuantReducePC),
        /*require_subgroup_32=*/false);
  }
  return slot;
}

int choose_auto_splits(int M, int N, int groups, int base_blocks,
                       void* workspace, std::size_t bytes, int target_blocks) {
  if (!workspace ||
      reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
      groups < 16 || base_blocks >= target_blocks) {
    return 1;
  }
  const int target = std::min(
      {groups, 16, (target_blocks + base_blocks - 1) / std::max(1, base_blocks)});
  for (int s = target; s >= 2; --s) {
    if (bytes >= rwkv7_quantized_workspace_bytes(M, N, s)) return s;
  }
  return 1;
}

}  // namespace

std::size_t rwkv7_asym_workspace_bytes(int M, int N, int splits) {
  return rwkv7_quantized_workspace_bytes(M, N, splits);
}

void rwkv7_asym_gather_rows_launch(
    cudaStream_t stream, int rows, int K,
    const std::int32_t* ids, const std::uint8_t* q, const half2* sm,
    half* out, int bits) {
  if ((bits != 4 && bits != 6) || K <= 0 || (K % 32) != 0 || rows <= 0 ||
      !ids || !q || !sm || !out) {
    throw std::invalid_argument("invalid SB6 row gather");
  }
  const std::uint32_t max_gx = caps().max_wg_count[0];
  const std::uint32_t gx =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(rows), max_gx);
  AsymGatherPC pc{};
  pc.ids = bda(ids);
  pc.q = bda(q);
  pc.sm = bda(sm);
  pc.out_ = bda(out);
  pc.K = static_cast<std::uint32_t>(K);
  pc.rows = static_cast<std::uint32_t>(rows);
  dispatch(stream, get_gather_pipe(bits), &pc, sizeof(pc), gx, 1, 1);
}

void rwkv7_asym_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::uint8_t* q, const half2* sm,
    half* y, int bits, void* workspace, std::size_t workspace_bytes,
    int force_split_k) {
  if ((bits != 4 && bits != 6) || force_split_k < 0) {
    throw std::invalid_argument("invalid SB6 bit width/split");
  }
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (!x || !q || !sm || !y) {
    throw std::invalid_argument("null SB6 buffer");
  }
  const int groups = (K - 1) / 32 + 1;
  if (force_split_k > groups || force_split_k > 65535) {
    throw std::invalid_argument("invalid SB6 split count");
  }
  if (force_split_k > 1 &&
      (!workspace ||
       reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
       workspace_bytes < rwkv7_asym_workspace_bytes(M, N, force_split_k))) {
    throw std::invalid_argument("insufficient/misaligned SB6 workspace");
  }

  const auto& c = caps();
  const bool use_coop = c.coop_f16 && (M >= 16) && ((K & 31) == 0);
  int grid_x, grid_y, rows_tile;
  if (use_coop) {
    rows_tile = 64;
    grid_x = (N - 1) / 64 + 1;
    grid_y = (M - 1) / 64 + 1;
  } else {
    rows_tile = (M == 1) ? 1 : (M == 2) ? 2 : (M <= 4) ? 4 : 8;
    grid_x = (N - 1) / 4 + 1;
    grid_y = (M - 1) / rows_tile + 1;
  }
  if (static_cast<std::uint32_t>(grid_x) > c.max_wg_count[0] ||
      static_cast<std::uint32_t>(grid_y) > c.max_wg_count[1]) {
    throw std::invalid_argument("SB6 linear grid too large");
  }

  int splits = force_split_k;
  if (splits == 0) {
    if (use_coop) {
      splits = choose_auto_splits(
          M, N, groups, grid_x * grid_y, workspace, workspace_bytes, c.discrete ? 256 : 40);
    } else if (M <= 8 && (K & 31) == 0) {
      splits = choose_auto_splits(
          M, N, groups, grid_x * grid_y, workspace, workspace_bytes, c.discrete ? 256 : 64);
    } else {
      splits = 1;
    }
  }
  if (static_cast<std::uint32_t>(splits) > c.max_wg_count[2]) {
    throw std::invalid_argument("SB6 linear split grid too large");
  }

  AsymLinearPC pc{};
  pc.x = bda(x);
  pc.q = bda(q);
  pc.sm = bda(sm);
  pc.y = bda(y);
  pc.partial = bda(workspace);
  pc.M = static_cast<std::uint32_t>(M);
  pc.K = static_cast<std::uint32_t>(K);
  pc.N = static_cast<std::uint32_t>(N);
  pc.splits = static_cast<std::uint32_t>(splits);
  pc.round_w = (use_coop || rows_tile > 4) ? 1u : 0u;
  pc.pad = 0u;

  const PipelineHandle pipe = use_coop ? get_gemm_coop_pipe(bits)
                                       : get_linear_pipe(bits, rows_tile);
  dispatch(stream, pipe, &pc, sizeof(pc),
           static_cast<std::uint32_t>(grid_x),
           static_cast<std::uint32_t>(grid_y),
           static_cast<std::uint32_t>(splits));

  if (splits > 1) {
    const std::size_t count = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
    const bool vec4_ok =
        ((count & 3u) == 0u) &&
        (reinterpret_cast<std::uintptr_t>(workspace) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(y) % 8 == 0);
    const std::uint64_t items = vec4_ok ? (count >> 2) : count;
    QuantReducePC rpc{};
    rpc.partial = bda(workspace);
    rpc.y = bda(y);
    rpc.count = static_cast<std::uint64_t>(count);
    rpc.splits = static_cast<std::uint32_t>(splits);
    rpc.pad = 0;
    dispatch(stream, get_reduce_pipe(), &rpc, sizeof(rpc), grid_1d(items, 256), 1, 1);
  }
}

}  // namespace rwkv::vk
