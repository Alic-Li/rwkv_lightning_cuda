#include "projection.vk.hpp"

#include "rwkv/runtime/rwkv_miss.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {

static const std::uint32_t kGemmF16CoopNtSpv[] = {
#include "gemm_f16_coop_nt.spv.inc"
};

static const std::uint32_t kGemmF16CoopNnSpv[] = {
#include "gemm_f16_coop_nn.spv.inc"
};

static const std::uint32_t kGemmF16CoopNt128Spv[] = {
#include "gemm_f16_coop_nt_128.spv.inc"
};

static const std::uint32_t kGemmF16CoopNn128Spv[] = {
#include "gemm_f16_coop_nn_128.spv.inc"
};

static const std::uint32_t kGemmF16CoopNt64x128Spv[] = {
#include "gemm_f16_coop_nt_64x128.spv.inc"
};

static const std::uint32_t kGemmF16CoopNn64x128Spv[] = {
#include "gemm_f16_coop_nn_64x128.spv.inc"
};

static const std::uint32_t kGemmF16CoopNt3WaySpv[] = {
#include "gemm_f16_coop_nt_3way.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x64Spv[] = {
#include "gemm_f16_cm2_32x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x128Spv[] = {
#include "gemm_f16_cm2_32x128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_64x64Spv[] = {
#include "gemm_f16_cm2_64x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_64x128Spv[] = {
#include "gemm_f16_cm2_64x128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x64Spv[] = {
#include "gemm_f16_cm2_128x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x128Spv[] = {
#include "gemm_f16_cm2_128x128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x128Bk32Spv[] = {
#include "gemm_f16_cm2_128x128_bk32.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way32x64Spv[] = {
#include "gemm_f16_cm2_3way_32x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way32x128Spv[] = {
#include "gemm_f16_cm2_3way_32x128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way64x64Spv[] = {
#include "gemm_f16_cm2_3way_64x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way64x128Spv[] = {
#include "gemm_f16_cm2_3way_64x128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way128x128Spv[] = {
#include "gemm_f16_cm2_3way_128x128.spv.inc"
};

static const std::uint32_t kLinearWagvRankInCm2Spv[] = {
#include "linear_wagv_rank_in_cm2.spv.inc"
};

static const std::uint32_t kRankOutSmallSpv[] = {
#include "linear_wagv_rank_out_small.spv.inc"
};

static const std::uint32_t kRankOutSmallFixedSpv[] = {
#include "linear_wagv_rank_out_small_fixed.spv.inc"
};

static const std::uint32_t kLinearWagvRankOutCm2_32x64PushSpv[] = {
#include "linear_wagv_rank_out_cm2_32x64_push.spv.inc"
};

static const std::uint32_t kLinearWagvRankOutCm2_32x64Spv[] = {
#include "linear_wagv_rank_out_cm2_32x64.spv.inc"
};

static const std::uint32_t kGemvF16Nk3WaySpv[] = {
#include "gemv_f16_nk_3way.spv.inc"
};

static const std::uint32_t kGemmF16TiledSpv[] = {
#include "gemm_f16_tiled.spv.inc"
};

static const std::uint32_t kGemvF16NkSpv[] = {
#include "gemv_f16_nk.spv.inc"
};

static const std::uint32_t kGemvF16KnSpv[] = {
#include "gemv_f16_kn.spv.inc"
};

static const std::uint32_t kGemvF16ReduceSpv[] = {
#include "gemv_f16_reduce.spv.inc"
};

static const std::uint32_t kGemvF16Reduce3WaySpv[] = {
#include "gemv_f16_reduce_3way.spv.inc"
};

static const std::uint32_t kLinearTActF16Spv[] = {
#include "linear_t_act_f16.spv.inc"
};

static const std::uint32_t kLinearTVresF16Spv[] = {
#include "linear_t_vres_f16.spv.inc"
};

static const std::uint32_t kLinearWagvRankInF16Spv[] = {
#include "linear_wagv_rank_in_f16.spv.inc"
};

static const std::uint32_t kRankOutWideSpv[] = {
#include "linear_wagv_rank_out_wide.spv.inc"
};
static const std::uint32_t kLinearWagvRankOutF16PushSpv[] = {
#include "linear_wagv_rank_out_f16_push.spv.inc"
};
static const std::uint32_t kLinearWagvRankOutF16Spv[] = {
#include "linear_wagv_rank_out_f16.spv.inc"
};

static const std::uint32_t kLinearWagvRankInCoopSpv[] = {
#include "linear_wagv_rank_in_coop.spv.inc"
};

static const std::uint32_t kLinearWagvRankInReduceSpv[] = {
#include "linear_wagv_rank_in_reduce.spv.inc"
};

static const std::uint32_t kLinearWagvRankOutCoopPushSpv[] = {
#include "linear_wagv_rank_out_coop_push.spv.inc"
};

static const std::uint32_t kLinearWagvRankOutCoopSpv[] = {
#include "linear_wagv_rank_out_coop.spv.inc"
};

static const std::uint32_t kActF16Spv[] = {
#include "act_f16.spv.inc"
};

struct GemmPC {
  std::uint64_t a;
  std::uint64_t b;
  std::uint64_t c;
  std::uint64_t partial;
  std::uint64_t stride_a;
  std::uint64_t stride_b;
  std::uint64_t stride_c;
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t K;
  std::uint32_t lda;
  std::uint32_t ldb;
  std::uint32_t ldc;
  std::uint32_t splits;
  std::uint32_t _pad;
};
static_assert(sizeof(GemmPC) == 88 && sizeof(GemmPC) <= 128, "GemmPC must fit in push constants");

struct ReducePC {
  std::uint64_t partial;
  std::uint64_t y;
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t ldc;
  std::uint32_t splits;
};
static_assert(sizeof(ReducePC) == 32 && sizeof(ReducePC) <= 128, "ReducePC must fit in push constants");

struct Reduce3WayPC {
  std::uint64_t partial;
  std::uint64_t y[3];
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t splits;
  std::uint32_t _pad;
};
static_assert(sizeof(Reduce3WayPC) == 48 && sizeof(Reduce3WayPC) <= 128, "Reduce3WayPC must fit in push constants");

struct LinearTActPC {
  std::uint64_t x;
  std::uint64_t wt;
  std::uint64_t y;
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
  std::int32_t act;
};
static_assert(sizeof(LinearTActPC) == 40 && sizeof(LinearTActPC) <= 128, "LinearTActPC must fit in push constants");

struct LinearTVresPC {
  std::uint64_t x;
  std::uint64_t wt;
  std::uint64_t v;
  std::uint64_t v_first;
  std::uint64_t v0;
  std::uint64_t y;
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
};
static_assert(sizeof(LinearTVresPC) == 64 && sizeof(LinearTVresPC) <= 128, "LinearTVresPC must fit in push constants");

struct Rkv3WayPC {
  std::uint64_t x[3];
  std::uint64_t w[3];
  std::uint64_t y[3];
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t K;
  std::uint32_t splits;
  std::uint64_t partial;
};
static_assert(sizeof(Rkv3WayPC) == 96 && sizeof(Rkv3WayPC) <= 128, "Rkv3WayPC must fit in push constants");

struct RankInParams {
  std::uint64_t x[4];
  std::uint64_t wt[4];
  std::uint64_t y[4];
  std::uint32_t R[4];
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t groups;
  std::uint32_t splits;
};
static_assert(sizeof(RankInParams) == 128 && offsetof(RankInParams, groups) == 120,
              "RankInParams must fit the portable push constant range");

// GEMV uses the prefix before the Split-K metadata.
constexpr std::uint32_t kRankInGemvBytes = offsetof(RankInParams, groups);

static_assert(sizeof(RankInReduceParams) == 88, "RankInReduceParams must match GLSL std430");

struct RankOutParams {
  std::uint64_t x[4];
  std::uint64_t wt[4];
  std::uint64_t y[4];
  std::uint64_t v;
  std::uint64_t v_first;
  std::uint64_t v0;
  std::uint32_t K[4];
  std::uint32_t M;
  std::uint32_t C;
};

static_assert(sizeof(RankOutParams) == 144, "RankOutParams layout must match GLSL std430");

struct PtrPC {
  std::uint64_t params;
};
static_assert(sizeof(PtrPC) == 8, "PtrPC must be 8 bytes");

struct ActPC {
  std::uint64_t x;
  std::uint64_t y;
  std::uint64_t n;
  std::int32_t act;
};
static_assert(sizeof(ActPC) == 32 && sizeof(ActPC) <= 128, "ActPC must fit in push constants");

constexpr std::size_t kMaxFp16SplitKBytes = std::size_t(32) << 20;
constexpr std::size_t kMaxTiledSplitKBytes = std::size_t(16) << 20;

inline std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1u) / b;
}

inline std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) {
  return (v + a - 1ull) & ~(a - 1ull);
}

inline VkSpecializationInfo make_bool_spec(VkBool32* val, VkSpecializationMapEntry* entry) {
  entry->constantID = 0;
  entry->offset = 0;
  entry->size = sizeof(VkBool32);
  VkSpecializationInfo info{};
  info.mapEntryCount = 1;
  info.pMapEntries = entry;
  info.dataSize = sizeof(VkBool32);
  info.pData = val;
  return info;
}

inline VkSpecializationInfo make_uint_spec(std::uint32_t* val, VkSpecializationMapEntry* entry) {
  entry->constantID = 0;
  entry->offset = 0;
  entry->size = sizeof(std::uint32_t);
  VkSpecializationInfo info{};
  info.mapEntryCount = 1;
  info.pMapEntries = entry;
  info.dataSize = sizeof(std::uint32_t);
  info.pData = val;
  return info;
}

struct BoolUintSpecData {
  VkBool32 b0;
  std::uint32_t u1;
};

inline VkSpecializationInfo make_bool_uint_spec(
    BoolUintSpecData* data, VkSpecializationMapEntry entries[2]) {
  entries[0].constantID = 0;
  entries[0].offset = offsetof(BoolUintSpecData, b0);
  entries[0].size = sizeof(VkBool32);
  entries[1].constantID = 1;
  entries[1].offset = offsetof(BoolUintSpecData, u1);
  entries[1].size = sizeof(std::uint32_t);
  VkSpecializationInfo info{};
  info.mapEntryCount = 2;
  info.pMapEntries = entries;
  info.dataSize = sizeof(BoolUintSpecData);
  info.pData = data;
  return info;
}

struct BoolBoolSpecData {
  VkBool32 b0;
  VkBool32 b1;
};

inline VkSpecializationInfo make_bool_bool_spec(
    BoolBoolSpecData* data, VkSpecializationMapEntry entries[2]) {
  entries[0].constantID = 0;
  entries[0].offset = offsetof(BoolBoolSpecData, b0);
  entries[0].size = sizeof(VkBool32);
  entries[1].constantID = 1;
  entries[1].offset = offsetof(BoolBoolSpecData, b1);
  entries[1].size = sizeof(VkBool32);
  VkSpecializationInfo info{};
  info.mapEntryCount = 2;
  info.pMapEntries = entries;
  info.dataSize = sizeof(BoolBoolSpecData);
  info.pData = data;
  return info;
}

struct BoolUintBoolSpecData {
  VkBool32 b0;
  std::uint32_t u1;
  VkBool32 b2;
};

inline VkSpecializationInfo make_bool_uint_bool_spec(
    BoolUintBoolSpecData* data, VkSpecializationMapEntry entries[3]) {
  entries[0].constantID = 0;
  entries[0].offset = offsetof(BoolUintBoolSpecData, b0);
  entries[0].size = sizeof(VkBool32);
  entries[1].constantID = 1;
  entries[1].offset = offsetof(BoolUintBoolSpecData, u1);
  entries[1].size = sizeof(std::uint32_t);
  entries[2].constantID = 2;
  entries[2].offset = offsetof(BoolUintBoolSpecData, b2);
  entries[2].size = sizeof(VkBool32);
  VkSpecializationInfo info{};
  info.mapEntryCount = 3;
  info.pMapEntries = entries;
  info.dataSize = sizeof(BoolUintBoolSpecData);
  info.pData = data;
  return info;
}

struct Bool3SpecData {
  VkBool32 b0;
  VkBool32 b1;
  VkBool32 b2;
};

inline VkSpecializationInfo make_bool3_spec(
    Bool3SpecData* data, VkSpecializationMapEntry entries[3]) {
  entries[0].constantID = 0;
  entries[0].offset = offsetof(Bool3SpecData, b0);
  entries[0].size = sizeof(VkBool32);
  entries[1].constantID = 1;
  entries[1].offset = offsetof(Bool3SpecData, b1);
  entries[1].size = sizeof(VkBool32);
  entries[2].constantID = 2;
  entries[2].offset = offsetof(Bool3SpecData, b2);
  entries[2].size = sizeof(VkBool32);
  VkSpecializationInfo info{};
  info.mapEntryCount = 3;
  info.pMapEntries = entries;
  info.dataSize = sizeof(Bool3SpecData);
  info.pData = data;
  return info;
}

// Local handle cache to avoid repeated mutex/map lookups on hot linear dispatches.
struct PipelineCache {
  rwkv::vk::PipelineHandle coop64[2][2][2]{};       // [transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle coop64x128[2][2][2]{};   // [transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle coop128[2][2][2]{};      // [transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle coop_nt_3way{};
  rwkv::vk::PipelineHandle cm2[6][2][2][2]{};       // [tile][transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle cm2_128_bk32[2][2][2]{}; // [transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle cm2_3way[5]{};           // [32x64, 32x128, 64x64, 64x128, 128x128]
  rwkv::vk::PipelineHandle rank_in_cm2[2]{};        // [preact]
  rwkv::vk::PipelineHandle rank_out_cm2[2]{};
  rwkv::vk::PipelineHandle rank_out_small[2]{};
  rwkv::vk::PipelineHandle gemv_nk_3way[2]{};       // [m1]
  rwkv::vk::PipelineHandle tiled[2][2][2]{};        // [transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle gemv[2][2][2][2]{};      // [transpose_b][out_f32][m1][relu_sq]
  rwkv::vk::PipelineHandle reduce[2][2]{};          // [out_f32][relu_sq]
  rwkv::vk::PipelineHandle reduce_3way{};
  rwkv::vk::PipelineHandle linear_t_act{};
  rwkv::vk::PipelineHandle linear_t_vres{};
  rwkv::vk::PipelineHandle rank_in[2]{};            // [m1]
  rwkv::vk::PipelineHandle rank_out_wide{};
  rwkv::vk::PipelineHandle rank_out[2][2]{};        // [m1][direct]
  rwkv::vk::PipelineHandle rank_in_coop[2]{};       // [preact]
  rwkv::vk::PipelineHandle rank_in_reduce[2]{};     // [preact]
  rwkv::vk::PipelineHandle rank_out_coop[2][2][2]{}; // [preact][direct][full]
  rwkv::vk::PipelineHandle act{};
};

PipelineCache& pipe_cache() {
  static PipelineCache c{};
  return c;
}

enum class CoopTile { T64x64, T64x128, T128x128 };
enum class Cm2Tile { T32x64, T32x128, T64x64, T64x128, T128x64, T128x128, T128x128_bk32 };
enum class Cm2_3WayTile { T32x64, T32x128, T64x64, T64x128, T128x128 };

// Keep the four specialization entries within the runtime's inline pipeline
// key. The low three bits select the output type, weight layout and ReLU².
// A zero row count selects the original dynamic shape, including splits.
template <class Params>
rwkv::vk::PipelineHandle cm2_projection_pipe(
    const char* name, const std::uint32_t* code, std::size_t words,
    const Params& pc, bool fixed, std::uint32_t flags) {
  const std::uint32_t data[] = {
      flags | (fixed ? pc.splits << 3u : 0u),
      fixed ? pc.M : 0u, fixed ? pc.N : 0u, fixed ? pc.K : 0u};
  constexpr VkSpecializationMapEntry entries[] = {
      {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
  const VkSpecializationInfo spec{4, entries, sizeof(data), data};
  return rwkv::vk::get_pipeline(name, code, words, sizeof(Params), false, &spec);
}

inline rwkv::vk::PipelineHandle get_cm2_pipe(
    Cm2Tile tile, bool transpose_b, bool out_f32, bool relu_sq, const GemmPC& pc) {
  const bool is_bk32 = (tile == Cm2Tile::T128x128_bk32);
  const std::size_t idx = is_bk32 ? 6u : static_cast<std::size_t>(tile);
  // Only specialize the measured decode batches. Shape-specific pipelines
  // use the device cache so a different N, K or split count cannot alias.
  const bool fixed = pc.M == 64u || pc.M == 256u;
  auto& slot = is_bk32
      ? pipe_cache().cm2_128_bk32[transpose_b][out_f32][relu_sq]
      : pipe_cache().cm2[idx][transpose_b][out_f32][relu_sq];
  if (!fixed && slot.pipeline != VK_NULL_HANDLE) return slot;

  const std::uint32_t* spv = nullptr;
  std::size_t words = 0;
  switch (tile) {
    case Cm2Tile::T32x64:
      spv = kGemmF16Cm2_32x64Spv;
      words = sizeof(kGemmF16Cm2_32x64Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T32x128:
      spv = kGemmF16Cm2_32x128Spv;
      words = sizeof(kGemmF16Cm2_32x128Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T64x64:
      spv = kGemmF16Cm2_64x64Spv;
      words = sizeof(kGemmF16Cm2_64x64Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T64x128:
      spv = kGemmF16Cm2_64x128Spv;
      words = sizeof(kGemmF16Cm2_64x128Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T128x64:
      spv = kGemmF16Cm2_128x64Spv;
      words = sizeof(kGemmF16Cm2_128x64Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T128x128:
      spv = kGemmF16Cm2_128x128Spv;
      words = sizeof(kGemmF16Cm2_128x128Spv) / sizeof(std::uint32_t);
      break;
    case Cm2Tile::T128x128_bk32:
      spv = kGemmF16Cm2_128x128Bk32Spv;
      words = sizeof(kGemmF16Cm2_128x128Bk32Spv) / sizeof(std::uint32_t);
      break;
  }

  static const char* const kNames[7][2][2][2] = {
      {{{"gemm_f16_cm2_32x64_nn_f16", "gemm_f16_cm2_32x64_nn_f16_rsq"},
        {"gemm_f16_cm2_32x64_nn_f32", "gemm_f16_cm2_32x64_nn_f32_rsq"}},
       {{"gemm_f16_cm2_32x64_nt_f16", "gemm_f16_cm2_32x64_nt_f16_rsq"},
        {"gemm_f16_cm2_32x64_nt_f32", "gemm_f16_cm2_32x64_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_32x128_nn_f16", "gemm_f16_cm2_32x128_nn_f16_rsq"},
        {"gemm_f16_cm2_32x128_nn_f32", "gemm_f16_cm2_32x128_nn_f32_rsq"}},
       {{"gemm_f16_cm2_32x128_nt_f16", "gemm_f16_cm2_32x128_nt_f16_rsq"},
        {"gemm_f16_cm2_32x128_nt_f32", "gemm_f16_cm2_32x128_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_64x64_nn_f16", "gemm_f16_cm2_64x64_nn_f16_rsq"},
        {"gemm_f16_cm2_64x64_nn_f32", "gemm_f16_cm2_64x64_nn_f32_rsq"}},
       {{"gemm_f16_cm2_64x64_nt_f16", "gemm_f16_cm2_64x64_nt_f16_rsq"},
        {"gemm_f16_cm2_64x64_nt_f32", "gemm_f16_cm2_64x64_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_64x128_nn_f16", "gemm_f16_cm2_64x128_nn_f16_rsq"},
        {"gemm_f16_cm2_64x128_nn_f32", "gemm_f16_cm2_64x128_nn_f32_rsq"}},
       {{"gemm_f16_cm2_64x128_nt_f16", "gemm_f16_cm2_64x128_nt_f16_rsq"},
        {"gemm_f16_cm2_64x128_nt_f32", "gemm_f16_cm2_64x128_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_128x64_nn_f16", "gemm_f16_cm2_128x64_nn_f16_rsq"},
        {"gemm_f16_cm2_128x64_nn_f32", "gemm_f16_cm2_128x64_nn_f32_rsq"}},
       {{"gemm_f16_cm2_128x64_nt_f16", "gemm_f16_cm2_128x64_nt_f16_rsq"},
        {"gemm_f16_cm2_128x64_nt_f32", "gemm_f16_cm2_128x64_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_128x128_nn_f16", "gemm_f16_cm2_128x128_nn_f16_rsq"},
        {"gemm_f16_cm2_128x128_nn_f32", "gemm_f16_cm2_128x128_nn_f32_rsq"}},
       {{"gemm_f16_cm2_128x128_nt_f16", "gemm_f16_cm2_128x128_nt_f16_rsq"},
        {"gemm_f16_cm2_128x128_nt_f32", "gemm_f16_cm2_128x128_nt_f32_rsq"}}},
      {{{"gemm_f16_cm2_128x128_bk32_nn_f16", "gemm_f16_cm2_128x128_bk32_nn_f16_rsq"},
        {"gemm_f16_cm2_128x128_bk32_nn_f32", "gemm_f16_cm2_128x128_bk32_nn_f32_rsq"}},
       {{"gemm_f16_cm2_128x128_bk32_nt_f16", "gemm_f16_cm2_128x128_bk32_nt_f16_rsq"},
        {"gemm_f16_cm2_128x128_bk32_nt_f32", "gemm_f16_cm2_128x128_bk32_nt_f32_rsq"}}},
  };
  const std::uint32_t flags = (out_f32 ? 1u : 0u) | (transpose_b ? 2u : 0u) | (relu_sq ? 4u : 0u);
  const auto pipe = cm2_projection_pipe(
      kNames[idx][transpose_b][out_f32][relu_sq], spv, words, pc, fixed, flags);
  if (!fixed) slot = pipe;
  return pipe;
}

inline rwkv::vk::PipelineHandle get_cm2_3way_pipe(Cm2_3WayTile tile, const Rkv3WayPC& pc) {
  const std::size_t idx = static_cast<std::size_t>(tile);
  const bool fixed = pc.M == 64u || pc.M == 128u || pc.M == 256u;
  auto& slot = pipe_cache().cm2_3way[idx];
  if (!fixed && slot.pipeline != VK_NULL_HANDLE) return slot;

  const std::uint32_t* spv = nullptr;
  std::size_t words = 0;
  const char* name = "";
  switch (tile) {
    case Cm2_3WayTile::T32x64:
      spv = kGemmF16Cm2_3Way32x64Spv;
      words = sizeof(kGemmF16Cm2_3Way32x64Spv) / sizeof(std::uint32_t);
      name = "gemm_f16_cm2_3way_32x64";
      break;
    case Cm2_3WayTile::T32x128:
      spv = kGemmF16Cm2_3Way32x128Spv;
      words = sizeof(kGemmF16Cm2_3Way32x128Spv) / sizeof(std::uint32_t);
      name = "gemm_f16_cm2_3way_32x128";
      break;
    case Cm2_3WayTile::T64x64:
      spv = kGemmF16Cm2_3Way64x64Spv;
      words = sizeof(kGemmF16Cm2_3Way64x64Spv) / sizeof(std::uint32_t);
      name = "gemm_f16_cm2_3way_64x64";
      break;
    case Cm2_3WayTile::T64x128:
      spv = kGemmF16Cm2_3Way64x128Spv;
      words = sizeof(kGemmF16Cm2_3Way64x128Spv) / sizeof(std::uint32_t);
      name = "gemm_f16_cm2_3way_64x128";
      break;
    case Cm2_3WayTile::T128x128:
      spv = kGemmF16Cm2_3Way128x128Spv;
      words = sizeof(kGemmF16Cm2_3Way128x128Spv) / sizeof(std::uint32_t);
      name = "gemm_f16_cm2_3way_128x128";
      break;
  }
  const auto pipe = cm2_projection_pipe(name, spv, words, pc, fixed, 0u);
  if (!fixed) slot = pipe;
  return pipe;
}

inline rwkv::vk::PipelineHandle get_rank_in_cm2_pipe(bool preact) {
  auto& slot = pipe_cache().rank_in_cm2[preact];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  VkBool32 flag = preact ? VK_TRUE : VK_FALSE;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_bool_spec(&flag, &entry);
  slot = rwkv::vk::get_pipeline(
      preact ? "linear_wagv_rank_in_cm2_preact" : "linear_wagv_rank_in_cm2",
      kLinearWagvRankInCm2Spv, sizeof(kLinearWagvRankInCm2Spv) / sizeof(std::uint32_t),
      sizeof(RankInParams), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_out_cm2_pipe(bool direct) {
  auto& slot = pipe_cache().rank_out_cm2[direct];
  if (slot.pipeline == VK_NULL_HANDLE) {
    slot = rwkv::vk::get_pipeline(
        "linear_wagv_rank_out_cm2_32x64_preact",
        direct ? kLinearWagvRankOutCm2_32x64PushSpv : kLinearWagvRankOutCm2_32x64Spv,
        (direct ? sizeof(kLinearWagvRankOutCm2_32x64PushSpv) : sizeof(kLinearWagvRankOutCm2_32x64Spv)) / sizeof(std::uint32_t),
        direct ? sizeof(RankOutParams) : sizeof(PtrPC), /*require_subgroup_32=*/false);
  }
  return slot;
}

inline rwkv::vk::PipelineHandle get_gemv_nk_3way_pipe(bool m1) {
  auto& slot = pipe_cache().gemv_nk_3way[m1];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;

  std::uint32_t m_rows = m1 ? 1u : 4u;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_uint_spec(&m_rows, &entry);
  slot = rwkv::vk::get_pipeline(
      m1 ? "gemv_f16_nk_3way_m1" : "gemv_f16_nk_3way_m4",
      kGemvF16Nk3WaySpv, sizeof(kGemvF16Nk3WaySpv) / sizeof(std::uint32_t),
      sizeof(Rkv3WayPC), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_coop_pipe(
    CoopTile tile, bool transpose_b, bool out_f32, bool relu_sq = false) {
  auto& pc_cache = pipe_cache();
  rwkv::vk::PipelineHandle* slot = nullptr;
  const std::uint32_t* spv = nullptr;
  std::size_t words = 0;
  const char* name = "";
  bool has_relu_sq = false;

  switch (tile) {
    case CoopTile::T64x64:
      has_relu_sq = transpose_b;
      relu_sq = relu_sq && has_relu_sq;
      slot = &pc_cache.coop64[transpose_b][out_f32][relu_sq];
      spv = transpose_b ? kGemmF16CoopNtSpv : kGemmF16CoopNnSpv;
      words = (transpose_b ? sizeof(kGemmF16CoopNtSpv) : sizeof(kGemmF16CoopNnSpv)) / sizeof(std::uint32_t);
      name = transpose_b
          ? (out_f32 ? "gemm_f16_coop_nt_f32"
                     : (relu_sq ? "gemm_f16_coop_nt_f16_rsq" : "gemm_f16_coop_nt_f16"))
          : (out_f32 ? "gemm_f16_coop_nn_f32" : "gemm_f16_coop_nn_f16");
      break;
    case CoopTile::T64x128:
      has_relu_sq = true;
      slot = &pc_cache.coop64x128[transpose_b][out_f32][relu_sq];
      spv = transpose_b ? kGemmF16CoopNt64x128Spv : kGemmF16CoopNn64x128Spv;
      words = (transpose_b ? sizeof(kGemmF16CoopNt64x128Spv) : sizeof(kGemmF16CoopNn64x128Spv)) / sizeof(std::uint32_t);
      name = transpose_b
          ? (out_f32 ? "gemm_f16_coop_nt_64x128_f32"
                     : (relu_sq ? "gemm_f16_coop_nt_64x128_f16_rsq" : "gemm_f16_coop_nt_64x128_f16"))
          : (out_f32 ? "gemm_f16_coop_nn_64x128_f32"
                     : (relu_sq ? "gemm_f16_coop_nn_64x128_f16_rsq" : "gemm_f16_coop_nn_64x128_f16"));
      break;
    case CoopTile::T128x128:
      has_relu_sq = transpose_b;
      relu_sq = relu_sq && has_relu_sq;
      slot = &pc_cache.coop128[transpose_b][out_f32][relu_sq];
      spv = transpose_b ? kGemmF16CoopNt128Spv : kGemmF16CoopNn128Spv;
      words = (transpose_b ? sizeof(kGemmF16CoopNt128Spv) : sizeof(kGemmF16CoopNn128Spv)) / sizeof(std::uint32_t);
      name = transpose_b
          ? (out_f32 ? "gemm_f16_coop_nt_128_f32"
                     : (relu_sq ? "gemm_f16_coop_nt_128_f16_rsq" : "gemm_f16_coop_nt_128_f16"))
          : (out_f32 ? "gemm_f16_coop_nn_128_f32" : "gemm_f16_coop_nn_128_f16");
      break;
  }

  if (slot->pipeline != VK_NULL_HANDLE) return *slot;

  if (has_relu_sq) {
    BoolBoolSpecData data{out_f32 ? VK_TRUE : VK_FALSE, relu_sq ? VK_TRUE : VK_FALSE};
    VkSpecializationMapEntry entries[2]{};
    const VkSpecializationInfo spec = make_bool_bool_spec(&data, entries);
    *slot = rwkv::vk::get_pipeline(
        name, spv, words, sizeof(GemmPC), /*require_subgroup_32=*/true, &spec);
  } else {
    VkBool32 flag = out_f32 ? VK_TRUE : VK_FALSE;
    VkSpecializationMapEntry entry{};
    const VkSpecializationInfo spec = make_bool_spec(&flag, &entry);
    *slot = rwkv::vk::get_pipeline(
        name, spv, words, sizeof(GemmPC), /*require_subgroup_32=*/true, &spec);
  }
  return *slot;
}

inline rwkv::vk::PipelineHandle get_tiled_pipe(bool transpose_b, bool out_f32, bool relu_sq = false) {
  auto& slot = pipe_cache().tiled[transpose_b][out_f32][relu_sq];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;

  Bool3SpecData data{
      out_f32 ? VK_TRUE : VK_FALSE,
      transpose_b ? VK_TRUE : VK_FALSE,
      relu_sq ? VK_TRUE : VK_FALSE};
  VkSpecializationMapEntry entries[3]{};
  const VkSpecializationInfo spec = make_bool3_spec(&data, entries);
  const char* name = transpose_b
      ? (out_f32 ? "gemm_f16_tiled_nt_f32"
                 : (relu_sq ? "gemm_f16_tiled_nt_f16_rsq" : "gemm_f16_tiled_nt_f16"))
      : (out_f32 ? "gemm_f16_tiled_nn_f32"
                 : (relu_sq ? "gemm_f16_tiled_nn_f16_rsq" : "gemm_f16_tiled_nn_f16"));
  slot = rwkv::vk::get_pipeline(
      name, kGemmF16TiledSpv, sizeof(kGemmF16TiledSpv) / sizeof(std::uint32_t),
      sizeof(GemmPC), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_gemv_pipe(
    bool transpose_b, bool out_f32, bool m1, bool relu_sq = false) {
  const bool use_rsq = transpose_b && relu_sq;
  auto& slot = pipe_cache().gemv[transpose_b][out_f32][m1][use_rsq];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;

  if (transpose_b) {
    BoolUintBoolSpecData data{
        out_f32 ? VK_TRUE : VK_FALSE,
        m1 ? 1u : 4u,
        use_rsq ? VK_TRUE : VK_FALSE};
    VkSpecializationMapEntry entries[3]{};
    const VkSpecializationInfo spec = make_bool_uint_bool_spec(&data, entries);
    const char* name = out_f32
        ? (m1 ? "gemv_f16_nk_f32_m1" : "gemv_f16_nk_f32_m4")
        : (use_rsq ? (m1 ? "gemv_f16_nk_f16_m1_rsq" : "gemv_f16_nk_f16_m4_rsq")
                   : (m1 ? "gemv_f16_nk_f16_m1" : "gemv_f16_nk_f16_m4"));
    slot = rwkv::vk::get_pipeline(
        name, kGemvF16NkSpv, sizeof(kGemvF16NkSpv) / sizeof(std::uint32_t),
        sizeof(GemmPC), /*require_subgroup_32=*/false, &spec);
  } else {
    BoolUintSpecData data{out_f32 ? VK_TRUE : VK_FALSE, m1 ? 1u : 4u};
    VkSpecializationMapEntry entries[2]{};
    const VkSpecializationInfo spec = make_bool_uint_spec(&data, entries);
    const char* name = out_f32
        ? (m1 ? "gemv_f16_kn_f32_m1" : "gemv_f16_kn_f32_m4")
        : (m1 ? "gemv_f16_kn_f16_m1" : "gemv_f16_kn_f16_m4");
    slot = rwkv::vk::get_pipeline(
        name, kGemvF16KnSpv, sizeof(kGemvF16KnSpv) / sizeof(std::uint32_t),
        sizeof(GemmPC), /*require_subgroup_32=*/false, &spec);
  }
  return slot;
}

inline rwkv::vk::PipelineHandle get_reduce_pipe(bool out_f32, bool relu_sq = false) {
  auto& slot = pipe_cache().reduce[out_f32][relu_sq];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;

  BoolBoolSpecData data{out_f32 ? VK_TRUE : VK_FALSE, relu_sq ? VK_TRUE : VK_FALSE};
  VkSpecializationMapEntry entries[2]{};
  const VkSpecializationInfo spec = make_bool_bool_spec(&data, entries);
  const char* name = out_f32
      ? "gemv_f16_reduce_f32"
      : (relu_sq ? "gemv_f16_reduce_f16_rsq" : "gemv_f16_reduce_f16");
  slot = rwkv::vk::get_pipeline(
      name, kGemvF16ReduceSpv, sizeof(kGemvF16ReduceSpv) / sizeof(std::uint32_t),
      sizeof(ReducePC), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_reduce_3way_pipe() {
  auto& slot = pipe_cache().reduce_3way;
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  slot = rwkv::vk::get_pipeline(
      "gemv_f16_reduce_3way",
      kGemvF16Reduce3WaySpv, sizeof(kGemvF16Reduce3WaySpv) / sizeof(std::uint32_t),
      sizeof(Reduce3WayPC), /*require_subgroup_32=*/false);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_in_pipe(bool m1) {
  auto& slot = pipe_cache().rank_in[m1];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  std::uint32_t m_rows = m1 ? 1u : 4u;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_uint_spec(&m_rows, &entry);
  slot = rwkv::vk::get_pipeline(
      m1 ? "linear_wagv_rank_in_f16_m1" : "linear_wagv_rank_in_f16_m4",
      kLinearWagvRankInF16Spv, sizeof(kLinearWagvRankInF16Spv) / sizeof(std::uint32_t),
      kRankInGemvBytes, /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_out_pipe(bool m1, bool direct) {
  auto& slot = pipe_cache().rank_out[m1][direct];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  std::uint32_t m_rows = m1 ? 1u : 4u;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_uint_spec(&m_rows, &entry);
  slot = rwkv::vk::get_pipeline(
      m1 ? "linear_wagv_rank_out_f16_m1" : "linear_wagv_rank_out_f16_m4",
      direct ? kLinearWagvRankOutF16PushSpv : kLinearWagvRankOutF16Spv,
      (direct ? sizeof(kLinearWagvRankOutF16PushSpv) : sizeof(kLinearWagvRankOutF16Spv)) / sizeof(std::uint32_t),
      direct ? sizeof(RankOutParams) : sizeof(PtrPC), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_coop_nt_3way_pipe() {
  auto& slot = pipe_cache().coop_nt_3way;
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  slot = rwkv::vk::get_pipeline(
      "gemm_f16_coop_nt_3way",
      kGemmF16CoopNt3WaySpv, sizeof(kGemmF16CoopNt3WaySpv) / sizeof(std::uint32_t),
      sizeof(Rkv3WayPC), /*require_subgroup_32=*/true);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_in_coop_pipe(bool preact) {
  auto& slot = pipe_cache().rank_in_coop[preact];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  VkBool32 flag = preact ? VK_TRUE : VK_FALSE;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_bool_spec(&flag, &entry);
  slot = rwkv::vk::get_pipeline(
      preact ? "linear_wagv_rank_in_coop_preact" : "linear_wagv_rank_in_coop",
      kLinearWagvRankInCoopSpv, sizeof(kLinearWagvRankInCoopSpv) / sizeof(std::uint32_t),
      sizeof(RankInParams), /*require_subgroup_32=*/true, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_in_reduce_pipe(bool preact) {
  auto& slot = pipe_cache().rank_in_reduce[preact];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  VkBool32 flag = preact ? VK_TRUE : VK_FALSE;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_bool_spec(&flag, &entry);
  slot = rwkv::vk::get_pipeline(
      preact ? "linear_wagv_rank_in_reduce_preact" : "linear_wagv_rank_in_reduce",
      kLinearWagvRankInReduceSpv, sizeof(kLinearWagvRankInReduceSpv) / sizeof(std::uint32_t),
      sizeof(RankInReduceParams), /*require_subgroup_32=*/false, &spec);
  return slot;
}

inline rwkv::vk::PipelineHandle get_rank_out_coop_pipe(bool preact, bool direct, bool full) {
  auto& slot = pipe_cache().rank_out_coop[preact][direct][full];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  const VkBool32 flags[] = {preact ? VK_TRUE : VK_FALSE, full ? VK_TRUE : VK_FALSE};
  const VkSpecializationMapEntry entries[] = {
      {0, 0, sizeof(VkBool32)}, {1, sizeof(VkBool32), sizeof(VkBool32)}};
  const VkSpecializationInfo spec{2, entries, sizeof(flags), flags};
  slot = rwkv::vk::get_pipeline(
      preact ? "linear_wagv_rank_out_coop_preact" : "linear_wagv_rank_out_coop",
      direct ? kLinearWagvRankOutCoopPushSpv : kLinearWagvRankOutCoopSpv,
      (direct ? sizeof(kLinearWagvRankOutCoopPushSpv) : sizeof(kLinearWagvRankOutCoopSpv)) / sizeof(std::uint32_t),
      direct ? sizeof(RankOutParams) : sizeof(PtrPC), /*require_subgroup_32=*/true, &spec);
  return slot;
}

struct LinearPlan {
  enum Kind {
    Cm2_128x128_bk32, Cm2_128x128, Cm2_128x64, Cm2_64x128, Cm2_64x64, Cm2_32x128, Cm2_32x64,
    Coop128, Coop64x128, Coop64,
    Tiled64, Gemv
  } kind;
  std::uint32_t gx = 1;
  std::uint32_t gy = 1;
  std::uint32_t k_step = 32;
  std::uint32_t target_wgs = 160;
  std::uint32_t min_k_split = 1024;
  std::uint32_t max_splits = 4;
  std::size_t max_partial_bytes = kMaxFp16SplitKBytes;
  bool m1 = false;
};

inline bool lr_cm2_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("RWKV_VULKAN_LR_CM2");
    if (v == nullptr || v[0] == '\0') return true;
    return v[0] != '0';
  }();
  return rwkv::vk::caps().coop_mat2 && enabled;
}

inline bool is_cm2_kind(LinearPlan::Kind k) {
  return k == LinearPlan::Cm2_128x128_bk32 || k == LinearPlan::Cm2_128x128 ||
         k == LinearPlan::Cm2_128x64 || k == LinearPlan::Cm2_64x128 ||
         k == LinearPlan::Cm2_64x64 || k == LinearPlan::Cm2_32x128 ||
         k == LinearPlan::Cm2_32x64;
}

inline bool is_cm2_wg256_kind(LinearPlan::Kind k) {
  return k == LinearPlan::Cm2_32x128 || k == LinearPlan::Cm2_64x128 ||
         k == LinearPlan::Cm2_128x64 || k == LinearPlan::Cm2_128x128;
}

LinearPlan make_linear_plan(int M, int K, int N, bool transpose_b, bool contiguous = true) {
  const auto& caps = rwkv::vk::caps();
  const auto uM = static_cast<std::uint32_t>(M);
  const auto uN = static_cast<std::uint32_t>(N);
  LinearPlan p{};

  if (caps.coop_mat2 && contiguous && M >= 8 && K >= 16) {
    const std::uint32_t gx64 = ceil_div_u32(uN, 64u);
    const std::uint32_t gx128 = ceil_div_u32(uN, 128u);
    const std::uint32_t gy32 = ceil_div_u32(uM, 32u);
    const std::uint32_t gy64 = ceil_div_u32(uM, 64u);
    const std::uint32_t gy128 = ceil_div_u32(uM, 128u);
    p.k_step = 64u;
    p.target_wgs = 188u;
    p.min_k_split = 512u;
    p.max_splits = 4u;
    p.max_partial_bytes = kMaxFp16SplitKBytes;

    if (M <= 32) {
      if (caps.cm2_max_wg_size >= 256u && N >= 128) {
        p.kind = LinearPlan::Cm2_32x128;
        p.gx = gx128;
        p.gy = gy32;
        p.target_wgs = 188u;
        p.max_splits = (K >= 8192) ? 6u : 4u;
      } else {
        p.kind = LinearPlan::Cm2_32x64;
        p.gx = gx64;
        p.gy = gy32;
        p.target_wgs = 320u;
        p.max_splits = 6u;
      }
    } else if (M <= 64) {
      if (caps.cm2_max_wg_size >= 256u && !transpose_b && K >= 4096) {
        p.kind = LinearPlan::Cm2_32x128;
        p.gx = gx128;
        p.gy = gy32;
        p.target_wgs = 188u;
        p.max_splits = 4u;
      } else if (caps.cm2_max_wg_size >= 256u && N >= 4096) {
        p.kind = LinearPlan::Cm2_64x128;
        p.gx = gx128;
        p.gy = gy64;
        p.target_wgs = 188u;
        p.max_splits = 4u;
      } else {
        p.kind = LinearPlan::Cm2_64x64;
        p.gx = gx64;
        p.gy = gy64;
        p.target_wgs = 320u;
        p.max_splits = 4u;
      }
    } else if (M < 256) {
      if (caps.cm2_max_wg_size >= 256u) {
        if (N >= 16384) {
          p.kind = LinearPlan::Cm2_128x128;
          p.gx = gx128;
          p.gy = gy128;
        } else {
          p.kind = LinearPlan::Cm2_128x64;
          p.gx = gx64;
          p.gy = gy128;
        }
        p.target_wgs = 188u;
        p.max_splits = 4u;
      } else {
        p.kind = LinearPlan::Cm2_64x64;
        p.gx = gx64;
        p.gy = gy64;
        p.target_wgs = 320u;
        p.max_splits = 4u;
      }
    } else if (M >= 1024 && N >= 128 && K >= 32 && gx128 * gy128 >= 120u) {
      p.kind = LinearPlan::Cm2_128x128_bk32;
      p.gx = gx128;
      p.gy = gy128;
      p.k_step = 32u;
      p.max_splits = (K >= 8192) ? 6u : 4u;
    } else {
      if (caps.cm2_max_wg_size >= 256u) {
        p.kind = LinearPlan::Cm2_128x128;
        p.gx = gx128;
        p.gy = gy128;
        p.target_wgs = 188u;
        p.max_splits = 4u;
      } else {
        p.kind = LinearPlan::Cm2_64x128;
        p.gx = gx128;
        p.gy = gy64;
        p.target_wgs = 188u;
        p.max_splits = 4u;
      }
    }
    return p;
  }

  if (caps.coop_f16 && M >= 8 && K >= 16) {
    const std::uint32_t gx128 = ceil_div_u32(uN, 128u);
    const std::uint32_t gy128 = ceil_div_u32(uM, 128u);
    const std::uint32_t gy64 = ceil_div_u32(uM, 64u);
    if (M >= 512 && N >= 128 && K >= 32 && gx128 * gy128 >= 256u) {
      p.kind = LinearPlan::Coop128;
      p.gx = gx128;
      p.gy = gy128;
      p.k_step = 32u;
      p.target_wgs = 188u;
      p.min_k_split = 512u;
      p.max_splits = 4u;
      p.max_partial_bytes = kMaxFp16SplitKBytes;
      return p;
    }
    const std::uint32_t blocks_64x128 = gx128 * gy64;
    if (M >= 48 && N >= 128 && K >= 32 &&
        (blocks_64x128 >= 120u || (blocks_64x128 >= 80u && (N >= 4096 || K >= 8192)))) {
      p.kind = LinearPlan::Coop64x128;
      p.gx = gx128;
      p.gy = gy64;
      p.k_step = 32u;
      p.target_wgs = 188u;
      p.min_k_split = 512u;
      p.max_splits = (K >= 8192) ? 6u : 4u;
      p.max_partial_bytes = kMaxFp16SplitKBytes;
      return p;
    }
    p.kind = LinearPlan::Coop64;
    p.gx = ceil_div_u32(uN, 64u);
    p.gy = gy64;
    p.k_step = 32u;
    p.target_wgs = 188u;
    p.min_k_split = 512u;
    p.max_splits = (K >= 8192) ? 6u : 4u;
    p.max_partial_bytes = kMaxFp16SplitKBytes;
    return p;
  }

  // Universal Vulkan 1.2 non-coop fallback: keep M < 16 on GEMV (zero M-padding waste).
  if (M >= 16) {
    p.kind = LinearPlan::Tiled64;
    p.gx = ceil_div_u32(uN, 64u);
    p.gy = ceil_div_u32(uM, 64u);
    p.k_step = 32u;
    p.target_wgs = 160u;
    p.min_k_split = 1024u;
    p.max_splits = 4u;
    p.max_partial_bytes = kMaxTiledSplitKBytes;
    return p;
  }

  p.kind = LinearPlan::Gemv;
  p.m1 = (M == 1);
  p.gy = ceil_div_u32(uM, p.m1 ? 1u : 4u);
  if (transpose_b) {
    const std::uint32_t sg = caps.subgroup_size ? caps.subgroup_size : 32u;
    const std::uint32_t num_sg = std::max(1u, 128u / sg);
    p.gx = ceil_div_u32(uN, num_sg);
    p.k_step = 8u;
  } else {
    p.gx = ceil_div_u32(uN, 512u);
    p.k_step = 32u;
  }
  p.target_wgs = 256u;
  p.min_k_split = 1024u;
  p.max_splits = (M <= 4) ? 32u : 8u;
  p.max_partial_bytes = kMaxFp16SplitKBytes;
  return p;
}

std::uint32_t compute_splits(
    const LinearPlan& plan, int batches, int M, int K, int N,
    std::size_t avail_bytes) {
  if (batches != 1 || M <= 0 || K <= 0 || N <= 0) return 1u;
  if (static_cast<std::uint32_t>(K) < plan.min_k_split) return 1u;
  const std::uint32_t base_wgs = plan.gx * plan.gy;
  if (base_wgs == 0u || base_wgs >= plan.target_wgs) return 1u;
  if (plan.kind != LinearPlan::Gemv && base_wgs >= 120u &&
      (is_cm2_kind(plan.kind) || (M >= 64 && K < 8192))) {
    return 1u;
  }

  const auto& caps = rwkv::vk::caps();
  const std::uint32_t k_tiles = ceil_div_u32(static_cast<std::uint32_t>(K), plan.k_step);
  const std::uint32_t wg_z_cap = caps.max_wg_count[2] ? caps.max_wg_count[2] : 65535u;
  std::uint32_t max_splits = std::min({plan.max_splits, k_tiles, wg_z_cap});
  if (is_cm2_kind(plan.kind) && plan.target_wgs >= 320u) {
    max_splits = std::min(max_splits, std::max(1u, k_tiles / 4u));
  }

  const std::size_t per_split = static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
  if (per_split == 0u) return 1u;
  const std::size_t mem_splits = std::min(avail_bytes, plan.max_partial_bytes) / per_split;
  if (mem_splits < 2u) return 1u;
  max_splits = std::min(max_splits, static_cast<std::uint32_t>(mem_splits));

  std::uint32_t needed = is_cm2_wg256_kind(plan.kind)
      ? (plan.target_wgs / base_wgs)
      : ceil_div_u32(plan.target_wgs, base_wgs);
  if (needed < 2u) return 1u;
  if (plan.kind == LinearPlan::Gemv && base_wgs <= 16u && needed > 2u) {
    std::uint32_t p2 = 1u;
    while (p2 < needed && p2 < plan.max_splits) p2 <<= 1u;
    needed = p2;
  }
  const std::uint32_t splits = std::min(needed, max_splits);
  return splits >= 2u ? splits : 1u;
}

void dispatch_gemm_f16_strided(
    cudaStream_t stream, int batches, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    std::uint64_t stride_a, std::uint64_t stride_b, std::uint64_t stride_c,
    int lda, int ldb, int ldc,
    void* y, bool out_f32,
    void* workspace = nullptr, std::size_t workspace_bytes = 0,
    bool emit_barrier = true, bool relu_sq = false, bool force_no_split = false,
    std::uint64_t* split4 = nullptr) {
  if (batches <= 0 || M <= 0 || K <= 0 || N <= 0) return;

  const bool contiguous = (lda == K) && (ldb == (transpose_b ? K : N)) && (ldc == N);
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b, contiguous);
  std::uint64_t partial_addr = 0ull;
  std::uint32_t splits = 1u;
  if (!force_no_split && workspace != nullptr && workspace_bytes > 0u && batches == 1) {
    const std::uint64_t raw = rwkv::vk::bda(workspace);
    const std::uint64_t aligned = align_up_u64(raw, 256ull);
    const std::size_t pad = static_cast<std::size_t>(aligned - raw);
    if (workspace_bytes > pad) {
      splits = compute_splits(plan, batches, M, K, N, workspace_bytes - pad);
      if (splits > 1u) partial_addr = aligned;
    }
  }

  const GemmPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(y),
      partial_addr,
      stride_a,
      stride_b,
      stride_c,
      static_cast<std::uint32_t>(M),
      static_cast<std::uint32_t>(N),
      static_cast<std::uint32_t>(K),
      static_cast<std::uint32_t>(lda),
      static_cast<std::uint32_t>(ldb),
      static_cast<std::uint32_t>(ldc),
      splits,
      0u,
  };

  const bool pipe_rsq = relu_sq && (splits == 1u) && !out_f32;
  rwkv::vk::PipelineHandle pipe{};
  switch (plan.kind) {
    case LinearPlan::Cm2_128x128_bk32: pipe = get_cm2_pipe(Cm2Tile::T128x128_bk32, transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_128x128:      pipe = get_cm2_pipe(Cm2Tile::T128x128,      transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_128x64:       pipe = get_cm2_pipe(Cm2Tile::T128x64,       transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_64x128:       pipe = get_cm2_pipe(Cm2Tile::T64x128,       transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_64x64:        pipe = get_cm2_pipe(Cm2Tile::T64x64,        transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_32x128:       pipe = get_cm2_pipe(Cm2Tile::T32x128,       transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_32x64:        pipe = get_cm2_pipe(Cm2Tile::T32x64,        transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Coop128:     pipe = get_coop_pipe(CoopTile::T128x128, transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Coop64x128:  pipe = get_coop_pipe(CoopTile::T64x128,  transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Coop64:      pipe = get_coop_pipe(CoopTile::T64x64,   transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Tiled64:     pipe = get_tiled_pipe(transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Gemv:        pipe = get_gemv_pipe(transpose_b, out_f32, plan.m1, pipe_rsq); break;
  }

  const std::uint32_t gz = (splits > 1u) ? splits : static_cast<std::uint32_t>(batches);
  if (emit_barrier || splits > 1u) {
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), plan.gx, plan.gy, gz);
  } else {
    rwkv::vk::dispatch_no_barrier(stream, pipe, &pc, sizeof(pc), plan.gx, plan.gy, gz);
  }

  // The next add + layer norm can consume four contiguous FP32 planes
  // directly. Only defer the vector reduction with its pairwise sum order.
  if (split4 && splits == 4u && contiguous && !out_f32 && !relu_sq &&
      (N & 3) == 0 && (pc.c & 15ull) == 0) {
    *split4 = partial_addr;
    return;
  }
  if (splits > 1u) {
    const auto reduce_pipe = get_reduce_pipe(out_f32, relu_sq && !out_f32);
    const std::uint64_t y_addr = rwkv::vk::bda(y);
    const ReducePC rpc{
        partial_addr,
        y_addr,
        static_cast<std::uint32_t>(M),
        static_cast<std::uint32_t>(N),
        static_cast<std::uint32_t>(ldc),
        splits,
    };
    const bool vec_ok = (ldc == N) && ((N & 3) == 0) &&
                        ((partial_addr & 15ull) == 0ull) &&
                        ((y_addr & (out_f32 ? 15ull : 7ull)) == 0ull);
    const std::uint64_t total = static_cast<std::uint64_t>(M) * static_cast<std::uint64_t>(N);
    const std::uint64_t items = vec_ok ? (total >> 2u) : total;
    const std::uint32_t rx = static_cast<std::uint32_t>((items + 255ull) / 256ull);
    rwkv::vk::dispatch(stream, reduce_pipe, &rpc, sizeof(rpc), rx, 1u, 1u);
  }
}

void apply_point_corrections(
    cudaStream_t stream, int M, int K,
    const half* xw, const half* xa, const half* xg,
    const PointCorrections* point) {
  if (!point) return;
  const half* xs[3] = {xw, xa, xg};
  for (int i = 0; i < 3; ++i) {
    const auto& cell = point->cells[i];
    if (cell.table && point->output[i]) {
      rwkv7_miss::forward_rows(
          stream, M, K, K, cell.max_rank, cell.row_slot,
          cell.table, xs[i], point->output[i], cell.latent, false);
    }
  }
}

void dispatch_act_f16(cudaStream_t stream, const half* x, half* y, std::uint64_t n, int act) {
  if (n == 0) return;
  auto& pipe = pipe_cache().act;
  if (pipe.pipeline == VK_NULL_HANDLE) {
    pipe = rwkv::vk::get_pipeline(
        "act_f16", kActF16Spv, sizeof(kActF16Spv) / sizeof(std::uint32_t),
        sizeof(ActPC), /*require_subgroup_32=*/false);
  }
  const ActPC pc{rwkv::vk::bda(x), rwkv::vk::bda(y), n, act};
  const std::uint32_t gx = static_cast<std::uint32_t>((n + 255u) / 256u);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, 1, 1);
}

}  // namespace

// Internal helpers used by linear/dispatch.cpp and forward/forward.cpp for Split-K FP16 linear projections.
std::size_t rwkv7_vk_linear_f16_splitk_bytes(int M, int K, int N, bool transpose_b) {
  if (M <= 0 || K <= 0 || N <= 0) return 0u;
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b);
  const std::uint32_t splits = compute_splits(plan, 1, M, K, N, plan.max_partial_bytes);
  if (splits <= 1u) return 0u;
  return static_cast<std::size_t>(splits) * static_cast<std::size_t>(M) *
         static_cast<std::size_t>(N) * sizeof(float) + 256u;
}

std::uint32_t rwkv7_vk_linear_f16_base_wgs(int M, int K, int N, bool transpose_b) {
  if (M <= 0 || K <= 0 || N <= 0) return 0u;
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b);
  return plan.gx * plan.gy;
}

std::uint32_t rwkv7_vk_linear_f16_plan_splits(
    int M, int K, int N, bool transpose_b, std::size_t workspace_bytes) {
  if (M <= 0 || K <= 0 || N <= 0) return 1u;
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b);
  return compute_splits(plan, 1, M, K, N, workspace_bytes);
}

void rwkv7_vk_linear_f16_ws_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, std::uint64_t* split4) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight, transpose_b,
      0, 0, 0, K, transpose_b ? K : N, N, y, /*out_f32=*/false,
      workspace, workspace_bytes, /*emit_barrier=*/true, /*relu_sq=*/false, /*force_no_split=*/false, split4);
}

void rwkv7_vk_linear_f16_ws_relu_sq_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight, transpose_b,
      0, 0, 0, K, transpose_b ? K : N, N, y, /*out_f32=*/false,
      workspace, workspace_bytes, /*emit_barrier=*/true, /*relu_sq=*/true);
}

void rwkv7_vk_linear_f16_ws_nb_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    void* workspace, std::size_t workspace_bytes, half* y, bool force_no_split) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight, transpose_b,
      0, 0, 0, K, transpose_b ? K : N, N, y, /*out_f32=*/false,
      workspace, workspace_bytes, /*emit_barrier=*/false, /*relu_sq=*/false, force_no_split);
}

void rwkv7_v3a_linear_t_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight_t, /*transpose_b=*/true,
      0, 0, 0, K, K, N, y, /*out_f32=*/false);
}

void rwkv7_v3a_linear_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight, /*transpose_b=*/false,
      0, 0, 0, K, N, N, y, /*out_f32=*/false);
}

void rwkv7_v3a_linear_f16_orig_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight_orig, /*transpose_b=*/true,
      0, 0, 0, K, K, N, y, /*out_f32=*/false);
}

void rwkv7_v3a_linear_f16_orig_f32out_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, float* y_f32) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight_orig, /*transpose_b=*/true,
      0, 0, 0, K, K, N, y_f32, /*out_f32=*/true,
      workspace, workspace_bytes);
}

void rwkv7_v3a_linear_f16_orig_tuned_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y,
    bool transpose_weight) {
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight_orig, transpose_weight,
      0, 0, 0, K, transpose_weight ? K : N, N, y, /*out_f32=*/false,
      workspace, workspace_bytes);
}

void rwkv7_v3a_linear_t_act_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  auto& pipe = pipe_cache().linear_t_act;
  if (pipe.pipeline == VK_NULL_HANDLE) {
    pipe = rwkv::vk::get_pipeline(
        "linear_t_act_f16", kLinearTActF16Spv,
        sizeof(kLinearTActF16Spv) / sizeof(std::uint32_t),
        sizeof(LinearTActPC), /*require_subgroup_32=*/false);
  }
  const LinearTActPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(weight_t),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(M),
      static_cast<std::uint32_t>(K),
      static_cast<std::uint32_t>(N),
      act,
  };
  const std::uint32_t sg = rwkv::vk::caps().subgroup_size ? rwkv::vk::caps().subgroup_size : 32u;
  const std::uint32_t num_sg = std::max(1u, 128u / sg);
  const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), num_sg);
  const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), 4u);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void DeferredRankIn::finish(cudaStream_t stream) {
  if (!pending()) return;
  const auto pipe = get_rank_in_reduce_pipe(preact);
  rwkv::vk::dispatch(stream, pipe, &params, sizeof(params), gx, groups, 1u);
  gx = 0;
}

void dispatch_wagv_rank_in_coop(
    cudaStream_t stream, RankInParams params, std::uint32_t groups,
    int M, int K, std::uint32_t Rmax, bool use_preact,
    void* workspace, std::size_t workspace_bytes, bool use_cm2 = false, DeferredRankIn* deferred = nullptr) {
  const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), 32u);
  const std::uint32_t k_step = use_cm2 ? 64u : 32u;
  std::uint32_t columns = 0u;
  for (std::uint32_t g = 0u; g < groups; ++g) {
    columns += ceil_div_u32(params.R[g], 32u);
  }
  const std::uint32_t active_wgs = columns * gy;

  std::uint32_t splits = 1u;
  if (workspace != nullptr && workspace_bytes > 0u && K >= 512 && active_wgs > 0u) {
    const std::uint32_t target = (active_wgs < 64u) ? 4u : (active_wgs < 160u) ? 2u : 1u;
    const std::uint32_t k_tiles = ceil_div_u32(static_cast<std::uint32_t>(K), k_step);
    const std::uint32_t wg_z_cap = rwkv::vk::caps().max_wg_count[2] ? rwkv::vk::caps().max_wg_count[2] : 65535u;
    std::uint32_t cand = std::min({target, k_tiles, wg_z_cap / groups});
    while (cand >= 2u) {
      std::uint64_t off = align_up_u64(rwkv::vk::bda(workspace), 256ull);
      const std::uint64_t end = rwkv::vk::bda(workspace) + static_cast<std::uint64_t>(workspace_bytes);
      bool fits = true;
      for (std::uint32_t g = 0u; g < groups; ++g) {
        if (params.R[g] == 0u) continue;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(cand) * static_cast<std::uint64_t>(M) *
            static_cast<std::uint64_t>(params.R[g]) * sizeof(float);
        if (off + bytes > end) {
          fits = false;
          break;
        }
        off = align_up_u64(off + bytes, 256ull);
      }
      if (fits) {
        splits = cand;
        break;
      }
      cand >>= 1u;
    }
  }

  RankInReduceParams reduce{};
  if (splits > 1u) {
    reduce.M = params.M;
    reduce.splits = splits;
    std::uint64_t off = align_up_u64(rwkv::vk::bda(workspace), 256ull);
    for (std::uint32_t g = 0u; g < groups; ++g) {
      if (params.R[g] == 0u) continue;
      reduce.R[g] = params.R[g];
      reduce.y[g] = params.y[g];
      reduce.partial[g] = off;
      params.y[g] = off;
      const std::uint64_t bytes =
          static_cast<std::uint64_t>(splits) * static_cast<std::uint64_t>(M) *
          static_cast<std::uint64_t>(params.R[g]) * sizeof(float);
      off = align_up_u64(off + bytes, 256ull);
    }
  }
  params.groups = groups;
  params.splits = splits;

  const auto pipe = use_cm2
      ? get_rank_in_cm2_pipe(splits == 1u && use_preact)
      : get_rank_in_coop_pipe(splits == 1u && use_preact);
  // Concatenate the per-group tiles, leaving Z for Split-K alone.
  const bool compact = use_cm2 && columns <= rwkv::vk::caps().max_wg_count[0];
  const std::uint32_t gx = compact ? columns : ceil_div_u32(Rmax, 32u);
  const std::uint32_t gz = compact ? splits : groups * splits;
  const auto submit = deferred && splits > 1u ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
  submit(stream, pipe, &params, sizeof(params), gx, gy, gz);

  if (splits > 1u) {
    std::uint64_t max_items = 0ull;
    for (std::uint32_t g = 0u; g < groups; ++g) {
      if (params.R[g] == 0u) continue;
      const std::uint64_t total = static_cast<std::uint64_t>(M) * static_cast<std::uint64_t>(params.R[g]);
      const bool vec_ok = ((params.R[g] & 3u) == 0u) &&
                          ((reduce.partial[g] & 15ull) == 0ull) &&
                          ((reduce.y[g] & 7ull) == 0ull);
      max_items = std::max(max_items, vec_ok ? (total >> 2u) : total);
    }
    const std::uint32_t rx = static_cast<std::uint32_t>((max_items + 255ull) / 256ull);
    DeferredRankIn work{reduce, rx, groups, use_preact};
    if (deferred) *deferred = work;
    else work.finish(stream);
  }
}

void rwkv7_vk_linear_f16_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const half* wr, const half* wk, const half* wv,
    half* r, half* k, half* v,
    void* workspace, std::size_t workspace_bytes, bool defer_rkv_barrier) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  Rkv3WayPC pc{
      {rwkv::vk::bda(xr), rwkv::vk::bda(xk), rwkv::vk::bda(xv)},
      {rwkv::vk::bda(wr), rwkv::vk::bda(wk), rwkv::vk::bda(wv)},
      {rwkv::vk::bda(r),  rwkv::vk::bda(k),  rwkv::vk::bda(v)},
      static_cast<std::uint32_t>(M),
      static_cast<std::uint32_t>(N),
      static_cast<std::uint32_t>(K),
      1u,
      0ull,
  };
  if (M < 8 && K >= 16) {
    const bool m1 = (M == 1);
    const auto pipe = get_gemv_nk_3way_pipe(m1);
    const std::uint32_t sg = rwkv::vk::caps().subgroup_size ? rwkv::vk::caps().subgroup_size : 32u;
    const std::uint32_t num_sg = std::max(1u, 128u / sg);
    const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), num_sg);
    const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), m1 ? 1u : 4u);
    const auto submit = defer_rkv_barrier ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
    submit(stream, pipe, &pc, sizeof(pc), gx, gy, 3u);
    return;
  }
  const auto& caps = rwkv::vk::caps();
  if (caps.coop_mat2 && M >= 8 && M <= 256 && K >= 16 &&
      caps.cm2_max_wg_size >= 256u && N >= 128) {
    Cm2_3WayTile tile = Cm2_3WayTile::T128x128;
    std::uint32_t bm = 128u;
    if (M <= 32) {
      tile = Cm2_3WayTile::T32x128;
      bm = 32u;
    } else if (M <= 64) {
      tile = Cm2_3WayTile::T64x128;
      bm = 64u;
    }
    const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), 128u);
    const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), bm);
    const std::uint32_t base_wgs = 3u * gx * gy;
    const std::uint32_t target_wgs = (M > 128) ? 360u : 188u;
    const std::uint32_t cap_splits = (M > 128) ? 3u : 4u;

    std::uint32_t splits = 1u;
    std::uint64_t partial_addr = 0ull;
    if (workspace != nullptr && workspace_bytes > 0u && K >= 512 && base_wgs < target_wgs) {
      const std::uint64_t raw = rwkv::vk::bda(workspace);
      const std::uint64_t aligned = align_up_u64(raw, 256ull);
      const std::size_t pad = static_cast<std::size_t>(aligned - raw);
      const std::uint32_t k_tiles = ceil_div_u32(static_cast<std::uint32_t>(K), 64u);
      const std::uint32_t max_k_splits = std::max(1u, k_tiles / 4u);
      const std::uint32_t cand = std::min({target_wgs / base_wgs, cap_splits, max_k_splits});
      if (cand >= 2u && workspace_bytes > pad) {
        const std::size_t per_split =
            static_cast<std::size_t>(3) * static_cast<std::size_t>(M) *
            static_cast<std::size_t>(N) * sizeof(float);
        const std::size_t avail = std::min(workspace_bytes - pad, kMaxFp16SplitKBytes);
        const std::uint32_t mem_splits = per_split ? static_cast<std::uint32_t>(avail / per_split) : 1u;
        const std::uint32_t chosen = std::min(cand, mem_splits);
        if (chosen >= 2u) {
          splits = chosen;
          partial_addr = aligned;
        }
      }
    }

    pc.splits = splits;
    pc.partial = partial_addr;
    const auto pipe = get_cm2_3way_pipe(tile, pc);
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 3u * splits);
    if (splits > 1u) {
      const auto reduce_pipe = get_reduce_3way_pipe();
      const Reduce3WayPC rpc{
          partial_addr,
          {pc.y[0], pc.y[1], pc.y[2]},
          static_cast<std::uint32_t>(M),
          static_cast<std::uint32_t>(N),
          splits,
          0u,
      };
      const std::uint64_t total = static_cast<std::uint64_t>(M) * static_cast<std::uint64_t>(N);
      const bool all_vec = ((N & 3) == 0) && ((partial_addr & 15ull) == 0ull) &&
                           ((pc.y[0] & 7ull) == 0ull) && ((pc.y[1] & 7ull) == 0ull) &&
                           ((pc.y[2] & 7ull) == 0ull);
      const std::uint64_t items = all_vec ? (total >> 2u) : total;
      const std::uint32_t rx = static_cast<std::uint32_t>((items + 255ull) / 256ull);
      const auto submit = defer_rkv_barrier ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
      submit(stream, reduce_pipe, &rpc, sizeof(rpc), rx, 1u, 3u);
    }
    return;
  }
  if (caps.coop_mat2 && M <= 256 && K >= 16) {
    Cm2_3WayTile tile = Cm2_3WayTile::T64x64;
    std::uint32_t bm = 64u;
    if (M <= 32) {
      tile = Cm2_3WayTile::T32x64;
      bm = 32u;
    }
    const auto pipe = get_cm2_3way_pipe(tile, pc);
    const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), 64u);
    const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), bm);
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 3u);
    return;
  }
  const auto pipe = get_coop_nt_3way_pipe();
  const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), 64u);
  const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), 64u);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 3u);
}

static void dispatch_rank_in_gemv(cudaStream_t stream, const RankInParams& params, int total_R) {
  const bool m1 = params.M == 1;
  const auto pipe = get_rank_in_pipe(m1);
  const auto sg = rwkv::vk::caps().subgroup_size;
  const auto num_sg = std::max(1u, 32u / (sg ? sg : 32u));
  const auto gx = ceil_div_u32(static_cast<std::uint32_t>(total_R), num_sg);
  const auto gy = ceil_div_u32(params.M, m1 ? 1u : 4u);
  rwkv::vk::dispatch(stream, pipe, &params, kRankInGemvBytes, gx, gy, 1u);
}

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, const PointCorrections* point,
    bool /*coop_f16*/, bool preact, void* workspace, std::size_t workspace_bytes,
    DeferredRankIn* deferred) {
  if (M <= 0 || K <= 0) return;
  const int total_R = Rw + Ra + Rg;
  if (total_R > 0) {
    RankInParams params{};
    params.x[0] = rwkv::vk::bda(xw);
    params.x[1] = rwkv::vk::bda(xa);
    params.x[2] = rwkv::vk::bda(xg);
    params.wt[0] = rwkv::vk::bda(w1_t);
    params.wt[1] = rwkv::vk::bda(a1_t);
    params.wt[2] = rwkv::vk::bda(g1_t);
    params.y[0] = rwkv::vk::bda(w1);
    params.y[1] = rwkv::vk::bda(a1);
    params.y[2] = rwkv::vk::bda(g1);
    params.R[0] = static_cast<std::uint32_t>(Rw);
    params.R[1] = static_cast<std::uint32_t>(Ra);
    params.R[2] = static_cast<std::uint32_t>(Rg);
    params.R[3] = 0u;
    params.M = static_cast<std::uint32_t>(M);
    params.K = static_cast<std::uint32_t>(K);

    if (lr_cm2_enabled() && M >= 16) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg}));
      dispatch_wagv_rank_in_coop(
          stream, params, 3u, M, K, Rmax, preact && point == nullptr,
          workspace, workspace_bytes, /*use_cm2=*/true, point ? nullptr : deferred);
    } else if (rwkv::vk::caps().coop_f16 && M >= 48) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg}));
      dispatch_wagv_rank_in_coop(
          stream, params, 3u, M, K, Rmax, preact && point == nullptr,
          workspace, workspace_bytes, /*use_cm2=*/false);
    } else {
      dispatch_rank_in_gemv(stream, params, total_R);
    }
  }
  apply_point_corrections(stream, M, K, xw, xa, xg, point);
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, const PointCorrections* point,
    bool /*verify4*/, bool /*coop_f16*/, bool preact, void* workspace, std::size_t workspace_bytes,
    DeferredRankIn* deferred) {
  if (M <= 0 || K <= 0) return;
  const int total_R = Rw + Ra + Rg + Rv;
  if (total_R > 0) {
    RankInParams params{};
    params.x[0] = rwkv::vk::bda(xw);
    params.x[1] = rwkv::vk::bda(xa);
    params.x[2] = rwkv::vk::bda(xg);
    params.x[3] = rwkv::vk::bda(xv);
    params.wt[0] = rwkv::vk::bda(w1_t);
    params.wt[1] = rwkv::vk::bda(a1_t);
    params.wt[2] = rwkv::vk::bda(g1_t);
    params.wt[3] = rwkv::vk::bda(v1_t);
    params.y[0] = rwkv::vk::bda(w1);
    params.y[1] = rwkv::vk::bda(a1);
    params.y[2] = rwkv::vk::bda(g1);
    params.y[3] = rwkv::vk::bda(v1);
    params.R[0] = static_cast<std::uint32_t>(Rw);
    params.R[1] = static_cast<std::uint32_t>(Ra);
    params.R[2] = static_cast<std::uint32_t>(Rg);
    params.R[3] = static_cast<std::uint32_t>(Rv);
    params.M = static_cast<std::uint32_t>(M);
    params.K = static_cast<std::uint32_t>(K);

    if (lr_cm2_enabled() && M >= 16) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg, Rv}));
      dispatch_wagv_rank_in_coop(
          stream, params, 4u, M, K, Rmax, preact && point == nullptr,
          workspace, workspace_bytes, /*use_cm2=*/true, point ? nullptr : deferred);
    } else if (rwkv::vk::caps().coop_f16 && M >= 48) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg, Rv}));
      dispatch_wagv_rank_in_coop(
          stream, params, 4u, M, K, Rmax, preact && point == nullptr,
          workspace, workspace_bytes, /*use_cm2=*/false);
    } else {
      dispatch_rank_in_gemv(stream, params, total_R);
    }
  }
  apply_point_corrections(stream, M, K, xw, xa, xg, point);
}

static void dispatch_rank_out(cudaStream_t stream, const RankOutParams& params,
                              std::uint32_t groups, bool preact) {
  const auto M = params.M, C = params.C;
  const auto& caps = rwkv::vk::caps();
  const bool preactivated_small = lr_cm2_enabled() && preact && M >= 16 && M < 48;
  const bool coop = caps.coop_f16 && M >= 48;
  // The direct CoopMat1 kernel leaves a 64-byte gap between K tiles.
  const bool direct = caps.max_push_constant_size >= sizeof(params) &&
      (!coop || caps.shared_memory_bytes >= 20u * 1024u + 64u);
  std::uint32_t gx, gy;
  rwkv::vk::PipelineHandle pipe{};
  const auto aligned = [&]() {
    bool full = true;
    for (std::uint32_t i = 0; full && i < groups; ++i) {
      full = params.K[i] % 32u == 0 && ((params.x[i] | params.wt[i] | params.y[i]) & 15u) == 0;
    }
    if (groups == 4) full = full && ((params.v | params.v_first | params.v0) & 15u) == 0;
    return full;
  };
  // On the CM2 tier a pre-activated 16..47-row projection can use
  // independent 16x16 KHR subgroup tiles when all rows are aligned.
  if (preactivated_small && caps.coop_f16 && direct && C % 32u == 0 &&
      C / 32u <= caps.max_wg_count[0] && std::uint64_t(M) * (C / 4u) <= UINT32_MAX && aligned()) {
    // Keep the smaller loop for projections with three row bands.
    const bool fixed = M <= 32u;
    auto& small = pipe_cache().rank_out_small[fixed];
    if (small.pipeline == VK_NULL_HANDLE) {
      small = rwkv::vk::get_pipeline(
          fixed ? "linear_wagv_rank_out_small_fixed" : "linear_wagv_rank_out_small",
          fixed ? kRankOutSmallFixedSpv : kRankOutSmallSpv,
          (fixed ? sizeof(kRankOutSmallFixedSpv) : sizeof(kRankOutSmallSpv)) / sizeof(std::uint32_t),
          sizeof(params), /*require_subgroup_32=*/true);
    }
    pipe = small;
    gx = C / 32u;
    gy = ceil_div_u32(M, 16u);
  } else if (preactivated_small) {
    pipe = get_rank_out_cm2_pipe(direct);
    gx = ceil_div_u32(C, 64u);
    gy = ceil_div_u32(M, 32u);
  } else if (coop) {
    const bool full = M % 64u == 0 && C % 64u == 0 && aligned();
    pipe = get_rank_out_coop_pipe(preact, direct, full);
    gx = ceil_div_u32(C, 64u);
    gy = ceil_div_u32(M, 64u);
  } else if (M >= 9 && M <= 15 && direct && C % 32u == 0 && caps.subgroup_size == 32 &&
             C / 32u <= caps.max_wg_count[0] && aligned() &&
             std::all_of(params.K, params.K + groups, [](auto k) { return k && k <= 512; }) &&
             std::any_of(params.K, params.K + groups, [](auto k) { return k > 128; })) {
    // Three or four row groups supply enough work for a narrower grid.
    // Long ranks reuse each activation across four columns per subgroup.
    // Short ranks keep eight lanes per column on the same 32-column grid.
    auto& wide = pipe_cache().rank_out_wide;
    if (wide.pipeline == VK_NULL_HANDLE) {
      wide = rwkv::vk::get_pipeline(
          "linear_wagv_rank_out_wide", kRankOutWideSpv,
          sizeof(kRankOutWideSpv) / sizeof(std::uint32_t), sizeof(params),
          /*require_subgroup_32=*/true);
    }
    pipe = wide;
    gx = C / 32u;
    gy = ceil_div_u32(M, 4u);
  } else {
    const bool m1 = (M == 1);
    pipe = get_rank_out_pipe(m1, direct);
    const auto num_sg = std::max(1u, 256u / (caps.subgroup_size ? caps.subgroup_size : 32u));
    gx = ceil_div_u32(C, num_sg);
    gy = ceil_div_u32(M, m1 ? 1u : 4u);
  }
  if (direct) {
    rwkv::vk::dispatch(stream, pipe, &params, sizeof(params), gx, gy, groups);
  } else {
    const PtrPC pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, groups);
  }
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g, bool /*coop_f16*/, bool preact) {
  if (M <= 0 || C <= 0) return;
  RankOutParams params{};
  params.x[0] = rwkv::vk::bda(w1);
  params.x[1] = rwkv::vk::bda(a1);
  params.x[2] = rwkv::vk::bda(g1);
  params.wt[0] = rwkv::vk::bda(w2_t);
  params.wt[1] = rwkv::vk::bda(a2_t);
  params.wt[2] = rwkv::vk::bda(g2_t);
  params.y[0] = rwkv::vk::bda(w);
  params.y[1] = rwkv::vk::bda(a);
  params.y[2] = rwkv::vk::bda(g);
  params.K[0] = static_cast<std::uint32_t>(Kw);
  params.K[1] = static_cast<std::uint32_t>(Ka);
  params.K[2] = static_cast<std::uint32_t>(Kg);
  params.K[3] = 0u;
  params.M = static_cast<std::uint32_t>(M);
  params.C = static_cast<std::uint32_t>(C);

  dispatch_rank_out(stream, params, 3u, preact);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool /*wave64*/, bool /*coop_f16*/, bool preact) {
  if (M <= 0 || C <= 0) return;
  RankOutParams params{};
  params.x[0] = rwkv::vk::bda(w1);
  params.x[1] = rwkv::vk::bda(a1);
  params.x[2] = rwkv::vk::bda(g1);
  params.x[3] = rwkv::vk::bda(v1);
  params.wt[0] = rwkv::vk::bda(w2_t);
  params.wt[1] = rwkv::vk::bda(a2_t);
  params.wt[2] = rwkv::vk::bda(g2_t);
  params.wt[3] = rwkv::vk::bda(v2_t);
  params.y[0] = rwkv::vk::bda(w);
  params.y[1] = rwkv::vk::bda(a);
  params.y[2] = rwkv::vk::bda(g);
  params.y[3] = rwkv::vk::bda(v_out);
  params.v = rwkv::vk::bda(v);
  params.v_first = rwkv::vk::bda(v_first);
  params.v0 = rwkv::vk::bda(v0);
  params.K[0] = static_cast<std::uint32_t>(Kw);
  params.K[1] = static_cast<std::uint32_t>(Ka);
  params.K[2] = static_cast<std::uint32_t>(Kg);
  params.K[3] = static_cast<std::uint32_t>(Kv);
  params.M = static_cast<std::uint32_t>(M);
  params.C = static_cast<std::uint32_t>(C);

  dispatch_rank_out(stream, params, 4u, preact);
}

void rwkv7_v3a_linear_t_vres_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  auto& pipe = pipe_cache().linear_t_vres;
  if (pipe.pipeline == VK_NULL_HANDLE) {
    pipe = rwkv::vk::get_pipeline(
        "linear_t_vres_f16", kLinearTVresF16Spv,
        sizeof(kLinearTVresF16Spv) / sizeof(std::uint32_t),
        sizeof(LinearTVresPC), /*require_subgroup_32=*/false);
  }
  const LinearTVresPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(weight_t),
      rwkv::vk::bda(v),
      rwkv::vk::bda(v_first),
      rwkv::vk::bda(v0),
      rwkv::vk::bda(y),
      static_cast<std::uint32_t>(M),
      static_cast<std::uint32_t>(K),
      static_cast<std::uint32_t>(N),
  };
  const std::uint32_t sg = rwkv::vk::caps().subgroup_size ? rwkv::vk::caps().subgroup_size : 32u;
  const std::uint32_t num_sg = std::max(1u, 128u / sg);
  const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), num_sg);
  const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), 4u);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_batched_linear_f16_launch(
    cudaStream_t stream, int batches, int M, int K, int N,
    const half* x, const half* weight, bool transpose, half* y) {
  const std::uint64_t stride_a = static_cast<std::uint64_t>(M) * K;
  const std::uint64_t stride_b = static_cast<std::uint64_t>(K) * N;
  const std::uint64_t stride_c = static_cast<std::uint64_t>(M) * N;
  dispatch_gemm_f16_strided(
      stream, batches, M, K, N, x, weight, transpose,
      stride_a, stride_b, stride_c,
      K, transpose ? K : N, N, y, /*out_f32=*/false);
}

void rwkv7_mtp_linear4_launch(
    cudaStream_t stream, int N, const half* x, const half* weight, half* y) {
  constexpr int K = 4096;
  const int preferred_groups = (N == 16384) ? 8 : 16;
  const int groups = (N % preferred_groups == 0) ? preferred_groups : 1;
  const int width = N / groups;
  dispatch_gemm_f16_strided(
      stream, groups, 4, K, width, x, weight, /*transpose_b=*/true,
      0, static_cast<std::uint64_t>(K) * width, static_cast<std::uint64_t>(width),
      K, K, N, y, /*out_f32=*/false);
}

// Helper for dispatch.cpp fallback activation before GEMM.
void rwkv7_vk_act_f16_launch(
    cudaStream_t stream, const half* x, half* y, std::uint64_t n, int act) {
  dispatch_act_f16(stream, x, y, n, act);
}
