#include "projection.vk.hpp"

#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace {

static const std::uint32_t kAligned3way_32x64[] = {
#include "gemm_f16_cm2_aligned_3way_32x64.spv.inc"
};
static const std::uint32_t kAligned3way_64x64_t[] = {
#include "gemm_f16_cm2_aligned_3way_64x64_t.spv.inc"
};
static const std::uint32_t kAligned64x64_bk64[] = {
#include "gemm_f16_cm2_aligned_64x64_bk64.spv.inc"
};

static const std::uint32_t kStaged16[] = {
#include "gemm_f16_coop_staged_16x64.spv.inc"
};
static const std::uint32_t kStaged32[] = {
#include "gemm_f16_coop_staged_32x64.spv.inc"
};
static const std::uint32_t kStaged64[] = {
#include "gemm_f16_coop_staged_64x64.spv.inc"
};
static const std::uint32_t kStagedGemm[] = {
#include "gemm_f16_coop_staged.spv.inc"
};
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

static const std::uint32_t kAligned128x192_t[] = {
#include "gemm_f16_cm2_aligned_128x192_t.spv.inc"
};
static const std::uint32_t kAligned128x96Clip[] = {
#include "gemm_f16_cm2_aligned_128x96_clip.spv.inc"
};
static const std::uint32_t kAligned32x64[] = {
#include "gemm_f16_cm2_aligned_32x64.spv.inc"
};
static const std::uint32_t kAligned64x64_t[] = {
#include "gemm_f16_cm2_aligned_64x64_t.spv.inc"
};
static const std::uint32_t kAligned64x96[] = {
#include "gemm_f16_cm2_aligned_64x96.spv.inc"
};
static const std::uint32_t kAligned64x128Bk128[] = {
#include "gemm_f16_cm2_aligned_64x128_bk128.spv.inc"
};
static const std::uint32_t kAligned96x128_t[] = {
#include "gemm_f16_cm2_aligned_96x128_t.spv.inc"
};
static const std::uint32_t kAligned3way_96x128_t[] = {
#include "gemm_f16_cm2_aligned_3way_96x128_t.spv.inc"
};
static const std::uint32_t kAligned128x192[] = {
#include "gemm_f16_cm2_aligned_128x192.spv.inc"
};
static const std::uint32_t kAligned128x96[] = {
#include "gemm_f16_cm2_aligned_128x96.spv.inc"
};
static const std::uint32_t kAligned128x128[] = {
#include "gemm_f16_cm2_aligned_128x128.spv.inc"
};
static const std::uint32_t kAligned128x128_t[] = {
#include "gemm_f16_cm2_aligned_128x128_t.spv.inc"
};
static const std::uint32_t kAligned64x64[] = {
#include "gemm_f16_cm2_aligned_64x64.spv.inc"
};
static const std::uint32_t kAligned3way_128x128_t[] = {
#include "gemm_f16_cm2_aligned_3way_128x128_t.spv.inc"
};
static const std::uint32_t kAligned3way_128x96[] = {
#include "gemm_f16_cm2_aligned_3way_128x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x64Spv[] = {
#include "gemm_f16_cm2_32x64.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x96Bk128Spv[] = {
#include "gemm_f16_cm2_32x96_bk128.spv.inc"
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

static const std::uint32_t kGemmF16Cm2_3Way32x96Bk128Spv[] = {
#include "gemm_f16_cm2_3way_32x96_bk128.spv.inc"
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

static const std::uint32_t kGemmF16Cm2_64x64Bk128Spv[] = {
#include "gemm_f16_cm2_64x64_bk128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_64x96Bk128Spv[] = {
#include "gemm_f16_cm2_64x96_bk128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_64x96ValueTSpv[] = {
#include "gemm_f16_cm2_64x96_value_t.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_64x96ValueSplitTSpv[] = {
#include "gemm_f16_cm2_64x96_value_split_t.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x64Bk128Spv[] = {
#include "gemm_f16_cm2_96x64_bk128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x64ValueSpv[] = {
#include "gemm_f16_cm2_96x64_value.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x64ValueFullSpv[] = {
#include "gemm_f16_cm2_96x64_value_full.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x64ValueSplitTSpv[] = {
#include "gemm_f16_cm2_96x64_value_split_t.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x96Spv[] = {
#include "gemm_f16_cm2_96x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x96Spv[] = {
#include "gemm_f16_cm2_128x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_160x96Spv[] = {
#include "gemm_f16_cm2_160x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x128Bk128Spv[] = {
#include "gemm_f16_cm2_32x128_bk128.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_32x128ValueSpv[] = {
#include "gemm_f16_cm2_32x128_value.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_96x128HeadSpv[] = {
#include "gemm_f16_cm2_96x128_head.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x96ValueSplitTSpv[] = {
#include "gemm_f16_cm2_128x96_value_split_t.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_192x96KeySpv[] = {
#include "gemm_f16_cm2_192x96_key.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_224x96KeySpv[] = {
#include "gemm_f16_cm2_224x96_key.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_128x192KeySpv[] = {
#include "gemm_f16_cm2_128x192_key.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way64x96Spv[] = {
#include "gemm_f16_cm2_3way_64x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way96x96Spv[] = {
#include "gemm_f16_cm2_3way_96x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way128x96Spv[] = {
#include "gemm_f16_cm2_3way_128x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way96x160Spv[] = {
#include "gemm_f16_cm2_3way_96x160.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way160x96Spv[] = {
#include "gemm_f16_cm2_3way_160x96.spv.inc"
};

static const std::uint32_t kGemmF16Cm2_3Way128x160Spv[] = {
#include "gemm_f16_cm2_3way_128x160.spv.inc"
};

static const std::uint32_t kRankInTall[] = {
#include "linear_wagv_rank_in_cm2_tall.spv.inc"
};
static const std::uint32_t kRankInSplit[] = {
#include "linear_wagv_rank_in_split.spv.inc"
};

static const std::uint32_t kLinearWagvRankInCm2Spv[] = {
#include "linear_wagv_rank_in_cm2.spv.inc"
};

static const std::uint32_t kLinearWagvRankInCm2Bk128Spv[] = {
#include "linear_wagv_rank_in_cm2_bk128.spv.inc"
};
static const std::uint32_t kRankInWide[] = {
#include "linear_wagv_rank_in_cm2_wide.spv.inc"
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

static const std::uint32_t kLinearWagvRankOutCm2Gate480Spv[] = {
#include "linear_wagv_rank_out_cm2_32x64_gate480.spv.inc"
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
static const std::uint32_t kGemmF16Tiled16x64Spv[] = {
#include "gemm_f16_tiled_16x64.spv.inc"
};
static const std::uint32_t kGemmF16Tiled32x64Spv[] = {
#include "gemm_f16_tiled_32x64.spv.inc"
};

static const std::uint32_t kGemvF16NkSpv[] = {
#include "gemv_f16_nk.spv.inc"
};

static const std::uint32_t kGemvF16KnSpv[] = {
#include "gemv_f16_kn.spv.inc"
};

static const std::uint32_t kGemvF16KnCompactSpv[] = {
#include "gemv_f16_kn_compact.spv.inc"
};

static const std::uint32_t kFfnValueOffsetsSpv[] = {
#include "ffn_value_offsets.spv.inc"
};

static const std::uint32_t kFfnValueOffsets32Spv[] = {
#include "ffn_value_offsets_32.spv.inc"
};

static const std::uint32_t kGemmF16CoopNnOffsetsSpv[] = {
#include "gemm_f16_coop_nn_offsets.spv.inc"
};

static const std::uint32_t kGemmF16CoopNnOffsets32Spv[] = {
#include "gemm_f16_coop_nn_offsets_32.spv.inc"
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

static const std::uint32_t kLinearWagvRankInF16Spv[] = {
#include "linear_wagv_rank_in_f16.spv.inc"
};

static const std::uint32_t kRankOutRowsSpv[] = {
#include "linear_wagv_rank_out_rows.spv.inc"
};
static const std::uint32_t kRankInTiledSpv[] = {
#include "linear_wagv_rank_in_tiled.spv.inc"
};
static const std::uint32_t kRankOutTiledSpv[] = {
#include "linear_wagv_rank_out_tiled.spv.inc"
};
static const std::uint32_t kRankInB8Spv[] = {
#include "linear_wagv_rank_in_b8.spv.inc"
};
static const std::uint32_t kRankOutB8Spv[] = {
#include "linear_wagv_rank_out_b8.spv.inc"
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
  rwkv::vk::PipelineHandle rank_in_cm2[3][2]{};     // [standard, fixed wide, dynamic wide][preact]
  rwkv::vk::PipelineHandle rank_out_cm2[2]{};
  rwkv::vk::PipelineHandle rank_out_small[2]{};
  rwkv::vk::PipelineHandle gemv_nk_3way[2]{};       // [m1]
  rwkv::vk::PipelineHandle tiled[3][2][2][2]{};     // [0=16x64,1=32x64,2=64x64][transpose_b][out_f32][relu_sq]
  rwkv::vk::PipelineHandle gemv[2][2][2][2]{};      // [transpose_b][out_f32][m1][relu_sq]
  rwkv::vk::PipelineHandle reduce[2][2]{};          // [out_f32][relu_sq]
  rwkv::vk::PipelineHandle reduce_3way{};
  rwkv::vk::PipelineHandle linear_t_act{};
  rwkv::vk::PipelineHandle linear_t_vres{};
  rwkv::vk::PipelineHandle rank_in_tiled{}, rank_out_tiled{};
  rwkv::vk::PipelineHandle rank_in[2]{};            // [m1]
  rwkv::vk::PipelineHandle rank_out_rows{};
  rwkv::vk::PipelineHandle rank_out_b8{};
  rwkv::vk::PipelineHandle rank_out_wide[2]{};  // 4 or 2 long-rank columns per subgroup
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
  // At 4096 channels the dynamic attention output kernel is faster at M=64.
  const bool fixed = (pc.M == 64u && !(transpose_b && pc.K == 4096u && pc.N == 4096u)) ||
                     pc.M == 256u;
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

inline rwkv::vk::PipelineHandle get_rank_in_cm2_pipe(bool preact, bool bk128, int k) {
  // Keep the fixed inner stride for the original wide kernel. Materializing
  // the stride from push constants slowed the small 4096-wide batches.
  const bool dynamic = bk128 && k != 4096;
  auto& slot = pipe_cache().rank_in_cm2[dynamic ? 2 : int(bk128)][preact];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  VkBool32 flag = preact ? VK_TRUE : VK_FALSE;
  VkSpecializationMapEntry entry{};
  const VkSpecializationInfo spec = make_bool_spec(&flag, &entry);
  if (dynamic) {
    slot = rwkv::vk::get_pipeline("linear_wagv_rank_in_cm2_wide", kRankInWide, std::size(kRankInWide),
                                  sizeof(RankInParams), false, &spec);
    return slot;
  }
  const char* name = bk128
      ? (preact ? "linear_wagv_rank_in_cm2_bk128_preact" : "linear_wagv_rank_in_cm2_bk128")
      : (preact ? "linear_wagv_rank_in_cm2_preact" : "linear_wagv_rank_in_cm2");
  const auto* code = bk128 ? kLinearWagvRankInCm2Bk128Spv : kLinearWagvRankInCm2Spv;
  const auto bytes = bk128 ? sizeof(kLinearWagvRankInCm2Bk128Spv) : sizeof(kLinearWagvRankInCm2Spv);
  slot = rwkv::vk::get_pipeline(name, code, bytes / sizeof(*code), sizeof(RankInParams),
                                /*require_subgroup_32=*/false, &spec);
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
      sizeof(Rkv3WayPC), /*require_subgroup_32=*/rwkv::vk::caps().subgroup_size_control, &spec);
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

inline rwkv::vk::PipelineHandle get_tiled_pipe(int mode, bool transpose_b, bool out_f32, bool relu_sq = false) {
  auto& slot = pipe_cache().tiled[mode][transpose_b][out_f32][relu_sq];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;

  Bool3SpecData data{
      out_f32 ? VK_TRUE : VK_FALSE,
      transpose_b ? VK_TRUE : VK_FALSE,
      relu_sq ? VK_TRUE : VK_FALSE};
  VkSpecializationMapEntry entries[3]{};
  const VkSpecializationInfo spec = make_bool3_spec(&data, entries);
  static const char* kNames[3][2][2][2] = {
      {{{"gemm_f16_tiled16_nn_f16", "gemm_f16_tiled16_nn_f16_rsq"},
        {"gemm_f16_tiled16_nn_f32", "gemm_f16_tiled16_nn_f32"}},
       {{"gemm_f16_tiled16_nt_f16", "gemm_f16_tiled16_nt_f16_rsq"},
        {"gemm_f16_tiled16_nt_f32", "gemm_f16_tiled16_nt_f32"}}},
      {{{"gemm_f16_tiled32_nn_f16", "gemm_f16_tiled32_nn_f16_rsq"},
        {"gemm_f16_tiled32_nn_f32", "gemm_f16_tiled32_nn_f32"}},
       {{"gemm_f16_tiled32_nt_f16", "gemm_f16_tiled32_nt_f16_rsq"},
        {"gemm_f16_tiled32_nt_f32", "gemm_f16_tiled32_nt_f32"}}},
      {{{"gemm_f16_tiled_nn_f16", "gemm_f16_tiled_nn_f16_rsq"},
        {"gemm_f16_tiled_nn_f32", "gemm_f16_tiled_nn_f32"}},
       {{"gemm_f16_tiled_nt_f16", "gemm_f16_tiled_nt_f16_rsq"},
        {"gemm_f16_tiled_nt_f32", "gemm_f16_tiled_nt_f32"}}},
  };
  const std::uint32_t* spv = (mode == 0) ? kGemmF16Tiled16x64Spv
                             : (mode == 1) ? kGemmF16Tiled32x64Spv
                                           : kGemmF16TiledSpv;
  const std::size_t words = (mode == 0) ? sizeof(kGemmF16Tiled16x64Spv) / sizeof(std::uint32_t)
                            : (mode == 1) ? sizeof(kGemmF16Tiled32x64Spv) / sizeof(std::uint32_t)
                                          : sizeof(kGemmF16TiledSpv) / sizeof(std::uint32_t);
  slot = rwkv::vk::get_pipeline(
      kNames[mode][transpose_b][out_f32][relu_sq], spv, words,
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
        sizeof(GemmPC), /*require_subgroup_32=*/rwkv::vk::caps().subgroup_size_control, &spec);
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

// K advances by gl_SubgroupSize. A 32-thread workgroup on wave64
// would never visit the second half of each stripe.
inline std::uint32_t rank_in_workgroup_size() {
  return std::max(32u, rwkv::vk::caps().subgroup_size);
}

inline rwkv::vk::PipelineHandle get_rank_in_pipe(bool m1) {
  auto& slot = pipe_cache().rank_in[m1];
  if (slot.pipeline != VK_NULL_HANDLE) return slot;
  const std::uint32_t data[] = {m1 ? 1u : 4u, rank_in_workgroup_size()};
  const VkSpecializationMapEntry entries[] = {
      {0, 0, sizeof(data[0])}, {1, sizeof(data[0]), sizeof(data[1])}};
  const VkSpecializationInfo spec{2, entries, sizeof(data), data};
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
      direct ? sizeof(RankOutParams) : sizeof(PtrPC), rwkv::vk::caps().supports_subgroup_32(), &spec);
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
    Tiled64, Tiled32, Tiled16, Gemv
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

LinearPlan make_linear_plan(int M, int K, int N, bool transpose_b, bool contiguous = true, bool dense_decode = false) {
  const auto& caps = rwkv::vk::caps();
  const auto uM = static_cast<std::uint32_t>(M);
  const auto uN = static_cast<std::uint32_t>(N);
  LinearPlan p{};

  const bool small_kn = dense_decode && M >= 5 && M <= 7 && !transpose_b && K == 4LL * N && N >= 2048 && N % 256 == 0;
  if (caps.coop_mat2 && contiguous && (M >= 8 || small_kn) && K >= 16) {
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

  const std::uint32_t igpu_gemm_target =
      (!caps.discrete && caps.sm_count > 0u && caps.sm_count < 12u)
          ? std::max(16u, caps.sm_count * 8u) : 64u;
  if (caps.coop_f16 && M >= 8 && K >= 16) {
    const std::uint32_t coop_target_wgs = caps.discrete ? 188u : igpu_gemm_target;
    const std::uint32_t gx128 = ceil_div_u32(uN, 128u);
    const std::uint32_t gy128 = ceil_div_u32(uM, 128u);
    const std::uint32_t gy64 = ceil_div_u32(uM, 64u);
    if (M >= 512 && N >= 128 && K >= 32 && gx128 * gy128 >= 256u &&
        caps.shared_memory_bytes >= 40960u) {
      p.kind = LinearPlan::Coop128;
      p.gx = gx128;
      p.gy = gy128;
      p.k_step = 32u;
      p.target_wgs = coop_target_wgs;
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
      p.target_wgs = coop_target_wgs;
      p.min_k_split = 512u;
      p.max_splits = (K >= 8192) ? 6u : 4u;
      p.max_partial_bytes = kMaxFp16SplitKBytes;
      return p;
    }
    p.kind = LinearPlan::Coop64;
    p.gx = ceil_div_u32(uN, 64u);
    p.gy = gy64;
    p.k_step = 32u;
    p.target_wgs = coop_target_wgs;
    p.min_k_split = 512u;
    p.max_splits = (K >= 8192) ? 6u : 4u;
    p.max_partial_bytes = kMaxFp16SplitKBytes;
    return p;
  }

  // Universal Vulkan 1.2 non-coop fallback: pick BM matching small/medium M to avoid padding waste.
  // On wave64 RDNA, GEMV still beats the portable tiled kernel through 32 rows.
  if (M >= 8 && !(caps.vendor_id == 0x1002 && caps.tiled_tier3() && M <= 32 && K >= 1024 && N >= 1024)) {
    if (M <= 16) {
      p.kind = LinearPlan::Tiled16;
      p.gy = ceil_div_u32(uM, 16u);
    } else if (M <= 32) {
      p.kind = LinearPlan::Tiled32;
      p.gy = ceil_div_u32(uM, 32u);
    } else {
      p.kind = LinearPlan::Tiled64;
      p.gy = ceil_div_u32(uM, 64u);
    }
    p.gx = ceil_div_u32(uN, 64u);
    p.k_step = 32u;
    p.target_wgs = caps.discrete ? 160u : igpu_gemm_target;
    p.min_k_split = 1024u;
    p.max_splits = 4u;
    p.max_partial_bytes = kMaxTiledSplitKBytes;
    return p;
  }

  p.kind = LinearPlan::Gemv;
  p.m1 = (M == 1);
  p.gy = ceil_div_u32(uM, p.m1 ? 1u : 4u);
  if (transpose_b) {
    const std::uint32_t sg = caps.supports_subgroup_32() ? 32u : (caps.subgroup_size ? caps.subgroup_size : 32u);
    const std::uint32_t num_sg = std::max(1u, 128u / sg);
    p.gx = ceil_div_u32(uN, num_sg);
    p.k_step = 8u;
  } else {
    p.gx = ceil_div_u32(uN, 512u);
    p.k_step = 32u;
  }
  p.target_wgs = (!caps.discrete && caps.sm_count > 0u && caps.sm_count < 12u)
      ? std::max(16u, caps.sm_count * 8u) : 256u;
  p.min_k_split = 1024u;
  p.max_splits = (M <= 4) ? 32u : 8u;
  p.max_partial_bytes = kMaxFp16SplitKBytes;
  return p;
}

// A 256-thread CM2 workgroup can occupy an entire SM. Fit two row
// groups (including all K partitions) into the existing 188-group target.
constexpr std::uint32_t kCm2Wave = 188u;
inline bool compact_width(std::uint32_t c) {
  return c >= 2048 && 2u * ceil_div_u32(c, 32u) <= kCm2Wave;
}

std::uint32_t compute_splits(
    const LinearPlan& plan, int batches, int M, int K, int N,
    std::size_t avail_bytes, bool ffn_decode = false) {
  if (batches != 1 || M <= 0 || K <= 0 || N <= 0) return 1u;
  if (static_cast<std::uint32_t>(K) < plan.min_k_split) return 1u;
  std::uint32_t base_wgs = plan.gx * plan.gy;
  // Count the actual two row tiles for aligned square attention
  // and the KN down projection. The narrow grid fits four partitions.
  if (is_cm2_wg256_kind(plan.kind) && M > 128 && M < 256 && N % 256 == 0 &&
      N >= 2048 && (K == N || (ffn_decode && K == 4LL * N))) {
    if (compact_width(N)) {
      base_wgs = 2u * ceil_div_u32(N, 128u);
    } else if (M > 160 && K == N && 8u * ceil_div_u32(N, 192u) <= kCm2Wave &&
               rwkv::vk::caps().cm2_max_dim >= 192u) {
      base_wgs = 2u * ceil_div_u32(N, 192u);
    }
  }
  if (ffn_decode && plan.kind == LinearPlan::Cm2_128x64 &&
      M > 128 && M < 256 && K == 16384 && N == 4096) {
    // The existing 96-column FFN schedules fit two row groups and
    // two K partitions in one wave (172 groups). A single partition
    // retains the former FP32 summation order for reproducibility.
    static const bool split_ffn = [] {
      const char* value = std::getenv("RWKV_VULKAN_FFN_SPLIT_K");
      return !value || !*value || std::strcmp(value, "2") == 0;
    }();
    if (split_ffn) base_wgs = 2u * ceil_div_u32(N, 96u);
  }
  if (is_cm2_wg256_kind(plan.kind) && M <= 128 && N == 4LL * K &&
      K >= 2048 && K % 256 == 0 && N / 64 <= kCm2Wave) return 1u;
  if (base_wgs == 0u || base_wgs >= plan.target_wgs) return 1u;
  const auto& caps = rwkv::vk::caps();
  const std::uint32_t enough_gemm_wgs = caps.discrete ? 120u : 40u;
  if (plan.kind != LinearPlan::Gemv && base_wgs >= enough_gemm_wgs &&
      (is_cm2_kind(plan.kind) || (M >= 64 && K < 8192))) {
    return 1u;
  }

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

// Keep the Split-K plan independent of physical tiles. A 96-row tile saves
// work over 128 rows only if it does not add another group along M.
inline bool use_96_rows(std::uint32_t m) {
  return (m > 64u && m <= 96u) || (m > 128u && m <= 192u);
}

// Each variant uses a fixed combination of flags. The push constants
// carry the shape and split count, so eager calls can reuse the pipeline.
template <const auto& Code, std::uint32_t Flags = 0, class Params>
rwkv::vk::PipelineHandle dynamic_cm2_pipe(const char* name, const Params& pc) {
  static const auto pipe = cm2_projection_pipe(
      name, Code, sizeof(Code) / sizeof(Code[0]), pc, /*fixed=*/false, Flags);
  return pipe;
}

// Aligned modules read complete weight tiles. They either cover whole
// rows or clamp only A. Keep the original Split-K plan, including the
// reduction order, when changing the physical workgroup grid.
rwkv::vk::PipelineHandle aligned_projection(
    const GemmPC& pc, bool transpose_b, bool out_f32, bool relu_sq,
    std::uint32_t& gx, std::uint32_t& gy) {
  const auto m = pc.M, k = pc.K, n = pc.N;
  if (m > 256 || (k | n) % 256 != 0 || ((pc.a | pc.b) & 15u) != 0) return {};
  const bool key = transpose_b && relu_sq && !out_f32 && pc.splits == 1 && n == 4ull * k;
  const bool value = !transpose_b && !out_f32 && !relu_sq && k == 4ull * n;
  const bool attention = transpose_b && !out_f32 && !relu_sq && k == n;
  const bool head = transpose_b && out_f32 && !relu_sq && n >= 32768 && pc.splits == 1;
  constexpr std::uint32_t nt = 2u, nt_relu = nt | 4u, nt_f32 = nt | 1u;
  // Compact attention uses the same four planes as ChannelMix. A
  // 64-column grid covers the output exactly, including partial M tiles.
  if (compact_width(n) && attention && m <= 64 && pc.splits == 4u) {
    gx = n / 64u;
    gy = ceil_div_u32(m, 32u);
    return dynamic_cm2_pipe<kAligned32x64, nt>("gemm_f16_cm2_aligned_32x64_attention", pc);
  }
  if (compact_width(n) && value && m > 32 && m <= 128 && pc.splits == 4u) {
    gx = n / 64u;
    gy = ceil_div_u32(m, 64u);
    if (m <= 64)
      return dynamic_cm2_pipe<kAligned64x64_t>("gemm_f16_cm2_aligned_64x64_t_value", pc);
    return dynamic_cm2_pipe<kAligned64x64_bk64>("gemm_f16_cm2_aligned_64x64_value", pc);
  }
  // Shift the last weight tile back into N and clip its predecessor's
  // store. CLIP_ROWS also handles the final partial batch tile.
  if (m > 128 && m < 256 && compact_width(n) && (value || attention) && pc.splits == 4u) {
    gx = n / 128u;
    gy = 2u;
    if (m <= 192)
      return value
          ? dynamic_cm2_pipe<kAligned96x128_t>("gemm_f16_cm2_aligned_96x128_t_value", pc)
          : dynamic_cm2_pipe<kAligned96x128_t, nt>("gemm_f16_cm2_aligned_96x128_t_attention", pc);
    return value
        ? dynamic_cm2_pipe<kAligned128x128_t>("gemm_f16_cm2_aligned_128x128_t_value", pc)
        : dynamic_cm2_pipe<kAligned128x128_t, nt>("gemm_f16_cm2_aligned_128x128_t_attention", pc);
  }
  // Keep the existing schedules for small tails and the full 256 rows.
  if (m > 160 && m < 256 && rwkv::vk::caps().cm2_max_dim >= 192u &&
      ((key && !compact_width(k)) || (attention && pc.splits == 4u)) &&
      2u * pc.splits * ceil_div_u32(n, 192u) <= kCm2Wave && n >= 3072) {
    gx = ceil_div_u32(n, 192u);
    gy = 2u;
    return key
        ? dynamic_cm2_pipe<kAligned128x192_t, nt_relu>("gemm_f16_cm2_aligned_128x192_t_key", pc)
        : dynamic_cm2_pipe<kAligned128x192_t, nt>("gemm_f16_cm2_aligned_128x192_t_attention", pc);
  }
  if (value && m > 192 && m < 256 && pc.splits == 2u && n >= 3072 && 4u * ceil_div_u32(n, 96u) <= kCm2Wave) {
    gx = ceil_div_u32(n, 96u);
    gy = 2u;
    return dynamic_cm2_pipe<kAligned128x96Clip>("gemm_f16_cm2_aligned_128x96_clip_value", pc);
  }
  if ((value || attention) && m > 96 && m <= 128 && pc.splits == 2u &&
      n >= 3072 && 4u * ceil_div_u32(n, 96u) <= kCm2Wave) {
    gx = ceil_div_u32(n, 96u);
    gy = 2u;
    return value
        ? dynamic_cm2_pipe<kAligned64x96>("gemm_f16_cm2_aligned_64x96_value", pc)
        : dynamic_cm2_pipe<kAligned64x96, nt>("gemm_f16_cm2_aligned_64x96_attention", pc);
  }
  if (key && m <= 64 && compact_width(k)) {
    gx = n / 64;
    gy = 1;
    if (m <= 32) return dynamic_cm2_pipe<kAligned32x64, nt_relu>("gemm_f16_cm2_aligned_32x64_key", pc);
    return dynamic_cm2_pipe<kAligned64x64_t, nt_relu>("gemm_f16_cm2_aligned_64x64_t_key", pc);
  }
  if (key && m > 64 && m < 128 && compact_width(k)) {
    gx = n / 128u;
    gy = 1u;
    return m <= 96
        ? dynamic_cm2_pipe<kAligned96x128_t, nt_relu>("gemm_f16_cm2_aligned_96x128_t_key", pc)
        : dynamic_cm2_pipe<kAligned128x128_t, nt_relu>("gemm_f16_cm2_aligned_128x128_t_key", pc);
  }
  if (key && m >= 128 && compact_width(k)) {
    gx = n / 128u;
    gy = 2u;
    if (m == 128)
      return dynamic_cm2_pipe<kAligned64x128Bk128, nt_relu>("gemm_f16_cm2_aligned_64x128_key", pc);
    return m <= 192
        ? dynamic_cm2_pipe<kAligned96x128_t, nt_relu>("gemm_f16_cm2_aligned_96x128_t_key", pc)
        : dynamic_cm2_pipe<kAligned128x128_t, nt_relu>("gemm_f16_cm2_aligned_128x128_t_key", pc);
  }
  if (m == 256 && (head || (key && 2u * ceil_div_u32(n, 192u) <= kCm2Wave)) &&
      rwkv::vk::caps().cm2_max_dim >= 192u) {
    gx = ceil_div_u32(n, 192u);
    gy = 2u;
    return head
        ? dynamic_cm2_pipe<kAligned128x192, nt_f32>("gemm_f16_cm2_aligned_128x192_head", pc)
        : dynamic_cm2_pipe<kAligned128x192, nt_relu>("gemm_f16_cm2_aligned_128x192_key", pc);
  }
  if (m == 256 && compact_width(n) && (value || attention) && pc.splits == 4u) {
    gx = n / 128u;
    gy = 2u;
    return value
        ? dynamic_cm2_pipe<kAligned128x128>("gemm_f16_cm2_aligned_128x128_value", pc)
        : dynamic_cm2_pipe<kAligned128x128, nt>("gemm_f16_cm2_aligned_128x128_attention", pc);
  }
  if (((m == 128 && key) || (m == 256 && value && pc.splits == 2u)) &&
      (m / 128u) * pc.splits * ceil_div_u32(n, 96u) <= kCm2Wave) {
    gx = ceil_div_u32(n, 96u);
    gy = m / 128u;
    return key
        ? dynamic_cm2_pipe<kAligned128x96, nt_relu>("gemm_f16_cm2_aligned_128x96_key", pc)
        : dynamic_cm2_pipe<kAligned128x96>("gemm_f16_cm2_aligned_128x96_value", pc);
  }
  if (m == 128 && attention && k % (128u * pc.splits) == 0) {
    gx = n / 64u;
    gy = 2u;
    return dynamic_cm2_pipe<kAligned64x64, nt>("gemm_f16_cm2_aligned_64x64_attention", pc);
  }
  return {};
}

// RDNA3 prefers 64 columns even for large NK grids. Single and grouped
// projections share the same push layout and FP32 Split-K planes.
bool dispatch_staged_nk(cudaStream_t stream, const Rkv3WayPC& pc, unsigned groups,
                        bool relu_sq, bool barrier) {
  const auto& caps = rwkv::vk::caps();
  if (caps.vendor_id != 0x1002 || !caps.coop_f16 || pc.M > 256 ||
      pc.K < 2048 || pc.N < 2048 || pc.K % 32 || pc.N % 64 ||
      std::uint64_t(pc.K) * pc.N > UINT32_MAX ||
      std::uint64_t(pc.M) * pc.N * pc.splits > UINT32_MAX ||
      pc.N / 64 > caps.max_wg_count[0]) return false;
  for (unsigned g = 0; g < groups; ++g)
    if ((pc.x[g] | pc.w[g] | pc.y[g]) & 15u) return false;

  const VkBool32 flag = relu_sq;
  constexpr VkSpecializationMapEntry entry{1, 0, sizeof(flag)};
  const VkSpecializationInfo spec{1, &entry, sizeof(flag), &flag};
  const auto launch = [&](unsigned rows, const char* name, const auto& code) {
    const auto pipe = rwkv::vk::get_pipeline(name, code, std::size(code), sizeof(pc), true, &spec);
    const auto submit = barrier ? rwkv::vk::dispatch : rwkv::vk::dispatch_no_barrier;
    submit(stream, pipe, &pc, sizeof(pc), pc.N / 64, ceil_div_u32(pc.M, rows), groups * pc.splits);
  };
  if (pc.M <= 16) launch(16, "gemm_f16_coop_staged_16x64", kStaged16);
  else if (pc.M <= 32) launch(32, "gemm_f16_coop_staged_32x64", kStaged32);
  else launch(64, "gemm_f16_coop_staged_64x64", kStaged64);
  return true;
}

void dispatch_gemm_f16_strided(
    cudaStream_t stream, int batches, int M, int K, int N,
    const half* x, const half* weight, bool transpose_b,
    std::uint64_t stride_a, std::uint64_t stride_b, std::uint64_t stride_c,
    int lda, int ldb, int ldc,
    void* y, bool out_f32,
    void* workspace = nullptr, std::size_t workspace_bytes = 0,
    bool emit_barrier = true, bool relu_sq = false, bool force_no_split = false,
    SplitKResidual* deferred = nullptr, FfnDecode ffn = FfnDecode::None) {
  if (batches <= 0 || M <= 0 || K <= 0 || N <= 0) return;

  const bool contiguous = (lda == K) && (ldb == (transpose_b ? K : N)) && (ldc == N);
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b, contiguous, ffn == FfnDecode::SmallDense);
  std::uint64_t partial_addr = 0ull;
  std::uint32_t splits = 1u;
  if (!force_no_split && workspace != nullptr && workspace_bytes > 0u && batches == 1) {
    const std::uint64_t raw = rwkv::vk::bda(workspace);
    const std::uint64_t aligned = align_up_u64(raw, 256ull);
    const std::size_t pad = static_cast<std::size_t>(aligned - raw);
    if (workspace_bytes > pad) {
      splits = compute_splits(plan, batches, M, K, N, workspace_bytes - pad,
                              ffn != FfnDecode::None && !out_f32 && !relu_sq);
      if (splits > 1u) partial_addr = aligned;
    }
  }

  GemmPC pc{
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
  auto gx = plan.gx;
  auto gy = plan.gy;
  // FFN value. With K=16384 and one or two partitions, BK=128
  // visits the same K ranges in the same order as the logical BK=64.
  const bool wide_value = !transpose_b && K == 16384 && N == 4096 &&
                          !out_f32 && !relu_sq && splits <= 2u;
  const bool cached_value = transpose_b && K == 16384 && N == 4096 &&
                            M >= 33 && M <= 256 && !out_f32 && !relu_sq && splits <= 2u;
  const bool wide_key = transpose_b && K == 4096 && N == 16384 && pipe_rsq;
  const bool wide_attention = transpose_b && K == 4096 && N == 4096 && !out_f32 && !relu_sq;
  constexpr std::uint32_t nt = 2u;
  // The two-part KN value keeps the original FP32 planes. Transpose
  // the product inside each workgroup to write the same 128 x 96 tile.
  const auto value_128x96 = [&] {
    return splits == 2u
        ? dynamic_cm2_pipe<kGemmF16Cm2_128x96ValueSplitTSpv>("gemm_f16_cm2_128x96_value_split_t", pc)
        : dynamic_cm2_pipe<kGemmF16Cm2_128x96Spv>("gemm_f16_cm2_128x96_nn_f16", pc);
  };
  if (batches == 1 && (is_cm2_wg256_kind(plan.kind) ||
      (plan.kind == LinearPlan::Cm2_64x64 && rwkv::vk::caps().cm2_max_wg_size >= 256u &&
       M <= 64 && transpose_b && K == N)))
    pipe = aligned_projection(pc, transpose_b, out_f32, relu_sq, gx, gy);
  // Tier 2. Only stage complete weight tiles. The shader clamps the
  // final activation rows and suppresses stores outside the batch.
  const bool coop = plan.kind == LinearPlan::Coop64x128 || plan.kind == LinearPlan::Coop64;
  const bool staged = coop && batches == 1 && contiguous && transpose_b && !out_f32 &&
      dispatch_staged_nk(stream, {{pc.a}, {pc.b}, {pc.c}, pc.M, pc.N, pc.K, splits, partial_addr},
                         1, pipe_rsq, emit_barrier || splits > 1);
  if (coop && !staged &&
      batches == 1 && M >= 48 && M <= 256 && contiguous && !out_f32 &&
      K >= 2048 && N >= 2048 && K % 32 == 0 && N % 128 == 0 &&
      ((pc.a | pc.b | pc.c) & 15u) == 0 && std::uint64_t(K) * N <= UINT32_MAX &&
      rwkv::vk::caps().vendor_id != 0x1002 && rwkv::vk::caps().shared_memory_bytes >= 30720u &&
      rwkv::vk::caps().max_wg_size_x >= 256) {
    const VkBool32 flags[] = {!transpose_b, pipe_rsq};
    constexpr VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
    const VkSpecializationInfo spec{2, entries, sizeof(flags), flags};
    pipe = rwkv::vk::get_pipeline("gemm_f16_coop_staged", kStagedGemm, std::size(kStagedGemm),
                                  sizeof(pc), true, &spec);
    gx = pc.N / 128;
  }
  if (!staged && !pipe.pipeline) switch (plan.kind) {
    case LinearPlan::Cm2_128x128_bk32: pipe = get_cm2_pipe(Cm2Tile::T128x128_bk32, transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_128x128:
      // FP32 vocabulary head. Cover 129..160 rows with one tile and
      // 161..192 with two shorter tiles. Keep each dot product intact.
      if (M > 128 && M <= 192 && transpose_b && out_f32 && !relu_sq &&
          K == 4096 && N == 65536 && splits == 1u) {
        constexpr std::uint32_t nt_f32 = nt | 1u;
        if (M <= 160 && rwkv::vk::caps().cm2_max_dim >= 160u) {
          gx = ceil_div_u32(pc.N, 96u);
          gy = 1u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_160x96Spv, nt_f32>("gemm_f16_cm2_160x96_nt_f32", pc);
        } else {
          gy = ceil_div_u32(pc.M, 96u);
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_96x128HeadSpv, nt_f32>("gemm_f16_cm2_96x128_head", pc);
        }
      } else if (M <= 256 && wide_key) {
        // FFN key. Above 224 rows, two row tiles of 86 column groups
        // keep the grid close to the 171 groups used for 129..224.
        constexpr std::uint32_t nt_relu_sq = nt | 4u;
        if (M > 224 && rwkv::vk::caps().cm2_max_dim >= 192u) {
          gx = ceil_div_u32(pc.N, 192u);
          gy = 2u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_128x192KeySpv, nt_relu_sq>("gemm_f16_cm2_128x192_key", pc);
          break;
        }
        gx = ceil_div_u32(pc.N, 96u);
        if (M > 192 && M <= 224 && rwkv::vk::caps().cm2_max_dim >= 224u) {
          gy = 1u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_224x96KeySpv, nt_relu_sq>("gemm_f16_cm2_224x96_key", pc);
        } else if (M > 160 && M <= 192 && rwkv::vk::caps().cm2_max_dim >= 192u) {
          gy = 1u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_192x96KeySpv, nt_relu_sq>("gemm_f16_cm2_192x96_key", pc);
        } else if (M > 128 && M <= 160 && rwkv::vk::caps().cm2_max_dim >= 160u) {
          // One row tile covers the batch and reads each weight just once.
          gy = 1u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_160x96Spv, nt_relu_sq>("gemm_f16_cm2_160x96_nt_f16_rsq", pc);
        } else {
          pipe = use_96_rows(pc.M)
              ? dynamic_cm2_pipe<kGemmF16Cm2_96x96Spv, nt_relu_sq>("gemm_f16_cm2_96x96_nt_f16_rsq", pc)
              : dynamic_cm2_pipe<kGemmF16Cm2_128x96Spv, nt_relu_sq>("gemm_f16_cm2_128x96_nt_f16_rsq", pc);
        }
      } else if (M == 256 && splits <= 2u && (wide_value || wide_attention || cached_value)) {
        // Two 128-row tiles and 43 column groups give 172 workgroups
        // with two splits. Keep the original BK=64 partition boundaries.
        gx = ceil_div_u32(pc.N, 96u);
        pipe = wide_value
            ? value_128x96()
            : dynamic_cm2_pipe<kGemmF16Cm2_128x96Spv, nt>("gemm_f16_cm2_128x96_nt_f16", pc);
      } else {
        pipe = get_cm2_pipe(Cm2Tile::T128x128, transpose_b, out_f32, pipe_rsq, pc);
      }
      break;
    case LinearPlan::Cm2_128x64:
      if (M < 256 && splits <= 2u && (wide_value || wide_attention || cached_value)) {
        if (M > 128 && splits == 2u && (wide_value || cached_value)) {
          gx = ceil_div_u32(pc.N, 96u);
          if (M <= 192) {
            pipe = wide_value
                ? dynamic_cm2_pipe<kGemmF16Cm2_96x96Spv>("gemm_f16_cm2_96x96_nn_f16", pc)
                : dynamic_cm2_pipe<kGemmF16Cm2_96x96Spv, nt>("gemm_f16_cm2_96x96_nt_f16", pc);
          } else {
            pipe = wide_value
                ? value_128x96()
                : dynamic_cm2_pipe<kGemmF16Cm2_128x96Spv, nt>("gemm_f16_cm2_128x96_nt_f16", pc);
          }
        } else if (cached_value && M > 128 && M <= 160 && splits == 1u) {
          gx = pc.N / 128u;
          gy = ceil_div_u32(pc.M, 32u);
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_32x128Bk128Spv, nt>("gemm_f16_cm2_32x128_bk128_nt_f16", pc);
        } else if (wide_value && splits == 1u &&
                   ((M > 128 && M <= 160) || (M > 192 && M <= 224))) {
          // Two full row tiles (64 or 96 rows each) leave 1..32 rows.
          // The 128 prefix groups and 32 tail groups write disjoint
          // rows and share the normal output barrier below.
          // Both FULL_VALUE_WEIGHT shaders require K=16384, N=4096
          // and one partition. Only the weight skips bounds checks.
          const bool short_prefix = M <= 160;
          auto prefix = pc;
          prefix.M = short_prefix ? 128u : 192u;
          const auto first = short_prefix
              ? dynamic_cm2_pipe<kGemmF16Cm2_64x64Bk128Spv>("gemm_f16_cm2_64x64_bk128_nn_f16", prefix)
              : dynamic_cm2_pipe<kGemmF16Cm2_96x64ValueFullSpv>("gemm_f16_cm2_96x64_value_full", prefix);
          rwkv::vk::dispatch_no_barrier(stream, first, &prefix, sizeof(prefix), pc.N / 64u, 2u, batches);

          pc.M -= prefix.M;
          pc.a += prefix.M * pc.K * sizeof(half);
          pc.c += prefix.M * pc.N * sizeof(half);
          gx = pc.N / 128u;
          gy = 1u;
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_32x128ValueSpv>("gemm_f16_cm2_32x128_value", pc);
        } else if (wide_value && M > 128 && splits == 1u) {
          // The remaining batches (161..192 and 225..255) use three
          // or four row tiles. Both shapes shift the final column tile.
          gx = ceil_div_u32(pc.N, 96u);
          gy = ceil_div_u32(pc.M, 64u);
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_64x96ValueTSpv>("gemm_f16_cm2_64x96_value_t", pc);
        } else if (wide_value && M >= 97 && M <= 128) {
          // Two 64-row tiles per partition. The single-partition
          // fallback keeps the previous 96-row shader.
          gx = ceil_div_u32(pc.N, 96u);
          gy = 2u;
          pipe = splits == 2u
              ? dynamic_cm2_pipe<kGemmF16Cm2_64x96ValueSplitTSpv>("gemm_f16_cm2_64x96_value_split_t", pc)
              : dynamic_cm2_pipe<kGemmF16Cm2_96x96Spv>("gemm_f16_cm2_96x96_nn_f16", pc);
        } else if (wide_value && M > 64 && M <= 96 && splits == 2u) {
          // Each 8192-wide partition reads whole 128 x 64 weight tiles.
          // Transpose the product on store to keep the FP32 plane layout.
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_96x64ValueSplitTSpv>("gemm_f16_cm2_96x64_value_split_t", pc);
        } else if (cached_value || (wide_attention && !use_96_rows(pc.M))) {
          // Both projections have K partitions divisible by 128.
          gx = ceil_div_u32(pc.N, 96u);
          gy = ceil_div_u32(pc.M, 64u);
          pipe = dynamic_cm2_pipe<kGemmF16Cm2_64x96Bk128Spv, nt>("gemm_f16_cm2_64x96_bk128_nt_f16", pc);
        } else if (use_96_rows(pc.M)) {
          // Attention uses one or two row tiles. The single-partition
          // KN value fallback at 65..96 rows keeps its sliced weight.
          pipe = wide_value
              ? dynamic_cm2_pipe<kGemmF16Cm2_96x64ValueSpv>("gemm_f16_cm2_96x64_value", pc)
              : dynamic_cm2_pipe<kGemmF16Cm2_96x64Bk128Spv, nt>("gemm_f16_cm2_96x64_bk128_nt_f16", pc);
        } else {
          pipe = get_cm2_pipe(Cm2Tile::T128x64, transpose_b, out_f32, pipe_rsq, pc);
        }
      } else {
        pipe = get_cm2_pipe(Cm2Tile::T128x64, transpose_b, out_f32, pipe_rsq, pc);
      }
      break;
    case LinearPlan::Cm2_64x64:        pipe = get_cm2_pipe(Cm2Tile::T64x64,        transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Cm2_64x128:
      if (M > 64 || !(wide_key || wide_attention || cached_value)) {
        pipe = get_cm2_pipe(Cm2Tile::T64x128, transpose_b, out_f32, pipe_rsq, pc);
        break;
      }
      // Above 48 rows, cover the FFN key with one 64-row tile to
      // avoid a second read of each weight. Smaller grids use 32 rows.
      if (M > 48 && wide_key) {
        gx = ceil_div_u32(pc.N, 96u);
        gy = 1u;
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_64x96Bk128Spv, nt | 4u>("gemm_f16_cm2_64x96_bk128_nt_f16_rsq", pc);
        break;
      }
      [[fallthrough]];
    case LinearPlan::Cm2_32x128: {
      // For K=4096 the planner splits 64 logical tiles into at most
      // four partitions. All starts and lengths are multiples of 128,
      // including the three-way case (22, 22 and 20 logical tiles).
      // The transposed FFN value uses one or two 8192-aligned partitions.
      if (M <= 64 && (wide_key || wide_attention || cached_value)) {
        gx = ceil_div_u32(pc.N, 96u);
        gy = ceil_div_u32(pc.M, 32u);
        pipe = wide_key
            ? dynamic_cm2_pipe<kGemmF16Cm2_32x96Bk128Spv, nt | 4u>("gemm_f16_cm2_32x96_bk128_nt_f16_rsq", pc)
            : dynamic_cm2_pipe<kGemmF16Cm2_32x96Bk128Spv, nt>("gemm_f16_cm2_32x96_bk128_nt_f16", pc);
        break;
      }
      const auto& caps = rwkv::vk::caps();
      // The final output holds K uint offsets until the FP32 partials
      // have consumed them. It has exactly 64 KiB at M=8. Check that
      // those bytes are disjoint from the input, including in-place calls.
      if (ffn == FfnDecode::SkipZero && !transpose_b && !out_f32 && !relu_sq && contiguous &&
          K == 16384 && N == 4096 && M >= 8 && M <= 32 && splits == 5u &&
          caps.coop_mat2 && caps.coop_f16 && caps.subgroup_size_control &&
          caps.shared_memory_bytes >= 16u * 1024u && ((pc.a | pc.b | pc.c) & 15ull) == 0 &&
          (pc.c + pc.K * sizeof(std::uint32_t) <= pc.a || pc.a + pc.M * pc.K * sizeof(half) <= pc.c)) {
        if (M <= 16) {
          static const auto offsets = rwkv::vk::get_pipeline(
              "ffn_value_offsets", kFfnValueOffsetsSpv, sizeof(kFfnValueOffsetsSpv) / sizeof(std::uint32_t),
              sizeof(GemmPC));
          rwkv::vk::dispatch(stream, offsets, &pc, sizeof(pc), pc.K / (4u * 64u), 1u, 1u);
          static const auto gather = rwkv::vk::get_pipeline(
              "gemm_f16_coop_nn_offsets", kGemmF16CoopNnOffsetsSpv,
              sizeof(kGemmF16CoopNnOffsetsSpv) / sizeof(std::uint32_t), sizeof(GemmPC), /*require_subgroup_32=*/true);
          pipe = gather;
        } else {
          static const auto offsets = rwkv::vk::get_pipeline(
              "ffn_value_offsets_32", kFfnValueOffsets32Spv, sizeof(kFfnValueOffsets32Spv) / sizeof(std::uint32_t),
              sizeof(GemmPC));
          rwkv::vk::dispatch(stream, offsets, &pc, sizeof(pc), pc.K / (2u * 32u), 1u, 1u);
          static const auto gather = rwkv::vk::get_pipeline(
              "gemm_f16_coop_nn_offsets_32", kGemmF16CoopNnOffsets32Spv,
              sizeof(kGemmF16CoopNnOffsets32Spv) / sizeof(std::uint32_t), sizeof(GemmPC), /*require_subgroup_32=*/true);
          pipe = gather;
        }
        gx = pc.N / 32u;
        gy = 1u;
      } else if (wide_value && M > 32 && M <= 64) {
        // One row tile consumes the weight once for both halves of M.
        gx = ceil_div_u32(pc.N, 64u);
        gy = 1u;
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_64x64Bk128Spv>("gemm_f16_cm2_64x64_bk128_nn_f16", pc);
      } else {
        pipe = get_cm2_pipe(Cm2Tile::T32x128, transpose_b, out_f32, pipe_rsq, pc);
      }
      break;
    }
    case LinearPlan::Cm2_32x64:        pipe = get_cm2_pipe(Cm2Tile::T32x64,        transpose_b, out_f32, pipe_rsq, pc); break;
    case LinearPlan::Coop128:     pipe = get_coop_pipe(CoopTile::T128x128, transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Coop64x128:  pipe = get_coop_pipe(CoopTile::T64x128,  transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Coop64:      pipe = get_coop_pipe(CoopTile::T64x64,   transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Tiled64:     pipe = get_tiled_pipe(2, transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Tiled32:     pipe = get_tiled_pipe(1, transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Tiled16:     pipe = get_tiled_pipe(0, transpose_b, out_f32, pipe_rsq); break;
    case LinearPlan::Gemv: {
      // Keep the original Split-K boundaries and reduction. One subgroup
      // packs one row independently, even in a partially filled batch.
      const auto& caps = rwkv::vk::caps();
      if (ffn == FfnDecode::SkipZero && !transpose_b && !out_f32 && !relu_sq && contiguous &&
          K == 16384 && N == 4096 && M <= 7 && (splits == 32u || splits == 8u) &&
          (pc.b & 7ull) == 0 && caps.coop_mat2 && caps.subgroup_ballot &&
          caps.subgroup_size_control && caps.subgroup_size == 32u) {
        static const auto compact = rwkv::vk::get_pipeline(
            "gemv_f16_kn_compact", kGemvF16KnCompactSpv, sizeof(kGemvF16KnCompactSpv) / sizeof(std::uint32_t),
            sizeof(GemmPC), /*require_subgroup_32=*/true);
        pipe = compact;
        gx = pc.N / (32u * 4u);
        gy = pc.M;
      } else {
        pipe = get_gemv_pipe(transpose_b, out_f32, plan.m1, pipe_rsq);
      }
      break;
    }
  }

  const std::uint32_t gz = (splits > 1u) ? splits : static_cast<std::uint32_t>(batches);
  if (!staged) {
    const auto submit = emit_barrier || splits > 1u ? rwkv::vk::dispatch : rwkv::vk::dispatch_no_barrier;
    submit(stream, pipe, &pc, sizeof(pc), gx, gy, gz);
  }

  // Only decode TimeMix supports the five- and six-plane KN reductions.
  if (deferred && (deferred->planes == splits || deferred->planes == 0u) &&
      (splits == 2u || splits == 4u || ((splits == 5u || splits == 6u) && !transpose_b)) &&
      contiguous && !out_f32 && !relu_sq &&
      (N & 3) == 0 && (pc.c & 15ull) == 0) {
    deferred->planes = splits;
    deferred->address = partial_addr;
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
std::size_t rwkv7_vk_linear_f16_splitk_bytes(
    int M, int K, int N, bool transpose_b, FfnDecode ffn) {
  if (M <= 0 || K <= 0 || N <= 0) return 0u;
  const LinearPlan plan = make_linear_plan(M, K, N, transpose_b, true, ffn == FfnDecode::SmallDense);
  const std::uint32_t splits = compute_splits(plan, 1, M, K, N, plan.max_partial_bytes, ffn != FfnDecode::None);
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
    void* workspace, std::size_t workspace_bytes, half* y, SplitKResidual* deferred, FfnDecode ffn) {
  if (deferred) deferred->address = 0;
  dispatch_gemm_f16_strided(
      stream, 1, M, K, N, x, weight, transpose_b,
      0, 0, 0, K, transpose_b ? K : N, N, y, /*out_f32=*/false,
      workspace, workspace_bytes, /*emit_barrier=*/true, /*relu_sq=*/false, /*force_no_split=*/false, deferred, ffn);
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

static void dispatch_wagv_rank_in_coop(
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
  const auto& caps = rwkv::vk::caps();
  const bool tall = use_cm2 && M > 192 && M <= 256 && K >= 3072 && K % 256 == 0;
  bool staged = caps.coop_f16 && K >= 1024 &&
                (M <= 64 || (use_cm2 && M <= 256 && compact_width(K))) &&
                (K < 3072 || (use_cm2 && K <= 4096)) &&
                K % 256 == 0 && columns <= caps.max_wg_count[0];
  for (std::uint32_t g = 0; staged && g < groups; ++g) {
    staged = params.R[g] % 32 == 0 && ((params.x[g] | params.wt[g]) & 15u) == 0 &&
             std::uint64_t(params.R[g]) * K <= UINT32_MAX;
  }

  std::uint32_t splits = 1u;
  if (workspace != nullptr && workspace_bytes > 0u && K >= 512 && active_wgs > 0u) {
    // A grid of 18..52 workgroups leaves most of a large GPU idle.
    // The workspace bound below also covers the borrowed FFN buffer.
    // Keep the original RDNA reduction boundaries. Eight planes
    // change cancellation results on RADV for the 2560-wide rank input.
    const bool eight_planes = staged && caps.vendor_id != 0x1002 &&
                              (active_wgs <= 64 || (M > 64 && active_wgs <= 224));
    const bool low_cu_igpu = !caps.discrete && caps.sm_count > 0u && caps.sm_count < 12u;
    const std::uint32_t split_lo = low_cu_igpu ? std::max(8u, caps.sm_count * 4u) : 20u;
    const std::uint32_t split_hi = low_cu_igpu ? std::max(16u, caps.sm_count * 8u) : 40u;
    const std::uint32_t target = (!caps.discrete && (staged || low_cu_igpu))
        ? (active_wgs < split_lo ? 4u : active_wgs < split_hi ? 2u : 1u) :
        eight_planes ? 8u :
        tall && active_wgs <= 224u ? 4u :
        (active_wgs < 64u || (use_cm2 && active_wgs < 96u && M <= 128)) ? 4u :
        active_wgs < 160u ? 2u : 1u;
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

  // Only use a wider K tile when each partition contains whole tiles.
  // On narrower models the 32-column grid keeps more workgroups active
  // when the workspace schedule drops to two splits above 128 rows.
  const bool wide_rank = M >= 16 && M <= 256 && (M <= 128 || K >= 3072);
  staged = staged && splits > 1 && K % (32u * splits) == 0;
  const bool tall_split = tall && splits > 1u;
  const bool bk128 = !staged && !tall_split && use_cm2 && K >= 2048 && wide_rank && K % (128u * splits) == 0u &&
                     rwkv::vk::caps().cm2_max_wg_size >= 256u;
  rwkv::vk::PipelineHandle pipe{};
  if (staged) {
    pipe = rwkv::vk::get_pipeline("linear_wagv_rank_in_split", kRankInSplit, std::size(kRankInSplit),
                                  sizeof(params), true);
  } else if (tall_split) {
    pipe = rwkv::vk::get_pipeline("linear_wagv_rank_in_cm2_tall", kRankInTall, std::size(kRankInTall),
                                  sizeof(params));
  } else {
    pipe = use_cm2 ? get_rank_in_cm2_pipe(splits == 1u && use_preact, bk128, K)
                   : get_rank_in_coop_pipe(splits == 1u && use_preact);
  }
  // Only the physical grid uses the wider columns. Recompute the
  // ceiling per group because each rank can end on a partial tile.
  if (bk128) {
    columns = 0u;
    for (std::uint32_t g = 0u; g < groups; ++g) {
      columns += ceil_div_u32(params.R[g], 64u);
    }
  }
  const bool compact = staged || (use_cm2 && columns <= caps.max_wg_count[0]);
  const std::uint32_t gx = compact ? columns : ceil_div_u32(Rmax, bk128 ? 64u : 32u);
  const std::uint32_t gz = compact ? splits : groups * splits;
  const auto submit = deferred && splits > 1u ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
  submit(stream, pipe, &params, sizeof(params), gx, tall_split ? ceil_div_u32(params.M, 64u) : gy, gz);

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
    void* workspace, std::size_t workspace_bytes, RkvBarrier barrier) {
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
    const auto& c = rwkv::vk::caps();
    const std::uint32_t sg = c.supports_subgroup_32() ? 32u : (c.subgroup_size ? c.subgroup_size : 32u);
    const std::uint32_t num_sg = std::max(1u, 128u / sg);
    const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), num_sg);
    const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), m1 ? 1u : 4u);
    const auto submit = barrier == RkvBarrier::DeferOutput ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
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
    // 64-column RKV tiles already expose 96..132 independent groups
    // across the three projections. Write the final half values directly.
    const bool direct = M <= 64 && K == N && K % 256 == 0 && compact_width(pc.K);
    if (!direct && workspace != nullptr && workspace_bytes > 0u && K >= 512 && base_wgs < target_wgs) {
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
    // Plan splits on the original grid. The physical tiles below
    // change only how work is distributed across M and N.
    auto physical_gx = gx;
    auto physical_gy = gy;
    rwkv::vk::PipelineHandle pipe{};
    const bool aligned = K == N && K % 256 == 0 && K >= 2048 &&
        ((pc.x[0] | pc.x[1] | pc.x[2] | pc.w[0] | pc.w[1] | pc.w[2]) & 15u) == 0;
    const bool narrow = aligned && compact_width(pc.K);
    if (narrow && direct) {
      physical_gx = pc.N / 64u;
      pipe = M <= 32
          ? dynamic_cm2_pipe<kAligned3way_32x64>("gemm_f16_cm2_aligned_3way_32x64", pc)
          : dynamic_cm2_pipe<kAligned3way_64x64_t>("gemm_f16_cm2_aligned_3way_64x64_t", pc);
    } else if (narrow && use_96_rows(pc.M)) {
      pipe = dynamic_cm2_pipe<kAligned3way_96x128_t>("gemm_f16_cm2_aligned_3way_96x128_t", pc);
    } else if (narrow && M > 96) {
      pipe = dynamic_cm2_pipe<kAligned3way_128x128_t>("gemm_f16_cm2_aligned_3way_128x128_t", pc);
    } else if (aligned && M == 128 && splits == 1u && 3u * ceil_div_u32(pc.N, 96u) <= kCm2Wave) {
      physical_gx = ceil_div_u32(pc.N, 96u);
      pipe = dynamic_cm2_pipe<kAligned3way_128x96>("gemm_f16_cm2_aligned_3way_128x96", pc);
    } else if (M <= 32 && K == 4096 && N == 4096) {
      physical_gx = ceil_div_u32(pc.N, 96u);
      pipe = dynamic_cm2_pipe<kGemmF16Cm2_3Way32x96Bk128Spv>("gemm_f16_cm2_3way_32x96_bk128", pc);
    } else if (M > 128 && K == 4096 && N == 4096 && splits == 1u && caps.cm2_max_dim >= 160u) {
      if (M <= 160) {
        // One row tile per projection reads each weight once.
        physical_gx = ceil_div_u32(pc.N, 96u);
        physical_gy = 1u;
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_3Way160x96Spv>("gemm_f16_cm2_3way_160x96", pc);
      } else {
        physical_gx = ceil_div_u32(pc.N, 160u);
        pipe = use_96_rows(pc.M)
            ? dynamic_cm2_pipe<kGemmF16Cm2_3Way96x160Spv>("gemm_f16_cm2_3way_96x160", pc)
            : dynamic_cm2_pipe<kGemmF16Cm2_3Way128x160Spv>("gemm_f16_cm2_3way_128x160", pc);
      }
    } else if (M > 32 && K == 4096 && N == 4096) {
      physical_gx = ceil_div_u32(pc.N, 96u);
      if (M <= 64) {
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_3Way64x96Spv>("gemm_f16_cm2_3way_64x96", pc);
      } else if (use_96_rows(pc.M)) {
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_3Way96x96Spv>("gemm_f16_cm2_3way_96x96", pc);
      } else {
        pipe = dynamic_cm2_pipe<kGemmF16Cm2_3Way128x96Spv>("gemm_f16_cm2_3way_128x96", pc);
      }
    } else {
      pipe = get_cm2_3way_pipe(tile, pc);
    }
    const auto multiply = splits == 1u && barrier == RkvBarrier::DeferOutput
        ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
    multiply(stream, pipe, &pc, sizeof(pc), physical_gx, physical_gy, 3u * splits);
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
      const auto submit = barrier != RkvBarrier::Full ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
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
  if (dispatch_staged_nk(stream, pc, 3, false, true)) return;
  const auto pipe = get_coop_nt_3way_pipe();
  const std::uint32_t gx = ceil_div_u32(static_cast<std::uint32_t>(N), 64u);
  const std::uint32_t gy = ceil_div_u32(static_cast<std::uint32_t>(M), 64u);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 3u);
}

static bool use_rank_b8(DecodeProjection projection, std::uint32_t rows, std::uint32_t channels) {
  if (projection != DecodeProjection::PackedGemm || rows != 8 || channels != 4096) return false;
  const auto& caps = rwkv::vk::caps();
  return caps.coop_mat2 && caps.cm2_max_wg_size >= 256 &&
         caps.subgroup_size == 32 && caps.subgroup_size_control && caps.subgroup_arithmetic;
}

static void dispatch_rank_in_tiled(cudaStream_t stream, const RankInParams& params) {
  auto& pipe = pipe_cache().rank_in_tiled;
  if (!pipe.pipeline)
    pipe = rwkv::vk::get_pipeline("linear_wagv_rank_in_tiled", kRankInTiledSpv,
                                  std::size(kRankInTiledSpv), kRankInGemvBytes);
  const auto rank = *std::max_element(std::begin(params.R), std::end(params.R));
  rwkv::vk::dispatch(stream, pipe, &params, kRankInGemvBytes, ceil_div_u32(rank, 32),
                     ceil_div_u32(params.M, 32), params.R[3] ? 4 : 3);
}

static void dispatch_rank_in_gemv(cudaStream_t stream, const RankInParams& params, int total_R,
                                  DecodeProjection projection) {
  const auto& caps = rwkv::vk::caps();
  const bool small = projection != DecodeProjection::PackedGemm && params.M >= 5 && params.M <= 15 &&
      params.K >= 2048 && params.K % 256 == 0 && caps.coop_mat2 && caps.subgroup_size == 32 &&
      caps.subgroup_size_control && caps.subgroup_arithmetic;
  if ((small || use_rank_b8(projection, params.M, params.K)) && total_R <= 4 * 512) {
    std::uint64_t addresses = 0;
    for (int i = 0; i < 4; ++i) addresses |= params.x[i] | params.wt[i];
    if ((addresses & 15u) == 0) {
      static const auto b8 = rwkv::vk::get_pipeline(
          "linear_wagv_rank_in_b8", kRankInB8Spv, std::size(kRankInB8Spv), kRankInGemvBytes, true);
      rwkv::vk::dispatch(stream, b8, &params, kRankInGemvBytes,
                         total_R, ceil_div_u32(params.M, 4u), 1u);
      return;
    }
  }
  const bool m1 = params.M == 1;
  const auto pipe = get_rank_in_pipe(m1);
  const auto sg = rwkv::vk::caps().subgroup_size;
  const auto num_sg = rank_in_workgroup_size() / (sg ? sg : 32u);
  const auto gx = ceil_div_u32(static_cast<std::uint32_t>(total_R), num_sg);
  const auto gy = ceil_div_u32(params.M, m1 ? 1u : 4u);
  rwkv::vk::dispatch(stream, pipe, &params, kRankInGemvBytes, gx, gy, 1u);
}

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1,
    bool /*coop_f16*/, bool preact, void* workspace, std::size_t workspace_bytes,
    DeferredRankIn* deferred, DecodeProjection projection) {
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
          stream, params, 3u, M, K, Rmax, preact,
          workspace, workspace_bytes, /*use_cm2=*/true, deferred);
    } else if (rwkv::vk::caps().coop_f16 &&
               M >= (rwkv::vk::caps().max_push_constant_size >= sizeof(RankOutParams) ? 16 : 48)) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg}));
      dispatch_wagv_rank_in_coop(
          stream, params, 3u, M, K, Rmax, preact,
          workspace, workspace_bytes, /*use_cm2=*/false);
    } else if (preact && K % 8 == 0 && rwkv::vk::caps().tiled_tier3()) {
      dispatch_rank_in_tiled(stream, params);
    } else {
      dispatch_rank_in_gemv(stream, params, total_R, projection);
    }
  }
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1,
    bool /*verify4*/, bool /*coop_f16*/, bool preact, void* workspace, std::size_t workspace_bytes,
    DeferredRankIn* deferred, DecodeProjection projection) {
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
          stream, params, 4u, M, K, Rmax, preact,
          workspace, workspace_bytes, /*use_cm2=*/true, deferred);
    } else if (rwkv::vk::caps().coop_f16 &&
               M >= (rwkv::vk::caps().max_push_constant_size >= sizeof(RankOutParams) ? 16 : 48)) {
      const std::uint32_t Rmax = static_cast<std::uint32_t>(std::max({Rw, Ra, Rg, Rv}));
      dispatch_wagv_rank_in_coop(
          stream, params, 4u, M, K, Rmax, preact,
          workspace, workspace_bytes, /*use_cm2=*/false);
    } else if (preact && K % 8 == 0 && rwkv::vk::caps().tiled_tier3()) {
      dispatch_rank_in_tiled(stream, params);
    } else {
      dispatch_rank_in_gemv(stream, params, total_R, projection);
    }
  }
}

static void dispatch_rank_out(cudaStream_t stream, const RankOutParams& params,
                              std::uint32_t groups, bool preact, DecodeProjection projection) {
  const auto M = params.M, C = params.C;
  const auto& caps = rwkv::vk::caps();
  if (preact && caps.tiled_tier3() &&
      std::all_of(params.K, params.K + groups, [](auto k) { return k % 8 == 0; })) {
    auto& pipe = pipe_cache().rank_out_tiled;
    if (!pipe.pipeline)
      pipe = rwkv::vk::get_pipeline("linear_wagv_rank_out_tiled", kRankOutTiledSpv,
                                    std::size(kRankOutTiledSpv), sizeof(PtrPC));
    const PtrPC pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), ceil_div_u32(C, 32), ceil_div_u32(M, 32), groups);
    return;
  }
  const bool batch8 = use_rank_b8(projection, M, C);
  const bool apple_wide = caps.apple_tier3() && M > 1 && M <= 32;
  const bool pair = !apple_wide && ((M < 8 && caps.coop_mat2) || batch8);
  const bool preactivated_small =
      (lr_cm2_enabled() || (caps.coop_f16 && caps.max_push_constant_size >= sizeof(params))) &&
      preact && M >= 16 && M < 48;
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
  // Reuse each weight across eight rows without rounding the activation
  // or changing the short-rank shuffle tree. Keep partial tiles on GEMV.
  if (caps.tiled_tier3() && !preact && direct && M >= 16 && M <= 32 && M % 8 == 0 &&
      C % 32 == 0 && C <= UINT32_MAX / M && C / 32 <= caps.max_wg_count[0] &&
      caps.max_wg_size_x >= 256 &&
      caps.subgroup_arithmetic && caps.subgroup_shuffle && aligned() &&
      std::all_of(params.K, params.K + groups, [](auto k) { return k && k <= 256; })) {
    auto& rows = pipe_cache().rank_out_rows;
    if (!rows.pipeline)
      rows = rwkv::vk::get_pipeline("linear_wagv_rank_out_rows", kRankOutRowsSpv,
                                    std::size(kRankOutRowsSpv), sizeof(params), true);
    rwkv::vk::dispatch(stream, rows, &params, sizeof(params), C / 32, M / 8, groups);
    return;
  }
  // For the 7.2B ranks, put the long gate first and use 128-wide
  // K steps. Every group still writes its own output plane.
  if (M >= 33u && M <= 64u && C == 4096u && preact && direct && lr_cm2_enabled() &&
      caps.cm2_max_wg_size >= 128u && caps.cm2_max_dim >= 128u &&
      params.K[0] == 128u && params.K[1] == 128u && params.K[2] == 480u &&
      (groups == 3u || params.K[3] == 96u) && aligned()) {
    static const auto gate = rwkv::vk::get_pipeline(
        "linear_wagv_rank_out_cm2_32x64_gate480", kLinearWagvRankOutCm2Gate480Spv,
        sizeof(kLinearWagvRankOutCm2Gate480Spv) / sizeof(std::uint32_t), sizeof(params));
    rwkv::vk::dispatch(stream, gate, &params, sizeof(params), C / 64u, 2u, groups);
    return;
  }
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
  } else if (preactivated_small && lr_cm2_enabled()) {
    pipe = get_rank_out_cm2_pipe(direct);
    gx = ceil_div_u32(C, 64u);
    gy = ceil_div_u32(M, 32u);
  } else if (coop || preactivated_small) {
    const bool full = M % 64u == 0 && C % 64u == 0 && aligned();
    pipe = get_rank_out_coop_pipe(preact, direct, full);
    gx = ceil_div_u32(C, 64u);
    gy = ceil_div_u32(M, 64u);
  } else if ((apple_wide ||
              ((M >= (caps.coop_mat2 ? 9u : 4u) || (M >= 2 && C >= 2048 && caps.coop_mat2)) && M <= 15)) &&
             direct && C % 32u == 0 && caps.supports_subgroup_32() &&
             C / (pair ? 16u : 32u) <= caps.max_wg_count[0] && aligned() &&
             std::all_of(params.K, params.K + groups, [](auto k) { return k && k <= 512; }) &&
             std::any_of(params.K, params.K + groups, [](auto k) { return k > 128; })) {
    // Two columns per subgroup keep small batches busy. Short ranks
    // always cover 32 columns and discard any excess groups before loading.
    // The transposed shared-memory layout also works for four columns
    // on Apple. The two-column variant is used only on CM2.
    const bool transposed = batch8 || apple_wide;
    std::uint32_t cols = pair ? 2u : 4u;
    auto& wide = transposed ? pipe_cache().rank_out_b8 : pipe_cache().rank_out_wide[pair];
    if (wide.pipeline == VK_NULL_HANDLE) {
      VkSpecializationMapEntry entry{};
      const auto spec = make_uint_spec(&cols, &entry);
      wide = rwkv::vk::get_pipeline(
          transposed ? "linear_wagv_rank_out_b8" : pair ? "linear_wagv_rank_out_pair" : "linear_wagv_rank_out_wide",
          transposed ? kRankOutB8Spv : kRankOutWideSpv,
          transposed ? std::size(kRankOutB8Spv) : std::size(kRankOutWideSpv), sizeof(params),
          /*require_subgroup_32=*/true, &spec);
    }
    pipe = wide;
    gx = C / (8u * cols);
    gy = ceil_div_u32(M, 4u);
  } else {
    const bool m1 = (M == 1);
    pipe = get_rank_out_pipe(m1, direct);
    const auto num_sg = std::max(1u, 256u / (caps.supports_subgroup_32() || !caps.subgroup_size ? 32u : caps.subgroup_size));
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
    half* w, half* a, half* g, bool /*coop_f16*/, bool preact,
    DecodeProjection projection) {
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

  dispatch_rank_out(stream, params, 3u, preact, projection);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool /*wave64*/, bool /*coop_f16*/, bool preact,
    DecodeProjection projection) {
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

  dispatch_rank_out(stream, params, 4u, preact, projection);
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

// Helper for dispatch.cpp fallback activation before GEMM.
void rwkv7_vk_act_f16_launch(
    cudaStream_t stream, const half* x, half* y, std::uint64_t n, int act) {
  dispatch_act_f16(stream, x, y, n, act);
}
