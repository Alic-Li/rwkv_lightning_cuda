#include "rwkv/vulkan/metal_matmul.hpp"
#include "rwkv/runtime/quantized_workspace.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <stdexcept>

namespace {

static const std::uint32_t kW8a16GemvSpv[] = {
#include "w8a16_gemv.spv.inc"
};
static const std::uint32_t kW8a16GemvTailSpv[] = {
#include "w8a16_gemv_tail.spv.inc"
};

static const std::uint32_t kW8a16GemvFourColsSpv[] = {
#include "w8a16_gemv_four_cols.spv.inc"
};
static const std::uint32_t kW8a16GemvFourColsTailSpv[] = {
#include "w8a16_gemv_four_cols_tail.spv.inc"
};

static const std::uint32_t kW8a16GemmSpv[] = {
#include "w8a16_gemm.spv.inc"
};
static const std::uint32_t kW8a16Gemm16x64Spv[] = {
#include "w8a16_gemm_16x64.spv.inc"
};
static const std::uint32_t kW8a16Gemm32x64Spv[] = {
#include "w8a16_gemm_32x64.spv.inc"
};

static const std::uint32_t kBlocked8[] = {
#include "w8a16_blocked_8.spv.inc"
};
static const std::uint32_t kBlocked12[] = {
#include "w8a16_blocked_12.spv.inc"
};
static const std::uint32_t kBlocked16[] = {
#include "w8a16_blocked_16.spv.inc"
};
static const std::uint32_t kBlocked24[] = {
#include "w8a16_blocked_24.spv.inc"
};
static const std::uint32_t kBlocked32[] = {
#include "w8a16_blocked_32.spv.inc"
};
static const std::uint32_t kBlocked40[] = {
#include "w8a16_blocked_40.spv.inc"
};
static const std::uint32_t kBlocked48[] = {
#include "w8a16_blocked_48.spv.inc"
};
static const std::uint32_t kBlocked64[] = {
#include "w8a16_blocked_64.spv.inc"
};

#ifdef RWKV_VK14_SHADERS
static const std::uint32_t kBlocked64Vk14[] = {
#include "w8a16_blocked_64_vk14.spv.inc"
};
#endif

struct BlockedTile {
  std::uint32_t rows;
  const std::uint32_t* code;
  std::size_t words;
  const char* name;
};

constexpr BlockedTile kBlockedTiles[] = {
    {8, kBlocked8, std::size(kBlocked8), "w8a16_blocked_8"},
    {12, kBlocked12, std::size(kBlocked12), "w8a16_blocked_12"},
    {16, kBlocked16, std::size(kBlocked16), "w8a16_blocked_16"},
    {24, kBlocked24, std::size(kBlocked24), "w8a16_blocked_24"},
    {32, kBlocked32, std::size(kBlocked32), "w8a16_blocked_32"},
    {40, kBlocked40, std::size(kBlocked40), "w8a16_blocked_40"},
    {48, kBlocked48, std::size(kBlocked48), "w8a16_blocked_48"},
    {64, kBlocked64, std::size(kBlocked64), "w8a16_blocked_64"},
};

static const std::uint32_t kW8a16GemmCoopSpv[] = {
#include "w8a16_gemm_coop.spv.inc"
};

static const std::uint32_t kWide128[] = {
#include "w8a16_wide128.spv.inc"
};
static const std::uint32_t kWide16[] = {
#include "w8a16_wide16.spv.inc"
};
static const std::uint32_t kWide32[] = {
#include "w8a16_wide32.spv.inc"
};
static const std::uint32_t kSquare64[] = {
#include "w8a16_square64.spv.inc"
};
static const std::uint32_t kWide64[] = {
#include "w8a16_wide64.spv.inc"
};
static const std::uint32_t kWide96[] = {
#include "w8a16_wide96.spv.inc"
};

static const std::uint32_t kBandsSpv[] = {
#include "w8a16_gemm_coop_bands.spv.inc"
};
static const std::uint32_t kBandsTailSpv[] = {
#include "w8a16_gemm_coop_bands_tail.spv.inc"
};
static const std::uint32_t kBands3WaySpv[] = {
#include "w8a16_gemm_coop_bands_3way.spv.inc"
};
static const std::uint32_t kBands3WayTailSpv[] = {
#include "w8a16_gemm_coop_bands_3way_tail.spv.inc"
};
static const std::uint32_t kTall96Spv[] = {
#include "w8a16_gemm_coop_tall96.spv.inc"
};
static const std::uint32_t kTall96RkvSpv[] = {
#include "w8a16_gemm_coop_tall96_3way.spv.inc"
};
static const std::uint32_t kSingle64Spv[] = {
#include "w8a16_gemm_coop_single64.spv.inc"
};
static const std::uint32_t kSingle64TailSpv[] = {
#include "w8a16_gemm_coop_single64_tail.spv.inc"
};
static const std::uint32_t kSingle64RkvSpv[] = {
#include "w8a16_gemm_coop_single64_3way.spv.inc"
};
static const std::uint32_t kSingle64RkvTailSpv[] = {
#include "w8a16_gemm_coop_single64_3way_tail.spv.inc"
};
static const std::uint32_t kTwoSubgroupSpv[] = {
#include "w8a16_gemm_coop_16x32.spv.inc"
};
static const std::uint32_t kTwoSubgroupTailSpv[] = {
#include "w8a16_gemm_coop_16x32_tail.spv.inc"
};
static const std::uint32_t kTwoSubgroup3WayTailSpv[] = {
#include "w8a16_gemm_coop_16x32_3way_tail.spv.inc"
};
static const std::uint32_t kTwoSubgroup3WaySpv[] = {
#include "w8a16_gemm_coop_16x32_3way.spv.inc"
};
static const std::uint32_t kThreeBandsSpv[] = {
#include "w8a16_gemm_coop_48x32_tail.spv.inc"
};
static const std::uint32_t kThreeBands3WaySpv[] = {
#include "w8a16_gemm_coop_48x32_3way_tail.spv.inc"
};
static const std::uint32_t kNarrowSpv[] = {
#include "w8a16_gemm_coop_narrow.spv.inc"
};
static const std::uint32_t kNarrowTailSpv[] = {
#include "w8a16_gemm_coop_narrow_tail.spv.inc"
};
static const std::uint32_t kNarrow3WaySpv[] = {
#include "w8a16_gemm_coop_narrow_3way.spv.inc"
};
static const std::uint32_t kNarrow3WayTailSpv[] = {
#include "w8a16_gemm_coop_narrow_3way_tail.spv.inc"
};

static const std::uint32_t kW8a16GemmCoopSmallSpv[] = {
#include "w8a16_gemm_coop_small.spv.inc"
};

static const std::uint32_t kW8a16GemmCoop64x64Spv[] = {
#include "w8a16_gemm_coop_64x64.spv.inc"
};

static const std::uint32_t kW8a16GemmCoop3WaySpv[] = {
#include "w8a16_gemm_coop_3way.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_32x64Spv[] = {
#include "w8a16_gemm_cm2_32x64.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_64x64Spv[] = {
#include "w8a16_gemm_cm2_64x64.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_64x128Spv[] = {
#include "w8a16_gemm_cm2_64x128.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_128x128Spv[] = {
#include "w8a16_gemm_cm2_128x128.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_3Way_32x64Spv[] = {
#include "w8a16_gemm_cm2_3way_32x64.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_3Way_64x64Spv[] = {
#include "w8a16_gemm_cm2_3way_64x64.spv.inc"
};

static const std::uint32_t kW8a16GemmCm2_3Way_64x128Spv[] = {
#include "w8a16_gemm_cm2_3way_64x128.spv.inc"
};

static const std::uint32_t kW8a16Gemv3WaySpv[] = {
#include "w8a16_gemv_3way.spv.inc"
};

static const std::uint32_t kW8a16DequantNkSpv[] = {
#include "w8a16_dequant_nk.spv.inc"
};

static const std::uint32_t kW8a16ScaleF32ToF16Spv[] = {
#include "w8a16_scale_f32_to_f16.spv.inc"
};

static const std::uint32_t kQuantReduceSpv[] = {
#include "quant_reduce.spv.inc"
};

static const std::uint32_t kQuantReduceRkvSpv[] = {
#include "quant_reduce_rkv.spv.inc"
};

struct W8LinearPC {
  std::uint64_t x;
  std::uint64_t q;
  std::uint64_t scales;
  std::uint64_t y;
  std::uint64_t partial;
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
  std::uint32_t kn;
  std::uint32_t splits;
};
static_assert(sizeof(W8LinearPC) == 64 && sizeof(W8LinearPC) <= 128,
              "W8LinearPC must fit in push constants");

struct W8Rkv3WayPC {
  std::uint64_t x[3];
  std::uint64_t q[3];
  std::uint64_t scales[3];
  std::uint64_t y[3];
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t N;
  std::uint32_t splits;
};
static_assert(sizeof(W8Rkv3WayPC) == 112 && sizeof(W8Rkv3WayPC) <= 128,
              "W8Rkv3WayPC must fit in push constants");

struct BlockedPC {
  W8Rkv3WayPC projections;
  std::uint64_t partial;
};
static_assert(sizeof(BlockedPC) == 120);

struct W8DequantNkPC {
  std::uint64_t q;
  std::uint64_t scales;
  std::uint64_t out_f16;
  std::uint32_t K;
  std::uint32_t N;
};
static_assert(sizeof(W8DequantNkPC) == 32 && sizeof(W8DequantNkPC) <= 128,
              "W8DequantNkPC must fit in push constants");

struct W8ScalePC {
  std::uint64_t in_f32;
  std::uint64_t scales;
  std::uint64_t out_f16;
  std::uint32_t M;
  std::uint32_t N;
};
static_assert(sizeof(W8ScalePC) == 32 && sizeof(W8ScalePC) <= 128,
              "W8ScalePC must fit in push constants");

struct QuantReducePC {
  std::uint64_t partial;
  std::uint64_t y;
  std::uint64_t count;
  std::uint32_t splits;
  std::uint32_t pad;
};
static_assert(sizeof(QuantReducePC) == 32 && sizeof(QuantReducePC) <= 128,
              "QuantReducePC must fit in push constants");

inline int ceil_div(int x, int y) { return x / y + (x % y != 0); }

inline std::uint32_t grid_1d(std::uint64_t items, std::uint32_t block_size) {
  const std::uint64_t blocks = (items + block_size - 1) / block_size;
  const std::uint32_t max_gx = rwkv::vk::caps().max_wg_count[0];
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(blocks, max_gx));
}

struct QuantPipeCache {
  int device = -1;
  rwkv::vk::PipelineHandle blocked[std::size(kBlockedTiles) + 1][2][2]{};
  rwkv::vk::PipelineHandle paired[3][2][2]{};       // [linear, relu_sq, four columns][tail rows][tail K]
  rwkv::vk::PipelineHandle gemv[2][2][2]{};          // [m_rows_1][kn][relu_sq]
  rwkv::vk::PipelineHandle gemm[3][2]{};             // [0=16x64,1=32x64,2=64x64][relu_sq] non-coop fallback
  rwkv::vk::PipelineHandle gemm_coop[2][2]{};        // [kn][relu_sq] 64x128
  rwkv::vk::PipelineHandle wide[6][2][2]{};  // [tile][kn][relu_sq]
  // [16, 32, 48, two 64s, single 64, 96][linear, relu_sq, RKV][tail]
  rwkv::vk::PipelineHandle narrow[6][3][2]{};
  rwkv::vk::PipelineHandle gemm_coop_small[2][2]{};  // [kn][relu_sq] 32x64
  rwkv::vk::PipelineHandle gemm_coop_64x64[2][2]{};  // [kn][relu_sq] 64x64
  rwkv::vk::PipelineHandle gemm_coop_3way{};         // 64x64 NK 3-way RKV
  rwkv::vk::PipelineHandle gemm_cm2[4][2][2]{};      // [mode: 0=32x64,1=64x64,2=64x128,3=128x128][kn][relu_sq]
  rwkv::vk::PipelineHandle gemm_cm2_3way[3]{};       // [mode: 0=32x64,1=64x64,2=64x128] NK 3-way RKV
  rwkv::vk::PipelineHandle gemv_3way[2]{};           // [m_rows_1] NK 3-way RKV
  rwkv::vk::PipelineHandle unpack_nk{};
  rwkv::vk::PipelineHandle scale_f32_to_f16{};
  rwkv::vk::PipelineHandle reduce_rkv{};
  rwkv::vk::PipelineHandle reduce[2]{};              // [relu_sq]
};

QuantPipeCache& pipe_cache() {
  static QuantPipeCache cache;
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (cache.device != dev) {
    cache = QuantPipeCache{};
    cache.device = dev;
  }
  return cache;
}

rwkv::vk::PipelineHandle get_paired_pipe(bool relu_sq, bool four_cols, bool tail, bool partial_stripe) {
  auto& slot = pipe_cache().paired[four_cols ? 2 : int(relu_sq)][tail][partial_stripe];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 data[] = {relu_sq, VK_TRUE, partial_stripe};
    const VkSpecializationMapEntry entries[] = {
        {2, 0, sizeof(VkBool32)}, {3, sizeof(VkBool32), sizeof(VkBool32)},
        {4, 2 * sizeof(VkBool32), sizeof(VkBool32)}};
    const VkSpecializationInfo spec{3, entries, sizeof(data), data};
    const auto create = [&](const char* name, const auto& spv) {
      return rwkv::vk::get_pipeline(name, spv, sizeof(spv) / sizeof(std::uint32_t),
                                    sizeof(W8LinearPC), true, &spec);
    };
    if (four_cols) {
      slot = tail ? create("w8_four_cols_tail", kW8a16GemvFourColsTailSpv)
                  : create("w8_four_cols", kW8a16GemvFourColsSpv);
    } else {
      slot = tail ? create(relu_sq ? "w8_paired_tail_rsq" : "w8_paired_tail", kW8a16GemvTailSpv)
                  : create(relu_sq ? "w8_paired_rsq" : "w8_paired", kW8a16GemvSpv);
    }
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemv_pipe(bool m_rows_1, bool kn, bool relu_sq) {
  auto& slot = pipe_cache().gemv[m_rows_1 ? 1 : 0][kn ? 1 : 0][relu_sq ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    struct SpecData {
      std::int32_t m_rows;
      VkBool32 kn;
      VkBool32 relu_sq;
    } data{m_rows_1 ? 1 : 4, kn ? VK_TRUE : VK_FALSE, relu_sq ? VK_TRUE : VK_FALSE};
    const VkSpecializationMapEntry entries[3] = {
        {0, 0, sizeof(std::int32_t)},
        {1, sizeof(std::int32_t), sizeof(VkBool32)},
        {2, sizeof(std::int32_t) + sizeof(VkBool32), sizeof(VkBool32)},
    };
    const VkSpecializationInfo spec{3, entries, sizeof(data), &data};
    static const char* kNames[2][2][2] = {
        {{"w8a16_gemv_m4_nk", "w8a16_gemv_m4_nk_relusq"},
         {"w8a16_gemv_m4_kn", "w8a16_gemv_m4_kn_relusq"}},
        {{"w8a16_gemv_m1_nk", "w8a16_gemv_m1_nk_relusq"},
         {"w8a16_gemv_m1_kn", "w8a16_gemv_m1_kn_relusq"}},
    };
    slot = rwkv::vk::get_pipeline(
        kNames[m_rows_1 ? 1 : 0][kn ? 1 : 0][relu_sq ? 1 : 0],
        kW8a16GemvSpv,
        sizeof(kW8a16GemvSpv) / sizeof(std::uint32_t),
        sizeof(W8LinearPC),
        /*require_subgroup_32=*/!kn && rwkv::vk::caps().subgroup_size_control,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemm_pipe(int mode, bool relu_sq) {
  // mode: 0 = 16x64, 1 = 32x64, 2 = 64x64
  auto& slot = pipe_cache().gemm[mode][relu_sq ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 spec_val = relu_sq ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
    const VkSpecializationInfo spec{1, &entry, sizeof(VkBool32), &spec_val};
    static const char* kNames[3][2] = {
        {"w8a16_gemm_16x64", "w8a16_gemm_16x64_relusq"},
        {"w8a16_gemm_32x64", "w8a16_gemm_32x64_relusq"},
        {"w8a16_gemm", "w8a16_gemm_relusq"},
    };
    const std::uint32_t* spv = (mode == 0) ? kW8a16Gemm16x64Spv
                               : (mode == 1) ? kW8a16Gemm32x64Spv
                                             : kW8a16GemmSpv;
    const std::size_t words = (mode == 0) ? sizeof(kW8a16Gemm16x64Spv) / sizeof(std::uint32_t)
                              : (mode == 1) ? sizeof(kW8a16Gemm32x64Spv) / sizeof(std::uint32_t)
                                            : sizeof(kW8a16GemmSpv) / sizeof(std::uint32_t);
    slot = rwkv::vk::get_pipeline(
        kNames[mode][relu_sq ? 1 : 0],
        spv, words, sizeof(W8LinearPC),
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemm_coop_pipe(int mode, bool kn, bool relu_sq) {
  // mode: 0 = 32x64, 1 = 64x64, 2 = 64x128
  const int ki = kn ? 1 : 0;
  const int ri = relu_sq ? 1 : 0;
  auto& slot = (mode == 0) ? pipe_cache().gemm_coop_small[ki][ri]
               : (mode == 1) ? pipe_cache().gemm_coop_64x64[ki][ri]
                             : pipe_cache().gemm_coop[ki][ri];
  if (slot.pipeline == VK_NULL_HANDLE) {
    struct SpecData {
      VkBool32 kn;
      VkBool32 relu_sq;
    } data{kn ? VK_TRUE : VK_FALSE, relu_sq ? VK_TRUE : VK_FALSE};
    const VkSpecializationMapEntry entries[2] = {
        {0, 0, sizeof(VkBool32)},
        {1, sizeof(VkBool32), sizeof(VkBool32)},
    };
    const VkSpecializationInfo spec{2, entries, sizeof(data), &data};
    static const char* kNames[3][2][2] = {
        {{"w8a16_gemm_coop_small_nk", "w8a16_gemm_coop_small_nk_relusq"},
         {"w8a16_gemm_coop_small_kn", "w8a16_gemm_coop_small_kn_relusq"}},
        {{"w8a16_gemm_coop_64x64_nk", "w8a16_gemm_coop_64x64_nk_relusq"},
         {"w8a16_gemm_coop_64x64_kn", "w8a16_gemm_coop_64x64_kn_relusq"}},
        {{"w8a16_gemm_coop_nk", "w8a16_gemm_coop_nk_relusq"},
         {"w8a16_gemm_coop_kn", "w8a16_gemm_coop_kn_relusq"}},
    };
    const std::uint32_t* spv = (mode == 0) ? kW8a16GemmCoopSmallSpv
                               : (mode == 1) ? kW8a16GemmCoop64x64Spv
                                             : kW8a16GemmCoopSpv;
    const std::size_t words = (mode == 0) ? sizeof(kW8a16GemmCoopSmallSpv) / sizeof(std::uint32_t)
                              : (mode == 1) ? sizeof(kW8a16GemmCoop64x64Spv) / sizeof(std::uint32_t)
                                            : sizeof(kW8a16GemmCoopSpv) / sizeof(std::uint32_t);
    slot = rwkv::vk::get_pipeline(
        kNames[mode][ki][ri], spv, words, sizeof(W8LinearPC),
        /*require_subgroup_32=*/true, &spec);
  }
  return slot;
}

// Base tile height in 16-row bands. The optional 96-row kernel
// combines two 64-row tiles without changing their column width.
int narrow_bands(int M) {
  return M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
}

// Subdivide the logical grid after planning Split-K to keep its sum order.
// This narrow shader handles at most two row bands. Larger batches use
// the wide or general-purpose GEMM.
std::uint32_t aligned_nk_grid_x(const rwkv::vk::DeviceCaps& caps, int M, int K, int N) {
  if (K % 32 || N % 64) return 0;
  if (M < 5 || M > 128) return 0;
  if (M > 32 && caps.max_wg_size_x < 256u) return 0;
  if (M > 32 && caps.shared_memory_bytes < 20u * 1024u + 64u) return 0;
  const std::uint32_t gx = N / (narrow_bands(M) == 4 ? 64u : 32u);
  return gx <= caps.max_wg_count[0] ? gx : 0;
}

// Each of the two K stages holds (96 + 64) rows of five uvec4s.
// Four more vectors separate the stages. aligned_nk_grid_x checks WG size.
bool use_tall96(const rwkv::vk::DeviceCaps& caps, int M) {
  return M > 64 && M <= 96 && caps.shared_memory_bytes >= 25u * 1024u + 64u;
}

rwkv::vk::PipelineHandle get_narrow_pipe(int M, bool rkv, bool relu_sq, bool tall96 = false) {
  const int mode = rkv ? 2 : int(relu_sq);
  const int bands = narrow_bands(M);
  // Grouping the weight loads helps the 64-row tile only when the grid
  // has one workgroup along M. Keep distinct pipelines across M=64.
  const bool single64 = bands == 4 && M <= 64;
  const int tile = tall96 ? 5 : single64 ? 4 : bands - 1;
  // The 48- and 96-row variants always check the last band.
  const bool tail = tall96 || bands == 3 || M % (16 * bands) != 0;
  auto& slot = pipe_cache().narrow[tile][mode][tail];
  if (slot.pipeline == VK_NULL_HANDLE) {
    static const char* names[6][3] = {
        {"w8_narrow16", "w8_narrow16_rsq", "w8_narrow16_3way"},
        {"w8_narrow32", "w8_narrow32_rsq", "w8_narrow32_3way"},
        {nullptr, nullptr, nullptr},
        {"w8_bands64", "w8_bands64_rsq", "w8_bands64_3way"},
        {"w8_single64", "w8_single64_rsq", "w8_single64_3way"},
        {nullptr, nullptr, nullptr}};
    static const char* tail_names[6][3] = {
        {"w8_narrow16_tail", "w8_narrow16_tail_rsq", "w8_narrow16_tail_3way"},
        {"w8_narrow32_tail", "w8_narrow32_tail_rsq", "w8_narrow32_tail_3way"},
        {"w8_narrow48", "w8_narrow48_rsq", "w8_narrow48_3way"},
        {"w8_bands64_tail", "w8_bands64_tail_rsq", "w8_bands64_tail_3way"},
        {"w8_single64_tail", "w8_single64_tail_rsq", "w8_single64_tail_3way"},
        {"w8_tall96", "w8_tall96_rsq", "w8_tall96_3way"}};
    const std::uint32_t data = relu_sq;
    const VkSpecializationMapEntry entry{0, 0, sizeof(data)};
    const VkSpecializationInfo spec{1, &entry, sizeof(data), &data};
    auto create = [&](const auto& spv) {
      return rwkv::vk::get_pipeline(
          tail ? tail_names[tile][mode] : names[tile][mode], spv, sizeof(spv) / sizeof(std::uint32_t),
          rkv ? sizeof(W8Rkv3WayPC) : sizeof(W8LinearPC), true, &spec);
    };
    if (tall96) {
      slot = rkv ? create(kTall96RkvSpv) : create(kTall96Spv);
    } else if (single64) {
      if (tail) slot = rkv ? create(kSingle64RkvTailSpv) : create(kSingle64TailSpv);
      else slot = rkv ? create(kSingle64RkvSpv) : create(kSingle64Spv);
    } else if (tail) {
      if (bands == 3) slot = rkv ? create(kThreeBands3WaySpv) : create(kThreeBandsSpv);
      else if (bands == 4) slot = rkv ? create(kBands3WayTailSpv) : create(kBandsTailSpv);
      else if (bands == 2) slot = rkv ? create(kNarrow3WayTailSpv) : create(kNarrowTailSpv);
      else slot = rkv ? create(kTwoSubgroup3WayTailSpv) : create(kTwoSubgroupTailSpv);
    } else if (bands == 4) {
      slot = rkv ? create(kBands3WaySpv) : create(kBandsSpv);
    } else if (bands == 1) {
      slot = rkv ? create(kTwoSubgroup3WaySpv) : create(kTwoSubgroupSpv);
    } else {
      slot = rkv ? create(kNarrow3WaySpv) : create(kNarrowSpv);
    }
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemm_coop_3way_pipe() {
  auto& slot = pipe_cache().gemm_coop_3way;
  if (slot.pipeline == VK_NULL_HANDLE) {
    slot = rwkv::vk::get_pipeline(
        "w8a16_gemm_coop_3way",
        kW8a16GemmCoop3WaySpv,
        sizeof(kW8a16GemmCoop3WaySpv) / sizeof(std::uint32_t),
        sizeof(W8Rkv3WayPC),
        /*require_subgroup_32=*/true);
  }
  return slot;
}

bool w8_cm2_enabled(const rwkv::vk::DeviceCaps& c) {
  if (!c.coop_mat2) return false;
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_VULKAN_W8_CM2");
    if (!env || env[0] == '\0') return false;
    return env[0] == '1';
  }();
  return enabled;
}

rwkv::vk::PipelineHandle get_gemm_cm2_pipe(int mode, bool kn, bool relu_sq) {
  // mode: 0 = 32x64 (BK=64), 1 = 64x64 (BK=64), 2 = 64x128 (BK=64), 3 = 128x128 (BK=64)
  const int ki = kn ? 1 : 0;
  const int ri = relu_sq ? 1 : 0;
  auto& slot = pipe_cache().gemm_cm2[mode][ki][ri];
  if (slot.pipeline == VK_NULL_HANDLE) {
    struct SpecData {
      VkBool32 kn;
      VkBool32 relu_sq;
    } data{kn ? VK_TRUE : VK_FALSE, relu_sq ? VK_TRUE : VK_FALSE};
    const VkSpecializationMapEntry entries[2] = {
        {0, 0, sizeof(VkBool32)},
        {1, sizeof(VkBool32), sizeof(VkBool32)},
    };
    const VkSpecializationInfo spec{2, entries, sizeof(data), &data};
    static const char* kNames[4][2][2] = {
        {{"w8a16_gemm_cm2_32x64_nk", "w8a16_gemm_cm2_32x64_nk_relusq"},
         {"w8a16_gemm_cm2_32x64_kn", "w8a16_gemm_cm2_32x64_kn_relusq"}},
        {{"w8a16_gemm_cm2_64x64_nk", "w8a16_gemm_cm2_64x64_nk_relusq"},
         {"w8a16_gemm_cm2_64x64_kn", "w8a16_gemm_cm2_64x64_kn_relusq"}},
        {{"w8a16_gemm_cm2_64x128_nk", "w8a16_gemm_cm2_64x128_nk_relusq"},
         {"w8a16_gemm_cm2_64x128_kn", "w8a16_gemm_cm2_64x128_kn_relusq"}},
        {{"w8a16_gemm_cm2_128x128_nk", "w8a16_gemm_cm2_128x128_nk_relusq"},
         {"w8a16_gemm_cm2_128x128_kn", "w8a16_gemm_cm2_128x128_kn_relusq"}},
    };
    static const std::uint32_t* kSpv[4] = {
        kW8a16GemmCm2_32x64Spv,
        kW8a16GemmCm2_64x64Spv,
        kW8a16GemmCm2_64x128Spv,
        kW8a16GemmCm2_128x128Spv,
    };
    static const std::size_t kWords[4] = {
        sizeof(kW8a16GemmCm2_32x64Spv) / sizeof(std::uint32_t),
        sizeof(kW8a16GemmCm2_64x64Spv) / sizeof(std::uint32_t),
        sizeof(kW8a16GemmCm2_64x128Spv) / sizeof(std::uint32_t),
        sizeof(kW8a16GemmCm2_128x128Spv) / sizeof(std::uint32_t),
    };
    slot = rwkv::vk::get_pipeline(
        kNames[mode][ki][ri], kSpv[mode], kWords[mode], sizeof(W8LinearPC),
        /*require_subgroup_32=*/true, &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemm_cm2_3way_pipe(int mode) {
  // mode: 0 = 32x64 (BK=64), 1 = 64x64 (BK=64), 2 = 64x128 (BK=64)
  auto& slot = pipe_cache().gemm_cm2_3way[mode];
  if (slot.pipeline == VK_NULL_HANDLE) {
    static const char* kNames[3] = {
        "w8a16_gemm_cm2_3way_32x64",
        "w8a16_gemm_cm2_3way_64x64",
        "w8a16_gemm_cm2_3way_64x128",
    };
    static const std::uint32_t* kSpv[3] = {
        kW8a16GemmCm2_3Way_32x64Spv,
        kW8a16GemmCm2_3Way_64x64Spv,
        kW8a16GemmCm2_3Way_64x128Spv,
    };
    static const std::size_t kWords[3] = {
        sizeof(kW8a16GemmCm2_3Way_32x64Spv) / sizeof(std::uint32_t),
        sizeof(kW8a16GemmCm2_3Way_64x64Spv) / sizeof(std::uint32_t),
        sizeof(kW8a16GemmCm2_3Way_64x128Spv) / sizeof(std::uint32_t),
    };
    slot = rwkv::vk::get_pipeline(
        kNames[mode], kSpv[mode], kWords[mode], sizeof(BlockedPC),
        /*require_subgroup_32=*/true);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemv_3way_pipe(bool m_rows_1) {
  auto& slot = pipe_cache().gemv_3way[m_rows_1 ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const std::int32_t m_rows = m_rows_1 ? 1 : 4;
    const VkSpecializationMapEntry entry{0, 0, sizeof(std::int32_t)};
    const VkSpecializationInfo spec{1, &entry, sizeof(std::int32_t), &m_rows};
    slot = rwkv::vk::get_pipeline(
        m_rows_1 ? "w8a16_gemv_3way_m1" : "w8a16_gemv_3way_m4",
        kW8a16Gemv3WaySpv,
        sizeof(kW8a16Gemv3WaySpv) / sizeof(std::uint32_t),
        sizeof(W8Rkv3WayPC),
        /*require_subgroup_32=*/rwkv::vk::caps().subgroup_size_control,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_unpack_pipe() {
  auto& slot = pipe_cache().unpack_nk;
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 spec_val = VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
    const VkSpecializationInfo spec{1, &entry, sizeof(VkBool32), &spec_val};
    slot = rwkv::vk::get_pipeline(
        "w8a16_unpack_nk",
        kW8a16DequantNkSpv,
        sizeof(kW8a16DequantNkSpv) / sizeof(std::uint32_t),
        sizeof(W8DequantNkPC),
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_scale_pipe() {
  auto& slot = pipe_cache().scale_f32_to_f16;
  if (slot.pipeline == VK_NULL_HANDLE) {
    slot = rwkv::vk::get_pipeline(
        "w8a16_scale_f32_to_f16",
        kW8a16ScaleF32ToF16Spv,
        sizeof(kW8a16ScaleF32ToF16Spv) / sizeof(std::uint32_t),
        sizeof(W8ScalePC),
        /*require_subgroup_32=*/false);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_reduce_pipe(bool relu_sq) {
  auto& slot = pipe_cache().reduce[relu_sq ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 spec_val = relu_sq ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
    const VkSpecializationInfo spec{1, &entry, sizeof(VkBool32), &spec_val};
    slot = rwkv::vk::get_pipeline(
        relu_sq ? "quant_reduce_relusq" : "quant_reduce",
        kQuantReduceSpv,
        sizeof(kQuantReduceSpv) / sizeof(std::uint32_t),
        sizeof(QuantReducePC),
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

void launch_reduce(cudaStream_t stream, const float* partial, half* y,
                   std::size_t count, int splits, bool relu_sq, bool emit_barrier) {
  if (splits <= 1 || count == 0) return;
  const bool vec4_ok =
      ((count & 3u) == 0u) &&
      (reinterpret_cast<std::uintptr_t>(partial) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(y) % 8 == 0);
  const std::uint64_t items = vec4_ok ? (count >> 2) : count;
  QuantReducePC pc{};
  pc.partial = rwkv::vk::bda(partial);
  pc.y = rwkv::vk::bda(y);
  pc.count = static_cast<std::uint64_t>(count);
  pc.splits = static_cast<std::uint32_t>(splits);
  pc.pad = 0;
  const auto pipe = get_reduce_pipe(relu_sq);
  const std::uint32_t gx = grid_1d(items, 256);
  if (emit_barrier) rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, 1, 1);
  else rwkv::vk::dispatch_no_barrier(stream, pipe, &pc, sizeof(pc), gx, 1, 1);
}

// Each projection occupies a contiguous set of split planes. Reduce
// all three with one dispatch, preserving the ordinary pairwise FP32 tree.
void reduce_rkv(cudaStream_t stream, const W8Rkv3WayPC& args, const void* partial,
                unsigned splits, bool defer_barrier) {
  struct RkvReducePC {
    std::uint64_t partial, y[3], count;
    std::uint32_t splits, pad;
  };
  const RkvReducePC pc{rwkv::vk::bda(partial), {args.y[0], args.y[1], args.y[2]},
                       std::uint64_t(args.M) * args.N, splits, 0};
  auto& pipe = pipe_cache().reduce_rkv;
  if (!pipe.pipeline)
    pipe = rwkv::vk::get_pipeline("quant_reduce_rkv", kQuantReduceRkvSpv, std::size(kQuantReduceRkvSpv), sizeof(pc));
  const auto submit = defer_barrier ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
  submit(stream, pipe, &pc, sizeof(pc), grid_1d(pc.count / 4, 256), 3, 1);
}

bool dispatch_blocked(cudaStream_t stream, W8Rkv3WayPC args, int groups, bool kn, bool relu,
                      std::uint64_t partial, unsigned splits, bool barrier) {
  const auto& caps = rwkv::vk::caps();
  const auto m = args.M, n = args.N, k = args.K;
  // RDNA runs the small NK grids faster as row groups of four.
  if (caps.vendor_id == 0x1002 && !kn && m <= 32 && std::min(k, n) >= 2048) return false;
  const bool small = m <= 8;
  if (!caps.tiled_tier3() || !caps.storage_8bit || !caps.shader_i8 ||
      (!kn && m < 5) || k % 32 || (!small && n % 64) || (small && kn && n % 128) ||
      (small && k % (8 * splits)) ||
      std::uint64_t(m) * k > UINT32_MAX || std::uint64_t(n) * k > UINT32_MAX ||
      std::uint64_t(k / 32) * splits > UINT32_MAX ||
      std::uint64_t(m) * n > UINT32_MAX / (groups * splits)) return false;
  for (int i = 0; i < groups; ++i)
    if ((args.x[i] & 7) || (args.q[i] & 3)) return false;

  std::size_t index = 0;
  while (index + 1 < std::size(kBlockedTiles) && kBlockedTiles[index].rows < m) ++index;
  auto tile = kBlockedTiles[index];
#ifdef RWKV_VK14_SHADERS
  if (caps.expect_assume && splits == 1 && m % 64 == 0) {
    index = std::size(kBlockedTiles);
    tile = {64, kBlocked64Vk14, std::size(kBlocked64Vk14), "w8a16_blocked_64_vk14"};
  }
#endif
  const auto gx = small && kn ? n / 128 : (n + 63u) / 64u;
  const auto gy = ceil_div(m, tile.rows);
  const auto gz = groups * splits;
  if (gx > caps.max_wg_count[0] || unsigned(gy) > caps.max_wg_count[1] || gz > caps.max_wg_count[2])
    return false;
  auto& pipe = pipe_cache().blocked[index][kn][relu];
  if (!pipe.pipeline) {
    const VkBool32 data[] = {relu, kn};
    const VkSpecializationMapEntry entries[] = {{0, 0, sizeof(data[0])}, {1, sizeof(data[0]), sizeof(data[1])}};
    const VkSpecializationInfo spec{2u, entries, sizeof(data), data};
    pipe = rwkv::vk::get_pipeline(tile.name, tile.code, tile.words, sizeof(BlockedPC), false, &spec);
  }
  args.splits = splits;
  const BlockedPC pc{args, partial};
  const auto submit = barrier ? rwkv::vk::dispatch : rwkv::vk::dispatch_no_barrier;
  submit(stream, pipe, &pc, sizeof(pc), gx, gy, gz);
  return true;
}

struct WideTile {
  unsigned m, n, threads;
  const char* name;
  const std::uint32_t* code;
  std::size_t words;
};

constexpr WideTile kWideTiles[] = {
    {32, 64, 128, "w8_wide32", kWide32, std::size(kWide32)},
    {64, 128, 256, "w8_wide64", kWide64, std::size(kWide64)},
    {96, 64, 128, "w8_wide96", kWide96, std::size(kWide96)},
    {128, 128, 256, "w8_wide128", kWide128, std::size(kWide128)},
    {64, 64, 128, "w8_square64", kSquare64, std::size(kSquare64)},
    {16, 64, 64, "w8_wide16", kWide16, std::size(kWide16)},
};

// Prefer the narrow NK kernels for smaller projections. A 96-row tile
// avoids padding 65..96 to 128 and also handles odd multiples of 64 columns.
const WideTile* wide_tile(const rwkv::vk::DeviceCaps& caps, int M, int K, int N, bool kn, bool rkv = false) {
  if (!caps.coop_f16 || M > 256 || K % 32 || N % 64 ||
      std::uint64_t(M) * K > UINT32_MAX || std::uint64_t(K) * N > UINT32_MAX)
    return nullptr;
  // On RDNA3 the contiguous KN loads already saturate memory with
  // the original kernel. Stagger the strided NK reads instead.
  if (caps.vendor_id == 0x1002) {
    if (kn || std::min(K, N) < 2048) return nullptr;
    const auto& tile = kWideTiles[M <= 16 ? 5 : M <= 32 ? 0 : N % 128 ? 4 : 1];
    return N / tile.n <= caps.max_wg_count[0] && caps.max_wg_size_x >= tile.threads &&
           caps.shared_memory_bytes >= (tile.m + tile.n) * 160u ? &tile : nullptr;
  }
  if (!kn && M <= 48) return nullptr;
  const bool wide = std::min(K, N) >= 3072;
  if (!kn && !rkv && M <= 64 && !wide) return nullptr;
  int mode = 1;
  if (M <= 32) mode = 0;
  else if (N % 128 || (wide && ((M > 64 && M <= 96) || (N > K && M > 128 && M <= 192)))) mode = 2;
  else if (!rkv && wide && M > 192) mode = 3;
  // Keep the 64x128 tile for NK contractions. A vocabulary projection
  // has enough independent columns to cover the rows in a single pass.
  const bool head = !kn && N >= 32768 && N > K && N % 128 == 0;
  if (wide && !rkv && M > 48 && M <= 64 && (kn || head)) mode = 4;
  if (wide && !rkv && M > 96 && M <= 128) {
    if (N > K) mode = head ? 3 : 4;
    if (kn && K > N && N % 128 == 0) mode = 3;
  }
  const auto& tile = kWideTiles[mode];
  if (caps.max_wg_size_x < tile.threads || caps.shared_memory_bytes < (tile.m + tile.n) * 160u ||
      N / tile.n > caps.max_wg_count[0] || unsigned(ceil_div(M, tile.m)) > caps.max_wg_count[1])
    return nullptr;
  return &tile;
}

struct W8SplitPolicy {
  std::size_t gemm_target;
  std::size_t enough_blocks;
  std::size_t gemv_target;
};

W8SplitPolicy w8_split_policy(const rwkv::vk::DeviceCaps& caps) {
  if (caps.discrete) return {280, 120, caps.tiled_tier3() ? 280u : 188u};
  // A 32-block projection on M5 benefits from four partitions. Preserve
  // the same FP32 reduction order for grouped RKV and sparse prefill.
  if (caps.apple_tier3()) return {128, 120, 128};
  if (caps.sm_count > 0u && caps.sm_count < 12u) {
    const std::size_t cu = caps.sm_count;
    return {std::max<std::size_t>(16u, cu * 8u),
            std::max<std::size_t>(16u, cu * 4u),
            std::max<std::size_t>(16u, cu * 8u)};
  }
  return {80, 40, 64};
}

int gemm_splits(int M, int K, int N, int tiles, std::size_t blocks, bool use_coop,
                W8SplitPolicy policy) {
  if (blocks >= policy.enough_blocks) return 1;
  int splits = 1;
  const int max_splits = use_coop ? ((K >= 8192) ? 6 : 4) : 4;
  const std::size_t partial_cap = use_coop ? kW8AutoPartialBytes : (std::size_t(16) << 20);
  for (int cand : {2, 3, 4, 6}) {
    if (cand > max_splits) break;
    if (blocks * static_cast<std::size_t>(splits) >= policy.gemm_target) break;
    if (tiles / cand >= 4 &&
        rwkv7_quantized_workspace_bytes(M, N, cand) <= partial_cap) {
      splits = cand;
    }
  }
  return splits;
}

int wide_splits(const WideTile& tile, int M, int K, int N, unsigned groups) {
  const unsigned blocks = (N / tile.n) * ceil_div(M, tile.m) * groups;
  if (K < 512) return 1;
  const auto& caps = rwkv::vk::caps();
  if (!caps.discrete)
    return gemm_splits(M, K, N, K / 32, blocks, true, w8_split_policy(caps));
  // Count physical workgroups, including all three projections. Long K
  // benefits from filling another wave even after the grid reaches 120.
  // Large expansions already have enough columns and cost more to reduce.
  int splits = 1;
  if (caps.vendor_id == 0x1002) {
    // Three projections or an FFN expansion already fill the device.
    // Split long contractions more when using the 128-column tile.
    if (groups == 1 && N <= K && blocks < 192)
      splits = K > N && M > 32 ? 6 : 3;
  } else if (groups == 3 && K == N && K >= 3072 && tile.m == 64 && tile.n == 128 && M <= 128) {
    splits = M <= 64 ? 3 : 5;
  } else if (tile.m == 64 && tile.n == 64 && M <= 64) {
    splits = N >= 32768 && N > K ? 1 : 16;
  } else if (groups == 1 && tile.m == 32 && M <= 32 && N >= 2048 && N < 3072 && K == 4LL * N) {
    splits = 16;
  } else if (groups == 1 && tile.m == 64 && M > 128 && M <= 192 && K == 4LL * N && blocks == 96) {
    splits = 10;
  } else if (groups == 1 && tile.m == 128 && M > 192 && blocks <= 256 && N > K) {
    splits = 2;
  } else if (groups == 1 && M > 96 && K == N && K >= 3072 && blocks == 64) {
    splits = 5;
  } else if (tile.m == 128 && K > N && M <= 128) {
    splits = 5;
  } else if (groups > 1) {
    if (blocks <= 192) splits = 4;
    else if (blocks < 256 || (blocks > 352 && blocks < 448)) splits = 2;
  } else if (N > K) {
    if (blocks < 224 || (tile.m == 96 && M <= 96 && blocks < 320)) splits = 2;
  } else if (blocks < 56 || (tile.m == 96 && blocks <= 64) || (K > N && M <= 64 && blocks <= 128)) {
    splits = 8;
  } else if (K > N && blocks < 64) {
    splits = 6;
  } else if (K > N && blocks < 80 && tile.m == 64) {
    splits = 5;
  } else if (K > N && tile.m == 128 && blocks <= 128) {
    splits = 8;
  } else if (tile.m == 64 && M > 128 && M <= 192 && blocks >= 96 && blocks <= 128) {
    splits = 3;
  } else if (blocks <= 128) {
    splits = 4;
  } else if (blocks <= 224) {
    splits = 2;
  }
  while (splits > 1 && (K / 32 < splits * 4 ||
         rwkv7_quantized_workspace_bytes(M, N, splits) > kW8AutoPartialBytes / groups))
    splits /= 2;
  return splits;
}

bool dispatch_wide(cudaStream_t stream, const WideTile& tile, W8Rkv3WayPC args, unsigned groups,
                   bool kn, bool relu, std::uint64_t partial, unsigned splits, bool barrier) {
  if ((splits > 1 && (partial & 15u)) || std::uint64_t(args.M) * args.N > UINT32_MAX / (groups * splits) ||
      groups * splits > rwkv::vk::caps().max_wg_count[2]) return false;
  for (unsigned i = 0; i < groups; ++i)
    if (((args.x[i] | args.q[i]) & 15u) || ((args.y[i] | args.scales[i]) & 7u)) return false;
  auto& pipe = pipe_cache().wide[&tile - kWideTiles][kn][relu];
  if (!pipe.pipeline) {
    const VkBool32 data[] = {kn, relu, rwkv::vk::caps().vendor_id == 0x1002};
    constexpr VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    const VkSpecializationInfo spec{3u, entries, sizeof(data), data};
    pipe = rwkv::vk::get_pipeline(tile.name, tile.code, tile.words, sizeof(BlockedPC), true, &spec);
  }
  args.splits = splits;
  const BlockedPC pc{args, partial};
  const auto submit = barrier ? rwkv::vk::dispatch : rwkv::vk::dispatch_no_barrier;
  submit(stream, pipe, &pc, sizeof(pc), args.N / tile.n, ceil_div(args.M, tile.m), groups * splits);
  return true;
}

struct W8TilePlan {
  bool use_gemv = false;
  bool use_coop = false;
  bool use_cm2 = false;
  int coop_mode = 0;  // coop1: 0=32x64,1=64x64,2=64x128; cm2: 0=32x64,1=64x64,2=64x128,3=128x128
  int tile_n = 64;
  int tile_m = 64;
  int tile_k = 32;
};

// A second four-row GEMV pass becomes expensive sooner when both
// dimensions are large. Keep the previous crossover on other vendors.
int crossover(int K, int N) {
  const auto& caps = rwkv::vk::caps();
  const auto vendor = caps.vendor_id;
  if (vendor == 0x1002) {
    if (!caps.discrete) return 9;
    return std::min(K, N) >= 2048 ? 5 : 13;
  }
  if (vendor != 0x10de) return 13;
  return std::min(K, N) >= 3072 ? 5 : std::min(K, N) >= 2048 ? 7 : 9;
}

W8TilePlan select_w8_tile(int M, int N, bool kn, bool has_coop_f16,
                          bool has_cm2, std::uint32_t cm2_max_wg_size, int K = 0, int force_split_k = 0) {
  W8TilePlan p{};
  if (has_cm2 && M >= 8) {
    p.use_cm2 = true;
    p.use_coop = true;
    p.tile_k = 64;
    if (M <= 32) {
      p.coop_mode = 0;
      p.tile_m = 32;
      p.tile_n = 64;
    } else if (M <= 64) {
      if (N >= 4096) {
        p.coop_mode = 2;
        p.tile_m = 64;
        p.tile_n = 128;
      } else {
        p.coop_mode = 1;
        p.tile_m = 64;
        p.tile_n = 64;
      }
    } else if (M <= 256) {
      const std::size_t blocks_64x128 =
          static_cast<std::size_t>(ceil_div(N, 128)) *
          static_cast<std::size_t>(ceil_div(M, 64));
      if (blocks_64x128 >= 80) {
        p.coop_mode = 2;
        p.tile_m = 64;
        p.tile_n = 128;
      } else {
        p.coop_mode = 1;
        p.tile_m = 64;
        p.tile_n = 64;
      }
    } else {
      const std::size_t blocks_128x128 =
          static_cast<std::size_t>(ceil_div(N, 128)) *
          static_cast<std::size_t>(ceil_div(M, 128));
      if (cm2_max_wg_size >= 256u && blocks_128x128 >= 120) {
        p.coop_mode = 3;
        p.tile_m = 128;
        p.tile_n = 128;
      } else {
        p.coop_mode = 2;
        p.tile_m = 64;
        p.tile_n = 128;
      }
    }
    return p;
  }

  // With transposed FFN weights, KN GEMV loses to the small CoopMat
  // tile even at one row on NAVI31. Keep NK and sub-8 CM2 plans intact.
  const bool coop_kn = has_coop_f16 && kn && !has_cm2;
  // The 128-element GEMV partition cannot represent every explicit
  // split accepted by the tiled GEMM.
  const auto& caps = rwkv::vk::caps();
  const bool rdna_gemv = !kn && M <= 32 && caps.vendor_id == 0x1002 && caps.tiled_tier3() &&
                         std::min(K, N) >= 2048 && force_split_k <= ceil_div(K, 128);
  p.use_gemv = !coop_kn && (has_coop_f16 ? M < crossover(K, N) : M <= 8 || rdna_gemv);
  p.use_coop = !p.use_gemv && has_coop_f16;
  const std::size_t blocks_64x128 =
      static_cast<std::size_t>(ceil_div(N, 128)) *
      static_cast<std::size_t>(ceil_div(M, 64));
  // 64x128 (30 KiB) when M>=48 filling >=80 tiles; 64x64 (20 KiB) for M>=48; 32x64 (15 KiB) otherwise.
  p.coop_mode = (M >= 48 && blocks_64x128 >= 80) ? 2
                : (M >= 48) ? 1
                : 0;
  if (p.use_gemv) {
    p.tile_n = kn ? 128 : 4;
    p.tile_m = (M == 1) ? 1 : 4;
    p.tile_k = 128;
  } else if (p.use_coop && p.coop_mode == 2) {
    p.tile_n = 128;
    p.tile_m = 64;
    p.tile_k = 32;
  } else if (p.use_coop && p.coop_mode == 1) {
    p.tile_n = 64;
    p.tile_m = 64;
    p.tile_k = 32;
  } else if (p.use_coop) {
    p.tile_n = 64;
    p.tile_m = 32;
    p.tile_k = 32;
  } else if (M <= 16) {
    p.coop_mode = 0;  // 16x64
    p.tile_n = 64;
    p.tile_m = 16;
    p.tile_k = 32;
  } else if (M <= 32) {
    p.coop_mode = 1;  // 32x64
    p.tile_n = 64;
    p.tile_m = 32;
    p.tile_k = 32;
  } else {
    p.coop_mode = 2;  // 64x64
    p.tile_n = 64;
    p.tile_m = 64;
    p.tile_k = 32;
  }
  return p;
}

}  // namespace

int rwkv7_w8a16_kn_prefill_splits(int M, int K, int N) {
  const auto blocks = std::size_t(ceil_div(M, 64)) * ceil_div(N, 64);
  return gemm_splits(M, K, N, ceil_div(K, 32), blocks, false, w8_split_policy(rwkv::vk::caps()));
}

std::uint32_t rwkv7_w8a16_base_wgs(int M, int N, W8BLayout layout) {
  if (M <= 0 || N <= 0) return 0u;
  const bool kn = (layout == W8BLayout::KN);
  const auto& c = rwkv::vk::caps();
  const auto p = select_w8_tile(M, N, kn, c.coop_f16, w8_cm2_enabled(c), c.cm2_max_wg_size);
  return static_cast<std::uint32_t>(ceil_div(N, p.tile_n)) *
         static_cast<std::uint32_t>(ceil_div(M, p.tile_m));
}

void rwkv7_w8a16_linear_ex_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace,
    std::size_t workspace_bytes, int force_split_k,
    bool relu_sq, bool emit_barrier, std::uint64_t* deferred, std::uint32_t* planes) {
  if (deferred) *deferred = 0;
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (layout != W8BLayout::NK && layout != W8BLayout::KN) {
    throw std::invalid_argument(
        "Vulkan W8A16 supports raw NK/KN; PackedNK is not supported");
  }
  if (!x || !qweight || !scale || !y || force_split_k < 0) {
    throw std::invalid_argument("invalid quantized linear arguments");
  }

  const auto& c = rwkv::vk::caps();
  const bool kn = (layout == W8BLayout::KN);
#ifdef __APPLE__
  if (c.use_metal(M) && !force_split_k && !rwkv::vk::graph_is_capturing(stream)) {
    const rwkv::vk::MetalProjection job{M, K, N, x, qweight, scale, y, kn, relu_sq};
    if (rwkv::vk::metal_matmul(stream, &job, 1)) return;
  }
#endif
  // Explicit partitions may be finer than the CM2 kernel's 64-element K tile.
  const bool cm2 = w8_cm2_enabled(c) && force_split_k <= ceil_div(K, 64);
  const auto plan = select_w8_tile(M, N, kn, c.coop_f16, cm2, c.cm2_max_wg_size, K, force_split_k);
  const bool use_gemv = plan.use_gemv;
  const bool use_coop = plan.use_coop;
  const bool use_cm2 = plan.use_cm2;
  const int coop_mode = plan.coop_mode;
  const int tile_n = plan.tile_n;
  const int tile_m = plan.tile_m;
  const int tile_k = plan.tile_k;

  const auto* wide = use_coop && !use_cm2 ? wide_tile(c, M, K, N, kn) : nullptr;
  const int tiles = ceil_div(K, tile_k);
  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, tile_n));
  const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, tile_m));

  int splits = force_split_k ? force_split_k : 1;
  if (force_split_k == 0) {
    const auto policy = w8_split_policy(c);
    const std::size_t blocks =
        static_cast<std::size_t>(gx) * static_cast<std::size_t>(gy);
    if (use_gemv) {
      if (c.tiled_tier3() && !c.discrete && c.vendor_id != 0x1002 && !kn && M >= 5 && M <= 8 && K >= 8192 && N <= 2048 && K % 32 == 0) {
        splits = 2;
      } else if (K >= 1024 && blocks < policy.gemv_target) {
        const int auto_tiles = kn ? ceil_div(K, 32) : tiles;
        while (splits < 32 &&
               blocks * static_cast<std::size_t>(splits) < policy.gemv_target &&
               auto_tiles / (splits * 2) >= 2 &&
               rwkv7_quantized_workspace_bytes(M, N, splits * 2) <= kW8AutoPartialBytes) {
          splits *= 2;
        }
      }
    } else {
      splits = wide ? wide_splits(*wide, M, K, N, 1) : gemm_splits(M, K, N, tiles, blocks, use_coop, policy);
      // The narrow kernels subdivide N after the generic plan. Four
      // partitions suffice for long reductions with >=96 column groups.
      if (use_coop && !use_cm2 && !wide && !kn && c.discrete && K % 32 == 0 && N % 64 == 0) {
        // The three-band shader processes 33..48 rows in one workgroup
        // along M. Counting two 32-row tiles suppresses Split-K until M=48.
        if (M > 32 && M < 48 && aligned_nk_grid_x(c, M, K, N))
          splits = gemm_splits(M, K, N, tiles, gx, true, policy);
        if (M <= 48 && N / 32 >= 96 && splits > 4) splits = 4;
        if (M >= 7 && M <= 32 && N >= 2048 && N < 3072 && K == 4LL * N) splits = 8;
        if (M >= 7 && M <= 12 && K == N && N >= 2048 && N < 3072) splits = 10;
        if (M >= 49 && M <= 64 && std::min(K, N) >= 2048 && std::min(K, N) < 3072 && N / 64 < 224)
          splits = N > K ? 2 : 8;
      }
    }
    while (splits > 1 &&
           (!workspace ||
            reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
            workspace_bytes < rwkv7_quantized_workspace_bytes(M, N, splits))) {
      splits /= 2;
    }
  }

  if (splits > tiles || splits > 65535) {
    if (!(use_gemv && kn && force_split_k == 0 && splits <= ceil_div(K, 32))) {
      throw std::invalid_argument(
          "quantized split exceeds K tiles or grid limit");
    }
  }
  const std::size_t needed = rwkv7_quantized_workspace_bytes(M, N, splits);
  if (splits > 1 &&
      (!workspace ||
       reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
       workspace_bytes < needed)) {
    throw std::invalid_argument(
        "split-K requires a sufficiently large float-aligned workspace");
  }

  const std::uint32_t gz = static_cast<std::uint32_t>(splits);
  if (gx > c.max_wg_count[0] || gy > c.max_wg_count[1] || gz > c.max_wg_count[2]) {
    throw std::invalid_argument("quantized linear grid too large");
  }

  W8LinearPC pc{};
  pc.x = rwkv::vk::bda(x);
  pc.q = rwkv::vk::bda(qweight);
  pc.scales = rwkv::vk::bda(scale);
  pc.y = rwkv::vk::bda(y);
  pc.partial = rwkv::vk::bda(workspace);
  pc.M = static_cast<std::uint32_t>(M);
  pc.K = static_cast<std::uint32_t>(K);
  pc.N = static_cast<std::uint32_t>(N);
  pc.kn = kn ? 1u : 0u;
  pc.splits = static_cast<std::uint32_t>(splits);

  const bool mat_relu_sq = relu_sq && (splits == 1);
  rwkv::vk::PipelineHandle pipe{};
  const auto aligned_gx = aligned_nk_grid_x(c, M, K, N);
  auto dispatch_x = gx;
  auto dispatch_y = gy;
  const W8Rkv3WayPC single{{pc.x}, {pc.q}, {pc.scales}, {pc.y}, pc.M, pc.K, pc.N, 0};
  if (c.tiled_tier3() &&
      dispatch_blocked(stream, single, 1, kn, mat_relu_sq, pc.partial, splits, emit_barrier || splits > 1)) {
    if (splits == 1) return;
    // Split projections share the portable reduction below.
  } else if (wide && dispatch_wide(stream, *wide, single, 1, kn, mat_relu_sq, pc.partial,
                                   splits, emit_barrier || splits > 1)) {
    if (splits == 1) return;
  } else if (use_gemv && !kn && c.supports_subgroup_32() && splits == 1 &&
      (c.coop_f16 || (c.vendor_id == 0x1002 && M > 4 && std::min(K, N) >= 2048 && !force_split_k)) &&
      M >= 4 && K % 512 == 0 && N % 8 == 0 &&
      gy <= c.max_wg_count[0] && std::uint32_t(N / 8) <= c.max_wg_count[1] && ((pc.x | pc.q) & 15u) == 0) {
    // With 9–12 rows, place all three row groups for eight output
    // columns in one workgroup. FFN key keeps the two-column kernel.
    const bool four_cols = M >= 9 && M <= 12 && !mat_relu_sq && N % 16 == 0 &&
                           c.max_wg_size_x >= 192u && std::uint32_t(N / 8) <= c.max_wg_count[0];
    dispatch_x = four_cols ? N / 8 : gy;
    dispatch_y = four_cols ? 1 : N / 8;
    pipe = get_paired_pipe(mat_relu_sq, four_cols, M % 4 != 0, (K / 512) % 5 != 0);
  } else if (use_gemv) {
    pipe = get_gemv_pipe(M == 1, kn, mat_relu_sq);
  } else if (use_cm2) {
    pipe = get_gemm_cm2_pipe(coop_mode, kn, mat_relu_sq);
  } else if (use_coop && !kn && aligned_gx && ((pc.x | pc.q) & 15u) == 0 &&
             std::uint64_t(M) * N * splits <= UINT32_MAX) {
    // Keep the logical Split-K plan even when one physical tile
    // covers both logical row tiles.
    dispatch_x = aligned_gx;
    const bool tall = use_tall96(c, M);
    dispatch_y = tall ? 1u : static_cast<std::uint32_t>(ceil_div(M, 64));
    pipe = get_narrow_pipe(M, false, mat_relu_sq, tall);
  } else if (use_coop) {
    pipe = get_gemm_coop_pipe(coop_mode, kn, mat_relu_sq);
  } else {
    pipe = get_gemm_pipe(coop_mode, mat_relu_sq);
  }

  if (pipe.pipeline && !emit_barrier && splits == 1) {
    rwkv::vk::dispatch_no_barrier(stream, pipe, &pc, sizeof(pc), dispatch_x, dispatch_y, gz);
  } else if (pipe.pipeline) {
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), dispatch_x, dispatch_y, gz);
  }

  // quant_reduce uses the same pairwise tree as residual.glsl only
  // on its aligned vector path. Preserve the scalar fallback ordering.
  const bool decode = planes && *planes == 0;
  if (deferred && (splits == 4 || (decode && (splits == 5 || splits == 8))) &&
      !relu_sq && N % 4 == 0 && (pc.partial & 15u) == 0 && (pc.y & 7u) == 0) {
    if (planes) *planes = splits;
    *deferred = pc.partial;
    return;
  }
  if (splits > 1) {
    launch_reduce(stream, static_cast<const float*>(workspace), y,
                  static_cast<std::size_t>(M) * static_cast<std::size_t>(N),
                  splits, relu_sq, emit_barrier);
  }
}

void rwkv7_w8a16_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::int8_t* qweight, const half* scale,
    W8BLayout layout, half* y, void* workspace,
    std::size_t workspace_bytes, int force_split_k) {
  rwkv7_w8a16_linear_ex_launch(
      stream, M, K, N, x, qweight, scale, layout, y,
      workspace, workspace_bytes, force_split_k,
      /*relu_sq=*/false, /*emit_barrier=*/true);
}

void rwkv7_w8a16_linear_3way_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* xr, const half* xk, const half* xv,
    const std::int8_t* qr, const std::int8_t* qk, const std::int8_t* qv,
    const half* sr, const half* sk, const half* sv,
    half* r, half* k, half* v,
    void* workspace, std::size_t workspace_bytes, bool defer_rkv_barrier) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (!xr || !xk || !xv || !qr || !qk || !qv || !sr || !sk || !sv || !r || !k || !v) {
    throw std::invalid_argument("invalid 3-way quantized linear arguments");
  }
  const auto& c = rwkv::vk::caps();
#ifdef __APPLE__
  if (c.use_metal(M) && !rwkv::vk::graph_is_capturing(stream)) {
    const rwkv::vk::MetalProjection jobs[] = {
        {M, K, N, xr, qr, sr, r}, {M, K, N, xk, qk, sk, k}, {M, K, N, xv, qv, sv, v}};
    if (rwkv::vk::metal_matmul(stream, jobs, 3)) return;
  }
#endif
  const auto submit = defer_rkv_barrier ? rwkv::vk::dispatch_no_barrier : rwkv::vk::dispatch;
  auto fill_rkv_pc = [&]() {
    W8Rkv3WayPC pc{};
    pc.x[0] = rwkv::vk::bda(xr);
    pc.x[1] = rwkv::vk::bda(xk);
    pc.x[2] = rwkv::vk::bda(xv);
    pc.q[0] = rwkv::vk::bda(qr);
    pc.q[1] = rwkv::vk::bda(qk);
    pc.q[2] = rwkv::vk::bda(qv);
    pc.scales[0] = rwkv::vk::bda(sr);
    pc.scales[1] = rwkv::vk::bda(sk);
    pc.scales[2] = rwkv::vk::bda(sv);
    pc.y[0] = rwkv::vk::bda(r);
    pc.y[1] = rwkv::vk::bda(k);
    pc.y[2] = rwkv::vk::bda(v);
    pc.M = static_cast<std::uint32_t>(M);
    pc.K = static_cast<std::uint32_t>(K);
    pc.N = static_cast<std::uint32_t>(N);
    pc.splits = 0u;
    return pc;
  };

  const auto policy = w8_split_policy(c);
  if (c.tiled_tier3() && M >= 5) {
    const auto args = fill_rkv_pc();
    const int splits = M <= 8 ? 1 : gemm_splits(M, K, N, K / 32,
        std::size_t(ceil_div(N, 64)) * ceil_div(M, 64), false, policy);
    const auto bytes = rwkv7_quantized_workspace_bytes(M, N, splits);
    if ((splits == 1 || (workspace && !(rwkv::vk::bda(workspace) & 15) && bytes <= workspace_bytes / 3)) &&
        dispatch_blocked(stream, args, 3, false, false, rwkv::vk::bda(workspace), splits,
                         splits > 1 || !defer_rkv_barrier)) {
      if (splits > 1) reduce_rkv(stream, args, workspace, splits, defer_rkv_barrier);
      return;
    }
  }
  const bool prefer_paired_rkv =
      !c.discrete && c.coop_f16 && c.supports_subgroup_32() && c.subgroup_size != 32u &&
      M >= 4 && M <= 8 && K % 512 == 0 && N % 8 == 0 &&
      (((rwkv::vk::bda(xr) | rwkv::vk::bda(xk) | rwkv::vk::bda(xv) |
         rwkv::vk::bda(qr) | rwkv::vk::bda(qk) | rwkv::vk::bda(qv)) & 15u) == 0);
  if ((!c.coop_f16 || M < crossover(K, N)) && M <= (prefer_paired_rkv ? 3 : 7) && K >= 128 && N >= 64) {
    const int m_rows = (M == 1) ? 1 : 4;
    const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, 4));
    const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, m_rows));
    if (gx <= c.max_wg_count[0] && gy <= c.max_wg_count[1] && 3u <= c.max_wg_count[2]) {
      const W8Rkv3WayPC pc = fill_rkv_pc();
      submit(stream, get_gemv_3way_pipe(M == 1), &pc, sizeof(pc), gx, gy, 3u);
      return;
    }
  }

  if (w8_cm2_enabled(c) && M >= 8 && M <= 256) {
    int mode = 1;
    int tile_m = 64;
    int tile_n = 64;
    if (M <= 32) {
      mode = 0;
      tile_m = 32;
      tile_n = 64;
    } else if (M <= 128) {
      mode = 1;
      tile_m = 64;
      tile_n = 64;
    } else {
      mode = 2;
      tile_m = 64;
      tile_n = 128;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, tile_n));
    const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, tile_m));
    if (gx <= c.max_wg_count[0] && gy <= c.max_wg_count[1] && 3u <= c.max_wg_count[2]) {
      auto args = fill_rkv_pc();
      unsigned splits = gemm_splits(M, K, N, ceil_div(K, 64), std::size_t(gx) * gy * 3, true, policy);
      if (!workspace || (reinterpret_cast<std::uintptr_t>(workspace) & 15u) || N % 4 ||
          splits * 3 > c.max_wg_count[2] ||
          rwkv7_quantized_workspace_bytes(M, N, splits) > workspace_bytes / 3) splits = 1;
      args.splits = splits;
      const BlockedPC pc{args, rwkv::vk::bda(workspace)};
      const auto launch = splits == 1 ? submit : rwkv::vk::dispatch;
      launch(stream, get_gemm_cm2_3way_pipe(mode), &pc, sizeof(pc), gx, gy, 3u * splits);
      if (splits > 1) reduce_rkv(stream, args, workspace, splits, defer_rkv_barrier);
      return;
    }
  }

  if (const auto* wide = M >= crossover(K, N) ? wide_tile(c, M, K, N, false, true) : nullptr) {
    auto args = fill_rkv_pc();
    int splits = wide_splits(*wide, M, K, N, 3);
    if (!workspace || rwkv7_quantized_workspace_bytes(M, N, splits) > workspace_bytes / 3) splits = 1;
    if (dispatch_wide(stream, *wide, args, 3, false, false, rwkv::vk::bda(workspace),
                      splits, splits > 1 || !defer_rkv_barrier)) {
      if (splits > 1) reduce_rkv(stream, args, workspace, splits, defer_rkv_barrier);
      return;
    }
  }
  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, 64));
  const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, 64));
  if (c.coop_f16 && M >= crossover(K, N) && M <= 256 &&
      gx <= c.max_wg_count[0] && gy <= c.max_wg_count[1] && 3u <= c.max_wg_count[2]) {
    const W8Rkv3WayPC pc = fill_rkv_pc();
    const auto aligned_gx = aligned_nk_grid_x(c, M, K, N);
    if (aligned_gx && std::uint64_t(M) * N <= UINT32_MAX &&
        ((pc.x[0] | pc.x[1] | pc.x[2] | pc.q[0] | pc.q[1] | pc.q[2]) & 15u) == 0) {
      const bool tall = use_tall96(c, M);
      const auto pipe = get_narrow_pipe(M, true, false, tall);
      submit(stream, pipe, &pc, sizeof(pc), aligned_gx, tall ? 1u : gy, 3u);
    } else {
      submit(stream, get_gemm_coop_3way_pipe(), &pc, sizeof(pc), gx, gy, 3u);
    }
    return;
  }
  const auto rkv_plan = select_w8_tile(M, N, /*kn=*/false, c.coop_f16, w8_cm2_enabled(c), c.cm2_max_wg_size, K);
  const std::size_t rkv_blocks =
      static_cast<std::size_t>(ceil_div(N, rkv_plan.tile_n)) *
      static_cast<std::size_t>(ceil_div(M, rkv_plan.tile_m));
  const bool independent = rkv_plan.use_gemv
      ? (M >= (prefer_paired_rkv ? 4 : 8) && M <= 12 && (K < 1024 || rkv_blocks >= policy.gemv_target))
      : (gemm_splits(M, K, N, ceil_div(K, rkv_plan.tile_k), rkv_blocks, rkv_plan.use_coop, policy) == 1);
  const auto project = [&](const half* x, const std::int8_t* q, const half* scale, half* y, bool last) {
    rwkv7_w8a16_linear_ex_launch(stream, M, K, N, x, q, scale, W8BLayout::NK, y, workspace, workspace_bytes,
                                /*force_split_k=*/0, /*relu_sq=*/false,
                                /*emit_barrier=*/!independent || (last && !defer_rkv_barrier));
  };
  project(xr, qr, sr, r, false);
  project(xk, qk, sk, k, false);
  project(xv, qv, sv, v, true);
}

void rwkv7_w8a16_unpack_nk_launch(
    cudaStream_t stream, int K, int N,
    const std::int8_t* q, half* out_f16) {
  if (K <= 0 || N <= 0) return;
  if ((K & 15) != 0) {
    throw std::invalid_argument("unpack_nk requires K divisible by 16");
  }
  if (!q || !out_f16) {
    throw std::invalid_argument("invalid unpack_nk arguments");
  }
  const std::uint64_t total_vecs =
      static_cast<std::uint64_t>(N) * static_cast<std::uint64_t>(K >> 4);
  W8DequantNkPC pc{};
  pc.q = rwkv::vk::bda(q);
  pc.scales = 0;
  pc.out_f16 = rwkv::vk::bda(out_f16);
  pc.K = static_cast<std::uint32_t>(K);
  pc.N = static_cast<std::uint32_t>(N);
  rwkv::vk::dispatch(stream, get_unpack_pipe(), &pc, sizeof(pc),
                     grid_1d(total_vecs, 256), 1, 1);
}

void rwkv7_w8a16_scale_f32_to_f16_launch(
    cudaStream_t stream, int M, int N,
    const float* in_f32, const half* scales, half* out_f16) {
  if (M <= 0 || N <= 0) return;
  if (!in_f32 || !scales || !out_f16) {
    throw std::invalid_argument("invalid scale_f32_to_f16 arguments");
  }
  const bool vec4_ok =
      ((N & 3) == 0) &&
      (reinterpret_cast<std::uintptr_t>(in_f32) % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(scales) % 8 == 0) &&
      (reinterpret_cast<std::uintptr_t>(out_f16) % 8 == 0);
  const std::uint64_t items =
      static_cast<std::uint64_t>(M) *
      static_cast<std::uint64_t>(vec4_ok ? (N >> 2) : N);
  W8ScalePC pc{};
  pc.in_f32 = rwkv::vk::bda(in_f32);
  pc.scales = rwkv::vk::bda(scales);
  pc.out_f16 = rwkv::vk::bda(out_f16);
  pc.M = static_cast<std::uint32_t>(M);
  pc.N = static_cast<std::uint32_t>(N);
  rwkv::vk::dispatch(stream, get_scale_pipe(), &pc, sizeof(pc),
                     grid_1d(items, 256), 1, 1);
}
