#include "rwkv/runtime/quantized_workspace.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace {

static const std::uint32_t kW8a16GemvSpv[] = {
#include "w8a16_gemv.spv.inc"
};

static const std::uint32_t kW8a16GemmSpv[] = {
#include "w8a16_gemm.spv.inc"
};

static const std::uint32_t kW8a16GemmCoopSpv[] = {
#include "w8a16_gemm_coop.spv.inc"
};

static const std::uint32_t kNarrowSpv[] = {
#include "w8a16_gemm_coop_narrow.spv.inc"
};
static const std::uint32_t kNarrow3WaySpv[] = {
#include "w8a16_gemm_coop_narrow_3way.spv.inc"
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
  std::uint32_t pad;
};
static_assert(sizeof(W8Rkv3WayPC) == 112 && sizeof(W8Rkv3WayPC) <= 128,
              "W8Rkv3WayPC must fit in push constants");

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
  rwkv::vk::PipelineHandle gemv[2][2][2]{};          // [m_rows_1][kn][relu_sq]
  rwkv::vk::PipelineHandle gemm[2]{};                // [relu_sq] non-coop fallback
  rwkv::vk::PipelineHandle gemm_coop[2][2]{};        // [kn][relu_sq] 64x128
  rwkv::vk::PipelineHandle narrow[2][3]{};           // [M == 32][linear, relu_sq, RKV]
  rwkv::vk::PipelineHandle gemm_coop_small[2][2]{};  // [kn][relu_sq] 32x64
  rwkv::vk::PipelineHandle gemm_coop_64x64[2][2]{};  // [kn][relu_sq] 64x64
  rwkv::vk::PipelineHandle gemm_coop_3way{};         // 64x64 NK 3-way RKV
  rwkv::vk::PipelineHandle gemm_cm2[4][2][2]{};      // [mode: 0=32x64,1=64x64,2=64x128,3=128x128][kn][relu_sq]
  rwkv::vk::PipelineHandle gemm_cm2_3way[3]{};       // [mode: 0=32x64,1=64x64,2=64x128] NK 3-way RKV
  rwkv::vk::PipelineHandle gemv_3way[2]{};           // [m_rows_1] NK 3-way RKV
  rwkv::vk::PipelineHandle dequant_nk[2]{};          // [apply_scale]
  rwkv::vk::PipelineHandle scale_f32_to_f16{};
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
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_gemm_pipe(bool relu_sq) {
  auto& slot = pipe_cache().gemm[relu_sq ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 spec_val = relu_sq ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
    const VkSpecializationInfo spec{1, &entry, sizeof(VkBool32), &spec_val};
    slot = rwkv::vk::get_pipeline(
        relu_sq ? "w8a16_gemm_relusq" : "w8a16_gemm",
        kW8a16GemmSpv,
        sizeof(kW8a16GemmSpv) / sizeof(std::uint32_t),
        sizeof(W8LinearPC),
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

rwkv::vk::PipelineHandle get_narrow_pipe(int M, bool rkv, bool relu_sq) {
  const int mode = rkv ? 2 : int(relu_sq);
  auto& slot = pipe_cache().narrow[M == 32][mode];
  if (slot.pipeline == VK_NULL_HANDLE) {
    static const char* names[2][3] = {
        {"w8_narrow16", "w8_narrow16_rsq", "w8_narrow16_3way"},
        {"w8_narrow32", "w8_narrow32_rsq", "w8_narrow32_3way"}};
    const std::uint32_t data[] = {std::uint32_t(M / 16), std::uint32_t(relu_sq)};
    const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
    const VkSpecializationInfo spec{2, entries, sizeof(data), data};
    slot = rwkv::vk::get_pipeline(
        names[M == 32][mode], rkv ? kNarrow3WaySpv : kNarrowSpv,
        (rkv ? sizeof(kNarrow3WaySpv) : sizeof(kNarrowSpv)) / sizeof(std::uint32_t),
        rkv ? sizeof(W8Rkv3WayPC) : sizeof(W8LinearPC), true, &spec);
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
        kNames[mode], kSpv[mode], kWords[mode], sizeof(W8Rkv3WayPC),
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
        /*require_subgroup_32=*/false,
        &spec);
  }
  return slot;
}

rwkv::vk::PipelineHandle get_dequant_pipe(bool apply_scale) {
  auto& slot = pipe_cache().dequant_nk[apply_scale ? 1 : 0];
  if (slot.pipeline == VK_NULL_HANDLE) {
    const VkBool32 spec_val = apply_scale ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
    const VkSpecializationInfo spec{1, &entry, sizeof(VkBool32), &spec_val};
    slot = rwkv::vk::get_pipeline(
        apply_scale ? "w8a16_dequant_nk" : "w8a16_unpack_nk",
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

struct W8TilePlan {
  bool use_gemv = false;
  bool use_coop = false;
  bool use_cm2 = false;
  int coop_mode = 0;  // coop1: 0=32x64,1=64x64,2=64x128; cm2: 0=32x64,1=64x64,2=64x128,3=128x128
  int tile_n = 64;
  int tile_m = 64;
  int tile_k = 32;
};

W8TilePlan select_w8_tile(int M, int N, bool kn, bool has_coop_f16,
                          bool has_cm2, std::uint32_t cm2_max_wg_size, int K = 0) {
  (void)K;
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

  p.use_gemv = (M <= 12);
  p.use_coop = !p.use_gemv && has_coop_f16;
  const std::size_t blocks_64x128 =
      static_cast<std::size_t>(ceil_div(N, 128)) *
      static_cast<std::size_t>(ceil_div(M, 64));
  // 64x128 (30 KiB) when M>=48 filling >=80 tiles; 64x64 (20 KiB) for M>=48; 32x64 (15 KiB) for 13<=M<48.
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
  } else {
    p.tile_n = 64;
    p.tile_m = 64;
    p.tile_k = 32;
  }
  return p;
}

}  // namespace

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
    bool relu_sq, bool emit_barrier) {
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
  const auto plan = select_w8_tile(M, N, kn, c.coop_f16, w8_cm2_enabled(c), c.cm2_max_wg_size, K);
  const bool use_gemv = plan.use_gemv;
  const bool use_coop = plan.use_coop;
  const bool use_cm2 = plan.use_cm2;
  const int coop_mode = plan.coop_mode;
  const int tile_n = plan.tile_n;
  const int tile_m = plan.tile_m;
  const int tile_k = plan.tile_k;

  const int tiles = ceil_div(K, tile_k);
  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, tile_n));
  const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, tile_m));

  int splits = force_split_k ? force_split_k : 1;
  if (force_split_k == 0) {
    const std::size_t blocks =
        static_cast<std::size_t>(gx) * static_cast<std::size_t>(gy);
    constexpr std::size_t kMaxAutoPartialBytes = std::size_t(32) << 20;
    if (use_gemv) {
      if (K >= 1024 && blocks < 188) {
        const int auto_tiles = kn ? ceil_div(K, 32) : tiles;
        while (splits < 32 &&
               blocks * static_cast<std::size_t>(splits) < 188 &&
               auto_tiles / (splits * 2) >= 2 &&
               rwkv7_quantized_workspace_bytes(M, N, splits * 2) <= kMaxAutoPartialBytes) {
          splits *= 2;
        }
      }
    } else if (blocks < 120) {
      const int max_splits = use_coop ? ((K >= 8192) ? 6 : 4) : 4;
      const std::size_t partial_cap = use_coop ? kMaxAutoPartialBytes : (std::size_t(16) << 20);
      constexpr std::size_t kTargetWgs = 280;
      for (int cand : {2, 3, 4, 6}) {
        if (cand > max_splits) break;
        if (blocks * static_cast<std::size_t>(splits) >= kTargetWgs) break;
        if (tiles / cand >= 4 &&
            rwkv7_quantized_workspace_bytes(M, N, cand) <= partial_cap) {
          splits = cand;
        }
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
  if (use_gemv) {
    pipe = get_gemv_pipe(M == 1, kn, mat_relu_sq);
  } else if (use_cm2) {
    pipe = get_gemm_cm2_pipe(coop_mode, kn, mat_relu_sq);
  } else if (use_coop && !kn && (M == 16 || M == 32) && K % 32 == 0 && N % 64 == 0 &&
             ((pc.x | pc.q) & 15u) == 0 && std::uint64_t(M) * N * splits <= UINT32_MAX) {
    pipe = get_narrow_pipe(M, false, mat_relu_sq);
  } else if (use_coop) {
    pipe = get_gemm_coop_pipe(coop_mode, kn, mat_relu_sq);
  } else {
    pipe = get_gemm_pipe(mat_relu_sq);
  }

  if (!emit_barrier && splits == 1) {
    rwkv::vk::dispatch_no_barrier(stream, pipe, &pc, sizeof(pc), gx, gy, gz);
  } else {
    rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, gz);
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
    void* workspace, std::size_t workspace_bytes) {
  if (M <= 0 || K <= 0 || N <= 0) return;
  if (!xr || !xk || !xv || !qr || !qk || !qv || !sr || !sk || !sv || !r || !k || !v) {
    throw std::invalid_argument("invalid 3-way quantized linear arguments");
  }
  const auto& c = rwkv::vk::caps();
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
    pc.pad = 0u;
    return pc;
  };

  if (M <= 7 && K >= 128 && N >= 64) {
    const int m_rows = (M == 1) ? 1 : 4;
    const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, 4));
    const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, m_rows));
    if (gx <= c.max_wg_count[0] && gy <= c.max_wg_count[1] && 3u <= c.max_wg_count[2]) {
      const W8Rkv3WayPC pc = fill_rkv_pc();
      rwkv::vk::dispatch(stream, get_gemv_3way_pipe(M == 1), &pc, sizeof(pc), gx, gy, 3u);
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
      const W8Rkv3WayPC pc = fill_rkv_pc();
      rwkv::vk::dispatch(stream, get_gemm_cm2_3way_pipe(mode), &pc, sizeof(pc), gx, gy, 3u);
      return;
    }
  }

  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div(N, 64));
  const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div(M, 64));
  if (c.coop_f16 && M >= 16 && M <= 128 &&
      gx <= c.max_wg_count[0] && gy <= c.max_wg_count[1] && 3u <= c.max_wg_count[2]) {
    const W8Rkv3WayPC pc = fill_rkv_pc();
    if ((M == 16 || M == 32) && K % 32 == 0 && N % 64 == 0 && std::uint64_t(M) * N <= UINT32_MAX &&
        ((pc.x[0] | pc.x[1] | pc.x[2] | pc.q[0] | pc.q[1] | pc.q[2]) & 15u) == 0) {
      rwkv::vk::dispatch(stream, get_narrow_pipe(M, true, false), &pc, sizeof(pc), gx, 1u, 3u);
    } else {
      rwkv::vk::dispatch(stream, get_gemm_coop_3way_pipe(), &pc, sizeof(pc), gx, gy, 3u);
    }
    return;
  }
  rwkv7_w8a16_linear_launch(
      stream, M, K, N, xr, qr, sr, W8BLayout::NK, r, workspace, workspace_bytes);
  rwkv7_w8a16_linear_launch(
      stream, M, K, N, xk, qk, sk, W8BLayout::NK, k, workspace, workspace_bytes);
  rwkv7_w8a16_linear_launch(
      stream, M, K, N, xv, qv, sv, W8BLayout::NK, v, workspace, workspace_bytes);
}

void rwkv7_w8a16_dequant_nk_launch(
    cudaStream_t stream, int K, int N,
    const std::int8_t* q, const half* s, half* out_f16) {
  if (K <= 0 || N <= 0) return;
  if ((K & 15) != 0) {
    throw std::invalid_argument("dequant_nk requires K divisible by 16");
  }
  if (!q || !s || !out_f16) {
    throw std::invalid_argument("invalid dequant_nk arguments");
  }
  const std::uint64_t total_vecs =
      static_cast<std::uint64_t>(N) * static_cast<std::uint64_t>(K >> 4);
  W8DequantNkPC pc{};
  pc.q = rwkv::vk::bda(q);
  pc.scales = rwkv::vk::bda(s);
  pc.out_f16 = rwkv::vk::bda(out_f16);
  pc.K = static_cast<std::uint32_t>(K);
  pc.N = static_cast<std::uint32_t>(N);
  rwkv::vk::dispatch(stream, get_dequant_pipe(true), &pc, sizeof(pc),
                     grid_1d(total_vecs, 256), 1, 1);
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
  rwkv::vk::dispatch(stream, get_dequant_pipe(false), &pc, sizeof(pc),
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
