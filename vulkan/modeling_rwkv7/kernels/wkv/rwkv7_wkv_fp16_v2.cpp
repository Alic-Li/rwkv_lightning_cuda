#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>

#include "rwkv/vulkan/vk_dispatch.hpp"
#include "wkv.vk.hpp"

namespace {

constexpr int kHeadSize = 64;

static const std::uint32_t kWkvFp16V2Spv[] = {
#include "rwkv7_wkv_fp16_v2.spv.inc"
};

static const std::uint32_t kWkvFp16OneFusedSpv[] = {
#include "rwkv7_wkv_fp16_one_fused.spv.inc"
};

static const std::uint32_t kWkvFp16OneFusedPushSpv[] = {
#include "rwkv7_wkv_fp16_one_fused_push.spv.inc"
};

static const std::uint32_t kWkvPackedSpv[] = {
#include "rwkv7_wkv_fp16_one_fused_packed.spv.inc"
};

static const std::uint32_t kWkvPairSpv[] = {
#include "rwkv7_wkv_fp16_one_fused_pair.spv.inc"
};

static const std::uint32_t kWkvColumnSpv[] = {
#include "rwkv7_wkv_fp16_one_fused_column.spv.inc"
};

static const std::uint32_t kWkvPair8Spv[] = {
#include "rwkv7_wkv_fp16_one_fused_pair8.spv.inc"
};

static const std::uint32_t kWkvColumn4Spv[] = {
#include "rwkv7_wkv_fp16_one_fused_column4.spv.inc"
};

static const std::uint32_t kWkvChunkDplrFusedSpv[] = {
#include "rwkv7_wkv_fp16_chunk_dplr_fused.spv.inc"
};

static const std::uint32_t kWkvChunkDplrFusedPushSpv[] = {
#include "rwkv7_wkv_fp16_chunk_dplr_fused_push.spv.inc"
};

struct WkvChunkFusedParams {
  std::uint64_t state;
  std::uint64_t r;
  std::uint64_t w12;
  std::uint64_t w0;
  std::uint64_t k;
  std::uint64_t k_k;
  std::uint64_t a0;
  std::uint64_t a12;
  std::uint64_t k_a;
  std::uint64_t v;
  std::uint64_t r_k;
  std::uint64_t ln_x_w;
  std::uint64_t ln_x_b;
  std::uint64_t g;
  std::uint64_t y2;
  std::int32_t T;
  std::int32_t C;
  std::int32_t H;
  std::int32_t round_w_sum;
};
static_assert(sizeof(WkvChunkFusedParams) == 136, "WkvChunkFusedParams must match std430 layout");

struct WkvFusedParams {
  std::uint64_t state;
  std::uint64_t r;
  std::uint64_t w12;
  std::uint64_t w0;
  std::uint64_t k;
  std::uint64_t k_k;
  std::uint64_t a0;
  std::uint64_t a12;
  std::uint64_t k_a;
  std::uint64_t v;
  std::uint64_t r_k;
  std::uint64_t ln_x_w;
  std::uint64_t ln_x_b;
  std::uint64_t g;
  std::uint64_t y2;
  std::uint64_t elapsed_t;
  std::uint64_t slot_indices;
  std::int32_t C;
  std::int32_t H;
};
static_assert(sizeof(WkvFusedParams) == 144, "WkvFusedParams must match std430 layout");

struct WkvFp16Push {
  std::uint64_t state;
  std::uint64_t r;
  std::uint64_t w;
  std::uint64_t w0;
  std::uint64_t k;
  std::uint64_t v;
  std::uint64_t a;
  std::uint64_t b;
  std::uint64_t y;
  std::uint64_t elapsed_t;
  std::uint64_t slot_indices;
  std::uint64_t cu_seqlens;
  std::uint64_t prefixes;
  std::int32_t T_in;
  std::int32_t C;
  std::int32_t H;
  std::int32_t round_w_sum;
};
static_assert(sizeof(WkvFp16Push) == 120, "WkvFp16Push must match std430 layout");
static_assert(sizeof(WkvFp16Push) <= 128, "WkvFp16Push must fit in 128-byte push constants");

inline rwkv::vk::PipelineHandle make_wkv_fp16_pipeline(const char* name, std::uint32_t lsx, bool split_v) {
  struct SpecData {
    std::uint32_t local_size_x;
    std::uint32_t split_v;
  } spec_data{lsx, split_v ? 1u : 0u};
  static constexpr VkSpecializationMapEntry kMap[2] = {
      {0u, offsetof(SpecData, local_size_x), sizeof(std::uint32_t)},
      {1u, offsetof(SpecData, split_v), sizeof(std::uint32_t)},
  };
  VkSpecializationInfo spec{};
  spec.mapEntryCount = 2u;
  spec.pMapEntries = kMap;
  spec.dataSize = sizeof(spec_data);
  spec.pData = &spec_data;
  return rwkv::vk::get_pipeline(
      name,
      kWkvFp16V2Spv,
      sizeof(kWkvFp16V2Spv) / sizeof(kWkvFp16V2Spv[0]),
      static_cast<std::uint32_t>(sizeof(WkvFp16Push)),
      /*require_subgroup_32=*/false,
      &spec);
}

inline rwkv::vk::PipelineHandle get_wkv_fp16_pipeline(bool split_v) {
  if (split_v) {
    static const rwkv::vk::PipelineHandle pipe_split =
        make_wkv_fp16_pipeline("rwkv7_wkv_fp16_v2_splitv", 32u, true);
    return pipe_split;
  }
  static const rwkv::vk::PipelineHandle pipe_full =
      make_wkv_fp16_pipeline("rwkv7_wkv_fp16_v2", 64u, false);
  return pipe_full;
}

void launch_wkv_fp16_common(
    cudaStream_t stream,
    int num_seqs,
    int T_in,
    int C,
    int H,
    half* state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* slot_indices,
    const half* r,
    const half* w,
    const half* w0,
    const half* k,
    const half* v,
    const half* a,
    const half* b,
    half* y,
    const int* elapsed_t,
    half* prefixes, bool round_w_sum = false) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      (!cu_seqlens && T_in <= 0) ||
      static_cast<std::int64_t>(num_seqs) * H > 2147483647LL) {
    throw std::invalid_argument("invalid WKV FP16 dimensions or grid size");
  }

  WkvFp16Push pc{};
  pc.state = rwkv::vk::bda(state);
  pc.r = rwkv::vk::bda(r);
  pc.w = rwkv::vk::bda(w);
  pc.w0 = rwkv::vk::bda(w0);
  pc.k = rwkv::vk::bda(k);
  pc.v = rwkv::vk::bda(v);
  pc.a = rwkv::vk::bda(a);
  pc.b = rwkv::vk::bda(b);
  pc.y = rwkv::vk::bda(y);
  pc.elapsed_t = rwkv::vk::bda(elapsed_t);
  pc.slot_indices = rwkv::vk::bda(slot_indices);
  pc.cu_seqlens = rwkv::vk::bda(cu_seqlens);
  pc.prefixes = rwkv::vk::bda(prefixes);
  pc.T_in = T_in;
  pc.C = C;
  pc.H = H;
  pc.round_w_sum = round_w_sum;

  const bool split_v = (static_cast<std::int64_t>(num_seqs) * H < 96) && (T_in >= 16);
  const auto pipe = get_wkv_fp16_pipeline(split_v);
  rwkv::vk::dispatch(
      stream,
      pipe,
      &pc,
      static_cast<std::uint32_t>(sizeof(pc)),
      static_cast<std::uint32_t>(num_seqs * H),
      split_v ? 2u : 1u,
      /*gz=*/1u);
}

}  // namespace

void rwkv7_wkv_fp16_seq_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  launch_wkv_fp16_common(
      stream, B, T, C, H, state, nullptr, nullptr,
      r, w, nullptr, k, v, a, b, y, elapsed_t, nullptr);
}

void rwkv7_wkv_fp16_seq_w0_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t, half* prefixes,
    bool round_w_sum) {
  launch_wkv_fp16_common(
      stream, B, T, C, H, state, nullptr, nullptr,
      r, w, w0, k, v, a, b, y, elapsed_t, prefixes, round_w_sum);
}

void rwkv7_wkv_fp16_one_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  launch_wkv_fp16_common(
      stream, B, 1, C, H, state, nullptr, nullptr,
      r, w, nullptr, k, v, a, b, y, elapsed_t, nullptr);
}

void rwkv7_wkv_fp16_one_w0_indexed_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  launch_wkv_fp16_common(
      stream, B, 1, C, H, state, nullptr, slot_indices,
      r, w, w0, k, v, a, b, y, elapsed_t, nullptr);
}

void rwkv7_wkv_fp16_varlen_w0_launch(
    cudaStream_t stream, int num_seqs, int num_decode_seqs, int max_prefill_len,
    int C, int H,
    half* state, const std::int32_t* cu_seqlens, const std::int32_t* slot_indices,
    const half* r, const half* w, const half* w0, const half* k, const half* v,
    const half* a, const half* b, half* y, const int* elapsed_t) {
  if (num_seqs <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      num_decode_seqs < 0 || num_decode_seqs > num_seqs) {
    throw std::invalid_argument("invalid varlen WKV FP16 dimensions");
  }
  if (num_decode_seqs > 0) {
    rwkv7_wkv_fp16_one_w0_indexed_launch(
        stream, num_decode_seqs, C, H, state, slot_indices,
        r, w, w0, k, v, a, b, y, elapsed_t);
  }
  const int num_prefill = num_seqs - num_decode_seqs;
  if (num_prefill <= 0) return;
  const std::int32_t* prefill_cu = cu_seqlens + num_decode_seqs;
  const std::int32_t* prefill_slots = slot_indices + num_decode_seqs;
  launch_wkv_fp16_common(
      stream, num_prefill, max_prefill_len, C, H, state, prefill_cu, prefill_slots,
      r, w, w0, k, v, a, b, y, elapsed_t, nullptr);
}

void rwkv7_wkv_fp16_one_fused_launch(
    cudaStream_t stream, int B, int C, int H,
    half* state, const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, const int* elapsed_t, const std::int32_t* slot_indices,
    DecodeProjection projection) {
  if (B <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      static_cast<std::int64_t>(B) * H > 2147483647LL) {
    throw std::invalid_argument("invalid fused WKV FP16 dimensions or grid size");
  }
  const WkvFusedParams params{
      rwkv::vk::bda(state),
      rwkv::vk::bda(r),
      rwkv::vk::bda(w12),
      rwkv::vk::bda(w0),
      rwkv::vk::bda(k),
      rwkv::vk::bda(k_k),
      rwkv::vk::bda(a0),
      rwkv::vk::bda(a12),
      rwkv::vk::bda(k_a),
      rwkv::vk::bda(v),
      rwkv::vk::bda(r_k),
      rwkv::vk::bda(ln_x_w),
      rwkv::vk::bda(ln_x_b),
      rwkv::vk::bda(g),
      rwkv::vk::bda(y2),
      rwkv::vk::bda(elapsed_t),
      rwkv::vk::bda(slot_indices),
      C,
      H,
  };
  if (rwkv::vk::caps().max_push_constant_size >= sizeof(params)) {
    const auto& caps = rwkv::vk::caps();
    // The packed attention path uses 64 heads per sequence. All heads
    // in a workgroup belong to one row and participate in the same barriers.
    if (projection == DecodeProjection::PackedGemm && B >= 8 && B <= 15 && H == 64 && !slot_indices &&
        caps.coop_mat2 && caps.cm2_max_wg_size >= 256 && caps.max_wg_size_x >= 256 &&
        caps.subgroup_size == 32 && caps.subgroup_size_control && caps.subgroup_arithmetic &&
        caps.shared_memory_bytes >= 8192) {
      if (B == 8 && ((params.state | params.v) & 3ull) == 0) {
        static const auto pair8 = rwkv::vk::get_pipeline(
            "rwkv7_wkv_fp16_one_fused_pair8", kWkvPair8Spv, std::size(kWkvPair8Spv), sizeof(params), true);
        rwkv::vk::dispatch(stream, pair8, &params, sizeof(params), B * H / 8, 1u, 1u);
        return;
      }
      if (B > 8) {
        static const auto column4 = rwkv::vk::get_pipeline(
            "rwkv7_wkv_fp16_one_fused_column4", kWkvColumn4Spv, std::size(kWkvColumn4Spv), sizeof(params), true);
        rwkv::vk::dispatch(stream, column4, &params, sizeof(params), B * H / 4, 1u, 1u);
        return;
      }
    }
    // The single-head pair kernel also handles indexed state. Both V and
    // the recurrent state must support aligned half pairs.
    // At B16 only the W8 graph benefits from switching off the column path.
    const int first_pair_batch = projection == DecodeProjection::W8 ? 16 : 17;
    // Apple runs the column kernel faster on small grids. Its FP32
    // epilogue also matches the packed fallback bitwise on KosmicKrisp.
    // Retain the existing reduction order for large W8 decode grids.
    const bool use_pair = !caps.apple_tier3() ||
        (projection == DecodeProjection::W8 && B * H >= 512);
    if (use_pair && B >= first_pair_batch && B < 48 && caps.subgroup_size == 32 && caps.subgroup_arithmetic &&
        (params.state & 3ull) == 0 && (params.v & 3ull) == 0) {
      static const auto pair = rwkv::vk::get_pipeline(
          "rwkv7_wkv_fp16_one_fused_pair", kWkvPairSpv,
          sizeof(kWkvPairSpv) / sizeof(std::uint32_t), sizeof(params), /*require_subgroup_32=*/true);
      rwkv::vk::dispatch(stream, pair, &params, sizeof(params), static_cast<std::uint32_t>(B * H), 1u, 1u);
      return;
    }
    if ((B <= 16 || (caps.apple_tier3() && B < 48)) && caps.subgroup_size == 32) {
      static const auto column = rwkv::vk::get_pipeline(
          "rwkv7_wkv_fp16_one_fused_column", kWkvColumnSpv,
          sizeof(kWkvColumnSpv) / sizeof(std::uint32_t), sizeof(params));
      rwkv::vk::dispatch(stream, column, &params, sizeof(params), static_cast<std::uint32_t>(B * H), 1u, 1u);
      return;
    }
    // Keep scalar coefficient loads for the smaller shared-state grids.
    if (B >= 64 && rwkv::vk::caps().subgroup_size == 32) {
      static const auto packed = rwkv::vk::get_pipeline(
          "rwkv7_wkv_fp16_one_fused_packed", kWkvPackedSpv,
          sizeof(kWkvPackedSpv) / sizeof(std::uint32_t), sizeof(params));
      rwkv::vk::dispatch(stream, packed, &params, sizeof(params), static_cast<std::uint32_t>(B * H), 1u, 1u);
      return;
    }
    static const auto direct = rwkv::vk::get_pipeline(
        "rwkv7_wkv_fp16_one_fused_push", kWkvFp16OneFusedPushSpv,
        sizeof(kWkvFp16OneFusedPushSpv) / sizeof(std::uint32_t), sizeof(params));
    rwkv::vk::dispatch(stream, direct, &params, sizeof(params), static_cast<std::uint32_t>(B * H), 1u, 1u);
    return;
  }
  struct Push {
    std::uint64_t params;
  } pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  static const rwkv::vk::PipelineHandle pipe = rwkv::vk::get_pipeline(
      "rwkv7_wkv_fp16_one_fused",
      kWkvFp16OneFusedSpv,
      sizeof(kWkvFp16OneFusedSpv) / sizeof(kWkvFp16OneFusedSpv[0]),
      static_cast<std::uint32_t>(sizeof(pc)),
      /*require_subgroup_32=*/false);
  rwkv::vk::dispatch(
      stream,
      pipe,
      &pc,
      static_cast<std::uint32_t>(sizeof(pc)),
      static_cast<std::uint32_t>(B * H),
      /*gy=*/1u,
      /*gz=*/1u);
}

bool rwkv7_wkv_fp16_chunk_dplr_supported(int B, int T, int H) {
  if (B <= 0 || T < 16 || H <= 0) return false;
  static const int mode = []() {
    const char* env = std::getenv("RWKV_VULKAN_WKV_DPLR");
    if (!env || env[0] == '\0' || std::strcmp(env, "auto") == 0) return 1;  // auto (default on when supported)
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) return 0;
    return 2;  // force on ("1")
  }();
  if (mode == 0) return false;
  const auto& caps = rwkv::vk::caps();
  if (!caps.coop_f16 || !caps.subgroup_arithmetic || !caps.subgroup_shuffle ||
      caps.subgroup_size != 32u || !caps.subgroup_size_control ||
      caps.max_wg_size_x < 128u || caps.shared_memory_bytes < 40u * 1024u) {
    return false;
  }
  if (mode == 2) return true;
  // SM-normalized auto heuristic (mirrors CUDA Round-4): enable for T >= 32
  // when 16-token chunk padding waste is small (<= 15% at small grid, <= 11% mid, <= 6% large).
  if (T < 32) return false;
  const int padded_T = ((T + 15) / 16) * 16;
  const std::int64_t blocks = static_cast<std::int64_t>(B) * H;
  const std::int64_t sm = caps.sm_count ? static_cast<std::int64_t>(caps.sm_count) : 46LL;
  if (blocks <= sm) {
    return T * 100 >= padded_T * 85;
  }
  if (blocks <= sm * 6) {
    return T >= 48 && T * 100 >= padded_T * 89;
  }
  return T >= 64 && T * 100 >= padded_T * 94;
}

void rwkv7_wkv_fp16_chunk_dplr_fused_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    half* state, const half* r, const half* w12, const half* w0,
    const half* k, const half* k_k, const half* a0, const half* a12, const half* k_a,
    const half* v, const half* r_k, const half* ln_x_w, const half* ln_x_b, const half* g,
    half* y2, bool round_w_sum) {
  if (B <= 0 || T <= 0 || H <= 0 || C != static_cast<std::int64_t>(H) * kHeadSize ||
      static_cast<std::int64_t>(B) * H > 2147483647LL) {
    throw std::invalid_argument("invalid chunk DPLR WKV FP16 dimensions or grid size");
  }
  const WkvChunkFusedParams params{
      rwkv::vk::bda(state),
      rwkv::vk::bda(r),
      rwkv::vk::bda(w12),
      rwkv::vk::bda(w0),
      rwkv::vk::bda(k),
      rwkv::vk::bda(k_k),
      rwkv::vk::bda(a0),
      rwkv::vk::bda(a12),
      rwkv::vk::bda(k_a),
      rwkv::vk::bda(v),
      rwkv::vk::bda(r_k),
      rwkv::vk::bda(ln_x_w),
      rwkv::vk::bda(ln_x_b),
      rwkv::vk::bda(g),
      rwkv::vk::bda(y2),
      T,
      C,
      H,
      round_w_sum ? 1 : 0,
  };
  if (rwkv::vk::caps().max_push_constant_size >= sizeof(params)) {
    static const auto pipe_push = rwkv::vk::get_pipeline(
        "rwkv7_wkv_fp16_chunk_dplr_fused_push",
        kWkvChunkDplrFusedPushSpv,
        std::size(kWkvChunkDplrFusedPushSpv),
        static_cast<std::uint32_t>(sizeof(params)),
        /*require_subgroup_32=*/true);
    rwkv::vk::dispatch(stream, pipe_push, &params, static_cast<std::uint32_t>(sizeof(params)),
                       static_cast<std::uint32_t>(B * H), 1u, 1u);
    return;
  }
  struct Push {
    std::uint64_t params;
  } pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  static const auto pipe = rwkv::vk::get_pipeline(
      "rwkv7_wkv_fp16_chunk_dplr_fused",
      kWkvChunkDplrFusedSpv,
      std::size(kWkvChunkDplrFusedSpv),
      static_cast<std::uint32_t>(sizeof(pc)),
      /*require_subgroup_32=*/true);
  rwkv::vk::dispatch(stream, pipe, &pc, static_cast<std::uint32_t>(sizeof(pc)),
                     static_cast<std::uint32_t>(B * H), 1u, 1u);
}
