#include "time_channel_mix.vk.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

#include "rwkv/vulkan/vk_dispatch.hpp"

namespace {

constexpr int HEAD_SIZE = 64;

static const std::uint32_t kTmixMix6Spv[] = {
#include "tmix_mix6.spv.inc"
};

static const std::uint32_t kTmixKkAGateSpv[] = {
#include "tmix_kk_a_gate.spv.inc"
};

static const std::uint32_t kTmixLnxRkvresXgSpv[] = {
#include "tmix_lnx_rkvres_xg.spv.inc"
};

static const std::uint32_t kTmixVresGateSpv[] = {
#include "tmix_vres_gate.spv.inc"
};

static const std::uint32_t kCmixMixSpv[] = {
#include "cmix_mix.spv.inc"
};

static const std::uint32_t kTmixMix6IndexedSpv[] = {
#include "tmix_mix6_indexed.spv.inc"
};

static const std::uint32_t kTmixMix6VarlenSpv[] = {
#include "tmix_mix6_varlen.spv.inc"
};

static const std::uint32_t kCmixMixVarlenSpv[] = {
#include "cmix_mix_varlen.spv.inc"
};

static const std::uint32_t kUpdateShiftStateVarlenSpv[] = {
#include "update_shift_state_varlen.spv.inc"
};

inline std::uint64_t ceil_div_u64(std::uint64_t n, std::uint64_t d) {
  return (n + d - 1u) / d;
}

inline std::pair<std::uint32_t, std::uint32_t> grid_2d(std::uint64_t workgroups) {
  constexpr std::uint64_t kMaxX = 65535u;
  if (workgroups <= kMaxX) {
    return {static_cast<std::uint32_t>(workgroups), 1u};
  }
  const std::uint32_t gy = static_cast<std::uint32_t>(ceil_div_u64(workgroups, kMaxX));
  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div_u64(workgroups, gy));
  return {gx, gy};
}

struct ParamsPtrPC {
  std::uint64_t params;
};
static_assert(sizeof(ParamsPtrPC) <= 128);

struct TmixMix6Params {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t x_r;
  std::uint64_t x_w;
  std::uint64_t x_k;
  std::uint64_t x_v;
  std::uint64_t x_a;
  std::uint64_t x_g;
  std::uint64_t out_r;
  std::uint64_t out_w;
  std::uint64_t out_k;
  std::uint64_t out_v;
  std::uint64_t out_a;
  std::uint64_t out_g;
  std::uint64_t total_pairs;
  std::int32_t T;
  std::int32_t C;
  std::int32_t use_vec4;
  std::int32_t update_state;
};

struct TmixKkAGatePC {
  std::uint64_t k;
  std::uint64_t k_k;
  std::uint64_t a0;
  std::uint64_t a12;
  std::uint64_t k_a;
  std::uint64_t new_k;
  std::uint64_t neg_kk;
  std::uint64_t kka;
  std::uint64_t bth_size;
  std::int32_t H;
  std::int32_t use_vec8;
};
static_assert(sizeof(TmixKkAGatePC) <= 128);

struct TmixLnxRkvresXgPC {
  std::uint64_t x;
  std::uint64_t r;
  std::uint64_t k;
  std::uint64_t v;
  std::uint64_t r_k;
  std::uint64_t weight;
  std::uint64_t bias;
  std::uint64_t g;
  std::uint64_t out_;
  std::uint64_t bth_size;
  std::int32_t H;
  std::int32_t use_vec8;
};
static_assert(sizeof(TmixLnxRkvresXgPC) <= 128);

struct TmixVresGatePC {
  std::uint64_t v;
  std::uint64_t v_first;
  std::uint64_t v0;
  std::uint64_t v12;
  std::uint64_t out_;
  std::uint64_t total;
  std::int32_t C;
  std::int32_t rows;
};
static_assert(sizeof(TmixVresGatePC) <= 128);

struct CmixMixPC {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t x_k;
  std::uint64_t out_;
  std::uint64_t total_pairs;
  std::int32_t T;
  std::int32_t C;
  std::int32_t use_vec4;
  std::int32_t update_state;
};
static_assert(sizeof(CmixMixPC) <= 128);

struct TmixMix6IndexedParams {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t slot_indices;
  std::uint64_t x_r;
  std::uint64_t x_w;
  std::uint64_t x_k;
  std::uint64_t x_v;
  std::uint64_t x_a;
  std::uint64_t x_g;
  std::uint64_t out_r;
  std::uint64_t out_w;
  std::uint64_t out_k;
  std::uint64_t out_v;
  std::uint64_t out_a;
  std::uint64_t out_g;
  std::uint64_t total_pairs;
  std::int32_t C;
  std::int32_t use_vec4;
};

struct TmixMix6VarlenParams {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t token_prev_slot;
  std::uint64_t x_r;
  std::uint64_t x_w;
  std::uint64_t x_k;
  std::uint64_t x_v;
  std::uint64_t x_a;
  std::uint64_t x_g;
  std::uint64_t out_r;
  std::uint64_t out_w;
  std::uint64_t out_k;
  std::uint64_t out_v;
  std::uint64_t out_a;
  std::uint64_t out_g;
  std::uint64_t total_pairs;
  std::int32_t C;
  std::int32_t use_vec4;
};

struct CmixMixVarlenPC {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t token_prev_slot;
  std::uint64_t x_k;
  std::uint64_t out_;
  std::uint64_t total_pairs;
  std::int32_t C;
  std::int32_t use_vec4;
};
static_assert(sizeof(CmixMixVarlenPC) <= 128);

struct UpdateShiftStateVarlenPC {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t seq_last_tok;
  std::uint64_t seq_slots;
  std::uint64_t total_pairs;
  std::int32_t C;
  std::int32_t _pad;
};
static_assert(sizeof(UpdateShiftStateVarlenPC) <= 128);

}  // namespace

void rwkv7_tmix_mix6_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, half* shift_state,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, bool update_state) {
  if (B <= 0 || T <= 0 || C <= 0 || (C & 1)) {
    throw std::invalid_argument("time mixing requires positive dimensions and even channels");
  }
  const std::uint64_t total_pairs =
      static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(T) * static_cast<std::uint64_t>(C >> 1);
  const std::uint64_t align_mask =
      rwkv::vk::bda(x) | rwkv::vk::bda(shift_state) |
      rwkv::vk::bda(x_r) | rwkv::vk::bda(x_w) | rwkv::vk::bda(x_k) |
      rwkv::vk::bda(x_v) | rwkv::vk::bda(x_a) | rwkv::vk::bda(x_g) |
      rwkv::vk::bda(out_r) | rwkv::vk::bda(out_w) | rwkv::vk::bda(out_k) |
      rwkv::vk::bda(out_v) | rwkv::vk::bda(out_a) | rwkv::vk::bda(out_g);
  const bool use_vec4 = ((C & 3) == 0) && ((align_mask & 7ull) == 0ull);
  TmixMix6Params params{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(x_r),
      rwkv::vk::bda(x_w),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(x_v),
      rwkv::vk::bda(x_a),
      rwkv::vk::bda(x_g),
      rwkv::vk::bda(out_r),
      rwkv::vk::bda(out_w),
      rwkv::vk::bda(out_k),
      rwkv::vk::bda(out_v),
      rwkv::vk::bda(out_a),
      rwkv::vk::bda(out_g),
      total_pairs,
      T,
      C,
      use_vec4 ? 1 : 0,
      update_state ? 1 : 0,
  };
  const ParamsPtrPC pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_mix6", kTmixMix6Spv, sizeof(kTmixMix6Spv) / sizeof(std::uint32_t), sizeof(pc));
  const std::uint64_t work = use_vec4 ? (total_pairs >> 1) : total_pairs;
  const auto [gx, gy] = grid_2d(ceil_div_u64(work, 256u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_tmix_kk_a_gate_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    const half* k, const half* k_k, const half* a0,
    const half* a12, const half* k_a,
    half* new_k, half* neg_kk, half* kka) {
  if (B <= 0 || T <= 0 || H <= 0 || static_cast<std::int64_t>(C) != static_cast<std::int64_t>(H) * HEAD_SIZE) {
    throw std::invalid_argument("time mixing requires positive dimensions and 64 channels per head");
  }
  const std::uint64_t bth_size =
      static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(T) * static_cast<std::uint64_t>(H);
  const std::uint64_t k_addr = rwkv::vk::bda(k);
  const std::uint64_t kk_addr = rwkv::vk::bda(k_k);
  const std::uint64_t a0_addr = rwkv::vk::bda(a0);
  const std::uint64_t a12_addr = rwkv::vk::bda(a12);
  const std::uint64_t ka_addr = rwkv::vk::bda(k_a);
  const std::uint64_t nk_addr = rwkv::vk::bda(new_k);
  const std::uint64_t nkk_addr = rwkv::vk::bda(neg_kk);
  const std::uint64_t kka_addr = rwkv::vk::bda(kka);
  const std::uint64_t align_mask =
      k_addr | kk_addr | a0_addr | a12_addr | ka_addr | nk_addr | nkk_addr | kka_addr;
  const bool use_vec8 = (bth_size >= 512u) && ((align_mask & 15ull) == 0ull);
  const TmixKkAGatePC pc{
      k_addr,
      kk_addr,
      a0_addr,
      a12_addr,
      ka_addr,
      nk_addr,
      nkk_addr,
      kka_addr,
      bth_size,
      H,
      use_vec8 ? 1 : 0,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_kk_a_gate", kTmixKkAGateSpv, sizeof(kTmixKkAGateSpv) / sizeof(std::uint32_t), sizeof(pc));
  const auto [gx, gy] = grid_2d(ceil_div_u64(bth_size, use_vec8 ? 16u : 4u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_tmix_lnx_rkvres_xg_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    const half* x, const half* r, const half* k, const half* v,
    const half* r_k, const half* weight, const half* bias,
    const half* g, half* out) {
  if (B <= 0 || T <= 0 || H <= 0 || static_cast<std::int64_t>(C) != static_cast<std::int64_t>(H) * HEAD_SIZE) {
    throw std::invalid_argument("time mixing requires positive dimensions and 64 channels per head");
  }
  const std::uint64_t bth_size =
      static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(T) * static_cast<std::uint64_t>(H);
  const TmixLnxRkvresXgPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(r),
      rwkv::vk::bda(k),
      rwkv::vk::bda(v),
      rwkv::vk::bda(r_k),
      rwkv::vk::bda(weight),
      rwkv::vk::bda(bias),
      rwkv::vk::bda(g),
      rwkv::vk::bda(out),
      bth_size,
      H,
      0,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_lnx_rkvres_xg",
      kTmixLnxRkvresXgSpv,
      sizeof(kTmixLnxRkvresXgSpv) / sizeof(std::uint32_t),
      sizeof(pc));
  const auto [gx, gy] = grid_2d(bth_size);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_tmix_vres_gate_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* v, const half* v_first, const half* v0,
    const half* v12, half* out) {
  if (B <= 0 || T <= 0 || C <= 0) {
    throw std::invalid_argument("time mixing requires positive dimensions");
  }
  const int rows = B * T;
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(C);
  const std::uint64_t v_addr = rwkv::vk::bda(v);
  const std::uint64_t vf_addr = rwkv::vk::bda(v_first);
  const std::uint64_t v0_addr = rwkv::vk::bda(v0);
  const std::uint64_t v12_addr = rwkv::vk::bda(v12);
  const std::uint64_t out_addr = rwkv::vk::bda(out);
  const std::uint64_t align_mask = v_addr | vf_addr | v0_addr | v12_addr | out_addr;
  const std::uint32_t c_units =
      (((C & 7) == 0) && ((align_mask & 15ull) == 0ull)) ? static_cast<std::uint32_t>(C >> 3)
      : ((((C & 3) == 0) && ((align_mask & 7ull) == 0ull)) ? static_cast<std::uint32_t>(C >> 2)
      : ((((C & 1) == 0) && ((align_mask & 3ull) == 0ull)) ? static_cast<std::uint32_t>(C >> 1)
                                                           : static_cast<std::uint32_t>(C)));
  const TmixVresGatePC pc{v_addr, vf_addr, v0_addr, v12_addr, out_addr, total, C, rows};
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_vres_gate", kTmixVresGateSpv, sizeof(kTmixVresGateSpv) / sizeof(std::uint32_t), sizeof(pc));
  const std::uint32_t gx = static_cast<std::uint32_t>(ceil_div_u64(c_units, 256u));
  const std::uint32_t gy = static_cast<std::uint32_t>(rows < 65535 ? rows : 65535);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_cmix_mix_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, half* shift_state, const half* x_k, half* out, bool update_state) {
  if (B <= 0 || T <= 0 || C <= 0 || (C & 1)) {
    throw std::invalid_argument("time mixing requires positive dimensions and even channels");
  }
  const std::uint64_t total_pairs =
      static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(T) * static_cast<std::uint64_t>(C >> 1);
  const std::uint64_t align_mask =
      rwkv::vk::bda(x) | rwkv::vk::bda(shift_state) | rwkv::vk::bda(x_k) | rwkv::vk::bda(out);
  const bool use_vec4 = ((C & 3) == 0) && ((align_mask & 7ull) == 0ull);
  const CmixMixPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(out),
      total_pairs,
      T,
      C,
      use_vec4 ? 1 : 0,
      update_state ? 1 : 0,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "cmix_mix", kCmixMixSpv, sizeof(kCmixMixSpv) / sizeof(std::uint32_t), sizeof(pc));
  const std::uint64_t work = use_vec4 ? (total_pairs >> 1) : total_pairs;
  const auto [gx, gy] = grid_2d(ceil_div_u64(work, 256u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_tmix_mix6_indexed_launch(
    cudaStream_t stream, int B, int C,
    const half* x, half* shift_state, const std::int32_t* slot_indices,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g) {
  if (B <= 0 || C <= 0 || (C & 1)) {
    throw std::invalid_argument("indexed time mixing requires positive dimensions and even channels");
  }
  const std::uint64_t total_pairs = static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(C >> 1);
  const std::uint64_t align_mask =
      rwkv::vk::bda(x) | rwkv::vk::bda(shift_state) |
      rwkv::vk::bda(x_r) | rwkv::vk::bda(x_w) | rwkv::vk::bda(x_k) |
      rwkv::vk::bda(x_v) | rwkv::vk::bda(x_a) | rwkv::vk::bda(x_g) |
      rwkv::vk::bda(out_r) | rwkv::vk::bda(out_w) | rwkv::vk::bda(out_k) |
      rwkv::vk::bda(out_v) | rwkv::vk::bda(out_a) | rwkv::vk::bda(out_g);
  const bool use_vec4 = ((C & 3) == 0) && ((align_mask & 7ull) == 0ull);
  TmixMix6IndexedParams params{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(slot_indices),
      rwkv::vk::bda(x_r),
      rwkv::vk::bda(x_w),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(x_v),
      rwkv::vk::bda(x_a),
      rwkv::vk::bda(x_g),
      rwkv::vk::bda(out_r),
      rwkv::vk::bda(out_w),
      rwkv::vk::bda(out_k),
      rwkv::vk::bda(out_v),
      rwkv::vk::bda(out_a),
      rwkv::vk::bda(out_g),
      total_pairs,
      C,
      use_vec4 ? 1 : 0,
  };
  const ParamsPtrPC pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_mix6_indexed",
      kTmixMix6IndexedSpv,
      sizeof(kTmixMix6IndexedSpv) / sizeof(std::uint32_t),
      sizeof(pc));
  const std::uint64_t work = use_vec4 ? (total_pairs >> 1) : total_pairs;
  const auto [gx, gy] = grid_2d(ceil_div_u64(work, 256u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);
}

void rwkv7_tmix_mix6_varlen_launch(
    cudaStream_t stream, int total_tokens, int num_seqs, int C,
    const half* x, half* shift_state,
    const std::int32_t* token_prev_slot, const std::int32_t* seq_last_tok, const std::int32_t* seq_slots,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g) {
  if (total_tokens <= 0 || num_seqs <= 0 || C <= 0 || (C & 1)) {
    throw std::invalid_argument("varlen time mixing requires positive dimensions and even channels");
  }
  const std::uint64_t total_pairs =
      static_cast<std::uint64_t>(total_tokens) * static_cast<std::uint64_t>(C >> 1);
  const std::uint64_t align_mask =
      rwkv::vk::bda(x) | rwkv::vk::bda(shift_state) |
      rwkv::vk::bda(x_r) | rwkv::vk::bda(x_w) | rwkv::vk::bda(x_k) |
      rwkv::vk::bda(x_v) | rwkv::vk::bda(x_a) | rwkv::vk::bda(x_g) |
      rwkv::vk::bda(out_r) | rwkv::vk::bda(out_w) | rwkv::vk::bda(out_k) |
      rwkv::vk::bda(out_v) | rwkv::vk::bda(out_a) | rwkv::vk::bda(out_g);
  const bool use_vec4 = ((C & 3) == 0) && ((align_mask & 7ull) == 0ull);
  TmixMix6VarlenParams params{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(token_prev_slot),
      rwkv::vk::bda(x_r),
      rwkv::vk::bda(x_w),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(x_v),
      rwkv::vk::bda(x_a),
      rwkv::vk::bda(x_g),
      rwkv::vk::bda(out_r),
      rwkv::vk::bda(out_w),
      rwkv::vk::bda(out_k),
      rwkv::vk::bda(out_v),
      rwkv::vk::bda(out_a),
      rwkv::vk::bda(out_g),
      total_pairs,
      C,
      use_vec4 ? 1 : 0,
  };
  const ParamsPtrPC pc{rwkv::vk::upload_params(stream, &params, sizeof(params))};
  static const auto pipe = rwkv::vk::get_pipeline(
      "tmix_mix6_varlen",
      kTmixMix6VarlenSpv,
      sizeof(kTmixMix6VarlenSpv) / sizeof(std::uint32_t),
      sizeof(pc));
  const std::uint64_t work = use_vec4 ? (total_pairs >> 1) : total_pairs;
  const auto [gx, gy] = grid_2d(ceil_div_u64(work, 256u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);

  const std::uint64_t state_pairs =
      static_cast<std::uint64_t>(num_seqs) * static_cast<std::uint64_t>(C >> 1);
  const UpdateShiftStateVarlenPC spc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(seq_last_tok),
      rwkv::vk::bda(seq_slots),
      state_pairs,
      C,
      0,
  };
  static const auto spipe = rwkv::vk::get_pipeline(
      "update_shift_state_varlen",
      kUpdateShiftStateVarlenSpv,
      sizeof(kUpdateShiftStateVarlenSpv) / sizeof(std::uint32_t),
      sizeof(spc));
  const auto [sgx, sgy] = grid_2d(ceil_div_u64(state_pairs, 256u));
  rwkv::vk::dispatch(stream, spipe, &spc, sizeof(spc), sgx, sgy, 1);
}

void rwkv7_cmix_mix_varlen_launch(
    cudaStream_t stream, int total_tokens, int num_seqs, int C,
    const half* x, half* shift_state,
    const std::int32_t* token_prev_slot, const std::int32_t* seq_last_tok, const std::int32_t* seq_slots,
    const half* x_k, half* out) {
  if (total_tokens <= 0 || num_seqs <= 0 || C <= 0 || (C & 1)) {
    throw std::invalid_argument("varlen channel mixing requires positive dimensions and even channels");
  }
  const std::uint64_t total_pairs =
      static_cast<std::uint64_t>(total_tokens) * static_cast<std::uint64_t>(C >> 1);
  const std::uint64_t align_mask =
      rwkv::vk::bda(x) | rwkv::vk::bda(shift_state) | rwkv::vk::bda(x_k) | rwkv::vk::bda(out);
  const bool use_vec4 = ((C & 3) == 0) && ((align_mask & 7ull) == 0ull);
  const CmixMixVarlenPC pc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(token_prev_slot),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(out),
      total_pairs,
      C,
      use_vec4 ? 1 : 0,
  };
  static const auto pipe = rwkv::vk::get_pipeline(
      "cmix_mix_varlen",
      kCmixMixVarlenSpv,
      sizeof(kCmixMixVarlenSpv) / sizeof(std::uint32_t),
      sizeof(pc));
  const std::uint64_t work = use_vec4 ? (total_pairs >> 1) : total_pairs;
  const auto [gx, gy] = grid_2d(ceil_div_u64(work, 256u));
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), gx, gy, 1);

  const std::uint64_t state_pairs =
      static_cast<std::uint64_t>(num_seqs) * static_cast<std::uint64_t>(C >> 1);
  const UpdateShiftStateVarlenPC spc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(seq_last_tok),
      rwkv::vk::bda(seq_slots),
      state_pairs,
      C,
      0,
  };
  static const auto spipe = rwkv::vk::get_pipeline(
      "update_shift_state_varlen",
      kUpdateShiftStateVarlenSpv,
      sizeof(kUpdateShiftStateVarlenSpv) / sizeof(std::uint32_t),
      sizeof(spc));
  const auto [sgx, sgy] = grid_2d(ceil_div_u64(state_pairs, 256u));
  rwkv::vk::dispatch(stream, spipe, &spc, sizeof(spc), sgx, sgy, 1);
}
