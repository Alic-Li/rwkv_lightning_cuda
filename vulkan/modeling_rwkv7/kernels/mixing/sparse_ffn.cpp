#include "sparse_ffn.vk.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

#include "rwkv/vulkan/vk_dispatch.hpp"
#include "rwkv/vulkan/w8a16.hpp"

namespace {

static_assert(sizeof(rwkv7_miss::Linear) == 56, "cmix_sparse_adapter.comp assumes LP64 Linear layout");

static const std::uint32_t kCmixSparseUpSpv[] = {
#include "cmix_sparse_up.spv.inc"
};

static const std::uint32_t kCmixSparseCopyStateSpv[] = {
#include "cmix_sparse_copy_state.spv.inc"
};

static const std::uint32_t kCmixSparseDownSpv[] = {
#include "cmix_sparse_down.spv.inc"
};

static const std::uint32_t kCmixSparseDownT512Spv[] = {
#include "cmix_sparse_down_t512.spv.inc"
};

static const std::uint32_t kCmixSparseDownPartialsSpv[] = {
#include "cmix_sparse_down_partials.spv.inc"
};

static const std::uint32_t kCmixSparseDownW8Spv[] = {
#include "cmix_sparse_down_w8.spv.inc"
};

static const std::uint32_t kCmixSparseDownW8WideSpv[] = {
#include "cmix_sparse_down_w8_wide.spv.inc"
};

static const std::uint32_t kCmixSparseW8RowsSpv[] = {
#include "cmix_sparse_w8_rows.spv.inc"
};

static const std::uint32_t kCmixSparseSumW8Spv[] = {
#include "cmix_sparse_sum_w8.spv.inc"
};

static const std::uint32_t kCmixSparseDownCompactSpv[] = {
#include "cmix_sparse_down_compact.spv.inc"
};

static const std::uint32_t kCmixSparseSum64Spv[] = {
#include "cmix_sparse_sum64.spv.inc"
};

static const std::uint32_t kCmixSparseSumTilesSpv[] = {
#include "cmix_sparse_sum_tiles.spv.inc"
};

static const std::uint32_t kCmixSparseAdapterSpv[] = {
#include "cmix_sparse_adapter.spv.inc"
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

struct SparseUpPC {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t x_k;
  std::uint64_t key_fc;
  std::uint64_t act;
  std::int32_t T;
  std::int32_t C;
  std::int32_t F;
  std::int32_t _pad;
};
static_assert(sizeof(SparseUpPC) <= 128);

struct SparseCopyStatePC {
  std::uint64_t x;
  std::uint64_t shift_state;
  std::uint64_t state_pairs;
  std::int32_t T;
  std::int32_t C;
};
static_assert(sizeof(SparseCopyStatePC) <= 128);

struct SparseDownPC {
  std::uint64_t input_buf;
  std::uint64_t value_fc;
  std::uint64_t out_;
  std::int32_t C;
  std::int32_t F;
  std::int32_t apply_relu;
  std::int32_t _pad;
};
static_assert(sizeof(SparseDownPC) <= 128);

struct SparseDownT512PC {
  std::uint64_t preact;
  std::uint64_t value_fc;
  std::uint64_t out_;
  std::int32_t C;
  std::int32_t F;
};
static_assert(sizeof(SparseDownT512PC) <= 128);

struct SparseDownPartialsPC {
  std::uint64_t preact;
  std::uint64_t value_fc;
  std::uint64_t partials;
  std::int32_t C;
  std::int32_t F;
};
static_assert(sizeof(SparseDownPartialsPC) <= 128);

struct SparseSumTilesPC {
  std::uint64_t partials;
  std::uint64_t out_;
  std::int32_t C;
  std::int32_t num_tiles;
};
static_assert(sizeof(SparseSumTilesPC) <= 128);

struct SparseAdapterPC {
  std::uint64_t table;
  std::uint64_t row_slot;
  std::uint64_t latent;
  std::uint64_t preact;
  std::uint64_t out_;
  std::int32_t C;
  std::int32_t F;
  std::int32_t mode;
  std::int32_t _pad;
};
static_assert(sizeof(SparseAdapterPC) <= 128);

void launch_down_partials_and_sum(
    cudaStream_t stream, int rows, int C, int F,
    const half* preact, const half* value_fc, half* partials, half* out) {
  const int num_tiles = F / 256;
  const SparseDownPartialsPC ppc{
      rwkv::vk::bda(preact),
      rwkv::vk::bda(value_fc),
      rwkv::vk::bda(partials),
      C,
      F,
  };
  const SparseSumTilesPC spc{
      rwkv::vk::bda(partials),
      rwkv::vk::bda(out),
      C,
      num_tiles,
  };
  const auto& caps = rwkv::vk::caps();
  if (rows == 1 && C == 4096 && F == 16384 && caps.coop_mat2 && caps.subgroup_ballot &&
      caps.subgroup_size_control && caps.subgroup_size == 32u &&
      ((ppc.value_fc | ppc.partials) & 7ull) == 0) {
    static const auto compact = rwkv::vk::get_pipeline(
        "cmix_sparse_down_compact", kCmixSparseDownCompactSpv,
        sizeof(kCmixSparseDownCompactSpv) / sizeof(std::uint32_t), sizeof(ppc), /*require_subgroup_32=*/true);
    static const auto sum = rwkv::vk::get_pipeline(
        "cmix_sparse_sum64", kCmixSparseSum64Spv,
        sizeof(kCmixSparseSum64Spv) / sizeof(std::uint32_t), sizeof(spc));
    rwkv::vk::dispatch(stream, compact, &ppc, sizeof(ppc), C / 128u, 1, num_tiles);
    rwkv::vk::dispatch(stream, sum, &spc, sizeof(spc), C / 32u, 1, 1);
    return;
  }

  static const auto ppipe = rwkv::vk::get_pipeline(
      "cmix_sparse_down_partials",
      kCmixSparseDownPartialsSpv,
      sizeof(kCmixSparseDownPartialsSpv) / sizeof(std::uint32_t),
      sizeof(ppc));
  rwkv::vk::dispatch(
      stream, ppipe, &ppc, sizeof(ppc),
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(C / 256),
      static_cast<std::uint32_t>(num_tiles));

  static const auto spipe = rwkv::vk::get_pipeline(
      "cmix_sparse_sum_tiles",
      kCmixSparseSumTilesSpv,
      sizeof(kCmixSparseSumTilesSpv) / sizeof(std::uint32_t),
      sizeof(spc));
  const bool use_vec4 = ((C & 3) == 0) && (((spc.partials | spc.out_) & 7ul) == 0ul);
  const std::uint64_t sum_work = static_cast<std::uint64_t>(use_vec4 ? (C >> 2) : (C >> 1));
  const std::uint32_t sum_gx = static_cast<std::uint32_t>(ceil_div_u64(sum_work, 256u));
  rwkv::vk::dispatch(stream, spipe, &spc, sizeof(spc), sum_gx, static_cast<std::uint32_t>(rows), 1);
}

void launch_adapter_correction(
    cudaStream_t stream, int C, int F, const half* preact, half* out,
    const rwkv7_server::modeling::ProjectionAdapter& producer) {
  if (!producer.table || !producer.latent || producer.max_rank <= 0) {
    return;
  }
  static const auto pipe = rwkv::vk::get_pipeline(
      "cmix_sparse_adapter",
      kCmixSparseAdapterSpv,
      sizeof(kCmixSparseAdapterSpv) / sizeof(std::uint32_t),
      sizeof(SparseAdapterPC));

  const SparseAdapterPC pc_latent{
      rwkv::vk::bda(producer.table),
      rwkv::vk::bda(producer.row_slot),
      rwkv::vk::bda(producer.latent),
      rwkv::vk::bda(preact),
      rwkv::vk::bda(out),
      C,
      F,
      0,
      0,
  };
  const std::uint32_t rank_gx =
      static_cast<std::uint32_t>(ceil_div_u64(static_cast<std::uint64_t>(producer.max_rank), 64u));
  rwkv::vk::dispatch(stream, pipe, &pc_latent, sizeof(pc_latent), rank_gx, 1, 1);

  const SparseAdapterPC pc_apply{
      rwkv::vk::bda(producer.table),
      rwkv::vk::bda(producer.row_slot),
      rwkv::vk::bda(producer.latent),
      rwkv::vk::bda(preact),
      rwkv::vk::bda(out),
      C,
      F,
      1,
      0,
  };
  const std::uint32_t c_gx = static_cast<std::uint32_t>(ceil_div_u64(static_cast<std::uint64_t>(C), 64u));
  rwkv::vk::dispatch(stream, pipe, &pc_apply, sizeof(pc_apply), c_gx, 1, 1);
}

}  // namespace

void rwkv7_cmix_sparse_one_launch(
    cudaStream_t stream, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out) {
  if (C <= 0 || F <= 0 || (C % 256) != 0 || (F % 128) != 0) {
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  }
  const SparseUpPC upc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(key_fc),
      rwkv::vk::bda(act_scratch),
      1,
      C,
      F,
      0,
  };
  static const auto upipe = rwkv::vk::get_pipeline(
      "cmix_sparse_up", kCmixSparseUpSpv, sizeof(kCmixSparseUpSpv) / sizeof(std::uint32_t), sizeof(upc));
  rwkv::vk::dispatch(stream, upipe, &upc, sizeof(upc), static_cast<std::uint32_t>(F), 1, 1);

  const std::uint64_t state_pairs = static_cast<std::uint64_t>(C >> 1);
  const SparseCopyStatePC cpc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      state_pairs,
      1,
      C,
  };
  static const auto cpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_copy_state",
      kCmixSparseCopyStateSpv,
      sizeof(kCmixSparseCopyStateSpv) / sizeof(std::uint32_t),
      sizeof(cpc));
  const auto [cgx, cgy] = grid_2d(ceil_div_u64(state_pairs, 128u));
  rwkv::vk::dispatch(stream, cpipe, &cpc, sizeof(cpc), cgx, cgy, 1);

  const SparseDownPC dpc{
      rwkv::vk::bda(act_scratch),
      rwkv::vk::bda(value_fc),
      rwkv::vk::bda(out),
      C,
      F,
      0,
      0,
  };
  static const auto dpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_down", kCmixSparseDownSpv, sizeof(kCmixSparseDownSpv) / sizeof(std::uint32_t), sizeof(dpc));
  rwkv::vk::dispatch(stream, dpipe, &dpc, sizeof(dpc), static_cast<std::uint32_t>(C / 256), 1, 1);
}

void rwkv7_cmix_sparse_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* x, half* shift_state, const half* x_k,
    const half* key_fc, const half* value_fc,
    half* act_scratch, half* out) {
  if (B <= 0 || T <= 0 || static_cast<std::int64_t>(B) * T > 65535) {
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  }
  if (C <= 0 || F <= 0 || (C % 256) != 0 || (F % 128) != 0) {
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  }
  const int rows = B * T;
  const SparseUpPC upc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      rwkv::vk::bda(x_k),
      rwkv::vk::bda(key_fc),
      rwkv::vk::bda(act_scratch),
      T,
      C,
      F,
      0,
  };
  static const auto upipe = rwkv::vk::get_pipeline(
      "cmix_sparse_up", kCmixSparseUpSpv, sizeof(kCmixSparseUpSpv) / sizeof(std::uint32_t), sizeof(upc));
  rwkv::vk::dispatch(
      stream, upipe, &upc, sizeof(upc),
      static_cast<std::uint32_t>(F), static_cast<std::uint32_t>(rows), 1);

  const std::uint64_t state_pairs = static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>(C >> 1);
  const SparseCopyStatePC cpc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(shift_state),
      state_pairs,
      T,
      C,
  };
  static const auto cpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_copy_state",
      kCmixSparseCopyStateSpv,
      sizeof(kCmixSparseCopyStateSpv) / sizeof(std::uint32_t),
      sizeof(cpc));
  const auto [cgx, cgy] = grid_2d(ceil_div_u64(state_pairs, 128u));
  rwkv::vk::dispatch(stream, cpipe, &cpc, sizeof(cpc), cgx, cgy, 1);

  const SparseDownPC dpc{
      rwkv::vk::bda(act_scratch),
      rwkv::vk::bda(value_fc),
      rwkv::vk::bda(out),
      C,
      F,
      0,
      0,
  };
  static const auto dpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_down", kCmixSparseDownSpv, sizeof(kCmixSparseDownSpv) / sizeof(std::uint32_t), sizeof(dpc));
  rwkv::vk::dispatch(
      stream, dpipe, &dpc, sizeof(dpc),
      static_cast<std::uint32_t>(C / 256), static_cast<std::uint32_t>(rows), 1);
}

void rwkv7_cmix_sparse_multi_launch(
    cudaStream_t stream, int rows, int C, int F,
    const half* preact, const half* weight, half* out, half* partials) {
  if (!partials) {
    if (rows >= 8) {
      rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, rows, 1, C, F, preact, weight, out);
    } else {
      rwkv7_cmix_sparse_down_relu_rows_launch(stream, rows, 1, C, F, preact, weight, out);
    }
    return;
  }
  if (C <= 0 || F <= 0 || (C % 512) != 0 || (F % 256) != 0 || rows <= 0 || rows > 65535) {
    throw std::invalid_argument("invalid sparse FFN multi shape");
  }
  launch_down_partials_and_sum(stream, rows, C, F, preact, weight, partials, out);
}

void rwkv7_cmix_sparse_down_relu_one_launch(
    cudaStream_t stream, int C, int F, const half* preact, const half* value_fc,
    half* out, bool coop_f16,
    const rwkv7_server::modeling::ProjectionAdapter* producer,
    half* partials) {
  (void)coop_f16;
  if (C <= 0 || F <= 0 || (C % 256) != 0 || (F % 128) != 0) {
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  }
  if (partials && (C % 256) == 0 && (F % 256) == 0) {
    launch_down_partials_and_sum(stream, 1, C, F, preact, value_fc, partials, out);
  } else {
    const SparseDownPC dpc{
        rwkv::vk::bda(preact),
        rwkv::vk::bda(value_fc),
        rwkv::vk::bda(out),
        C,
        F,
        1,
        0,
    };
    static const auto dpipe = rwkv::vk::get_pipeline(
        "cmix_sparse_down", kCmixSparseDownSpv, sizeof(kCmixSparseDownSpv) / sizeof(std::uint32_t), sizeof(dpc));
    rwkv::vk::dispatch(stream, dpipe, &dpc, sizeof(dpc), static_cast<std::uint32_t>(C / 256), 1, 1);
  }
  if (producer) {
    launch_adapter_correction(stream, C, F, preact, out, *producer);
  }
}

void rwkv7_cmix_sparse_down_relu_rows_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out) {
  if (B <= 0 || T <= 0 || static_cast<std::int64_t>(B) * T > 65535) {
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  }
  if (C <= 0 || F <= 0 || (C % 256) != 0 || (F % 128) != 0) {
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  }
  const int rows = B * T;
  const SparseDownPC dpc{
      rwkv::vk::bda(preact),
      rwkv::vk::bda(value_fc),
      rwkv::vk::bda(out),
      C,
      F,
      1,
      0,
  };
  static const auto dpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_down", kCmixSparseDownSpv, sizeof(kCmixSparseDownSpv) / sizeof(std::uint32_t), sizeof(dpc));
  rwkv::vk::dispatch(
      stream, dpipe, &dpc, sizeof(dpc),
      static_cast<std::uint32_t>(C / 256), static_cast<std::uint32_t>(rows), 1);
}

void rwkv7_cmix_sparse_down_relu_rows_t512_launch(
    cudaStream_t stream, int B, int T, int C, int F,
    const half* preact, const half* value_fc, half* out) {
  if (B <= 0 || T <= 0 || static_cast<std::int64_t>(B) * T > 65535) {
    throw std::invalid_argument("sparse CMix row count exceeds grid limits");
  }
  if (C <= 0 || F <= 0 || (C % 256) != 0 || (F % 128) != 0) {
    throw std::invalid_argument("sparse CMix requires C multiple of 256 and F multiple of 128");
  }
  if ((C % 512) != 0 || (F % 512) != 0) {
    rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, preact, value_fc, out);
    return;
  }
  const int rows = B * T;
  const SparseDownT512PC dpc{
      rwkv::vk::bda(preact),
      rwkv::vk::bda(value_fc),
      rwkv::vk::bda(out),
      C,
      F,
  };
  static const auto dpipe = rwkv::vk::get_pipeline(
      "cmix_sparse_down_t512",
      kCmixSparseDownT512Spv,
      sizeof(kCmixSparseDownT512Spv) / sizeof(std::uint32_t),
      sizeof(dpc));
  rwkv::vk::dispatch(
      stream, dpipe, &dpc, sizeof(dpc),
      static_cast<std::uint32_t>(C / 512), static_cast<std::uint32_t>(rows), 1);
}

bool rwkv7_cmix_sparse_w8_rows(
    cudaStream_t stream, int rows, int C, int F, const half* preact,
    const std::int8_t* weight_kn, const half* scales, half* out, bool activated) {
  const auto& caps = rwkv::vk::caps();
  if (!caps.tiled_tier3() || !caps.subgroup_shuffle || !caps.subgroup_ballot ||
      rows < 32 || rows > 65535 || C <= 0 || C % 512 || F <= 0 || F % 256 ||
      unsigned(C / 512) > caps.max_wg_count[1] || std::uint64_t(rows) * F > UINT32_MAX ||
      std::uint64_t(C / 16) * F > UINT32_MAX || std::uint64_t(rows) * (C / 4) > UINT32_MAX ||
      (rwkv::vk::bda(weight_kn) & 15) || ((rwkv::vk::bda(scales) | rwkv::vk::bda(out)) & 7))
    return false;

  struct RowsPC {
    std::uint64_t preact, weight, scale, y;
    std::int32_t C, F;
  };
  const RowsPC pc{rwkv::vk::bda(preact), rwkv::vk::bda(weight_kn), rwkv::vk::bda(scales),
                  rwkv::vk::bda(out), C, F};
  // Preserve the dense KN reduction order. The sparse shader implements
  // one plane or two equal planes made of complete 256-feature blocks.
  const int planes = activated && rows >= 128 ? rwkv7_w8a16_kn_prefill_splits(rows, F, C) : 1;
  if (planes > 2 || (planes == 2 && F % 512)) return false;
  const std::uint32_t value = activated ? planes : 0;
  const VkSpecializationMapEntry entry{0, 0, sizeof(value)};
  const VkSpecializationInfo spec{1, &entry, sizeof(value), &value};
  const auto pipe = rwkv::vk::get_pipeline(
      planes == 2 ? "cmix_sparse_w8_split2" : activated ? "cmix_sparse_w8_activated" : "cmix_sparse_w8_rows",
      kCmixSparseW8RowsSpv,
      sizeof(kCmixSparseW8RowsSpv) / sizeof(std::uint32_t), sizeof(pc), true, &spec);
  rwkv::vk::dispatch(stream, pipe, &pc, sizeof(pc), rows, C / 512, 1);
  return true;
}

void rwkv7_cmix_sparse_w8_launch(
    cudaStream_t stream, int rows, int C, int F, const half* preact,
    const std::int8_t* weight_kn, const half* scales, half* out,
    rwkv7_fast_v4::DeviceBuffer<unsigned char>& workspace) {
  if (rows <= 0 || rows > 65535 || C <= 0 || C % 256 || F <= 0 || F % 256)
    throw std::invalid_argument("invalid sparse W8 FFN shape");
  if (rwkv7_cmix_sparse_w8_rows(stream, rows, C, F, preact, weight_kn, scales, out, false)) return;
  const int tiles = F / 256;
  workspace.resize(static_cast<std::size_t>(rows) * tiles * C * sizeof(float), "W8 sparse partials");
  const SparseDownPartialsPC down{
      rwkv::vk::bda(preact), rwkv::vk::bda(weight_kn), rwkv::vk::bda(workspace.p), C, F};
  struct SumPC {
    std::uint64_t partials, scales, out;
    std::int32_t channels, tiles;
  };
  const SumPC sum{down.partials, rwkv::vk::bda(scales), rwkv::vk::bda(out), C, tiles};
  const auto& caps = rwkv::vk::caps();
  const bool wide = caps.tiled_tier3() && caps.subgroup_ballot && C % 1024 == 0 &&
      (rwkv::vk::bda(weight_kn) & 15) == 0 && std::uint64_t(C / 16) * F <= UINT32_MAX;
  const auto down_pipe = wide
      ? rwkv::vk::get_pipeline("cmix_sparse_down_w8_wide", kCmixSparseDownW8WideSpv,
                               std::size(kCmixSparseDownW8WideSpv), sizeof(down))
      : rwkv::vk::get_pipeline("cmix_sparse_down_w8", kCmixSparseDownW8Spv,
                               std::size(kCmixSparseDownW8Spv), sizeof(down));
  const auto sum_pipe = rwkv::vk::get_pipeline(
      "cmix_sparse_sum_w8", kCmixSparseSumW8Spv, sizeof(kCmixSparseSumW8Spv) / sizeof(std::uint32_t), sizeof(sum));
  rwkv::vk::dispatch(stream, down_pipe, &down, sizeof(down), rows, C / (wide ? 1024 : 256), tiles);
  rwkv::vk::dispatch(stream, sum_pipe, &sum, sizeof(sum), C / 256, rows, 1);
}
