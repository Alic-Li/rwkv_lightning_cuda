#include "adapter_merge.hpp"
#include "rwkv/runtime/rwkv_miss.hpp"
#include "rwkv/runtime/rwkv_nora.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace rwkv7_miss {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxGridRows = 65535;
constexpr int kUniformRowTile = 4;

// Verify C++ rwkv7_miss::Linear layout matches GLSL MissLinear (std430) byte-for-byte.
static_assert(sizeof(Linear) == 56, "MissLinear size mismatch between C++ and GLSL");
static_assert(alignof(Linear) == 8, "MissLinear align mismatch between C++ and GLSL");
static_assert(offsetof(Linear, in) == 0, "MissLinear.in offset mismatch");
static_assert(offsetof(Linear, out) == 4, "MissLinear.out offset mismatch");
static_assert(offsetof(Linear, rank) == 8, "MissLinear.rank offset mismatch");
static_assert(offsetof(Linear, scale) == 12, "MissLinear.scale offset mismatch");
static_assert(offsetof(Linear, d) == 16, "MissLinear.d offset mismatch");
static_assert(offsetof(Linear, a) == 24, "MissLinear.a offset mismatch");
static_assert(offsetof(Linear, at) == 32, "MissLinear.at offset mismatch");
static_assert(offsetof(Linear, packed_d) == 40, "MissLinear.packed_d offset mismatch");
static_assert(offsetof(Linear, packed_a) == 48, "MissLinear.packed_a offset mismatch");

// Device-side merge plan matching GLSL MergeJobDev / MergePlanDev (std430).
struct MergeJobDev {
  std::uint64_t x = 0;
  std::uint64_t y = 0;
  std::uint64_t table = 0;
  std::int32_t in_dim = 0;
  std::int32_t out_dim = 0;
};
static_assert(sizeof(MergeJobDev) == 32, "MergeJobDev size mismatch");
static_assert(alignof(MergeJobDev) == 8, "MergeJobDev align mismatch");
static_assert(offsetof(MergeJobDev, x) == 0);
static_assert(offsetof(MergeJobDev, y) == 8);
static_assert(offsetof(MergeJobDev, table) == 16);
static_assert(offsetof(MergeJobDev, in_dim) == 24);
static_assert(offsetof(MergeJobDev, out_dim) == 28);

struct MergePlanDev {
  MergeJobDev job[kMergeJobMax];
  std::int32_t chunk_off[kMergeJobMax + 1]{};
  std::int32_t tile_off[kMergeJobMax + 1]{};
  std::int32_t count = 0;
  std::int32_t pad = 0;
};
static_assert(sizeof(MergePlanDev) == 256, "MergePlanDev size mismatch");
static_assert(alignof(MergePlanDev) == 8, "MergePlanDev align mismatch");
static_assert(offsetof(MergePlanDev, job) == 0);
static_assert(offsetof(MergePlanDev, chunk_off) == 192);
static_assert(offsetof(MergePlanDev, tile_off) == 220);
static_assert(offsetof(MergePlanDev, count) == 248);

static const std::uint32_t kMissReduceSpv[] = {
#include "miss_reduce.spv.inc"
};

static const std::uint32_t kMissProjectSpv[] = {
#include "miss_project.spv.inc"
};

static const std::uint32_t kMissLatentSpv[] = {
#include "miss_latent.spv.inc"
};

static const std::uint32_t kMissExpandSpv[] = {
#include "miss_expand.spv.inc"
};

static const std::uint32_t kMissExpandUniformSpv[] = {
#include "miss_expand_uniform.spv.inc"
};

static const std::uint32_t kMissLatentMergedSpv[] = {
#include "miss_latent_merged.spv.inc"
};

static const std::uint32_t kMissExpandMergedSpv[] = {
#include "miss_expand_merged.spv.inc"
};

struct ReducePC {
  std::uint64_t x;
  std::uint64_t s;
  std::int32_t rows;
  std::int32_t in_dim;
  std::int32_t rank;
  std::int32_t pad;
};
static_assert(sizeof(ReducePC) == 32);

struct ProjectPC {
  std::uint64_t x;
  std::uint64_t saved;
  std::uint64_t d;
  std::uint64_t y;
  std::int32_t in_dim;
  std::int32_t out_dim;
  std::int32_t rank;
  float scale;
  std::int32_t read_saved;
  std::int32_t pad;
};
static_assert(sizeof(ProjectPC) == 56);

struct LatentPC {
  std::uint64_t row_slot;
  std::uint64_t table;
  std::uint64_t x;
  std::uint64_t latent;
  std::int32_t in_dim;
  std::int32_t chunks;
  std::int32_t max_rank;
  std::int32_t relu2_input;
};
static_assert(sizeof(LatentPC) == 48);

struct ExpandPC {
  std::uint64_t row_slot;
  std::uint64_t table;
  std::uint64_t latent;
  std::uint64_t y;
  std::int32_t out_dim;
  std::int32_t chunks;
  std::int32_t max_rank;
  std::int32_t pad;
};
static_assert(sizeof(ExpandPC) == 48);

struct ExpandUniformPC {
  std::uint64_t table;
  std::uint64_t latent;
  std::uint64_t y;
  std::int32_t rows;
  std::int32_t out_dim;
  std::int32_t chunks;
  std::int32_t max_rank;
  std::int32_t pad;
};
static_assert(sizeof(ExpandUniformPC) == 48);

struct LatentMergedPC {
  std::uint64_t plan_ptr;
  std::uint64_t row_slot;
  std::uint64_t latent;
  std::int32_t max_rank;
  std::int32_t relu2_input;
};
static_assert(sizeof(LatentMergedPC) == 32);

struct ExpandMergedPC {
  std::uint64_t plan_ptr;
  std::uint64_t row_slot;
  std::uint64_t latent;
  std::int32_t max_rank;
  std::int32_t pad;
};
static_assert(sizeof(ExpandMergedPC) == 32);

void validate(int rows, const Linear& w) {
  if (rows <= 0 || rows > 65535 || w.in <= 0 || w.out <= 0 || w.rank <= 0 ||
      w.rank > 1024 || !std::isfinite(w.scale)) {
    throw std::invalid_argument("invalid MiSS shape/scale (rank <= 1024)");
  }
}

}  // namespace

std::size_t forward_rows_scratch(int rows, int in, int max_rank) {
  return static_cast<std::size_t>(rows) *
         static_cast<std::size_t>((in + kLatentChunk - 1) / kLatentChunk) *
         static_cast<std::size_t>(max_rank);
}

std::size_t adapter_latent_scratch_bound(int rows, int max_rank, int in_max) {
  if (rows <= 0 || max_rank <= 0 || in_max <= 0) return 0;
  const std::size_t chunks =
      static_cast<std::size_t>((in_max + kLatentChunk - 1) / kLatentChunk);
  return static_cast<std::size_t>(rows) * kMergeJobMax * chunks *
         static_cast<std::size_t>(max_rank);
}

void forward_rows(cudaStream_t stream, int rows, int in, int out, int max_rank,
                  const int* row_slot, const Linear* table, const half* x,
                  half* y, float* latent, bool relu2_input) {
  if (rows <= 0) return;
  if (in <= 0 || out <= 0 || max_rank <= 0 || max_rank > 1024 || !table ||
      !x || !y || !latent) {
    throw std::invalid_argument("invalid packed adapter forward arguments");
  }
  const int chunks = (in + kLatentChunk - 1) / kLatentChunk;
  const int out_tiles = (out + kThreads - 1) / kThreads;

  auto latent_pipe = rwkv::vk::get_pipeline(
      "miss_latent", kMissLatentSpv,
      sizeof(kMissLatentSpv) / sizeof(std::uint32_t), sizeof(LatentPC), false);
  auto expand_pipe = rwkv::vk::get_pipeline(
      "miss_expand", kMissExpandSpv,
      sizeof(kMissExpandSpv) / sizeof(std::uint32_t), sizeof(ExpandPC), false);
  auto expand_uniform_pipe = rwkv::vk::get_pipeline(
      "miss_expand_uniform", kMissExpandUniformSpv,
      sizeof(kMissExpandUniformSpv) / sizeof(std::uint32_t), sizeof(ExpandUniformPC), false);

  for (int r0 = 0; r0 < rows; r0 += kMaxGridRows) {
    const int n = std::min(kMaxGridRows, rows - r0);
    const int* slots = row_slot ? row_slot + r0 : nullptr;
    const half* xs = x + static_cast<std::size_t>(r0) * in;
    half* ys = y + static_cast<std::size_t>(r0) * out;
    float* lat = latent + static_cast<std::size_t>(r0) * chunks * max_rank;

    LatentPC lpc{
        rwkv::vk::bda(slots),
        rwkv::vk::bda(table),
        rwkv::vk::bda(xs),
        rwkv::vk::bda(lat),
        in,
        chunks,
        max_rank,
        relu2_input ? 1 : 0,
    };
    rwkv::vk::dispatch(stream, latent_pipe, &lpc, sizeof(lpc),
                       static_cast<std::uint32_t>(chunks),
                       static_cast<std::uint32_t>(n), 1u);

    if (!slots && n > 8 && max_rank <= 256) {
      ExpandUniformPC epc{
          rwkv::vk::bda(table),
          rwkv::vk::bda(lat),
          rwkv::vk::bda(ys),
          n,
          out,
          chunks,
          max_rank,
          0,
      };
      rwkv::vk::dispatch(stream, expand_uniform_pipe, &epc, sizeof(epc),
                         static_cast<std::uint32_t>(out_tiles),
                         static_cast<std::uint32_t>((n + kUniformRowTile - 1) / kUniformRowTile),
                         1u);
    } else {
      ExpandPC epc{
          rwkv::vk::bda(slots),
          rwkv::vk::bda(table),
          rwkv::vk::bda(lat),
          rwkv::vk::bda(ys),
          out,
          chunks,
          max_rank,
          0,
      };
      rwkv::vk::dispatch(stream, expand_pipe, &epc, sizeof(epc),
                         static_cast<std::uint32_t>(out_tiles),
                         static_cast<std::uint32_t>(n), 1u);
    }
  }
}

std::size_t forward_rows_merged_scratch(int rows, const MergeJob* jobs, int njobs, int max_rank) {
  if (rows <= 0 || njobs <= 0 || max_rank <= 0) return 0;
  std::size_t chunks = 0;
  for (int j = 0; j < njobs; ++j) {
    if (jobs[j].in <= 0) {
      throw std::invalid_argument("invalid merged adapter job shape");
    }
    chunks += static_cast<std::size_t>((jobs[j].in + kLatentChunk - 1) / kLatentChunk);
  }
  return static_cast<std::size_t>(rows) * chunks * static_cast<std::size_t>(max_rank);
}

void forward_rows_merged(cudaStream_t stream, int rows, const MergeJob* jobs, int njobs,
                         int max_rank, const int* row_slot, float* latent,
                         bool relu2_input, int /*compact_chunks*/,
                         void* /*before_base*/, bool /*coop_f16*/) {
  if (rows <= 0 || njobs <= 0) return;
  if (njobs > kMergeJobMax || max_rank <= 0 || max_rank > 1024 || !jobs || !latent) {
    throw std::invalid_argument("invalid fused adapter forward arguments");
  }
  MergePlanDev plan{};
  plan.count = njobs;
  int chunks_total = 0;
  int tiles_total = 0;
  for (int j = 0; j < njobs; ++j) {
    const MergeJob& job = jobs[j];
    if (job.in <= 0 || job.out <= 0 || !job.x || !job.y || !job.table) {
      throw std::invalid_argument("invalid merged adapter job");
    }
    plan.job[j] = MergeJobDev{
        rwkv::vk::bda(job.x),
        rwkv::vk::bda(job.y),
        rwkv::vk::bda(job.table),
        job.in,
        job.out,
    };
    plan.chunk_off[j] = chunks_total;
    chunks_total += (job.in + kLatentChunk - 1) / kLatentChunk;
    plan.tile_off[j] = tiles_total;
    tiles_total += (job.out + kThreads - 1) / kThreads;
  }
  plan.chunk_off[njobs] = chunks_total;
  plan.tile_off[njobs] = tiles_total;

  auto latent_pipe = rwkv::vk::get_pipeline(
      "miss_latent_merged", kMissLatentMergedSpv,
      sizeof(kMissLatentMergedSpv) / sizeof(std::uint32_t), sizeof(LatentMergedPC), false);
  auto expand_pipe = rwkv::vk::get_pipeline(
      "miss_expand_merged", kMissExpandMergedSpv,
      sizeof(kMissExpandMergedSpv) / sizeof(std::uint32_t), sizeof(ExpandMergedPC), false);

  for (int r0 = 0; r0 < rows; r0 += kMaxGridRows) {
    const int n = std::min(kMaxGridRows, rows - r0);
    MergePlanDev slice = plan;
    for (int j = 0; j < njobs; ++j) {
      slice.job[j].x = rwkv::vk::bda(jobs[j].x + static_cast<std::size_t>(r0) * jobs[j].in);
      slice.job[j].y = rwkv::vk::bda(jobs[j].y + static_cast<std::size_t>(r0) * jobs[j].out);
    }
    const std::uint64_t plan_addr = rwkv::vk::upload_params(stream, &slice, sizeof(slice));
    const int* slots = row_slot ? row_slot + r0 : nullptr;
    float* lat = latent + static_cast<std::size_t>(r0) * chunks_total * max_rank;

    LatentMergedPC lpc{
        plan_addr,
        rwkv::vk::bda(slots),
        rwkv::vk::bda(lat),
        max_rank,
        relu2_input ? 1 : 0,
    };
    rwkv::vk::dispatch(stream, latent_pipe, &lpc, sizeof(lpc),
                       static_cast<std::uint32_t>(chunks_total),
                       static_cast<std::uint32_t>(n), 1u);

    ExpandMergedPC epc{
        plan_addr,
        rwkv::vk::bda(slots),
        rwkv::vk::bda(lat),
        max_rank,
        0,
    };
    rwkv::vk::dispatch(stream, expand_pipe, &epc, sizeof(epc),
                       static_cast<std::uint32_t>(tiles_total),
                       static_cast<std::uint32_t>(n), 1u);
  }
}

void forward(cudaStream_t stream, int rows, const Linear& w, const half* x,
             half* y, float* s) {
  if (w.a) return rwkv7_nora::forward(stream, rows, w, x, y, s);
  if (w.at) throw std::invalid_argument("transposed-only NoRA requires forward_rows");
  if (!w.d) return;
  validate(rows, w);
  if (!x || !y) throw std::invalid_argument("null MiSS forward input");

  const int out_tiles = (w.out + kThreads - 1) / kThreads;
  const bool separate = s && w.out > kThreads;
  if (separate) {
    auto reduce_pipe = rwkv::vk::get_pipeline(
        "miss_reduce", kMissReduceSpv,
        sizeof(kMissReduceSpv) / sizeof(std::uint32_t), sizeof(ReducePC), false);
    ReducePC rpc{
        rwkv::vk::bda(x),
        rwkv::vk::bda(s),
        rows,
        w.in,
        w.rank,
        0,
    };
    const std::uint32_t total = static_cast<std::uint32_t>(rows) * static_cast<std::uint32_t>(w.rank);
    rwkv::vk::dispatch(stream, reduce_pipe, &rpc, sizeof(rpc),
                       (total + kThreads - 1) / kThreads, 1u, 1u);
  }

  auto proj_pipe = rwkv::vk::get_pipeline(
      "miss_project", kMissProjectSpv,
      sizeof(kMissProjectSpv) / sizeof(std::uint32_t), sizeof(ProjectPC), false);
  ProjectPC ppc{
      rwkv::vk::bda(x),
      rwkv::vk::bda(s),
      rwkv::vk::bda(w.d),
      rwkv::vk::bda(y),
      w.in,
      w.out,
      w.rank,
      w.scale,
      separate ? 1 : 0,
      0,
  };
  rwkv::vk::dispatch(stream, proj_pipe, &ppc, sizeof(ppc),
                     static_cast<std::uint32_t>(out_tiles),
                     static_cast<std::uint32_t>(rows), 1u);
}

}  // namespace rwkv7_miss
