#include "rwkv_asym_a16.vk.hpp"

#include "rwkv/runtime/quantized_workspace.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>

namespace rwkv::vk {
namespace {

static const std::uint32_t kAsymGatherRowsSpv[] = {
#include "asym_gather_rows.spv.inc"
};

static const std::uint32_t kAsymLinearSpv[] = {
#include "asym_linear.spv.inc"
};

static const std::uint32_t kLinearSoftSpv[] = {
#include "asym_linear_soft.spv.inc"
};
static const std::uint32_t kSumsSpv[] = {
#include "asym_sums.spv.inc"
};
static const std::uint32_t kGemvSpv[] = {
#include "asym_gemv.spv.inc"
};
static const std::uint32_t kCoop16Spv[] = {
#include "asym_coop16.spv.inc"
};
static const std::uint32_t kCoop32Spv[] = {
#include "asym_coop32.spv.inc"
};
static const std::uint32_t kCoop64Spv[] = {
#include "asym_coop64.spv.inc"
};
static const std::uint32_t kCoop128Spv[] = {
#include "asym_coop128.spv.inc"
};
static const std::uint32_t kTiled16Spv[] = {
#include "asym_tiled16.spv.inc"
};
static const std::uint32_t kTiled32Spv[] = {
#include "asym_tiled32.spv.inc"
};
static const std::uint32_t kTiled64Spv[] = {
#include "asym_tiled64.spv.inc"
};
static const std::uint32_t kReduceSpv[] = {
#include "asym_reduce.spv.inc"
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
  std::uint64_t x[3], q[3], sm[3], y[3];
  std::uint64_t partial;
  std::uint32_t M, K, N, splits;
  std::uint64_t sums;
};
static_assert(sizeof(AsymLinearPC) == 128);

struct QuantReducePC {
  std::uint64_t partial, y[3], count;
  std::uint32_t splits, pad;
};
static_assert(sizeof(QuantReducePC) == 48);

inline std::uint32_t grid_1d(std::uint64_t items, std::uint32_t block_size) {
  const std::uint64_t blocks = (items + block_size - 1) / block_size;
  const std::uint32_t max_gx = caps().max_wg_count[0];
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(blocks, max_gx));
}

PipelineHandle get_gather_pipe(int bits) {
  const VkSpecializationMapEntry entry{0, 0, sizeof(bits)};
  const VkSpecializationInfo spec{1, &entry, sizeof(bits), &bits};
  return get_pipeline(bits == 4 ? "asym_gather_rows_w4" : "asym_gather_rows_w6",
                      kAsymGatherRowsSpv, std::size(kAsymGatherRowsSpv),
                      sizeof(AsymGatherPC), false, &spec);
}

struct Kernel {
  const char* name;
  const std::uint32_t* code;
  std::size_t words;
  int rows, cols;
  bool subgroup32;
};

template<std::size_t Size>
Kernel kernel(const char* name, const std::uint32_t (&code)[Size], int rows, int cols,
              bool subgroup32 = true) {
  return {name, code, Size, rows, cols, subgroup32};
}

constexpr int kMaxAutoSplits = 16;

int choose_auto_splits(int M, int N, int groups, std::int64_t base_blocks,
                       void* workspace, std::size_t bytes, int target_blocks) {
  if (!workspace ||
      reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0 ||
      groups < 16 || base_blocks >= target_blocks) {
    return 1;
  }
  // Cached GEMV partitions whole 256-element tiles. Other paths split groups.
  const int tiles = M <= 4 && groups % 8 == 0 ? groups / 8 : groups;
  const int target = std::min({tiles, kMaxAutoSplits, int((target_blocks - 1) / base_blocks + 1)});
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

namespace {

// The shared-memory sizes include both padded banks. The NVIDIA W4
// crossover favors two 16-row fragments even when the second is masked.
Kernel matrix_kernel(const DeviceCaps& c, int M, int N, int bits, bool coop) {
  if (!coop) {
    if (M <= 16) return kernel("asym_tiled16", kTiled16Spv, 16, 64, false);
    if (M <= 32) return kernel("asym_tiled32", kTiled32Spv, 32, 64, false);
    return kernel("asym_tiled64", kTiled64Spv, 64, 64, false);
  }
  if (c.max_wg_size_x >= 256 && M > 32) {
    if (M > 64 && N % 128 == 0 && c.shared_memory_bytes >= 40960)
      return kernel("asym_coop128", kCoop128Spv, 128, 128);
    if (c.shared_memory_bytes >= 20480)
      return kernel("asym_coop64", kCoop64Spv, 64, 64);
  }
  if ((M > 16 || (bits == 4 && c.vendor_id == 0x10de)) && c.shared_memory_bytes >= 15360)
    return kernel("asym_coop32", kCoop32Spv, 32, 64);
  return kernel("asym_coop16", kCoop16Spv, 16, 64);
}

void launch(cudaStream_t stream, int M, int K, int N,
            const AsymProjection* args, int projections, int bits,
            void* workspace, std::size_t bytes, int force, bool relu_sq, bool defer) {
  if ((bits != 4 && bits != 6) || force < 0)
    throw std::invalid_argument("invalid SB6 bit width/split");
  if (M <= 0 || K <= 0 || N <= 0) return;
  const int groups = (K - 1) / 32 + 1;
  if (force > groups || force > 65535)
    throw std::invalid_argument("invalid SB6 split count");
  if (force > 1 && (!workspace || bda(workspace) % 4 ||
                    bytes / projections < rwkv7_asym_workspace_bytes(M, N, force)))
    throw std::invalid_argument("insufficient/misaligned SB6 workspace");

  AsymLinearPC pc{};
  pc.M = M;
  pc.K = K;
  pc.N = N;
  pc.partial = bda(workspace);
  bool aligned = K % 32 == 0 && std::uint64_t(groups) * N * bits <= UINT32_MAX &&
                 std::uint64_t(M) * groups * 4 <= UINT32_MAX;
  for (int p = 0; p < projections; ++p) {
    const auto& a = args[p];
    if (!a.x || !a.q || !a.sm || !a.y) throw std::invalid_argument("null SB6 buffer");
    pc.x[p] = bda(a.x);
    pc.q[p] = bda(a.q);
    pc.sm[p] = bda(a.sm);
    pc.y[p] = bda(a.y);
    aligned &= !(pc.x[p] % 16 || pc.q[p] % 4 || pc.y[p] % 8);
  }

  const auto& c = caps();
  const int rows = M <= 2 ? M : M <= 4 ? 4 : 8;
  Kernel op = c.shader_f16 ? kernel("asym_linear", kAsymLinearSpv, rows, 4, false)
                           : kernel("asym_linear_soft", kLinearSoftSpv, rows, 4, false);
  const bool tiled = M >= 5 && aligned && c.shader_f16 && N % 64 == 0 &&
                     c.shared_memory_bytes >= 8192 && std::uint64_t(M) * N <= UINT32_MAX;
  const bool coop = tiled && c.coop_f16 && c.shared_memory_bytes >= 12800 && !(pc.partial % 16);
  if (tiled) op = matrix_kernel(c, M, N, bits, coop);
  // GEMV indexes the entire partial allocation in uints. Larger forced
  // split counts can exceed 32 bits even when each output plane fits.
  const bool gemv = M <= 4 && aligned && K % 256 == 0 && force <= K / 256 &&
                    c.shader_f16 && c.subgroup_shuffle && c.supports_subgroup_32() &&
                    std::uint64_t(M) * N * projections * std::max(force, kMaxAutoSplits) <= UINT32_MAX;
  const bool paired = gemv && M == 1 && N % 8 == 0;
  if (paired) op = kernel("asym_gemv", kGemvSpv, 1, 8);
  const int gx = (N - 1) / op.cols + 1;
  const int gy = (M - 1) / op.rows + 1;
  if (std::uint32_t(gx) > c.max_wg_count[0] || std::uint32_t(gy) > c.max_wg_count[1])
    throw std::invalid_argument("SB6 linear grid too large");

  int splits = force;
  if (!splits) {
    // Account for all three independent grids before reserving partials.
    // Four workgroups per SM on the 188-SM reference GPU. Short GEMV
    // workgroups need more parallelism to hide global load latency.
    int target = c.discrete ? 4 * 188 : 48;
    if (c.discrete && M <= 4) target = paired ? 2048 : 4096;
    const auto blocks = std::int64_t(gx) * gy * projections;
    splits = (tiled || M <= 4) && aligned
                 ? choose_auto_splits(M, N, groups, blocks, workspace, bytes / projections, target)
                 : 1;
  }
  if (std::uint32_t(splits * projections) > c.max_wg_count[2])
    throw std::invalid_argument("SB6 linear split grid too large");
  pc.splits = splits;

  // B1 forms the group sum in registers. For B2-B4 cache sums after all
  // projection-major partials. Exact-size split workspaces remain valid.
  if (gemv && M > 1 && workspace && !(pc.partial % 4)) {
    const auto partial = rwkv7_asym_workspace_bytes(M, N, splits);
    const auto blocks = std::uint32_t(M * groups / 4);
    if (blocks <= c.max_wg_count[0] &&
        bytes / projections >= partial + std::size_t(M) * groups * sizeof(float)) {
      pc.sums = pc.partial + partial * projections;
      const auto sums = get_pipeline("asym_sums", kSumsSpv, std::size(kSumsSpv), sizeof(pc), true);
      dispatch(stream, sums, &pc, sizeof(pc), blocks, projections, 1);
      op = kernel("asym_gemv", kGemvSpv, M, 4);
    }
  }

  const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
  const int data[] = {bits, relu_sq && splits == 1, op.rows};
  const VkSpecializationInfo spec{tiled ? 2u : 3u, entries, sizeof(data), data};
  const auto pipe = get_pipeline(op.name, op.code, op.words, sizeof(pc), op.subgroup32, &spec);
  const auto submit = defer ? dispatch_no_barrier : dispatch;
  (splits > 1 ? dispatch : submit)(stream, pipe, &pc, sizeof(pc), gx, gy, splits * projections);
  if (splits == 1) return;

  QuantReducePC rpc{};
  rpc.partial = pc.partial;
  rpc.count = std::uint64_t(M) * N;
  rpc.splits = splits;
  bool vector = !(rpc.count % 4 || rpc.partial % 16);
  for (int p = 0; p < projections; ++p) {
    rpc.y[p] = pc.y[p];
    vector &= pc.y[p] % 8 == 0;
  }
  const int relu = relu_sq;
  const VkSpecializationInfo rspec{1, entries, sizeof(relu), &relu};
  const auto reduce = get_pipeline("asym_reduce", kReduceSpv, std::size(kReduceSpv),
                                   sizeof(rpc), false, &rspec);
  submit(stream, reduce, &rpc, sizeof(rpc), grid_1d(vector ? rpc.count / 4 : rpc.count, 256),
         projections, 1);
}
}  // namespace

void rwkv7_asym_linear_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const std::uint8_t* q, const half2* sm,
    half* y, int bits, void* workspace, std::size_t bytes, int force, bool relu_sq) {
  const AsymProjection arg{x, q, sm, y};
  launch(stream, M, K, N, &arg, 1, bits, workspace, bytes, force, relu_sq, false);
}

void rwkv7_asym_rkv_launch(
    cudaStream_t stream, int M, int K, int N, const AsymProjection (&rkv)[3],
    int bits, void* workspace, std::size_t bytes, bool defer_barrier) {
  launch(stream, M, K, N, rkv, 3, bits, workspace, bytes, 0, false, defer_barrier);
}

}  // namespace rwkv::vk
