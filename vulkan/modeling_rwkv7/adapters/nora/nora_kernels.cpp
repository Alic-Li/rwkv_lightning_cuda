#include "rwkv/runtime/rwkv_nora.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace rwkv7_nora {

namespace {

constexpr int kThreads = 256;

static const std::uint32_t kNoraGemmSpv[] = {
#include "nora_gemm.spv.inc"
};

static const std::uint32_t kNoraFusedSpv[] = {
#include "nora_fused.spv.inc"
};

struct GemmPC {
  std::uint64_t a_ptr;
  std::uint64_t b_ptr;
  std::uint64_t c_ptr;
  std::int32_t M;
  std::int32_t N;
  std::int32_t K;
  float scale;
  std::int32_t mode;
  std::int32_t pad;
};
static_assert(sizeof(GemmPC) == 48);

struct FusedPC {
  std::uint64_t a;
  std::uint64_t d;
  std::uint64_t x;
  std::uint64_t y;
  std::int32_t in_dim;
  std::int32_t out_dim;
  std::int32_t rank;
  float scale;
};
static_assert(sizeof(FusedPC) == 48);

}  // namespace

void forward(cudaStream_t stream, int rows, const rwkv7_miss::Linear& w,
             const half* x, half* y, float* s) {
  if (!w.a || !w.d || !x || !y || rows < 1 || rows > 65535 || w.in < 1 ||
      w.out < 1 || w.rank < 1 || w.rank > 1024 || !std::isfinite(w.scale)) {
    throw std::invalid_argument("invalid NoRA forward arguments");
  }
  if (w.scale == 0.0f) return;

  if (s) {
    auto gemm_pipe = rwkv::vk::get_pipeline(
        "nora_gemm", kNoraGemmSpv,
        sizeof(kNoraGemmSpv) / sizeof(std::uint32_t), sizeof(GemmPC), false);

    // Stage 1: s[rows, rank] = x[rows, in] * A[rank, in]^T (FP32 accumulation)
    GemmPC pc1{
        rwkv::vk::bda(x),
        rwkv::vk::bda(w.a),
        rwkv::vk::bda(s),
        rows,
        w.rank,
        w.in,
        1.0f,
        0,
        0,
    };
    rwkv::vk::dispatch(stream, gemm_pipe, &pc1, sizeof(pc1),
                       static_cast<std::uint32_t>((w.rank + 15) / 16),
                       static_cast<std::uint32_t>((rows + 15) / 16), 1u);

    // Stage 2: y[rows, out] += scale * s[rows, rank] * D[out, rank]^T (FP32 accum, single FP16 round)
    GemmPC pc2{
        rwkv::vk::bda(s),
        rwkv::vk::bda(w.d),
        rwkv::vk::bda(y),
        rows,
        w.out,
        w.rank,
        w.scale,
        1,
        0,
    };
    rwkv::vk::dispatch(stream, gemm_pipe, &pc2, sizeof(pc2),
                       static_cast<std::uint32_t>((w.out + 15) / 16),
                       static_cast<std::uint32_t>((rows + 15) / 16), 1u);
  } else {
    auto fused_pipe = rwkv::vk::get_pipeline(
        "nora_fused", kNoraFusedSpv,
        sizeof(kNoraFusedSpv) / sizeof(std::uint32_t), sizeof(FusedPC), false);
    FusedPC pc{
        rwkv::vk::bda(w.a),
        rwkv::vk::bda(w.d),
        rwkv::vk::bda(x),
        rwkv::vk::bda(y),
        w.in,
        w.out,
        w.rank,
        w.scale,
    };
    rwkv::vk::dispatch(stream, fused_pipe, &pc, sizeof(pc),
                       static_cast<std::uint32_t>((w.out + kThreads - 1) / kThreads),
                       static_cast<std::uint32_t>(rows), 1u);
  }
}

}  // namespace rwkv7_nora
