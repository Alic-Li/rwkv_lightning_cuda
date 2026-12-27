#include "mtp_attention.vk.hpp"

#include "projection.vk.hpp"
#include "rwkv/vulkan/vk_dispatch.hpp"

#include <cstdint>

namespace rwkv7_server::modeling::mtp {
namespace {

static const std::uint32_t kPackQkvSpv[] = {
#include "mtp_pack_qkv.spv.inc"
};

static const std::uint32_t kWindowSoftmaxSpv[] = {
#include "mtp_window_softmax.spv.inc"
};

static const std::uint32_t kGatedOutputSpv[] = {
#include "mtp_gated_output.spv.inc"
};

static_assert(Ring == 520 && CacheSize == 266240, "MTP shader ring constants must match mtp_attention.vk.hpp");

struct PackQkvPC {
  std::uint64_t q;
  std::uint64_t k;
  std::uint64_t v;
  std::uint64_t qw;
  std::uint64_t kw;
  std::uint64_t queries;
  std::uint64_t keys;
  std::uint64_t values;
  std::uint64_t positions;
  std::uint32_t n;
  std::int32_t pos;
};
static_assert(sizeof(PackQkvPC) == 80 && sizeof(PackQkvPC) <= 128);

struct WindowSoftmaxPC {
  std::uint64_t scores;
  std::uint64_t positions;
  std::uint32_t n;
  std::int32_t pos;
};
static_assert(sizeof(WindowSoftmaxPC) == 24 && sizeof(WindowSoftmaxPC) <= 128);

struct GatedOutputPC {
  std::uint64_t grouped;
  std::uint64_t gate;
  std::uint64_t y;
  std::uint32_t n;
  std::uint32_t pad;
};
static_assert(sizeof(GatedOutputPC) == 32 && sizeof(GatedOutputPC) <= 128);

}  // namespace

void attention(
    cudaStream_t stream, int n, int pos, const half* q, const half* k,
    const half* v, const half* qw, const half* kw, const half* gate,
    half* keys, half* values, half* y, rwkv7_fast_v4::HalfArena& scratch,
    int batch, const int* positions) {
  if (batch <= 0 || n <= 0) return;
  auto rows = [&](int channels) {
    return scratch.take(static_cast<std::size_t>(batch) * n * channels, "MTP attention");
  };
  half* queries = rows(H * D);
  half* scores = rows(H * Ring);
  half* grouped = rows(H * D);

  {
    PackQkvPC pc{
        rwkv::vk::bda(q),
        rwkv::vk::bda(k),
        rwkv::vk::bda(v),
        rwkv::vk::bda(qw),
        rwkv::vk::bda(kw),
        rwkv::vk::bda(queries),
        rwkv::vk::bda(keys),
        rwkv::vk::bda(values),
        positions ? rwkv::vk::bda(positions) : 0ull,
        static_cast<std::uint32_t>(n),
        pos,
    };
    const auto pipe = rwkv::vk::get_pipeline(
        "mtp_pack_qkv", kPackQkvSpv,
        sizeof(kPackQkvSpv) / sizeof(std::uint32_t), sizeof(pc), false);
    rwkv::vk::dispatch(
        stream, pipe, &pc, sizeof(pc),
        static_cast<std::uint32_t>(H + KV),
        static_cast<std::uint32_t>(n),
        static_cast<std::uint32_t>(batch));
  }

  rwkv7_batched_linear_f16_launch(
      stream, batch * KV, n * Group, D, Ring, queries, keys, true, scores);

  {
    WindowSoftmaxPC pc{
        rwkv::vk::bda(scores),
        positions ? rwkv::vk::bda(positions) : 0ull,
        static_cast<std::uint32_t>(n),
        pos,
    };
    const auto pipe = rwkv::vk::get_pipeline(
        "mtp_window_softmax", kWindowSoftmaxSpv,
        sizeof(kWindowSoftmaxSpv) / sizeof(std::uint32_t), sizeof(pc), false);
    rwkv::vk::dispatch(
        stream, pipe, &pc, sizeof(pc),
        static_cast<std::uint32_t>(batch * n * H));
  }

  rwkv7_batched_linear_f16_launch(
      stream, batch * KV, n * Group, Ring, D, scores, values, false, grouped);

  {
    GatedOutputPC pc{
        rwkv::vk::bda(grouped),
        rwkv::vk::bda(gate),
        rwkv::vk::bda(y),
        static_cast<std::uint32_t>(n),
        0u,
    };
    const auto pipe = rwkv::vk::get_pipeline(
        "mtp_gated_output", kGatedOutputSpv,
        sizeof(kGatedOutputSpv) / sizeof(std::uint32_t), sizeof(pc), false);
    rwkv::vk::dispatch(
        stream, pipe, &pc, sizeof(pc),
        static_cast<std::uint32_t>(H),
        static_cast<std::uint32_t>(n),
        static_cast<std::uint32_t>(batch));
  }
}

}  // namespace rwkv7_server::modeling::mtp
