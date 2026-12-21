#include "drafter.cuh"
#include "copy_slice.cuh"
#include "wkv.cuh"
#include <array>
#include <numeric>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

constexpr int WkvHeads = C / HeadSize;
constexpr int ReplayThreads = 256;

// One block per layer and head. Each warp updates one K row at a time,
// pairing adjacent V channels for coalesced access to the [K,V] state.
__global__ void publish_prefix(int batch, int width, int row, int cursor, int stride, int slot,
                               const half* anchor, const Rwkv7WkvDelta* deltas,
                               const half* shifts, const int* end_positions,
                               half* state, half* dst_shifts, int* positions) {
  static_assert(HeadSize == Rwkv7WkvDelta::Width);
  constexpr int Pairs = HeadSize / 2;
  constexpr int RowsPerBlock = ReplayThreads / Pairs;
  constexpr int RowsPerThread = HeadSize / RowsPerBlock;
  const int layer = blockIdx.y, head = blockIdx.x;
  const int lane = threadIdx.x % Pairs;
  const int first_k = threadIdx.x / Pairs;
  const int src = layer * batch + row;
  const int dst = layer * stride + slot;
  const std::size_t src_head = static_cast<std::size_t>(src) * WkvHeads + head;
  const std::size_t dst_head = static_cast<std::size_t>(dst) * WkvHeads + head;
  const auto* input = reinterpret_cast<const half2*>(anchor) + src_head * HeadSize * Pairs;
  auto* output = reinterpret_cast<half2*>(state) + dst_head * HeadSize * Pairs;
  half2 s[RowsPerThread];
#pragma unroll
  for (int j = 0; j < RowsPerThread; ++j)
    s[j] = input[threadIdx.x + j * ReplayThreads];

  for (int t = 0; t <= cursor; ++t) {
    const auto& delta = deltas[(src * width + t) * WkvHeads + head];
    const half2 v = reinterpret_cast<const half2*>(delta.v)[lane];
    const half2 sa = reinterpret_cast<const half2*>(delta.sa)[lane];
#pragma unroll
    for (int j = 0; j < RowsPerThread; ++j) {
      const int k = first_k + j * RowsPerBlock;
      s[j] = rwkv7_apply_delta(s[j], __half2half2(delta.w[k]), __half2half2(delta.k[k]),
                              v, __half2half2(delta.b[k]), sa);
    }
  }
#pragma unroll
  for (int j = 0; j < RowsPerThread; ++j)
    output[threadIdx.x + j * ReplayThreads] = s[j];

  if (threadIdx.x < HeadSize) {
    const int channel = head * HeadSize + threadIdx.x;
    for (int i = 0; i < 2; ++i) {
      const int plane = 2 * layer + i;
      dst_shifts[(plane * stride + slot) * C + channel] =
          shifts[((plane * batch + row) * width + cursor) * C + channel];
    }
  }
  if (layer == 0 && head == 0 && threadIdx.x == 0)
    positions[slot] = end_positions[row] - width + cursor + 1;
}

// A verification sweep evaluates [sampled token, draft 1, ..., draft K].
// Keep the speculative states private until the regular sampler accepts each token.
class Decoder final : public SpeculativeDecoder {
  const CudaWeights& main;
  std::string sparse;
  Drafter drafter;
  GenerationState work;
  DeviceBuffer<half> features, shifts;
  DeviceBuffer<Rwkv7WkvDelta> deltas;
  DeviceLogits verified;
  const int batch, depth;
  const bool stats;
  std::vector<std::vector<int64_t>> drafts;
  std::vector<int> cursor;
  int sweeps = 0;
  std::array<int, MaxDepth> hits{};
  cudaStream_t stream = nullptr;  // Borrow the verification workspace stream after warmup.

  void copy_row(const GenerationState& src, int i, GenerationState& dst, int j) {
    rwkv7_v4_copy_state_slice_launch(stream, Layers, state_row_stride(src), i, state_row_stride(dst), j, 1, C,
                                     C * HeadSize, src.shift.p, dst.shift.p, src.wkv_state.p, dst.wkv_state.p,
                                     nullptr, nullptr, src.elapsed.p, dst.elapsed.p);
    check_cuda(cudaGetLastError(), "copy MTP state");
  }

  void validate(int b, int64_t token, int slot, const GenerationState& pool, const DeviceLogits& logits) {
    if (b < 0 || b >= batch || token < 0 || token >= V || slot < 0 || slot >= state_row_stride(pool) ||
        pool.wkv32 || logits.values.n < (size_t(slot) + 1) * V)
      throw std::invalid_argument("invalid MTP decode row, slot, token or state");
  }

  void publish(int b, int slot, GenerationState& pool, DeviceLogits& logits) {
    const int width = verified.rows / batch;
    const int row = b * width + cursor[b];
    if (width == 1) {
      copy_row(work, b, pool, slot);
    } else {
      publish_prefix<<<dim3(WkvHeads, Layers), ReplayThreads, 0, stream>>>(
          batch, width, b, cursor[b], state_row_stride(pool), slot, work.wkv_state.p,
          deltas.p, shifts.p, work.elapsed.p, pool.wkv_state.p, pool.shift.p, pool.elapsed.p);
      check_cuda(cudaGetLastError(), "publish MTP prefix");
    }
    check_cuda(cudaMemcpyAsync(logits.values.p + slot * V, verified.values.p + row * V, V * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream), "publish MTP logits");
  }

 public:
  Decoder(const ModelBackend& backend, const CudaWeights& main_, const MtpWeights& weights,
          const std::string& sparse_, int count)
      : main(main_), sparse(sparse_), drafter(main_, weights, count),
        work(backend.create_state(count)),
        batch(count), depth(weights.depth), stats(weights.stats), drafts(count), cursor(count) {
    const std::size_t rows = batch * (depth + 1);
    features.resize(3 * rows * C, "MTP features");
    shifts.resize(2 * Layers * rows * C, "MTP shifts");
    deltas.resize(Layers * rows * WkvHeads, "MTP WKV deltas");
  }

  ~Decoder() override {
    if (!stats) return;
    int accepted = std::accumulate(hits.begin(), hits.end(), 0);
    std::fprintf(stderr, "[mtp] sweeps=%d accepted=%d tokens=%d hits_by_depth=", sweeps, accepted,
                 sweeps * batch + accepted);
    for (int i = 0; i < depth; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", hits[i]);
    std::fprintf(stderr, " batch=%d\n", batch);
  }

  void verify_batch(const std::vector<int64_t>& tokens, const std::vector<int>& slots,
                    GenerationState& pool, DeviceLogits& logits) override {
    if (tokens.size() != drafts.size() || slots.size() != drafts.size())
      throw std::invalid_argument("invalid MTP batch size");
    for (int b = 0; b < batch; ++b) validate(b, tokens[b], slots[b], pool, logits);
    if (sweeps) drafter.propose(stream, features.p, verified.rows / batch, cursor, tokens, drafts);
    std::vector<std::vector<int64_t>> input(batch);
    for (int b = 0; b < batch; ++b) {
      cursor[b] = 0;
      input[b].push_back(tokens[b]);
      input[b].insert(input[b].end(), drafts[b].begin(), drafts[b].end());
      copy_row(pool, slots[b], work, b);
    }
    if (!sweeps) {
      check_cuda(cudaStreamSynchronize(stream), "prepare first MTP verification");
    }
    VerifyOutputs taps{features.p, shifts.p, deltas.p};
    run_backend_forward(main, input, false, sparse, work, verified, false, nullptr, &taps);
    stream = backend_workspace_stream(verified);
    ++sweeps;
    for (int b = 0; b < batch; ++b) publish(b, slots[b], pool, logits);
    check_cuda(cudaStreamSynchronize(stream), "publish MTP batch");
  }

  bool accept(int b, int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    validate(b, token, slot, pool, logits);
    if (cursor[b] >= int(drafts[b].size()) || drafts[b][cursor[b]] != token) return false;
    ++hits[cursor[b]++];
    publish(b, slot, pool, logits);
    return true;
  }

  void sync_accepted() override {
    check_cuda(cudaStreamSynchronize(stream), "publish MTP state");
  }

  bool advance(int token, int slot, GenerationState& pool, DeviceLogits& logits) override {
    if (batch != 1) throw std::logic_error("advance requires a single row");
    if (accept(0, token, slot, pool, logits)) {
      sync_accepted();
      return true;
    }
    verify_batch({token}, {slot}, pool, logits);
    return false;
  }
};
}  // namespace

std::unique_ptr<SpeculativeDecoder> make_decoder(const ModelBackend& backend, const CudaWeights& main,
                                                 const MtpWeights& m, const std::string& sparse, int batch) {
  return std::make_unique<Decoder>(backend, main, m, sparse, batch);
}
}  // namespace rwkv7_server::modeling
