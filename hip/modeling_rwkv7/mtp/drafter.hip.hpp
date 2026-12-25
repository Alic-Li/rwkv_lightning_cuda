#pragma once

#include "forward.hpp"
#include "mtp_config.hpp"
#include "rwkv/hip/w8a16.hpp"
#include "rwkv/runtime/mtp_adaptive.hpp"
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace rwkv7_server::modeling {
struct MtpWeights {
  using Buffer = DeviceBuffer<half>;
  struct Norm {
    Buffer weight, bias;
  };
  struct W8Matrix {
    DeviceBuffer<std::int8_t> i8;
    DeviceBuffer<half> scale;
  };
  int depth = mtp::DefaultDepth;  // proposals reserved per sweep
  int draft = mtp::DefaultDepth;  // longest drafted proposal
  float min_confidence = 0;
  int copy_match = 0;
  bool use_w8 = false;
  bool use_sparse_value = false;
  int effective_depth(int batch_size) const {
    return rwkv7_server::mtp::effective_depth(batch_size, depth, draft, min_confidence);
  }
  // Decoder of the last single-row request. Reusing it keeps every address, so
  // that recorded graphs stay valid for the next request.
  mutable std::mutex idle_mu;
  mutable std::shared_ptr<void> idle;
  bool stats = false;
  Norm hidden, tap0, tap1, embedding, recurrent, output, ln0, ln1, ln2;
  Buffer fusion, projection, depth_bias;
  Buffer q, k, v, gate, out, q_norm, k_norm;
  Buffer mix, key, value, value_kn, head;
  W8Matrix fusion_w8, projection_w8, q_w8, k_w8, v_w8, gate_w8, out_w8, key_w8, value_w8, head_w8;
  DeviceBuffer<int32_t> ids;
};

namespace mtp {
class Drafter {
 public:
  Drafter(const HipWeights& main, const MtpWeights& weights, int batch);
  ~Drafter();
  // Forget the sequence but keep all buffers and recorded graphs.
  void reset();
  // Replace the previous guesses after consuming the accepted prefix and
  // the new main-model token. Features use the previous verification stride.
  // At most `limit` tokens are drafted. A single row with min_confidence > 0
  // also stops after the token that brings the joint confidence below it.
  void propose(hipStream_t stream, const half* features, int width, const std::vector<int>& accepted,
               const std::vector<int64_t>& input, std::vector<std::vector<int64_t>>& drafts,
               int limit, float min_confidence);

 private:
  void run_block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
                 int stride, float* confidence);
  std::unordered_map<std::uint64_t, hipGraphExec_t> graphs;
  bool record = false;
  void block(int width, int depth, const int32_t* input, int32_t* next, const half* features,
             int stride, float* confidence = nullptr);
  const MtpWeights& m;
  const half* embedding;
  const bool wave64;
  const int batch;
  const int max_depth;
  std::vector<int> positions;
  hipStream_t stream = nullptr;
  DeviceBuffer<half> keys, values, shift, hidden, sparse_partials;
  DeviceBuffer<int32_t> tokens;
  DeviceBuffer<unsigned char> lt_ws;
  PinnedHostBuffer host;
  HalfArena scratch;
};
}  // namespace mtp
}  // namespace rwkv7_server::modeling
