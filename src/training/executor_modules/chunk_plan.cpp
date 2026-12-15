#include "chunk_plan.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/runtime/rwkv_training_wkv.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace rwkv_bf16_training::executor_detail {

namespace {
struct DeviceHwInfo {
  int sm_count = 108;
  int max_l2_lanes = 6;
};

DeviceHwInfo query_device_hw(int heads) {
  static thread_local int cached_dev = -1;
  static thread_local DeviceHwInfo cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
    dev = 0;
  if (dev != cached_dev) {
    int sms = 0, l2 = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess ||
        sms <= 0)
      sms = 108;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) !=
            cudaSuccess ||
        l2 <= 0)
      l2 = 40 * 1024 * 1024;
#ifdef RWKV_USE_HIP
    // HIP exact_backward_kernel_w4 keeps all K=4 replay states in VGPRs (0 HBM
    // history).
    const int max_lanes = 16;
#else
    const size_t per_lane = size_t(heads) *
                            rwkv7_state_tuning::kWkvCheckpointInterval * 64 *
                            64 * 4;
    const size_t budget = (size_t(l2) * 7) / 8;
    const int max_lanes =
        std::clamp(int(budget / (per_lane ? per_lane : 1)), 2, 16);
#endif
    cached_dev = dev;
    cached = {sms, max_lanes};
  }
  return cached;
}

int wkv_sm_waves(int lanes, int heads, const DeviceHwInfo &hw) {
  if (lanes <= 0)
    return 0;
  auto waves_of = [&](int b) {
    return (b * heads + hw.sm_count - 1) / hw.sm_count;
  };
#ifdef RWKV_USE_HIP
  // HIP WKV backward launches all active lanes in a single dim3(heads, lanes)
  // grid.
  return waves_of(lanes);
#else
  if (lanes <= hw.max_l2_lanes)
    return waves_of(lanes);
  constexpr int kMaxB = 64;
  if (lanes <= kMaxB) {
    int dp[kMaxB + 1];
    dp[0] = 0;
    for (int r = 1; r <= lanes; ++r) {
      dp[r] = 1 << 28;
      const int lim = std::min(r, hw.max_l2_lanes);
      for (int s = lim; s >= 1; --s)
        dp[r] = std::min(dp[r], waves_of(s) + dp[r - s]);
    }
    return dp[lanes];
  }
  const int full = lanes / hw.max_l2_lanes;
  const int rem = lanes % hw.max_l2_lanes;
  return full * waves_of(hw.max_l2_lanes) + (rem ? waves_of(rem) : 0);
#endif
}

struct StreamAssignment {
  std::vector<std::vector<int>> samples;
  std::vector<int> lengths;
};

StreamAssignment assign_streams(const std::vector<int> &sample_len,
                                int active_samples, int lanes, int heads,
                                int chunk) {
  const int n = int(sample_len.size());
  // Assign the longest remaining sample to the shortest stream, then sort
  // streams by length so every chunk has a contiguous prefix of active lanes.
  std::vector<int> valid_idx;
  valid_idx.reserve(active_samples);
  for (int b = 0; b < n; ++b)
    if (sample_len[b] > 0)
      valid_idx.push_back(b);
  std::stable_sort(valid_idx.begin(), valid_idx.end(),
                   [&](int a, int b) { return sample_len[a] > sample_len[b]; });

  const int max_streams = std::min(int(valid_idx.size()), lanes);

  auto pack_onto = [&](int S, std::vector<std::vector<int>> &bins,
                       std::vector<int> &bin_lens) {
    bins.assign(S, {});
    bin_lens.assign(S, 0);
    for (int idx : valid_idx) {
      int best = 0;
      for (int s = 1; s < S; ++s)
        if (bin_lens[s] < bin_lens[best])
          best = s;
      bins[best].push_back(idx);
      bin_lens[best] += sample_len[idx];
    }
    std::vector<int> perm(S);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(),
                     [&](int a, int b) { return bin_lens[a] > bin_lens[b]; });
    std::vector<std::vector<int>> sorted_bins(S);
    std::vector<int> sorted_lens(S);
    for (int s = 0; s < S; ++s) {
      sorted_bins[s] = std::move(bins[perm[s]]);
      sorted_lens[s] = bin_lens[perm[s]];
    }
    bins = std::move(sorted_bins);
    bin_lens = std::move(sorted_lens);
  };

  int best_S = max_streams;
  if (!consistent_forward_enabled() && max_streams > 1) {
    const DeviceHwInfo hw = query_device_hw(heads);
    double best_cost = 1e30;
    std::vector<std::vector<int>> cand_bins;
    std::vector<int> cand_lens;
    for (int S = 1; S <= max_streams; ++S) {
      pack_onto(S, cand_bins, cand_lens);
      const int c_steps = (cand_lens[0] + chunk - 1) / chunk;
      double cost = 0.0;
      for (int j = 0; j < c_steps; ++j) {
        const int off = j * chunk;
        int b_act = 0;
        int rows_j = 0;
        int max_t = 0;
        for (int s = 0; s < S; ++s) {
          const int t = std::clamp(cand_lens[s] - off, 0, chunk);
          if (t > 0) {
            ++b_act;
            rows_j += t;
            max_t = std::max(max_t, t);
          }
        }
        // Each chunk sweeps all 14.4 GB of model weights once (memory-bound
        // below ~4096 rows, compute-bound above ~4096 rows), so merging short
        // samples without increasing chunk count is pure profit while doubling
        // stream length for 1-2 lonely tail streams is properly penalized.
        const double gemm_cost = std::max(double(rows_j), 4096.0);
        const double wkv_cost =
            double(wkv_sm_waves(b_act, heads, hw)) * double(max_t) * 42.0;
        const double bound_cost = double(b_act) * 180.0 + 600.0;
        cost += gemm_cost + wkv_cost + bound_cost;
      }
      if (cost < best_cost) {
        best_cost = cost;
        best_S = S;
      }
    }
  }

  std::vector<std::vector<int>> stream_samples;
  std::vector<int> stream_lens;
  pack_onto(best_S, stream_samples, stream_lens);
  return {std::move(stream_samples), std::move(stream_lens)};
}
} // namespace

std::vector<ChunkSpec> ChunkPlanner::single(
    const std::vector<int> &tokens, const std::vector<float> &weights,
    size_t normalizer, float temperature, const std::vector<int> *label_ids,
    const std::vector<TokenRklMeta> *rkl_meta, const BackwardOptions &options,
    const std::vector<TokenRlMeta> *rl_meta) const {
  if (tokens.size() < 2 || weights.size() != tokens.size() || !normalizer ||
      !std::isfinite(temperature) || temperature <= 0 ||
      !std::isfinite(options.rkl_clip) || options.rkl_clip <= 0.0f)
    throw std::invalid_argument("backward tokens/weights/normalizer");
  for (size_t i = 0; i < tokens.size(); ++i)
    if (tokens[i] < 0 || tokens[i] >= vocab || !std::isfinite(weights[i]))
      throw std::invalid_argument("invalid backward token/weight");
  if (label_ids) {
    if (label_ids->size() != tokens.size())
      throw std::invalid_argument("label size mismatch");
    for (const int id : *label_ids)
      if (id < 0 || id >= vocab)
        throw std::invalid_argument("invalid label id");
  }
  if (rkl_meta && rkl_meta->size() != tokens.size())
    throw std::invalid_argument("rkl_meta size mismatch");
  if (rl_meta && rl_meta->size() != tokens.size())
    throw std::invalid_argument("rl_meta size mismatch");
  const auto &labels = label_ids ? *label_ids : tokens;
  int length = int(tokens.size()) - 1;
  while (length > 0 && weights[length] == 0.0f &&
         !(rl_meta && options.kl_beta > 0.0f &&
           std::isfinite((*rl_meta)[length].ref_logp)))
    --length;
  if (!length)
    return {};
  const int chunks = 1 + (length - 1) / chunk;
  const float inv_norm = 1.0f / float(normalizer);
  std::vector<ChunkSpec> specs(chunks);
  for (int j = 0; j < chunks; ++j) {
    const int off = j * chunk;
    const int T = std::min(chunk, length - off);
    auto &sp = specs[j];
    sp.rows = T;
    sp.inv_normalizer = inv_norm;
    sp.active_lanes = 1;
    sp.packed = false;
    sp.inputs.assign(tokens.begin() + off, tokens.begin() + off + T);
    sp.targets.assign(labels.begin() + off + 1, labels.begin() + off + 1 + T);
    sp.weights.assign(weights.begin() + off + 1, weights.begin() + off + 1 + T);
    if (rkl_meta)
      sp.rkl.assign(rkl_meta->begin() + off + 1,
                    rkl_meta->begin() + off + 1 + T);
    if (rl_meta)
      sp.rl.assign(rl_meta->begin() + off + 1, rl_meta->begin() + off + 1 + T);
  }
  return specs;
}

std::vector<ChunkSpec> ChunkPlanner::packed(
    const std::vector<std::vector<int>> &tokens,
    const std::vector<std::vector<float>> &weights, size_t normalizer,
    float temperature, const std::vector<std::vector<int>> *label_ids,
    const std::vector<std::vector<TokenRklMeta>> *rkl_meta,
    const BackwardOptions &options,
    const std::vector<std::vector<TokenRlMeta>> *rl_meta) const {
  const int n = int(tokens.size());
  if (n < 1 || weights.size() != tokens.size() || !normalizer ||
      !std::isfinite(temperature) || temperature <= 0 ||
      !std::isfinite(options.rkl_clip) || options.rkl_clip <= 0.0f)
    throw std::invalid_argument("packed backward samples/normalizer");
  if (label_ids) {
    if (label_ids->size() != tokens.size())
      throw std::invalid_argument("packed label size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*label_ids)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed label length mismatch");
      for (const int id : (*label_ids)[b])
        if (id < 0 || id >= vocab)
          throw std::invalid_argument("invalid packed label id");
    }
  }
  if (rkl_meta) {
    if (rkl_meta->size() != tokens.size())
      throw std::invalid_argument("packed rkl_meta size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*rkl_meta)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed rkl_meta length mismatch");
    }
  }
  if (rl_meta) {
    if (rl_meta->size() != tokens.size())
      throw std::invalid_argument("packed rl_meta size mismatch");
    for (size_t b = 0; b < tokens.size(); ++b) {
      if ((*rl_meta)[b].size() != tokens[b].size())
        throw std::invalid_argument("packed rl_meta length mismatch");
    }
  }

  std::vector<int> sample_len(n, 0);
  int active_samples = 0;
  for (int b = 0; b < n; ++b) {
    const auto &tok = tokens[b];
    const auto &wt = weights[b];
    if (tok.size() < 2 || wt.size() != tok.size())
      throw std::invalid_argument("packed backward tokens/weights");
    for (size_t i = 0; i < tok.size(); ++i)
      if (tok[i] < 0 || tok[i] >= vocab || !std::isfinite(wt[i]))
        throw std::invalid_argument("invalid backward token/weight");
    int len = int(tok.size()) - 1;
    while (len > 0 && wt[len] == 0.0f &&
           !(rl_meta && options.kl_beta > 0.0f &&
             std::isfinite((*rl_meta)[b][len].ref_logp)))
      --len;
    sample_len[b] = len;
    if (len > 0)
      ++active_samples;
  }
  if (!active_samples)
    return {};

  // Legacy sample-ordered 1-sample-per-lane path when consistent GEMM mode is
  // enabled AND sample count fits in lanes (preserves bit-exact per-lane
  // dState).
  const float inv_norm = 1.0f / float(normalizer);
  if (consistent_forward_enabled() && n <= lanes) {
    int steps = 0;
    for (int b = 0; b < n; ++b)
      steps = std::max(steps, (sample_len[b] + chunk - 1) / chunk);
    std::vector<ChunkSpec> specs(steps);
    for (int j = 0; j < steps; ++j) {
      auto &sp = specs[j];
      sp.inv_normalizer = inv_norm;
      sp.packed = true;
      sp.active_lanes = lanes;
      sp.offsets.assign(1, 0);
      for (int b = 0; b < lanes; ++b) {
        const int len = b < n ? sample_len[b] : 0;
        const int off = j * chunk;
        const int T = std::clamp(len - off, 0, chunk);
        for (int t = off; t < off + T; ++t) {
          sp.inputs.push_back(tokens[b][t]);
          sp.targets.push_back(label_ids ? (*label_ids)[b][t + 1]
                                         : tokens[b][t + 1]);
          sp.weights.push_back(weights[b][t + 1]);
          if (rkl_meta)
            sp.rkl.push_back((*rkl_meta)[b][t + 1]);
          if (rl_meta)
            sp.rl.push_back((*rl_meta)[b][t + 1]);
        }
        sp.offsets.push_back(sp.offsets.back() + T);
      }
      sp.rows = sp.offsets.back();
    }
    return specs;
  }

  auto [stream_samples, stream_lens] =
      assign_streams(sample_len, active_samples, lanes, heads, chunk);
  const int best_S = int(stream_samples.size());
  struct FlatStream {
    std::vector<int> inputs;
    std::vector<int> targets;
    std::vector<float> weights;
    std::vector<TokenRklMeta> rkl;
    std::vector<TokenRlMeta> rl;
    std::vector<uint8_t> doc_start;
  };
  std::vector<FlatStream> streams(best_S);
  const bool need_doc_start = (active_samples > best_S);
  for (int s = 0; s < best_S; ++s) {
    auto &fs = streams[s];
    fs.inputs.reserve(stream_lens[s]);
    fs.targets.reserve(stream_lens[s]);
    fs.weights.reserve(stream_lens[s]);
    if (rkl_meta)
      fs.rkl.reserve(stream_lens[s]);
    if (rl_meta)
      fs.rl.reserve(stream_lens[s]);
    if (need_doc_start)
      fs.doc_start.reserve(stream_lens[s]);
    for (int idx : stream_samples[s]) {
      const int len = sample_len[idx];
      for (int t = 0; t < len; ++t) {
        fs.inputs.push_back(tokens[idx][t]);
        fs.targets.push_back(label_ids ? (*label_ids)[idx][t + 1]
                                       : tokens[idx][t + 1]);
        fs.weights.push_back(weights[idx][t + 1]);
        if (rkl_meta)
          fs.rkl.push_back((*rkl_meta)[idx][t + 1]);
        if (rl_meta)
          fs.rl.push_back((*rl_meta)[idx][t + 1]);
        if (need_doc_start)
          fs.doc_start.push_back(t == 0 ? 1 : 0);
      }
    }
  }

  const int steps = (stream_lens[0] + chunk - 1) / chunk;
  std::vector<ChunkSpec> specs(steps);
  for (int j = 0; j < steps; ++j) {
    const int off = j * chunk;
    int b_act = 0;
    while (b_act < best_S && stream_lens[b_act] > off)
      ++b_act;
    auto &sp = specs[j];
    sp.inv_normalizer = inv_norm;
    sp.packed = true;
    sp.active_lanes = b_act;
    sp.has_doc_start = need_doc_start;
    sp.offsets.assign(1, 0);
    for (int s = 0; s < b_act; ++s) {
      const int T = std::clamp(stream_lens[s] - off, 0, chunk);
      sp.inputs.insert(sp.inputs.end(), streams[s].inputs.begin() + off,
                       streams[s].inputs.begin() + off + T);
      sp.targets.insert(sp.targets.end(), streams[s].targets.begin() + off,
                        streams[s].targets.begin() + off + T);
      sp.weights.insert(sp.weights.end(), streams[s].weights.begin() + off,
                        streams[s].weights.begin() + off + T);
      if (rkl_meta) {
        sp.rkl.insert(sp.rkl.end(), streams[s].rkl.begin() + off,
                      streams[s].rkl.begin() + off + T);
      }
      if (rl_meta) {
        sp.rl.insert(sp.rl.end(), streams[s].rl.begin() + off,
                     streams[s].rl.begin() + off + T);
      }
      if (need_doc_start) {
        sp.doc_start.insert(sp.doc_start.end(),
                            streams[s].doc_start.begin() + off,
                            streams[s].doc_start.begin() + off + T);
      }
      sp.offsets.push_back(sp.offsets.back() + T);
    }
    sp.rows = sp.offsets.back();
  }
  return specs;
}

} // namespace rwkv_bf16_training::executor_detail
