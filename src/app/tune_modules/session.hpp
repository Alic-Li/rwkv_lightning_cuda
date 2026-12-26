#pragma once

#include "options.hpp"
#include "metrics.hpp"
#include "batch.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include <chrono>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef RWKV_NCCL_DP
#include "nccl_dp.hpp"
#endif
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
#include "rwkv/bf16_training/trainer.hpp"
#elif defined(RWKV_FULL_TUNE)
#include "rwkv/bf16_training/full_trainer.hpp"
#endif

namespace rwkv_tune {

using rwkv_bf16_training::DeviceBuffer;
inline void check(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(error));
}

struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
          "create training stream");
  }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  ~Stream() {
    if (value)
      rwkv_gpu::check_cleanup(cudaStreamDestroy(value), "cudaStreamDestroy");
  }
};

struct StateBuffers {
  StateBuffers(const Options &options, const rwkv_bf16_training::Model &model,
               std::size_t state_count);
  DeviceBuffer<float> time_state, state_gradient, adam_m, adam_v;
};

// One session per worker. The caller owns the frozen model and tokenizer.
// The trainer binds to the executor tapes. The stream outlives both.
class TrainingSession {
public:
  TrainingSession(const Options &options,
                  rwkv_bf16_training::Model &model, int micro_bsz,
#ifdef RWKV_NCCL_DP
                  rwkv_dp::Group &dp,
#endif
                  std::uint64_t planned);
  void run(const rwkv7_server::TrieTokenizer &tokenizer,
           std::size_t dataset_rows);

private:
  const Options &options;
  const int micro_bsz;
  std::uint64_t planned;
#ifdef RWKV_NCCL_DP
  rwkv_dp::Group &dp;
  const bool primary = rwkv_dp::rank() == 0;
#else
  static constexpr bool primary = true;
#endif
  rwkv_bf16_training::FrozenModelView frozen;
  const int L, H, N;
  const std::size_t state_lane, state_count;
  Stream stream;
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE)
  Json::Value adapter_config(const rwkv_bf16_training::Model &model);
  rwkv_bf16_miss::Trainer miss;
#elif defined(RWKV_FULL_TUNE)
  Json::Value full_config(const rwkv_bf16_training::Model &model);
  rwkv_bf16_training::FullTrainerConfig make_full_trainer_config() const;
  rwkv_bf16_training::FullTrainer full;
#else
  std::vector<float> host_gradient, accumulated;
  void accumulate_state(std::size_t samples);
#endif
  StateBuffers buffers;
  rwkv_bf16_training::Executor executor;
  Metrics metrics;
  std::uint64_t global_step = 0;
  std::uint64_t optimizer_step_ = 0;
  std::uint64_t total_trained_tokens_ = 0;
  std::uint64_t decay_start_tokens_ = 0;
  bool decay_start_recorded_ = false;
  SpikeGuardState spike_guard_;
  bool pending_nonfinite_ = false;
  std::uint64_t last_eval_step_ = ~std::uint64_t(0);
  std::vector<EvalBucket> eval_buckets_;
  std::size_t skipped = 0;
  int resume_epoch = 1;
  std::uint64_t resume_row = 0;
  Json::Value resume_mix_state_;

  std::uint64_t lr_planned() const {
    return options.lr_steps ? options.lr_steps : planned;
  }
  bool spike_guard_enabled() const {
    return options.grad_spike_factor > 0.0f || options.grad_spike_abs_max > 0.0f;
  }
  bool reached_target_tokens() const {
    return options.target_tokens > 0 &&
           total_trained_tokens_ >= options.target_tokens;
  }
  void run_epoch(const rwkv7_server::TrieTokenizer &tokenizer, int epoch);
  StepMetrics train_step(PrefetchedBatch &cur);
  float backward(const std::vector<Sample> &batch,
                 const MicroGroups &micro_groups, std::size_t batch_tokens);
  double update(float lr, std::uint64_t next_step, StepMetrics &step);
  void run_eval(double &out_macro_nll,
                std::vector<std::pair<std::string, double>> &out_buckets);
  void resume(std::size_t dataset_rows);
  void save_checkpoint(int epoch, std::uint64_t data_row,
                       const Json::Value *mix_state = nullptr);
  void export_final();
#ifdef RWKV_NCCL_DP
  std::vector<double> dp_inv_speeds;
  bool dp_ema_ready = false;
  struct RankStep {
    std::vector<std::size_t> loads;
    std::chrono::steady_clock::time_point compute_started;
  };
  void prepare_dp();
  RankStep partition(std::vector<Sample> &batch, StepMetrics &step);
  void reduce(const RankStep &rank_step, StepMetrics &step);
#if defined(RWKV_MISS_TUNE) || defined(RWKV_NORA_TUNE) || defined(RWKV_FULL_TUNE)
  struct GradBucket {
    int trigger_layer = 0;
    std::size_t offset = 0;
    std::size_t count = 0;
    std::size_t recv_offset = 0;
    std::size_t shard_count = 0;
  };
  std::vector<GradBucket> grad_buckets;
  std::size_t next_bucket = 0;
  bool use_async_ar = false;
  void enqueue_buckets(int layer);
#endif
#ifdef RWKV_FULL_TUNE
  void all_gather_full_weights();
#endif
#endif
};

} // namespace rwkv_tune
