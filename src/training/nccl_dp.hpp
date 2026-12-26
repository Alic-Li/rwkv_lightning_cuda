#pragma once
#include "rwkv/bf16_training/runtime.hpp"
#ifdef RWKV_USE_HIP
#include <rccl/rccl.h>
#else
#include <nccl.h>
#endif
#include <cstdint>
#include <string>
#include <vector>

namespace rwkv_dp {
// Linux single-node launcher: fork BEFORE any CUDA initialization. Each child
// owns one device/context/model; the parent supervises and reaps every rank.
// Returns -1 in workers, otherwise the aggregate exit status in the parent.
int launch(const std::string &devices);
int rank();
int size();
class Group {
public:
  Group();
  ~Group();
  Group(const Group &) = delete;
  Group &operator=(const Group &) = delete;
  void sum(float *values, size_t count, cudaStream_t stream);
  void reserve_bf16_allreduce(size_t max_elems);
  void sum_grads(float *values, size_t count, cudaStream_t stream);
  void sum_grads_async(float *values, size_t count, cudaStream_t compute_stream,
                       int bucket_idx);
  void wait_async_grads(cudaStream_t compute_stream);
  void reduce_scatter_grads(const float *send_f32, float *recv_shard_f32,
                            size_t shard_elems, cudaStream_t stream);
  void reduce_scatter_grads_async(const float *send_f32, float *recv_shard_f32,
                                  size_t shard_elems,
                                  cudaStream_t compute_stream, int bucket_idx);
  void all_gather_bf16(const bf16 *send_shard, bf16 *recv_full,
                       size_t shard_elems, cudaStream_t stream);
  void begin_group();
  void end_group();
  bool bf16_allreduce() const { return bf16_allreduce_; }
  bool async_allreduce() const { return async_allreduce_; }
  float sum_loss(float value, cudaStream_t stream);
  float sum_loss_and_times(float local_loss, float local_compute_s,
                           std::vector<float> &rank_compute_s,
                           cudaStream_t stream);
  void sum_doubles(double *values, size_t count, cudaStream_t stream);
  void broadcast_u64(std::uint64_t *values, size_t count, cudaStream_t stream);
  std::uint64_t allreduce_max_u64(std::uint64_t value, cudaStream_t stream);
  void barrier(cudaStream_t stream);

private:
  ncclComm_t comm_ = nullptr;
  cudaStream_t comm_stream_ = nullptr;
  cudaEvent_t comm_done_event_ = nullptr;
  std::vector<cudaEvent_t> bucket_events_;
  bool bf16_allreduce_ = false;
  bool async_allreduce_ = false;
  rwkv_bf16_training::DeviceBuffer<float> scalar_;
  rwkv_bf16_training::DeviceBuffer<double> d64_buf_;
  rwkv_bf16_training::DeviceBuffer<std::uint64_t> u64_buf_;
  rwkv_bf16_training::DeviceBuffer<bf16> bf16_buf_;
};
// Deterministic longest-first assignment balancing tokens, chunk sweeps, and
// optional measured per-rank inverse speed factors (relative sec/unit-load).
// Every rank sees the same global batch and same inv_speeds, so assignments are
// bit-identical across ranks.
std::vector<int> assign(const std::vector<size_t> &lengths, int ranks,
                        int micro_bsz,
                        const std::vector<double> *inv_speeds = nullptr,
                        std::vector<size_t> *out_raw_loads = nullptr);
void update_speed_model(const std::vector<size_t> &raw_loads,
                        const std::vector<float> &rank_compute_s,
                        std::vector<double> &inv_speeds, bool &ready);
} // namespace rwkv_dp
