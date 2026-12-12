#pragma once

namespace rwkv_sampling {
// Compute raw log-softmax before the next decode overwrites this row.
// Only neutral sampling is accepted by the HTTP layer.
static __global__ void score_rows_kernel(const float* logits, int* tokens, float* result,
                                        int vocab, const RowSamplingOptions* opts) {
  const int b = blockIdx.x, t = threadIdx.x;
  const int target = opts[b].score_target;
  if (target == -2) return;
  const int id = target < 0 ? tokens[b] : target;
  const int slot = opts[b].slot_index < 0 ? b : opts[b].slot_index;
  const float* row = logits + static_cast<int64_t>(slot) * vocab;
  __shared__ float buf[256];
  float m = -INFINITY;
  for (int j = t; j < vocab; j += 256) m = fmaxf(m, row[j]);
  buf[t] = m;
  __syncthreads();
  for (int k = 128; k; k >>= 1) {
    if (t < k) buf[t] = fmaxf(buf[t], buf[t+k]);
    __syncthreads();
  }
  m = buf[0];
  __syncthreads();
  float sum = 0;
  for (int j = t; j < vocab; j += 256) sum += expf(row[j] - m);
  buf[t] = sum;
  __syncthreads();
  for (int k = 128; k; k >>= 1) {
    if (t < k) buf[t] += buf[t+k];
    __syncthreads();
  }
  if (t == 0) {
    result[b] = id >= 0 && id < vocab ? (row[id] - m) - logf(buf[0]) : NAN;
    if (target >= 0) tokens[b] = id;
  }
}

cudaError_t score_rows_raw(const float* logits, int* tokens, float* result,
    int rows, int vocab, const RowSamplingOptions* opts, cudaStream_t stream) {
  score_rows_kernel<<<rows,256,0,stream>>>(logits, tokens, result, vocab, opts);
  return cudaGetLastError();
}
}  // namespace rwkv_sampling
