#pragma once

#include "rwkv/bf16_training/miss.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/runtime/rwkv_training_wkv.hpp"

namespace rwkv_bf16_training {

// Reuse the existing standard state-passing operator, without a local copy.
// All training call sites explicitly select IoType::BF16.
using rwkv7_state_tuning::IoType;
using rwkv7_state_tuning::wkv_backward_input;
using rwkv7_state_tuning::wkv_forward;
using rwkv7_state_tuning::wkv_tape_elements;
using rwkv7_state_tuning::WkvShape;
using rwkv7_state_tuning::WkvTapeView;

// Forward Y=X*W^T, frozen W=[N,K]. Computes only dX=dY*W.
void linear_orig_backward_input_bf16(cudaStream_t stream, int rows,
                                     int in_features, int out_features,
                                     const bf16 *dy,
                                     const bf16 *frozen_weight_orig, bf16 *dx);

// Forward Y=X*W, runtime frozen W=[K,N]. Computes only dX=dY*W^T.
void linear_runtime_backward_input_bf16(cudaStream_t stream, int rows,
                                        int in_features, int out_features,
                                        const bf16 *dy,
                                        const bf16 *frozen_weight_runtime,
                                        bf16 *dx);
void linear_runtime_backward_input_accumulate_bf16(
    cudaStream_t stream, int rows, int in_features, int out_features,
    const bf16 *dy, const bf16 *frozen_weight_runtime, bf16 *dx);

void layer_norm_backward_input_bf16(cudaStream_t stream, int rows, int channels,
                                    const bf16 *x, const bf16 *frozen_weight,
                                    const bf16 *dy, bf16 *dx, float eps,
                                    const bf16 *residual_grad = nullptr);
void group_norm_backward_input_bf16(cudaStream_t stream, int rows, int channels,
                                    int groups, const bf16 *x,
                                    const bf16 *frozen_weight, const bf16 *dy,
                                    bf16 *dx, float eps);

// Backward of branches of x + (prev-x)*mix. d_shift may be null. With device
// offsets[batch + 1], batch is the lane count and time the packed row count.
// When final_d_shift is provided, empty packed lanes pass final_d_shift through
// unchanged into d_shift (exact adjoint of forward's identity on empty lanes).
void time_mix_backward_input_bf16(cudaStream_t stream, int batch, int time,
                                  int channels, int branches,
                                  const bf16 *const *branch_grads,
                                  const bf16 *const *frozen_mixes, bf16 *dx,
                                  bf16 *d_shift, const int *offsets = nullptr,
                                  const std::uint8_t *doc_start = nullptr,
                                  const bf16 *final_d_shift = nullptr);

void relu_square_backward_input_bf16(cudaStream_t stream, const bf16 *x,
                                     const bf16 *dy, bf16 *dx,
                                     std::size_t elements);
void sigmoid_backward_input_bf16(cudaStream_t stream, const bf16 *sigmoid_y,
                                 const bf16 *dy, bf16 *dx,
                                 std::size_t elements);
void tanh_backward_input_bf16(cudaStream_t stream, const bf16 *tanh_y,
                              const bf16 *dy, bf16 *dx, std::size_t elements);
void add_bf16(cudaStream_t stream, const bf16 *a, const bf16 *b, bf16 *out,
              std::size_t elements);
void add_inplace_bf16(cudaStream_t stream, bf16 *destination,
                      const bf16 *source, std::size_t elements);

struct FullBlockGrads {
  float *ln1_weight = nullptr, *ln1_bias = nullptr;
  float *ln2_weight = nullptr, *ln2_bias = nullptr;
  float *mix_r = nullptr, *mix_w = nullptr, *mix_k = nullptr;
  float *mix_v = nullptr, *mix_a = nullptr, *mix_g = nullptr;
  float *receptance = nullptr, *key = nullptr, *value = nullptr, *output = nullptr;
  float *w0 = nullptr, *a0 = nullptr, *v0 = nullptr;
  float *k_k = nullptr, *k_a = nullptr, *r_k = nullptr;
  float *att_group_norm_weight = nullptr, *att_group_norm_bias = nullptr;
  float *ffn_mix = nullptr, *ffn_key = nullptr, *ffn_value = nullptr;
};

struct FullModelGrads {
  float *emb_weight = nullptr;    // [V, C] FP32
  float *ln0_weight = nullptr;    // [C] FP32
  float *ln0_bias = nullptr;      // [C] FP32
  float *ln_out_weight = nullptr; // [C] FP32
  float *ln_out_bias = nullptr;   // [C] FP32
  float *head_weight = nullptr;   // [V, C] FP32
  float l2wrap_factor = 0.0f;
};

// Non-owning views used by the state-only block executor. All matrices are in
// the same runtime layouts as rwkv7_fast_v4: the four attention projections
// and FFN key are original [N,K]; low-rank and FFN value matrices are runtime
// [K,N]. Biases are omitted because frozen affine biases do not affect dX.
struct FrozenBlockWeights {
  rwkv_bf16_miss::Block
      miss{}; // request/training-owned view, never LayerWeights
  int channels = 0;
  int heads = 0;
  int ffn = 0;
  // Paired FP32 parameter gradients in runtime [in, out] order.
  float *gate_w = nullptr, *gate_a = nullptr, *gate_g = nullptr, *gate_v = nullptr;
  // Optional full-parameter FP32 gradient destinations (null for PEFT/State).
  const FullBlockGrads *full_grad = nullptr;
  int rank_w = 0;
  int rank_a = 0;
  int rank_g = 0;
  int rank_v = 0;
  const bf16 *ln1_weight = nullptr;
  const bf16 *ln1_bias = nullptr;
  const bf16 *ln2_weight = nullptr;
  const bf16 *ln2_bias = nullptr;
  const bf16 *mix_r = nullptr;
  const bf16 *mix_w = nullptr;
  const bf16 *mix_k = nullptr;
  const bf16 *mix_v = nullptr;
  const bf16 *mix_a = nullptr;
  const bf16 *mix_g = nullptr;
  const bf16 *receptance = nullptr;
  const bf16 *key = nullptr;
  const bf16 *value = nullptr;
  const bf16 *output = nullptr;
  const bf16 *w1 = nullptr;
  const bf16 *w2 = nullptr;
  const bf16 *w0 = nullptr;
  const bf16 *a1 = nullptr;
  const bf16 *a2 = nullptr;
  const bf16 *a0 = nullptr;
  const bf16 *g1 = nullptr;
  const bf16 *g2 = nullptr;
  const bf16 *v1 = nullptr;
  const bf16 *v2 = nullptr;
  const bf16 *v0 = nullptr;
  const bf16 *k_k = nullptr;
  const bf16 *k_a = nullptr;
  const bf16 *r_k = nullptr;
  const bf16 *att_group_norm_weight = nullptr;
  const bf16 *att_group_norm_bias = nullptr;
  const bf16 *ffn_mix = nullptr;
  const bf16 *ffn_key = nullptr;
  const bf16 *ffn_value = nullptr;
};

struct FrozenModelView {
  int layers = 0;
  int channels = 0;
  int heads = 0;
  int vocab = 0;
  const std::uint16_t *cpu_emb_ln0_bf16 = nullptr;
  std::size_t cpu_emb_ln0_elements = 0;
  const bf16 *gpu_emb_weight = nullptr; // optional GPU raw [V, C] BF16
  const bf16 *gpu_ln0_weight = nullptr; // optional GPU [C] BF16
  const bf16 *gpu_ln0_bias = nullptr;   // optional GPU [C] BF16
  const bf16 *ln_out_weight = nullptr;
  const bf16 *ln_out_bias = nullptr;
  const bf16 *head_weight_orig = nullptr;
  const FullModelGrads *full_grad = nullptr;
  std::vector<FrozenBlockWeights> blocks;
};

// Activations required by one block backward. The state-tuning forward
// recorder owns these buffers; no activation is attached to inference state.
struct BlockTapeView {
  std::array<float *, rwkv_bf16_miss::TargetCount> miss_reduced{};
  bf16 *nora_att_shift = nullptr, *nora_ffn_shift = nullptr;
  bf16 *nora_input = nullptr; // executor-owned shared replay scratch
  float *nora_ds = nullptr;
  int batch = 0;
  int time = 0;
  // Packed lanes: device offsets[batch + 1]; time is then the total row count.
  const int *offsets = nullptr;
  const std::uint8_t *doc_start = nullptr;
  const float *doc_initial_state = nullptr;
  bf16 *x = nullptr;
  bf16 *ln1 = nullptr;
  bf16 *r = nullptr;
  bf16 *raw_w = nullptr;
  bf16 *k = nullptr;
  bf16 *v_base = nullptr;
  bf16 *v_first = nullptr;
  bf16 *v = nullptr;
  bf16 *alpha = nullptr;
  bf16 *neg_kk = nullptr;
  bf16 *wkv_k = nullptr;
  bf16 *kka = nullptr;
  bf16 *w1_tanh = nullptr;
  bf16 *g1_sigmoid = nullptr;
  bf16 *v_gate = nullptr;
  bf16 *wkv_y = nullptr;
  bf16 *att_group_norm = nullptr;
  bf16 *att_gate = nullptr;
  bf16 *x_after_att = nullptr;
  bf16 *ln2 = nullptr;
  bf16 *ffn_hid = nullptr;
  // Optional direct NoRA branch-input caches (populated on single shared tape).
  bf16 *xr = nullptr;
  bf16 *xk = nullptr;
  bf16 *xv = nullptr;
  bf16 *att_post = nullptr;
  bf16 *ffn_mixed = nullptr;
  const bf16 *ffn_act = nullptr; // optional cached relu_square(ffn_hid) for NoRA target 5
  WkvTapeView wkv;
  // Optional replay mode: owned initial state and shared final-state scratch.
  // wkv storage may be shared by blocks executed sequentially on one stream.
  float *wkv_replay_initial = nullptr;
  float *wkv_replay_final = nullptr;
};

inline int tape_rows(const BlockTapeView &tape) {
  return tape.offsets ? tape.time : tape.batch * tape.time;
}

std::size_t
block_forward_workspace_bf16_elements(int batch, int time,
                                      const FrozenBlockWeights &weights);

// Reuses the inference BF16 kernels and records only the values required by
// block_backward_state_only. initial/final WKV states are FP32 [B,H,K,V].
// v_first is a shared [B,T,C] buffer: layer 0 writes it, later layers read it.
// With device offsets[batch + 1], rows are packed lanes: time is the total
// row count while states and shifts keep one entry per lane.
void block_forward_state_tuning_bf16(
    cudaStream_t stream, int batch, int time, const bf16 *input,
    bf16 *attention_shift, bf16 *ffn_shift, const float *initial_state,
    float *final_state, bf16 *v_first, bf16 *output,
    const FrozenBlockWeights &frozen_weights, BlockTapeView &tape,
    bf16 *workspace, std::size_t workspace_elements, bool layer_zero,
    const int *offsets = nullptr, bool record_tape = true,
    const std::uint8_t *doc_start = nullptr);

struct BlockBackwardState {
  const float *final_state_grad = nullptr; // optional [B,H,K,V]
  float *initial_state_grad = nullptr;     // required [B,H,K,V]
  bf16 *att_shift_grad = nullptr;          // optional [B,C]
  bf16 *ffn_shift_grad = nullptr;          // optional [B,C]
  bf16 *v_first_grad = nullptr;            // in/out accumulator [B,T,C]
  const bf16 *final_att_shift_grad = nullptr;
  const bf16 *final_ffn_shift_grad = nullptr;
  float *doc_state_grad = nullptr;         // optional [B,H,K,V] doc_start accum
};

std::size_t
block_backward_workspace_bf16_elements(int batch, int time,
                                       const FrozenBlockWeights &weights);

// grad_out/grad_in are [B,T,C]. The model executor calls this from layer N to
// layer 0 and ping-pongs those two long-lived buffers. workspace is ephemeral
// per-block scratch and is reused for every layer. At layer 0 only, grad_in
// may be null to skip the embedding-side gradient. Other requested outputs,
// including att_shift_grad, are still computed.
void block_backward_state_only(cudaStream_t stream, const bf16 *grad_out,
                               bf16 *grad_in, BlockBackwardState state_grad,
                               const BlockTapeView &tape,
                               const FrozenBlockWeights &frozen_weights,
                               bf16 *workspace, std::size_t workspace_elements,
                               bool layer_zero);

// Optional per-row supervision controls for multi-mode training (mixed SFT,
// soft-damped Unlikelihood, and online byte-span Reverse-KL distillation).
// All pointer fields are optional device arrays of length `rows`.
struct CrossEntropyOptions {
  // When true, negative row_weights use target_prob-damped soft Unlikelihood
  // (loss = |w| * p_target, dL/dz = w * p_target * (p - onehot) / T) instead
  // of raw signed REINFORCE.
  bool soft_unlikelihood = false;
  // Optional device array [rows]: finite value <= 0 enables online Reverse-KL
  // for that row; NaN (or null pointer) selects standard SFT / signed-weight
  // mode for that row.
  const float *teacher_logprobs = nullptr;
  // Optional device arrays [rows]: for multi-token RKL spans (m > 1) contained
  // within the tile, span_len[row] == m and span_start[row] is the tile-local
  // first row of the span, while teacher_logprobs[row] holds the span's total
  // teacher log-probability. Single-token RKL (m <= 1) and non-RKL rows run in
  // one fused pass with zero extra overhead.
  const int *span_start = nullptr;
  const int *span_len = nullptr;
  // Symmetric clip bound for Reverse-KL advantage (nats per token, > 0).
  float rkl_clip = 2.0f;
  // Optional device scratch [rows] for multi-token RKL span student log-probs.
  // Required only when has_multi_token_rkl_spans is true.
  float *student_logprobs_scratch = nullptr;
  // Host hint: true only when at least one row in this tile has span_len > 1.
  bool has_multi_token_rkl_spans = false;
  // Optional off-policy RL / Schulman k3 KL controls (all null/0 = disabled).
  const float *behavior_logprobs = nullptr;
  const float *ref_logprobs = nullptr;
  float ppo_clip_low = 0.0f;
  float ppo_clip_high = 0.0f;
  float ppo_dual_clip = 3.0f;
  float tis_cap = 0.0f;
  float kl_beta = 0.0f;
  float kl_exp_cap = 10.0f;
  // Optional 6-float device accumulator:
  // [0]=kl_k3_sum, [1]=is_ratio_sum, [2]=is_tokens, [3]=kl_tokens,
  // [4]=clipped_tokens, [5]=tis_capped_tokens.
  float *rl_metrics_out = nullptr;
  // Optional BlinkDL L2Wrap regularization on max logit (0 = disabled).
  float l2wrap_factor = 0.0f;
};

// Cross entropy over rows. loss must point to one FP32 device scalar and is
// overwritten with the sum over kept rows of (row loss * gradient_scale /
// rows). Rows whose target equals ignore_index add no loss and get zero
// d_logits; the divisor stays rows, so callers normalising by a count of kept
// tokens across chunks/samples pass rows / kept. gradient_scale is not loss
// scaling. d_logits is BF16. Optional signed row_weights multiply CE and its
// derivative (REINFORCE); temperature applies to logits and its chain rule.
// Optional CrossEntropyOptions enables soft-damped Unlikelihood and online
// single-/multi-token byte-span Reverse-KL distillation per row.
void cross_entropy_forward_backward_bf16(
    cudaStream_t stream, int rows, int vocab, const bf16 *logits,
    const int *targets, int ignore_index, float *loss, bf16 *d_logits,
    float gradient_scale = 1.0f, const float *row_weights = nullptr,
    float temperature = 1.0f, bool accumulate_loss = false,
    const CrossEntropyOptions &options = {});

void gradient_norm_and_check_f32(cudaStream_t stream, const float *gradient,
                                 std::size_t elements, double *out_norm_sq,
                                 int *out_bad_flag);

struct GradNormSegment {
  std::uint64_t offset;
  std::uint64_t count;
  int group;
};

void gradient_norm_and_check_grouped_f32(
    cudaStream_t stream, const float *gradient,
    const GradNormSegment *segments, int num_segments,
    double *out_norm_sq_groups, int num_groups, int *out_bad_flag);

// out[row] = log softmax(logits[row] / temperature)[targets[row]] in FP32,
// reduced exactly like the CE kernel above.
void target_logprobs_bf16(cudaStream_t stream, int rows, int vocab,
                          const bf16 *logits, const int *targets, float *out,
                          float temperature = 1.0f);

// Fused GPU online-softmax inverse-CDF sampler for BF16 rollout logits.
// Reads fixed device pointers so it is 100% CUDA Graph capture-safe:
// - inv_temperature: device scalar (1.0f / temperature)
// - u01: device array [rows] of uniform draws in [0, 1)
// - out_tokens: device array [rows] of sampled token IDs
// - out_logprobs: device array [rows] of exact log-softmax(logits/T)[tok]
// - bad_flag: device scalar set to 1 if any logit is non-finite
void sample_logits_bf16(cudaStream_t stream, int rows, int vocab,
                        const bf16 *logits, const float *inv_temperature,
                        const float *u01, int *out_tokens, float *out_logprobs,
                        int *bad_flag);

void import_decode_shift(cudaStream_t stream, int layers, int channels, int stride,
                         int row, const bf16 *src, void *dst, int elapsed, int *time);
void sample_logits_f32(cudaStream_t stream, int rows, int vocab,
                       const float *logits, const float *inv_temperature,
                       const float *u01, int *tokens, float *lp, int *bad);

// Optional device destinations, each [rows, channels]. Block indices are
// zero-based. Outputs are copied before the next layer reuses the activation.
struct ForwardFeatures {
  int first_layer, second_layer;
  bf16 *first, *second, *normalized, *embedding;
};

// Short-context model forward. input is the existing emb+ln0 BF16 table
// result [B,T,C]. time_state is FP32 [L,H,K,V] and is broadcast across B.
// Without carried_states, shifts is zeroed and time_state is broadcast.
// With carried_states [L,B,H,K,V], both states and shifts are advanced in
// place. Tapes and all tape storage are caller-owned. compute_logits=false
// skips ln_out/head (boundary checkpoint sweeps and masked-only chunks).
// offsets selects the packed-lane layout described at the block forward.
const bf16 *model_forward_state_tuning_bf16(
    cudaStream_t stream, int layers, int batch, int time,
    const FrozenBlockWeights *weights, BlockTapeView *tapes, const bf16 *input,
    const float *time_state, bf16 *shifts, const bf16 *ln_out_weight,
    const bf16 *ln_out_bias, const bf16 *head_weight_orig, int vocab,
    bf16 *activation_ping, bf16 *activation_pong, float *state_batch,
    float *state_final, bf16 *block_workspace,
    std::size_t block_workspace_elements, bf16 *final_normalized, bf16 *logits,
    float *carried_states = nullptr, bool compute_logits = true,
    const int *offsets = nullptr, bool record_tape = true,
    const std::uint8_t *doc_start = nullptr,
    const ForwardFeatures *features = nullptr);

void add_last_shift_gradient(cudaStream_t stream, int batch, int time,
                             int channels, bf16 *dx, const bf16 *dshift,
                             const int *offsets = nullptr);

// Frozen output head backward: logits -> ln_out -> last block. Returns the
// same ping/pong alias contract as model_backward_state_only.
const bf16 *model_output_backward_state_only(
    cudaStream_t stream, int layers, int batch, int time,
    const FrozenBlockWeights *weights, const BlockTapeView *tapes,
    BlockBackwardState *state_gradients, const bf16 *final_block_output,
    const bf16 *ln_out_weight, const bf16 *head_weight_orig, int vocab,
    const bf16 *d_logits, bf16 *gradient_ping, bf16 *gradient_pong,
    bf16 *block_workspace, std::size_t block_workspace_elements,
    bool compute_input_gradient = true);

// Reverse-order block scheduler. gradient_ping and gradient_pong are the only
// two model-sized [B,T,C] gradient buffers. The return value aliases one of
// them and is the gradient at the embedding side. With compute_input_gradient
// false, that output is skipped and the return value is null; requested state
// and shift gradients are still computed.
const bf16 *model_backward_state_only(
    cudaStream_t stream, int layers, const FrozenBlockWeights *weights,
    const BlockTapeView *tapes, BlockBackwardState *state_gradients,
    const bf16 *output_gradient, bf16 *gradient_ping, bf16 *gradient_pong,
    bf16 *block_workspace, std::size_t block_workspace_elements,
    bool compute_input_gradient = true);

// Reduces [B,H,K,V] to the trainable [H,K,V]. Set accumulate=true when
// accumulating micro-batches.
void reduce_state_gradient_f32(cudaStream_t stream, int batch, int heads,
                               int head_size, const float *per_batch_gradient,
                               float *state_gradient, bool accumulate);

// Each contiguous 64x64 state matrix is orthogonalized independently.
struct MuonConfig {
  float learning_rate = 0.02f;
  float momentum = 0.95f;
  int ns_steps = 5;
  bool nesterov = true;
  float weight_decay = 0.0f;
  float grad_scale = 1.0f;
};

void muon_update_state_f32(cudaStream_t stream, float *time_state,
                           float *gradient, float *momentum,
                           std::size_t elements, const MuonConfig &config,
                           bool zero_gradient);

struct AdamConfig {
  float learning_rate = 1.0e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float epsilon = 1.0e-8f;
  float weight_decay = 0.0f;
  float grad_scale = 1.0f;
};

// The optimizer owns no model weights: only time_state, its gradient and the
// FP32 Adam moments are accepted.
void adam_update_state_f32(cudaStream_t stream, float *time_state,
                           float *gradient, float *moment1, float *moment2,
                           std::size_t elements, std::uint64_t step,
                           const AdamConfig &config, bool zero_gradient);

void save_state_checkpoint_pth(const std::string &path, cudaStream_t stream,
                               int layers, int heads, int head_size,
                               const float *runtime_time_state);

void save_state_checkpoint_pth_host(
    const std::string &path, int layers, int heads, int head_size,
    const std::vector<float> &runtime_time_state);

// Full-parameter BF16 training gradient kernels (FP32 accumulation).
void full_gather_emb_ln0_bf16(cudaStream_t stream, int rows, int channels,
                              int vocab, const int *tokens_dev,
                              const bf16 *emb_w, const bf16 *ln0_w,
                              const bf16 *ln0_b, bf16 *out_ln0,
                              bf16 *out_raw_opt = nullptr);

void full_emb_ln0_backward_bf16(cudaStream_t stream, int rows, int channels,
                                int vocab, const int *tokens_dev,
                                const bf16 *emb_w, const bf16 *ln0_w,
                                const bf16 *d_ln0_out, float *d_ln0_w_f32,
                                float *d_ln0_b_f32, float *d_emb_f32,
                                bf16 *scratch_raw_emb, bf16 *scratch_d_raw);

// Accumulates C_mn_f32[M, N] += A_km^T[M, K] * B_kn[K, N] in FP32.
void full_gemm_grad_w_bf16_to_f32(cudaStream_t stream, int M, int N, int K,
                                  const bf16 *A_km, const bf16 *B_kn,
                                  float *C_mn_f32);

void full_layer_norm_param_grad_bf16(cudaStream_t stream, int rows,
                                     int channels, const bf16 *x,
                                     const bf16 *dy, float *d_weight_f32,
                                     float *d_bias_f32, float eps);

void full_row_sum_bf16_to_f32(cudaStream_t stream, int rows, int channels,
                              const bf16 *src, float *dst_f32);

void full_time_mix_param_grad_bf16(cudaStream_t stream, int batch, int time,
                                   int channels, const int *offsets,
                                   const std::uint8_t *doc_start,
                                   const bf16 *x, const bf16 *shift,
                                   int branches,
                                   const bf16 *const *branch_grads,
                                   float *const *d_mix_f32);

const bf16 *full_resolve_target_input_bf16(cudaStream_t stream,
                                           const FrozenBlockWeights &w,
                                           const BlockTapeView &tape,
                                           int target);

void full_add_f32_to_bf16_and_zero(cudaStream_t stream, float *src_f32,
                                   bf16 *dst_bf16, std::size_t elements);

} // namespace rwkv_bf16_training
