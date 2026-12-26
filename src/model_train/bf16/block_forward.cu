// Copied from src/state_tuning; independent BF16 training implementation.
#include "rwkv/bf16_training/training.hpp"

#include "rwkv/bf16_training/runtime.hpp"

#include <stdexcept>

#include "rwkv/bf16_training/ops.hpp"

namespace rwkv_bf16_training {
namespace {

constexpr int kN = 64;
constexpr int kThreads = 256;
constexpr float kLnEps = 1.0e-5f;

__global__ void
vres_forward_kernel(int C, const bf16 *__restrict__ base,
                    const bf16 *__restrict__ first, const bf16 *__restrict__ v0,
                    const bf16 *__restrict__ v12, bf16 *__restrict__ gate,
                    bf16 *__restrict__ out, std::size_t elements) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements)
    return;
  const int c = static_cast<int>(i % C);
  const float x = to_float(v0[c]) + to_float(v12[i]);
  const float g = 1.0f / (1.0f + expf(-x));
  const float b = to_float(base[i]);
  gate[i] = to_bf16(x);
  out[i] = to_bf16(b + (to_float(first[i]) - b) * g);
}

__global__ void vres_forward_vec8_kernel(
    int C8, const bf16 *__restrict__ base, const bf16 *__restrict__ first,
    const bf16 *__restrict__ v0, const bf16 *__restrict__ v12,
    bf16 *__restrict__ gate, bf16 *__restrict__ out) {
  const std::size_t row = blockIdx.x;
  const std::size_t row_off = row * static_cast<std::size_t>(C8);
  const uint4 *v0_4 = reinterpret_cast<const uint4 *>(v0);
  const uint4 *b_4 = reinterpret_cast<const uint4 *>(base) + row_off;
  const uint4 *f_4 = reinterpret_cast<const uint4 *>(first) + row_off;
  const uint4 *v12_4 = reinterpret_cast<const uint4 *>(v12) + row_off;
  uint4 *g_4 = reinterpret_cast<uint4 *>(gate) + row_off;
  uint4 *o_4 = reinterpret_cast<uint4 *>(out) + row_off;
  for (int c = threadIdx.x; c < C8; c += blockDim.x) {
    const uint4 v0u = v0_4[c];
    const uint4 bu = b_4[c];
    const uint4 fu = f_4[c];
    const uint4 v12u = v12_4[c];
    const bf16 *v0p = reinterpret_cast<const bf16 *>(&v0u);
    const bf16 *bp = reinterpret_cast<const bf16 *>(&bu);
    const bf16 *fp = reinterpret_cast<const bf16 *>(&fu);
    const bf16 *v12p = reinterpret_cast<const bf16 *>(&v12u);
    uint4 gu, ou;
    bf16 *gp = reinterpret_cast<bf16 *>(&gu);
    bf16 *op = reinterpret_cast<bf16 *>(&ou);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float x = to_float(v0p[k]) + to_float(v12p[k]);
      const float g = 1.0f / (1.0f + expf(-x));
      const float b = to_float(bp[k]);
      gp[k] = to_bf16(x);
      op[k] = to_bf16(b + (to_float(fp[k]) - b) * g);
    }
    g_4[c] = gu;
    o_4[c] = ou;
  }
}

__global__ void copy_dual_vec8_kernel(const uint4 *__restrict__ src,
                                      uint4 *__restrict__ dst0,
                                      uint4 *__restrict__ dst1,
                                      std::size_t n_vec8) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec8)
    return;
  const uint4 v = src[i];
  dst0[i] = v;
  dst1[i] = v;
}

bool is_aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

struct Arena {
  bf16 *data;
  std::size_t size;
  std::size_t offset = 0;
  bf16 *take(std::size_t count) {
    if (offset + count > size) {
      throw std::invalid_argument("block forward workspace is too small");
    }
    bf16 *result = data + offset;
    offset += count;
    return result;
  }
};

int blocks(std::size_t n) {
  return static_cast<int>((n + kThreads - 1) / kThreads);
}

void copy(cudaStream_t stream, const bf16 *source, bf16 *destination,
          std::size_t n) {
  if (source == destination)
    return;
  const cudaError_t error = cudaMemcpyAsync(
      destination, source, n * sizeof(bf16), cudaMemcpyDeviceToDevice, stream);
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

void require(const void *pointer) {
  if (!pointer)
    throw std::invalid_argument("missing block forward buffer");
}

} // namespace

std::size_t block_forward_workspace_bf16_elements(int batch, int time,
                                                  const FrozenBlockWeights &w) {
  if (batch <= 0 || time <= 0 || w.channels <= 0 || w.ffn <= 0 ||
      w.channels != w.heads * kN || w.rank_w <= 0 || w.rank_a <= 0 ||
      w.rank_g <= 0 || w.rank_v < 0) {
    throw std::invalid_argument("invalid block forward dimensions");
  }
  const std::size_t rows = static_cast<std::size_t>(batch) * time;
  return rows * w.channels * 14 + rows * w.ffn +
         rows * (w.rank_w + w.rank_a + w.rank_g + w.rank_v);
}

void block_forward_state_tuning_bf16(
    cudaStream_t stream, int B, int T, const bf16 *input, bf16 *attention_shift,
    bf16 *ffn_shift, const float *initial_state, float *final_state,
    bf16 *v_first, bf16 *output, const FrozenBlockWeights &w,
    BlockTapeView &tape, bf16 *workspace, std::size_t workspace_elements,
    bool layer_zero, const int *offsets, bool record_tape,
    const std::uint8_t *doc_start) {
  // Row-wise kernels see packed lanes as one dense batch of T rows.
  const int dense = offsets ? 1 : B;
  const std::size_t required =
      block_forward_workspace_bf16_elements(dense, T, w);
  if (!input || !attention_shift || !ffn_shift || !initial_state ||
      !final_state || !v_first || (!output && !record_tape) || !workspace ||
      workspace_elements < required) {
    throw std::invalid_argument("invalid block forward arguments");
  }
  const int rows = dense * T;
  const int C = w.channels;
  const std::size_t R = static_cast<std::size_t>(rows) * C;
  const std::size_t F = static_cast<std::size_t>(rows) * w.ffn;
  tape.batch = B;
  tape.time = T;
  tape.offsets = offsets;
  tape.doc_start = doc_start;
  tape.ffn_act = nullptr;
  for (void *pointer :
       {static_cast<void *>(tape.x), static_cast<void *>(tape.ln1),
        static_cast<void *>(tape.r), static_cast<void *>(tape.raw_w),
        static_cast<void *>(tape.k), static_cast<void *>(tape.v_base),
        static_cast<void *>(tape.v), static_cast<void *>(tape.alpha),
        static_cast<void *>(tape.neg_kk), static_cast<void *>(tape.wkv_k),
        static_cast<void *>(tape.kka), static_cast<void *>(tape.w1_tanh),
        static_cast<void *>(tape.g1_sigmoid), static_cast<void *>(tape.wkv_y),
        static_cast<void *>(tape.att_group_norm),
        static_cast<void *>(tape.att_gate),
        static_cast<void *>(tape.x_after_att), static_cast<void *>(tape.ln2),
        static_cast<void *>(tape.ffn_hid)}) {
    require(pointer);
  }
  for (const void *pointer :
       {static_cast<const void *>(w.ln1_weight),
        static_cast<const void *>(w.ln1_bias),
        static_cast<const void *>(w.ln2_weight),
        static_cast<const void *>(w.ln2_bias),
        static_cast<const void *>(w.mix_r),
        static_cast<const void *>(w.mix_w),
        static_cast<const void *>(w.mix_k),
        static_cast<const void *>(w.mix_v),
        static_cast<const void *>(w.mix_a),
        static_cast<const void *>(w.mix_g),
        static_cast<const void *>(w.receptance),
        static_cast<const void *>(w.key),
        static_cast<const void *>(w.value),
        static_cast<const void *>(w.output),
        static_cast<const void *>(w.w0),
        static_cast<const void *>(w.w1),
        static_cast<const void *>(w.w2),
        static_cast<const void *>(w.a0),
        static_cast<const void *>(w.a1),
        static_cast<const void *>(w.a2),
        static_cast<const void *>(w.g1),
        static_cast<const void *>(w.g2),
        static_cast<const void *>(w.k_k),
        static_cast<const void *>(w.k_a),
        static_cast<const void *>(w.r_k),
        static_cast<const void *>(w.att_group_norm_weight),
        static_cast<const void *>(w.att_group_norm_bias),
        static_cast<const void *>(w.ffn_mix),
        static_cast<const void *>(w.ffn_key),
        static_cast<const void *>(w.ffn_value)}) {
    require(pointer);
  }
  if (!layer_zero) {
    require(w.v0);
    require(w.v1);
    require(w.v2);
    require(tape.v_gate);
  }

  Arena arena{workspace, workspace_elements};
  bf16 *xr = (record_tape && tape.xr) ? tape.xr : arena.take(R);
  bf16 *xw = arena.take(R);
  bf16 *xk = (record_tape && tape.xk) ? tape.xk : arena.take(R);
  bf16 *xv = (record_tape && tape.xv) ? tape.xv : arena.take(R);
  bf16 *xa = arena.take(R);
  bf16 *xg = arena.take(R);
  bf16 *w1 = arena.take(static_cast<std::size_t>(rows) * w.rank_w);
  bf16 *a1 = arena.take(static_cast<std::size_t>(rows) * w.rank_a);
  bf16 *g1 = arena.take(static_cast<std::size_t>(rows) * w.rank_g);
  bf16 *w12 = arena.take(R);
  bf16 *a12 = arena.take(R);
  bf16 *v12 = arena.take(R);
  bf16 *attention_post =
      (record_tape && tape.att_post) ? tape.att_post : arena.take(R);
  bf16 *attention_out = arena.take(R);
  bf16 *ffn_mixed =
      (record_tape && tape.ffn_mixed) ? tape.ffn_mixed : arena.take(R);
  bf16 *ffn_act = arena.take(F);
  bf16 *ffn_out = output ? arena.take(R) : nullptr;

  if (record_tape) {
    if (tape.nora_att_shift)
      copy(stream, attention_shift, tape.nora_att_shift, size_t(B) * C);
    if (tape.nora_ffn_shift)
      copy(stream, ffn_shift, tape.nora_ffn_shift, size_t(B) * C);
    if (input != tape.x)
      copy(stream, input, tape.x, R);
  }
  rwkv7_v3a_layer_norm_bf16_launch(stream, rows, C, input, w.ln1_weight,
                                   w.ln1_bias, tape.ln1, kLnEps);
  rwkv7_tmix_mix6_launch(stream, B, T, C, tape.ln1, attention_shift, w.mix_r,
                         w.mix_w, w.mix_k, w.mix_v, w.mix_a, w.mix_g, xr, xw,
                         xk, xv, xa, xg, offsets, doc_start);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, xr, w.receptance,
                                    tape.r);
  rwkv_bf16_miss::forward(stream, rows, w.miss[0], xr, tape.r,
                          record_tape ? tape.miss_reduced[0] : nullptr);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, xk, w.key, tape.k);
  rwkv_bf16_miss::forward(stream, rows, w.miss[1], xk, tape.k,
                          record_tape ? tape.miss_reduced[1] : nullptr);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, xv, w.value,
                                    tape.v_base);
  rwkv_bf16_miss::forward(stream, rows, w.miss[2], xv, tape.v_base,
                          record_tape ? tape.miss_reduced[2] : nullptr);

  rwkv7_v3a_linear_bf16_launch(stream, rows, C, w.rank_w, xw, w.w1, w1);
  rwkv7_act_tanh_launch(stream, w1, tape.w1_tanh,
                        static_cast<long long>(rows) * w.rank_w);
  rwkv7_v3a_linear_bf16_launch(stream, rows, w.rank_w, C, tape.w1_tanh, w.w2,
                               w12);
  rwkv7_add_vec_launch(stream, C, w12, w.w0, tape.raw_w, R);

  rwkv7_v3a_linear_bf16_launch(stream, rows, C, w.rank_a, xa, w.a1, a1);
  rwkv7_v3a_linear_bf16_launch(stream, rows, w.rank_a, C, a1, w.a2, a12);

  rwkv7_v3a_linear_bf16_launch(stream, rows, C, w.rank_g, xg, w.g1, g1);
  rwkv7_act_sigmoid_launch(stream, g1, tape.g1_sigmoid,
                           static_cast<long long>(rows) * w.rank_g);
  rwkv7_v3a_linear_bf16_launch(stream, rows, w.rank_g, C, tape.g1_sigmoid, w.g2,
                               tape.att_gate);

  if (layer_zero) {
    if ((R & 7u) == 0u && v_first != tape.v_base && tape.v != tape.v_base &&
        v_first != tape.v && is_aligned16(tape.v_base) &&
        is_aligned16(v_first) && is_aligned16(tape.v)) {
      const std::size_t n8 = R >> 3;
      copy_dual_vec8_kernel<<<blocks(n8), kThreads, 0, stream>>>(
          reinterpret_cast<const uint4 *>(tape.v_base),
          reinterpret_cast<uint4 *>(v_first), reinterpret_cast<uint4 *>(tape.v),
          n8);
    } else {
      copy(stream, tape.v_base, v_first, R);
      copy(stream, tape.v_base, tape.v, R);
    }
  } else {
    bf16 *v1 = arena.take(static_cast<std::size_t>(rows) * w.rank_v);
    rwkv7_v3a_linear_bf16_launch(stream, rows, C, w.rank_v, xv, w.v1, v1);
    rwkv7_v3a_linear_bf16_launch(stream, rows, w.rank_v, C, v1, w.v2, v12);
    if ((C & 7) == 0 && is_aligned16(tape.v_base) && is_aligned16(v_first) &&
        is_aligned16(w.v0) && is_aligned16(v12) && is_aligned16(tape.v_gate) &&
        is_aligned16(tape.v)) {
      vres_forward_vec8_kernel<<<rows, kThreads, 0, stream>>>(
          C >> 3, tape.v_base, v_first, w.v0, v12, tape.v_gate, tape.v);
    } else {
      vres_forward_kernel<<<blocks(R), kThreads, 0, stream>>>(
          C, tape.v_base, v_first, w.v0, v12, tape.v_gate, tape.v, R);
    }
  }
  tape.v_first = v_first;

  rwkv7_tmix_kk_a_gate_launch(stream, dense, T, C, w.heads, tape.k, w.k_k, w.a0,
                              a12, w.k_a, tape.wkv_k, tape.neg_kk, tape.kka,
                              record_tape ? tape.alpha : nullptr);
  if (record_tape && tape.wkv_replay_initial) {
    if (!tape.wkv_replay_final)
      throw std::invalid_argument("missing WKV replay final-state scratch");
    const auto error = cudaMemcpyAsync(tape.wkv_replay_initial, initial_state,
                                       static_cast<std::size_t>(B) * w.heads *
                                           kN * kN * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream);
    if (error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(error));
  }
  wkv_forward(
      stream, IoType::BF16,
      {B, T, w.heads, kN, offsets, doc_start, tape.doc_initial_state},
      initial_state, tape.r, tape.raw_w, tape.wkv_k, tape.v, tape.neg_kk,
      tape.kka, tape.wkv_y, final_state,
      (!record_tape || tape.wkv_replay_initial) ? WkvTapeView{} : tape.wkv);

  rwkv7_tmix_lnx_rkvres_xg_launch(
      stream, dense, T, C, w.heads, tape.wkv_y, tape.r, tape.wkv_k, tape.v, w.r_k,
      w.att_group_norm_weight, w.att_group_norm_bias, tape.att_gate,
      attention_post, record_tape ? tape.att_group_norm : nullptr);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, C, attention_post,
                                    w.output, attention_out);
  rwkv_bf16_miss::forward(stream, rows, w.miss[3], attention_post,
                          attention_out,
                          record_tape ? tape.miss_reduced[3] : nullptr);
  bf16 *sum_after_att = record_tape ? tape.x_after_att : output;
  rwkv7_add_layer_norm_bf16_launch(stream, rows, C, input, attention_out,
                                   sum_after_att, w.ln2_weight, w.ln2_bias,
                                   tape.ln2, kLnEps);
  rwkv7_cmix_mix_launch(stream, B, T, C, tape.ln2, ffn_shift, w.ffn_mix,
                        ffn_mixed, offsets, doc_start);
  rwkv7_v3a_linear_bf16_orig_launch(stream, rows, C, w.ffn, ffn_mixed,
                                    w.ffn_key, tape.ffn_hid);
  rwkv_bf16_miss::forward(stream, rows, w.miss[4], ffn_mixed, tape.ffn_hid,
                          record_tape ? tape.miss_reduced[4] : nullptr);
  if (record_tape) {
    if (output) {
      rwkv7_relu_square_launch(stream, tape.ffn_hid, ffn_act, F);
      rwkv7_v3a_linear_bf16_launch(stream, rows, w.ffn, C, ffn_act, w.ffn_value,
                                   ffn_out);
      rwkv_bf16_miss::forward(stream, rows, w.miss[5], ffn_act, ffn_out,
                              tape.miss_reduced[5]);
      rwkv7_v3a_add_bf16_launch(stream, tape.x_after_att, ffn_out, output, R);
    } else if ((w.miss[5].gradient || w.miss[5].gradient_a) &&
               tape.miss_reduced[5]) {
      bf16 *act_dst =
          (tape.nora_input && w.miss[5].a && w.miss[5].gradient_a)
              ? tape.nora_input
              : ffn_act;
      rwkv7_relu_square_launch(stream, tape.ffn_hid, act_dst, F);
      rwkv_bf16_miss::forward(stream, rows, w.miss[5], act_dst, nullptr,
                              tape.miss_reduced[5]);
      if (act_dst == tape.nora_input)
        tape.ffn_act = act_dst;
    }
  } else {
    const int sparse_max = rl_cmix_sparse_max_rows();
    const bool use_sparse_ffn =
        !consistent_forward_enabled() && !offsets && T == 1 && sparse_max > 0 &&
        rows <= sparse_max && (C % 4 == 0);
    if (use_sparse_ffn) {
      // xr..xg at workspace[0..6*R) are dead here; reuse the leading R floats
      // (2*R bf16s) as an FP32 accumulator for zero-precision-loss sparse SpMV.
      float *fp32_scratch = reinterpret_cast<float *>(workspace);
      rwkv7_cmix_sparse_down_relu_bf16_launch(
          stream, rows, C, w.ffn, tape.ffn_hid, w.ffn_value, ffn_out,
          fp32_scratch);
      if (w.miss[5].d) {
        rwkv7_relu_square_launch(stream, tape.ffn_hid, ffn_act, F);
        rwkv_bf16_miss::forward(stream, rows, w.miss[5], ffn_act, ffn_out,
                                nullptr);
      }
    } else {
      rwkv7_relu_square_launch(stream, tape.ffn_hid, ffn_act, F);
      rwkv7_v3a_linear_bf16_launch(stream, rows, w.ffn, C, ffn_act, w.ffn_value,
                                   ffn_out);
      rwkv_bf16_miss::forward(stream, rows, w.miss[5], ffn_act, ffn_out,
                              nullptr);
    }
    rwkv7_v3a_add_bf16_launch(stream, sum_after_att, ffn_out, output, R);
  }
}

} // namespace rwkv_bf16_training
