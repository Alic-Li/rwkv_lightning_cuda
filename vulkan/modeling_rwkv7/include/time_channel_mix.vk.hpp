#pragma once

#include <cstddef>
#include <cstdint>

#include "rwkv/vulkan/runtime_compat.hpp"

void rwkv7_tmix_mix6_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, half* shift_state,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g, bool update_state = true);

void rwkv7_tmix_kk_a_gate_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    const half* k, const half* k_k, const half* a0,
    const half* a12, const half* k_a,
    half* new_k, half* neg_kk, half* kka);

void rwkv7_tmix_lnx_rkvres_xg_launch(
    cudaStream_t stream, int B, int T, int C, int H,
    const half* x, const half* r, const half* k, const half* v,
    const half* r_k, const half* weight, const half* bias,
    const half* g, half* out);

void rwkv7_tmix_vres_gate_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* v, const half* v_first, const half* v0,
    const half* v12, half* out);

void rwkv7_cmix_mix_launch(
    cudaStream_t stream, int B, int T, int C,
    const half* x, half* shift_state, const half* x_k, half* out, bool update_state = true);

void rwkv7_tmix_mix6_indexed_launch(
    cudaStream_t stream, int B, int C,
    const half* x, half* shift_state, const std::int32_t* slot_indices,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g);

void rwkv7_tmix_mix6_varlen_launch(
    cudaStream_t stream, int total_tokens, int num_seqs, int C,
    const half* x, half* shift_state,
    const std::int32_t* token_prev_slot, const std::int32_t* seq_last_tok, const std::int32_t* seq_slots,
    const half* x_r, const half* x_w, const half* x_k,
    const half* x_v, const half* x_a, const half* x_g,
    half* out_r, half* out_w, half* out_k,
    half* out_v, half* out_a, half* out_g);

void rwkv7_cmix_mix_varlen_launch(
    cudaStream_t stream, int total_tokens, int num_seqs, int C,
    const half* x, half* shift_state,
    const std::int32_t* token_prev_slot, const std::int32_t* seq_last_tok, const std::int32_t* seq_slots,
    const half* x_k, half* out);
