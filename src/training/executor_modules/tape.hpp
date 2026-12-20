#pragma once

#include "rwkv/bf16_training/training.hpp"
#include <array>

namespace rwkv_bf16_training::executor_detail {

// Owns the buffers behind a BlockTapeView. Both training and batch decoding
// use these allocations, but only training needs replay and gradient storage.
struct OwnedTape {
  DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka,
      w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate, x_after_att,
      ln2, ffn_hid, xr, xk, xv, att_post, ffn_mixed, nora_att_shift,
      nora_ffn_shift;
  DeviceBuffer<float> wkv_initial, owned_wkv_tape;
  std::array<DeviceBuffer<float>, rwkv_bf16_miss::TargetCount> miss_reduced;
  BlockTapeView view;
  void allocate(int time, const FrozenBlockWeights &w, bf16 *v_first,
                float *shared_tape, std::size_t shared_tape_elems,
                bool replay = true, float *shared_final = nullptr,
                int lanes = 1, std::size_t own_wkv_tape_elems = 0);
};

} // namespace rwkv_bf16_training::executor_detail
