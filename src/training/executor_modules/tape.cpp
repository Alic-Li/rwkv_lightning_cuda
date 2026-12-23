#include "tape.hpp"
#include <string>

namespace rwkv_bf16_training::executor_detail {

namespace {

void allocate_core_activations(OwnedTape &t, int rows,
                               const FrozenBlockWeights &w,
                               const char *prefix) {
  const std::size_t row = static_cast<std::size_t>(rows) * w.channels;
  auto alloc = [row, prefix](DeviceBuffer<bf16> &buffer, const char *suffix) {
    const std::string label = std::string(prefix) + suffix;
    buffer.resize(row, label.c_str());
  };
  alloc(t.ln1, " ln1");
  alloc(t.r, " r");
  alloc(t.raw_w, " raw_w");
  alloc(t.k, " k");
  alloc(t.v_base, " v_base");
  alloc(t.v, " v");
  alloc(t.alpha, " alpha");
  alloc(t.neg_kk, " neg_kk");
  alloc(t.wkv_k, " wkv_k");
  alloc(t.kka, " kka");
  t.w1_tanh.resize(static_cast<std::size_t>(rows) * w.rank_w,
                   (std::string(prefix) + " w1 tanh").c_str());
  t.g1_sigmoid.resize(static_cast<std::size_t>(rows) * w.rank_g,
                      (std::string(prefix) + " g1 sigmoid").c_str());
  if (w.rank_v > 0)
    alloc(t.v_gate, " v gate");
  alloc(t.wkv_y, " wkv y");
  alloc(t.att_group_norm, " att group norm");
  alloc(t.att_gate, " att gate");
  alloc(t.x_after_att, " x after att");
  alloc(t.ln2, " ln2");
  t.ffn_hid.resize(static_cast<std::size_t>(rows) * w.ffn,
                   (std::string(prefix) + " ffn hid").c_str());
}

} // namespace

void OwnedTape::allocate(int time, const FrozenBlockWeights &w, bf16 *v_first,
                         float *shared_tape, std::size_t shared_tape_elems,
                         bool replay, float *shared_final, int lanes) {
  const std::size_t row = static_cast<std::size_t>(time) * w.channels;
  auto alloc = [row](DeviceBuffer<bf16> &buffer, const char *name) {
    buffer.resize(row, name);
  };
  alloc(x, "tune tape x");
  allocate_core_activations(*this, time, w, "tune tape");
  if (replay) {
    alloc(xr, "tune tape xr");
    alloc(xk, "tune tape xk");
    alloc(xv, "tune tape xv");
    alloc(att_post, "tune tape att_post");
    alloc(ffn_mixed, "tune tape ffn_mixed");
    if (shared_final) {
      wkv_initial.resize(static_cast<std::size_t>(lanes) * w.heads * 64 * 64,
                         "tune WKV replay initial");
      view.wkv_replay_initial = wkv_initial.p;
      view.wkv_replay_final = shared_final;
      nora_att_shift.resize(size_t(lanes) * w.channels,
                            "NoRA incoming attention shift");
      nora_ffn_shift.resize(size_t(lanes) * w.channels,
                            "NoRA incoming FFN shift");
      view.nora_att_shift = nora_att_shift.p;
      view.nora_ffn_shift = nora_ffn_shift.p;
    } else {
      view.wkv_replay_initial = nullptr;
      view.wkv_replay_final = nullptr;
    }
    view.wkv = {shared_tape, shared_tape_elems};
  }
  view.batch = 1;
  view.time = time;
  view.x = x.p;
  view.ln1 = ln1.p;
  view.r = r.p;
  view.raw_w = raw_w.p;
  view.k = k.p;
  view.v_base = v_base.p;
  view.v_first = v_first;
  view.v = v.p;
  view.alpha = alpha.p;
  view.neg_kk = neg_kk.p;
  view.wkv_k = wkv_k.p;
  view.kka = kka.p;
  view.w1_tanh = w1_tanh.p;
  view.g1_sigmoid = g1_sigmoid.p;
  view.v_gate = v_gate.p;
  view.wkv_y = wkv_y.p;
  view.att_group_norm = att_group_norm.p;
  view.att_gate = att_gate.p;
  view.x_after_att = x_after_att.p;
  view.ln2 = ln2.p;
  view.ffn_hid = ffn_hid.p;
  view.xr = xr.p;
  view.xk = xk.p;
  view.xv = xv.p;
  view.att_post = att_post.p;
  view.ffn_mixed = ffn_mixed.p;
  if (!replay) {
    for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i)
      if (w.miss[i].d && !w.miss[i].gradient) {
        miss_reduced[i].resize(size_t(time) * w.miss[i].rank,
                               "frozen MiSS reduced");
        view.miss_reduced[i] = miss_reduced[i].p;
      }
  }
}

void OwnedTape::allocate_selective(int total_rows, const FrozenBlockWeights &w,
                                   std::size_t own_wkv_tape_elems) {
  allocate_core_activations(*this, total_rows, w, "selective tape");
  for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i) {
    if (w.miss[i].d && w.miss[i].rank > 0) {
      miss_reduced[i].resize(static_cast<std::size_t>(total_rows) *
                                 w.miss[i].rank,
                             "selective adapter latent");
    }
  }
  if (own_wkv_tape_elems > 0) {
    owned_wkv_tape.resize(own_wkv_tape_elems, "selective WKV tape");
  }
}

BlockTapeView OwnedTape::slice_selective(
    int row_off, int rows, const FrozenBlockWeights &w, bf16 *x_ptr,
    bf16 *v_first_ptr, float *wkv_ptr, std::size_t wkv_elems,
    float *wkv_replay_init, float *wkv_replay_final, bf16 *att_shift_ptr,
    bf16 *ffn_shift_ptr) const {
  const std::size_t off_c = static_cast<std::size_t>(row_off) * w.channels;
  BlockTapeView out{};
  out.batch = 1;
  out.time = rows;
  out.x = x_ptr;
  out.ln1 = ln1.p + off_c;
  out.r = r.p + off_c;
  out.raw_w = raw_w.p + off_c;
  out.k = k.p + off_c;
  out.v_base = v_base.p + off_c;
  out.v_first = v_first_ptr;
  out.v = v.p + off_c;
  out.alpha = alpha.p + off_c;
  out.neg_kk = neg_kk.p + off_c;
  out.wkv_k = wkv_k.p + off_c;
  out.kka = kka.p + off_c;
  out.w1_tanh = w1_tanh.p + static_cast<std::size_t>(row_off) * w.rank_w;
  out.g1_sigmoid =
      g1_sigmoid.p + static_cast<std::size_t>(row_off) * w.rank_g;
  out.v_gate = v_gate.p ? (v_gate.p + off_c) : nullptr;
  out.wkv_y = wkv_y.p + off_c;
  out.att_group_norm = att_group_norm.p + off_c;
  out.att_gate = att_gate.p + off_c;
  out.x_after_att = x_after_att.p + off_c;
  out.ln2 = ln2.p + off_c;
  out.ffn_hid = ffn_hid.p + static_cast<std::size_t>(row_off) * w.ffn;
  out.wkv = {wkv_ptr, wkv_elems};
  out.wkv_replay_initial = wkv_replay_init;
  out.wkv_replay_final = wkv_replay_final;
  out.nora_att_shift = att_shift_ptr;
  out.nora_ffn_shift = ffn_shift_ptr;
  for (int i = 0; i < rwkv_bf16_miss::TargetCount; ++i) {
    out.miss_reduced[i] =
        miss_reduced[i].p
            ? (miss_reduced[i].p +
               static_cast<std::size_t>(row_off) * w.miss[i].rank)
            : nullptr;
  }
  return out;
}

} // namespace rwkv_bf16_training::executor_detail
