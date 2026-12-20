#include "tape.hpp"

namespace rwkv_bf16_training::executor_detail {

void OwnedTape::allocate(int time, const FrozenBlockWeights &w, bf16 *v_first,
                         float *shared_tape, std::size_t shared_tape_elems,
                         bool replay, float *shared_final, int lanes,
                         std::size_t own_wkv_tape_elems) {
  const std::size_t row = static_cast<std::size_t>(time) * w.channels;
  auto alloc = [row](DeviceBuffer<bf16> &buffer, const char *name) {
    buffer.resize(row, name);
  };
  alloc(x, "tune tape x");
  alloc(ln1, "tune tape ln1");
  alloc(r, "tune tape r");
  alloc(raw_w, "tune tape raw_w");
  alloc(k, "tune tape k");
  alloc(v_base, "tune tape v_base");
  alloc(v, "tune tape v");
  alloc(alpha, "tune tape alpha");
  alloc(neg_kk, "tune tape neg_kk");
  alloc(wkv_k, "tune tape wkv_k");
  alloc(kka, "tune tape kka");
  w1_tanh.resize(static_cast<std::size_t>(time) * w.rank_w,
                 "tune tape w1 tanh");
  g1_sigmoid.resize(static_cast<std::size_t>(time) * w.rank_g,
                    "tune tape g1 sigmoid");
  if (w.rank_v > 0)
    alloc(v_gate, "tune tape v gate");
  alloc(wkv_y, "tune tape wkv y");
  alloc(att_group_norm, "tune tape att group norm");
  alloc(att_gate, "tune tape att gate");
  alloc(x_after_att, "tune tape x after att");
  alloc(ln2, "tune tape ln2");
  ffn_hid.resize(static_cast<std::size_t>(time) * w.ffn, "tune tape ffn hid");
  if (replay) {
    alloc(xr, "tune tape xr");
    alloc(xk, "tune tape xk");
    alloc(xv, "tune tape xv");
    alloc(att_post, "tune tape att_post");
    alloc(ffn_mixed, "tune tape ffn_mixed");
    if (own_wkv_tape_elems > 0) {
      owned_wkv_tape.resize(own_wkv_tape_elems, "tune selective WKV tape");
      view.wkv = {owned_wkv_tape.p, owned_wkv_tape.n};
      view.wkv_replay_initial = nullptr;
      view.wkv_replay_final = nullptr;
      nora_att_shift.resize(size_t(lanes) * w.channels,
                            "NoRA incoming attention shift");
      nora_ffn_shift.resize(size_t(lanes) * w.channels,
                            "NoRA incoming FFN shift");
      view.nora_att_shift = nora_att_shift.p;
      view.nora_ffn_shift = nora_ffn_shift.p;
    } else if (shared_final) {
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
      view.wkv = {shared_tape, shared_tape_elems};
    } else {
      view.wkv_replay_initial = nullptr;
      view.wkv_replay_final = nullptr;
      view.wkv = {shared_tape, shared_tape_elems};
    }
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

} // namespace rwkv_bf16_training::executor_detail
