#include <algorithm>
#include <cctype>
#include <cmath>
#include <cuda.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "rwkv7_fast_v4_kernels.cuh"
#include "utils/sampling.h"

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template<class T> struct Buffer {
  T* p; std::size_t size;
  explicit Buffer(std::size_t n): size(n) { check(cudaMalloc(&p, n * sizeof(T))); }
  explicit Buffer(const std::vector<T>& v): Buffer(v.size()) { set(v); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void set(const std::vector<T>& v) {
    require(v.size() == size, "buffer size");
    check(cudaMemcpy(p, v.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> v(size);
    check(cudaMemcpy(v.data(), p, size * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};
std::vector<half> pattern(std::size_t n, float scale = 0.02f) {
  std::vector<half> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = __float2half((int((i * 17 + i / 13) % 23) - 11) * scale);
  return v;
}
void near(const std::vector<half>& a, const std::vector<half>& b, float tol, const char* msg) {
  require(a.size() == b.size(), msg);
  for (std::size_t i = 0; i < a.size(); ++i)
    require(std::fabs(__half2float(a[i]) - __half2float(b[i])) <= tol, msg);
}
void sampling() {
  constexpr int B = 3, T = 5, V = 4100;
  std::vector<float> logits(B*T*V, -100.0f);
  for (int b = 0; b < B; ++b) logits[(b*T+T-1)*V+V-1-b] = 100.0f;
  Buffer<float> x(logits), probs(B*V);
  Buffer<rwkv_sampling::TokenHistory> penalties(std::vector<rwkv_sampling::TokenHistory>(B*V));
  Buffer<int> out(B);
  Buffer<unsigned char> rng(rwkv_sampling::rand_state_bytes(B));
  check(rwkv_sampling::setup_rand_raw(rng.p, 991, B, nullptr));
  for (int mode = 0; mode < 3; ++mode) {
    if (mode == 0)
      check(rwkv_sampling::batch_sampling_repetition_temperature_topk_topp_raw(
          x.p, penalties.p, out.p, rng.p, probs.p, B,T,V, 1,1,1, 0.8, 1,1, nullptr));
    else
      check(rwkv_sampling::batch_sampling_temperature_topk_topp_raw(
          x.p, out.p, rng.p, probs.p, B,T,V, mode == 1 ? 0.8 : 1, mode == 1 ? 1 : V,1, nullptr));
    const auto values = out.get();
    for (int b = 0; b < B; ++b) require(values[b] == V-1-b, "sampling last time step / scratch stride");
  }
}
void wkv(int B, int T) {
  constexpr int H = 2, C = H*64;
  const auto input = pattern(std::size_t(B)*T*C);
  std::vector<half> neg_input(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) neg_input[i] = __float2half(-__half2float(input[i]));
  const auto initial = pattern(std::size_t(B)*H*64*64, 0.001f);
  Buffer<half> x(input), neg_x(neg_input), state(initial), reference_state(initial), y(input.size()), reference_y(input.size());
  Buffer<half> value(pattern(input.size(), 0.035f));
  Buffer<int> elapsed(std::vector<int>(B, 0));
  rwkv7_wkv_fp16_seq_launch(nullptr,B,T,C,H,state.p,x.p,x.p,x.p,value.p,neg_x.p,x.p,y.p,elapsed.p);
  // Independent sequence/decode launches must give the same recurrence.
  for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) {
    elapsed.set(std::vector<int>(B, t));
    const auto offset = (std::size_t(b)*T+t)*C;
    rwkv7_wkv_fp16_one_launch(nullptr,1,C,H,reference_state.p+std::size_t(b)*H*64*64,
        x.p+offset,x.p+offset,x.p+offset,value.p+offset,neg_x.p+offset,x.p+offset,reference_y.p+offset,elapsed.p);
  }
  near(y.get(), reference_y.get(), 0.002f, "FP16 WKV sequence/decode");
  near(state.get(), reference_state.get(), 0.002f, "FP16 WKV state");
  std::vector<float> initial32(initial.size());
  for (std::size_t i=0; i<initial.size(); ++i) initial32[i]=__half2float(initial[i]);
  Buffer<float> state32(initial32), ref32(initial32);
  rwkv7_wkv_fp32io16_launch(nullptr,B,T,C,H,1,ref32.p,x.p,x.p,x.p,value.p,neg_x.p,x.p,reference_y.p);
  const auto ref_out = reference_y.get();
  const auto ref_state = ref32.get();
  for (int mode : {0,2,3,4,5,6,7,8,9}) {
    state32.set(initial32);
    rwkv7_wkv_fp32io16_launch(nullptr,B,T,C,H,mode,state32.p,x.p,x.p,x.p,value.p,neg_x.p,x.p,y.p);
    near(y.get(), ref_out, 0.001f, "FP32 WKV modes");
    const auto got=state32.get();
    for (std::size_t i=0;i<got.size();++i) require(std::fabs(got[i]-ref_state[i])<1e-5f,"FP32 WKV state");
  }
}
void wkv_albatross_large_fp16() {
  // Default FP16 WKV must keep Albatross dithered recurrence (chunk_dplr is opt-in).
  require(!rwkv7_wkv_fp16_uses_chunk_dplr(1, 64, 64), "chunk_dplr must default off");
  require(!rwkv7_wkv_fp16_uses_chunk_dplr(4, 128, 64), "chunk_dplr must default off for batch prefill");

  // Exercise Albatross faster3a_2607 kv_warp_pair (T>1, B*H=1280), kv_warp_pair (T=1, B*H=16000),
  // and kv_vector (T=1, B*H=20480, including negative inactive slot_indices) against exact B=1 one_w0.
  {
    constexpr int B = 20, T = 4, H = 64, C = H * 64;
    const auto input = pattern(std::size_t(B) * T * C);
    const auto value = pattern(std::size_t(B) * T * C, 0.035f);
    const auto w0 = pattern(C, 0.05f);
    const auto initial = pattern(std::size_t(B) * H * 64 * 64, 0.001f);
    std::vector<int> el(B);
    for (int b = 0; b < B; ++b) el[b] = b * 7 + 3;
    Buffer<half> x(input), v(value), bw0(w0), state(initial), y(input.size());
    Buffer<int> elapsed(el);
    rwkv7_wkv_fp16_seq_w0_launch(nullptr, B, T, C, H, state.p, x.p, x.p, bw0.p, x.p, v.p, x.p, x.p, y.p, elapsed.p);
    const auto got_y = y.get();
    const auto got_s = state.get();

    // Spot-check batch rows 0, 7, 19 against sequential B=1 T=1 recurrence.
    for (int b : {0, 7, 19}) {
      const std::size_t s_off = std::size_t(b) * H * 64 * 64;
      std::vector<half> ref_s_init(initial.begin() + s_off, initial.begin() + s_off + H * 64 * 64);
      Buffer<half> ref_s(ref_s_init), ref_y(std::size_t(T) * C);
      Buffer<int> ref_el(std::vector<int>{0});
      for (int t = 0; t < T; ++t) {
        ref_el.set({el[b] + t});
        const std::size_t off = (std::size_t(b) * T + t) * C;
        rwkv7_wkv_fp16_seq_w0_launch(nullptr, 1, 1, C, H, ref_s.p, x.p + off, x.p + off, bw0.p,
            x.p + off, v.p + off, x.p + off, x.p + off, ref_y.p + std::size_t(t) * C, ref_el.p);
      }
      const auto ry = ref_y.get();
      const auto rs = ref_s.get();
      std::vector<half> gy(got_y.begin() + std::size_t(b) * T * C,
                           got_y.begin() + std::size_t(b + 1) * T * C);
      std::vector<half> gs(got_s.begin() + s_off, got_s.begin() + s_off + H * 64 * 64);
      near(gy, ry, 0.002f, "FP16 kv_warp_pair T>1 output");
      near(gs, rs, 0.002f, "FP16 kv_warp_pair T>1 state");
    }
  }

  for (int B : {250, 320}) {
    constexpr int H = 64, C = H * 64;
    const auto input = pattern(std::size_t(B) * C);
    const auto value = pattern(std::size_t(B) * C, 0.035f);
    const auto w0 = pattern(C, 0.05f);
    // Use compact physical slot pool of 4 slots mapped via slot_indices, plus -1 inactive rows.
    constexpr int S = 4;
    const auto initial = pattern(std::size_t(S) * H * 64 * 64, 0.001f);
    std::vector<int32_t> slots(B, -1);
    slots[0] = 2;
    slots[B / 2] = 0;
    slots[B - 1] = 3;
    std::vector<int> el{11, 22, 33, 44};
    Buffer<half> x(input), v(value), bw0(w0), state(initial), y(input.size());
    Buffer<int32_t> d_slots(slots);
    Buffer<int> elapsed(el);
    rwkv7_wkv_fp16_one_w0_indexed_launch(
        nullptr, B, C, H, state.p, d_slots.p, x.p, x.p, bw0.p, x.p, v.p, x.p, x.p, y.p, elapsed.p);
    const auto got_y = y.get();
    const auto got_s = state.get();
    // Inactive row must be zeroed.
    for (int c = 0; c < C; ++c) {
      require(__half2float(got_y[std::size_t(1) * C + c]) == 0.0f, "large FP16 inactive slot zero");
    }
    // Active rows must match B=1 exact one_w0.
    for (int b : {0, B / 2, B - 1}) {
      const int sl = slots[b];
      const std::size_t s_off = std::size_t(sl) * H * 64 * 64;
      std::vector<half> ref_s_init(initial.begin() + s_off, initial.begin() + s_off + H * 64 * 64);
      Buffer<half> ref_s(ref_s_init), ref_y(C);
      Buffer<int> ref_el(std::vector<int>{el[sl]});
      const std::size_t off = std::size_t(b) * C;
      rwkv7_wkv_fp16_seq_w0_launch(nullptr, 1, 1, C, H, ref_s.p, x.p + off, x.p + off, bw0.p,
          x.p + off, v.p + off, x.p + off, x.p + off, ref_y.p, ref_el.p);
      std::vector<half> gy(got_y.begin() + off, got_y.begin() + off + C);
      std::vector<half> gs(got_s.begin() + s_off, got_s.begin() + s_off + H * 64 * 64);
      near(gy, ref_y.get(), 0.002f, "large FP16 T=1 indexed output");
      near(gs, ref_s.get(), 0.002f, "large FP16 T=1 indexed state");
    }
  }
}
void sparse(int C, int F, int rows) {
  auto input=pattern(std::size_t(rows)*F);
  auto weight=pattern(std::size_t(F)*C);
  Buffer<half> x(input), w(weight), y(std::size_t(rows)*C), ref(std::size_t(rows)*C);
  rwkv7_cmix_sparse_down_relu_rows_launch(nullptr,rows,1,C,F,x.p,w.p,ref.p);
  rwkv7_cmix_sparse_down_relu_rows_t512_launch(nullptr,rows,1,C,F,x.p,w.p,y.p);
  near(y.get(),ref.get(),0.004f,"sparse FP16 tile fallback");
  std::vector<std::int8_t> q(weight.size());
  for (std::size_t i=0;i<q.size();++i) q[i]=int(i%11)-5;
  Buffer<std::int8_t> qw(q);
  Buffer<half> scale(std::vector<half>(C,__float2half(0.01f)));
  rwkv7_cmix_sparse_down_relu_rows_i8_launch(nullptr,rows,1,C,F,x.p,qw.p,scale.p,ref.p);
  rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(nullptr,rows,1,C,F,x.p,qw.p,scale.p,y.p);
  near(y.get(),ref.get(),0.004f,"sparse INT8 tile fallback");
}
void odd_linear() {
  constexpr int M=3,K=65,N=7;
  const auto input=pattern(M*K), weights=pattern(N*K);
  Buffer<half> x(input),w(weights),y(M*N),ref(M*N);
  rwkv7_v3a_linear_f16_orig_launch(nullptr,M,K,N,x.p,w.p,ref.p);
  rwkv7_v3a_linear_t_f16_launch(nullptr,M,K,N,x.p,w.p,y.p);
  near(y.get(),ref.get(),0.002f,"odd K transposed linear");
  rwkv7_v3a_linear_orig_rows_cfg_f16_launch(nullptr,M,K,N,x.p,w.p,64,3,4,y.p);
  near(y.get(),ref.get(),0.002f,"odd K tiled projection");
  Buffer<half> y1(M*N),y2(M*N),y3(M*N);
  rwkv7_v3a_linear_wagv_rank_in_f16_launch(nullptr,M,K,N,N,N,N,x.p,x.p,x.p,x.p,w.p,w.p,w.p,w.p,
      y.p,y1.p,y2.p,y3.p);
  for (auto output : {&y,&y1,&y2,&y3}) near(output->get(),ref.get(),0.002f,"odd K rank projection");
}
void sliced_exact_output() {
  constexpr int M=2,K=128,N=8;
  Buffer<half> x(pattern(M*K)), w(pattern(N*K)), out(std::vector<half>(M*N+1, __float2half(0.0f))), ref(M*N);
  rwkv7_v3a_linear_f16_orig_launch(nullptr,M,K,N,x.p,w.p,ref.p);
  rwkv7_v3a_linear_orig_rows_exact_f16_launch(nullptr,M,K,N,x.p,w.p,64,2,true,out.p+1);
  auto actual=out.get();
  actual.erase(actual.begin());
  near(actual,ref.get(),0.002f,"unaligned exact GEMV output");
}
template<class T> void state_slices() {
  // Check every destination element, including untouched rows and spare slots.
  // Odd widths exercise the scalar fallback; aligned widths use vector loads.
  for (auto shape : {std::pair<int,int>{64,4096},{63,4095}}) {
    for (bool same_buffer : {false,true}) {
      constexpr int layers=3, source_capacity=7;
      const int destination_capacity=same_buffer ? 7 : 5;
      const int from=same_buffer ? 0 : 2, to=same_buffer ? 5 : 1;
      const int count=same_buffer ? 2 : 3;
      const int C=shape.first, W=shape.second;
      auto values=[](auto type, std::size_t n, int salt) {
        std::vector<decltype(type)> v(n);
        for (std::size_t i=0;i<n;++i) v[i]=static_cast<decltype(type)>((i*17+salt)%30001);
        return v;
      };
      auto ss=values(std::uint16_t{},layers*2*source_capacity*C,11);
      auto sw=values(T{},layers*source_capacity*W,23);
      auto se=values(int{},source_capacity,37);
      auto ds=same_buffer ? ss : values(std::uint16_t{},layers*2*destination_capacity*C,47);
      auto dw=same_buffer ? sw : values(T{},layers*destination_capacity*W,59);
      auto de=same_buffer ? se : values(int{},destination_capacity,71);
      Buffer<std::uint16_t> source_shift(ss), destination_shift(ds);
      Buffer<T> source_wkv(sw), destination_wkv(dw);
      Buffer<int> source_elapsed(se), destination_elapsed(de);
      auto* shift=same_buffer ? source_shift.p : destination_shift.p;
      auto* wkv=same_buffer ? source_wkv.p : destination_wkv.p;
      auto* elapsed=same_buffer ? source_elapsed.p : destination_elapsed.p;
      auto copy_rows=[&](const auto& src, auto& dst, int blocks, int width) {
        for (int block=0;block<blocks;++block)
          std::copy_n(src.begin()+(std::size_t(block)*source_capacity+from)*width,
                      count*width,
                      dst.begin()+(std::size_t(block)*destination_capacity+to)*width);
      };
      copy_rows(ss,ds,layers*2,C);
      copy_rows(sw,dw,layers,W);
      copy_rows(se,de,1,1);
      cudaStream_t stream;
      check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
      rwkv7_v4_copy_state_slice_launch(
          stream,layers,source_capacity,from,destination_capacity,to,count,C,W,
          reinterpret_cast<const half*>(source_shift.p),reinterpret_cast<half*>(shift),
          sizeof(T)==2 ? reinterpret_cast<const half*>(source_wkv.p) : nullptr,
          sizeof(T)==2 ? reinterpret_cast<half*>(wkv) : nullptr,
          sizeof(T)==4 ? reinterpret_cast<const float*>(source_wkv.p) : nullptr,
          sizeof(T)==4 ? reinterpret_cast<float*>(wkv) : nullptr,
          source_elapsed.p,elapsed);
      check(cudaStreamSynchronize(stream));
      check(cudaStreamDestroy(stream));
      require((same_buffer ? source_shift.get() : destination_shift.get())==ds,"state slice shifts");
      require((same_buffer ? source_wkv.get() : destination_wkv.get())==dw,"state slice WKV");
      require((same_buffer ? source_elapsed.get() : destination_elapsed.get())==de,"state slice elapsed");
    }
  }
}
void odd_elementwise() {
  const auto input=pattern(65);
  Buffer<half> x(input), y(65), v(std::vector<half>(5,__float2half(1.0f)));
  for (int op=0;op<4;++op) {
    if (op==0) rwkv7_relu_square_launch(nullptr,x.p,y.p,65);
    if (op==1) rwkv7_act_tanh_launch(nullptr,x.p,y.p,65);
    if (op==2) rwkv7_act_sigmoid_launch(nullptr,x.p,y.p,65);
    if (op==3) rwkv7_add_vec_launch(nullptr,5,x.p,v.p,y.p,65);
    const auto got=y.get();
    for (int i=0;i<65;++i) {
      const float f=__half2float(input[i]);
      const float expected=op==0 ? std::max(f,0.0f)*std::max(f,0.0f) :
          op==1 ? std::tanh(f) : op==2 ? 1.0f/(1.0f+std::exp(-f)) : f+1;
      require(std::fabs(__half2float(got[i])-expected)<0.001f,"odd elementwise tail");
    }
  }
}
void normalization_tiles() {
  constexpr int C=4096;
  const auto row=pattern(C);
  const auto weight=pattern(C,0.03f),bias=pattern(C,0.01f);
  double mean=0,variance=0;
  for (half v:row) mean+=__half2float(v);
  mean/=C;
  for (half v:row) { const double d=__half2float(v)-mean; variance+=d*d; }
  variance/=C;
  std::vector<half> expected(C);
  for (int c=0;c<C;++c) expected[c]=__float2half(
      (__half2float(row[c])-mean)/std::sqrt(variance+1e-5)*__half2float(weight[c])+__half2float(bias[c]));
  Buffer<half> w(weight),b(bias);
  for (int rows : {1,512,1024}) {
    std::vector<half> input(std::size_t(rows)*C);
    for (int r=0;r<rows;++r) std::copy(row.begin(),row.end(),input.begin()+std::size_t(r)*C);
    Buffer<half> x(input),residual(std::vector<half>(input.size(),__float2half(0))),y(input.size());
    for (int fused=0;fused<2;++fused) {
      if (fused) rwkv7_v3a_add_layer_norm_f16_launch(nullptr,rows,C,x.p,residual.p,w.p,b.p,x.p,y.p,1e-5f);
      else rwkv7_v3a_layer_norm_f16_launch(nullptr,rows,C,x.p,w.p,b.p,y.p,1e-5f);
      const auto got=y.get();
      for (std::size_t i=0;i<got.size();++i)
        require(std::fabs(__half2float(got[i])-__half2float(expected[i%C]))<0.002f,"4096-channel norm tile");
    }
  }
}
void quantized_batch() {
  constexpr int K=320;
  const bool supports_packed = rwkv7_w8a16_device_info().compute_major >= 8;
  for (int N : {128,192}) for (int M : {1,3,8,24,32,33,64,65,129,257,1024}) {
    Buffer<half> x(std::vector<half>(M*K,__float2half(0.125f))), y(M*N),
        scales(std::vector<half>(N,__float2half(0.125f)));
    Buffer<std::int8_t> q(std::vector<std::int8_t>(N*K,1)), packed(N*K);
    Buffer<float> workspace(M*N);
    rwkv7_v4_i8_pack_launch(nullptr,q.p,packed.p,N,K);
    for (auto layout : {W8BLayout::NK,W8BLayout::KN,W8BLayout::PackedNK}) {
      if (layout == W8BLayout::PackedNK && !supports_packed) continue;
      for (int split : {0,1,3,5}) {
        rwkv7_w8a16_linear_launch(nullptr,M,K,N,x.p,
            layout == W8BLayout::PackedNK ? packed.p : q.p,scales.p,layout,
            y.p,workspace.p,M*N*sizeof(float),split);
        for (half v:y.get()) require(__half2float(v)==5.0f,"W8 tail batch/split K");
      }
    }
  }
}
void concurrent_linear() {
  std::vector<std::future<void>> jobs;
  for (int job=0;job<4;++job) jobs.emplace_back(std::async(std::launch::async,[job] {
    check(cudaSetDevice(0));
    cudaStream_t stream; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    constexpr int M=33,K=256,N=128;
    Buffer<half> x(std::vector<half>(M*K,__float2half(0.125f*(job+1)))),
        w(std::vector<half>(N*K,__float2half(0.125f))),y(M*N),s(std::vector<half>(N,__float2half(0.125f)));
    Buffer<std::int8_t> q(std::vector<std::int8_t>(N*K,1));
    Buffer<float> workspace(M*N);
    for (int i=0;i<20;++i) {
      rwkv7_w8a16_linear_launch(stream,M,K,N,x.p,q.p,s.p,W8BLayout::KN,y.p,workspace.p,M*N*sizeof(float),3);
      rwkv7_v3a_linear_f16_orig_launch(stream,M,K,N,x.p,w.p,y.p);
    }
    check(cudaStreamSynchronize(stream));
    for (half v:y.get()) require(__half2float(v)==4.0f*(job+1),"concurrent BLAS stream routing");
    check(cudaStreamDestroy(stream));
  }));
  for (auto& job:jobs) job.get();
}

std::string strip_cpp_comments(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  bool in_str = false;
  bool in_char = false;
  bool esc = false;
  for (std::size_t i = 0; i < src.size(); ++i) {
    const char c = src[i];
    const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
    if (in_str) {
      out.push_back(c);
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"') {
        in_str = false;
      }
    } else if (in_char) {
      out.push_back(c);
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '\'') {
        in_char = false;
      }
    } else if (c == '/' && next == '/') {
      i += 2;
      while (i < src.size() && src[i] != '\n') ++i;
      if (i < src.size()) out.push_back('\n');
    } else if (c == '/' && next == '*') {
      i += 2;
      while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) {
        if (src[i] == '\n') out.push_back('\n');
        ++i;
      }
      ++i;
    } else {
      if (c == '"') in_str = true;
      else if (c == '\'') in_char = true;
      out.push_back(c);
    }
  }
  return out;
}

bool is_ident_char(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

void ptx_inline_asm_audit() {
#ifdef RWKV_TEST_REPO_ROOT
  namespace fs = std::filesystem;
  const fs::path repo_root(RWKV_TEST_REPO_ROOT);
  std::size_t ldmatrix_count = 0;
  std::size_t cp_async_count = 0;
  std::vector<std::string> errors;

  for (const char* sub : {"cuda", "quant"}) {
    const fs::path base = repo_root / sub;
    if (!fs::exists(base)) continue;
    for (const auto& entry : fs::recursive_directory_iterator(base)) {
      if (!entry.is_regular_file()) continue;
      const auto ext = entry.path().extension().string();
      if (ext != ".cu" && ext != ".cuh" && ext != ".hpp" && ext != ".h") continue;
      bool skip = false;
      for (const auto& part : entry.path()) {
        const auto s = part.string();
        if (s == "bak" || s == "build" || s == "build_sm120" || s == "third_party") {
          skip = true;
          break;
        }
      }
      if (skip) continue;

      std::ifstream in(entry.path(), std::ios::binary);
      require(in.good(), "open source for PTX audit");
      std::ostringstream ss;
      ss << in.rdbuf();
      const std::string clean = strip_cpp_comments(ss.str());
      const std::string rel = fs::relative(entry.path(), repo_root).generic_string();

      std::size_t pos = 0;
      while (pos < clean.size()) {
        std::size_t hit = std::string::npos;
        std::size_t tok_len = 0;
        for (const char* kw : {"asm", "__asm__", "__asm"}) {
          const std::size_t klen = std::strlen(kw);
          std::size_t p = clean.find(kw, pos);
          while (p != std::string::npos) {
            const bool left_ok = (p == 0 || !is_ident_char(clean[p - 1]));
            const bool right_ok = (p + klen >= clean.size() || !is_ident_char(clean[p + klen]));
            if (left_ok && right_ok) {
              if (p < hit) {
                hit = p;
                tok_len = klen;
              }
              break;
            }
            p = clean.find(kw, p + 1);
          }
        }
        if (hit == std::string::npos) break;

        std::size_t cur = hit + tok_len;
        auto skip_ws = [&]() {
          while (cur < clean.size() && std::isspace(static_cast<unsigned char>(clean[cur]))) ++cur;
        };
        skip_ws();
        for (const char* q : {"volatile", "__volatile__", "__volatile"}) {
          const std::size_t qlen = std::strlen(q);
          if (clean.compare(cur, qlen, q) == 0 &&
              (cur + qlen >= clean.size() || !is_ident_char(clean[cur + qlen]))) {
            cur += qlen;
            skip_ws();
            break;
          }
        }
        if (cur >= clean.size() || clean[cur] != '(') {
          pos = hit + tok_len;
          continue;
        }

        const std::size_t line_no =
            static_cast<std::size_t>(std::count(clean.begin(), clean.begin() + hit, '\n')) + 1;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        std::vector<std::string> sections(1);
        std::size_t i = cur;
        for (; i < clean.size(); ++i) {
          const char c = clean[i];
          if (in_str) {
            sections.back().push_back(c);
            if (esc) {
              esc = false;
            } else if (c == '\\') {
              esc = true;
            } else if (c == '"') {
              in_str = false;
            }
            continue;
          }
          if (c == '"') {
            in_str = true;
            sections.back().push_back(c);
          } else if (c == '(') {
            ++depth;
            if (depth > 1) sections.back().push_back(c);
          } else if (c == ')') {
            --depth;
            if (depth == 0) {
              ++i;
              break;
            }
            sections.back().push_back(c);
          } else if (c == ':' && depth == 1) {
            sections.emplace_back();
          } else if (depth >= 1) {
            sections.back().push_back(c);
          }
        }
        pos = i;
        if (sections.empty()) continue;

        const std::string& ptx = sections[0];
        const std::string clobbers = sections.size() >= 4 ? sections[3] : std::string();

        if (ptx.find("ldmatrix") != std::string::npos) {
          ++ldmatrix_count;
          if (ptx.find(".shared") == std::string::npos) {
            errors.push_back(rel + ":" + std::to_string(line_no) + ": ldmatrix missing .shared qualifier");
          }
        }
        if (ptx.find("stmatrix") != std::string::npos) {
          if (ptx.find(".shared") == std::string::npos) {
            errors.push_back(rel + ":" + std::to_string(line_no) + ": stmatrix missing .shared qualifier");
          }
        }
        if (ptx.find("cp.async.") != std::string::npos) {
          ++cp_async_count;
          const bool is_sync_op =
              ptx.find("commit_group") != std::string::npos ||
              ptx.find("wait_group") != std::string::npos ||
              ptx.find("wait_all") != std::string::npos ||
              ptx.find("mbarrier") != std::string::npos;
          if (!is_sync_op &&
              (ptx.find(".shared") == std::string::npos || ptx.find(".global") == std::string::npos)) {
            errors.push_back(rel + ":" + std::to_string(line_no) + ": cp.async missing .shared/.global qualifier");
          }
          if (clobbers.find("\"memory\"") == std::string::npos) {
            errors.push_back(rel + ":" + std::to_string(line_no) + ": cp.async missing \"memory\" clobber");
          }
        }
        if (ptx.find("bar.sync") != std::string::npos) {
          if (clobbers.find("\"memory\"") == std::string::npos) {
            errors.push_back(rel + ":" + std::to_string(line_no) + ": bar.sync missing \"memory\" clobber");
          }
        }
      }
    }
  }

  if (!errors.empty()) {
    std::ostringstream msg;
    msg << "inline PTX static audit failed:\n";
    for (const auto& e : errors) msg << "  " << e << '\n';
    throw std::runtime_error(msg.str());
  }
  require(ldmatrix_count > 0 && cp_async_count > 0, "inline PTX audit scanned zero PTX blocks");
#endif
}

struct CudaVmmApi {
  using FnDeviceGetAttr = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
  using FnGetGranularity = CUresult(CUDAAPI*)(std::size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using FnAddrReserve = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long);
  using FnAddrFree = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, std::size_t, const CUmemAllocationProp*, unsigned long long);
  using FnRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
  using FnMap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long);
  using FnUnmap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t);

  FnDeviceGetAttr device_get_attr = nullptr;
  FnGetGranularity get_granularity = nullptr;
  FnAddrReserve addr_reserve = nullptr;
  FnAddrFree addr_free = nullptr;
  FnCreate create = nullptr;
  FnRelease release = nullptr;
  FnMap map = nullptr;
  FnUnmap unmap = nullptr;
  FnSetAccess set_access = nullptr;
  std::size_t granularity = 0;
  int device = 0;
  bool available = false;

  template <class Fn>
  static bool load_symbol(const char* name, Fn& out) {
    void* ptr = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault);
#else
    const cudaError_t err = cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault);
#endif
    if (err != cudaSuccess || ptr == nullptr) {
      (void)cudaGetLastError();
      return false;
    }
    out = reinterpret_cast<Fn>(ptr);
    return true;
  }

  static const CudaVmmApi& instance() {
    static const CudaVmmApi api = []() {
      CudaVmmApi a;
      check(cudaFree(nullptr));
      if (cudaGetDevice(&a.device) != cudaSuccess) return a;
      if (!load_symbol("cuDeviceGetAttribute", a.device_get_attr) ||
          !load_symbol("cuMemGetAllocationGranularity", a.get_granularity) ||
          !load_symbol("cuMemAddressReserve", a.addr_reserve) ||
          !load_symbol("cuMemAddressFree", a.addr_free) ||
          !load_symbol("cuMemCreate", a.create) ||
          !load_symbol("cuMemRelease", a.release) ||
          !load_symbol("cuMemMap", a.map) ||
          !load_symbol("cuMemUnmap", a.unmap) ||
          !load_symbol("cuMemSetAccess", a.set_access)) {
        return a;
      }
      int vmm_supported = 0;
      if (a.device_get_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, a.device) != CUDA_SUCCESS ||
          !vmm_supported) {
        return a;
      }
      CUmemAllocationProp prop{};
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      prop.location.id = a.device;
      if (a.get_granularity(&a.granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
          a.granularity == 0) {
        return a;
      }
      a.available = true;
      return a;
    }();
    return api;
  }
};

// Allocates a GPU buffer whose final 16-byte-aligned element ends directly at
// an unmapped virtual guard page, trapping any unclamped tail pointer access.
template <class T>
struct GuardPageBuffer {
  T* p = nullptr;
  std::size_t size = 0;
  CUdeviceptr va_base = 0;
  std::size_t total_va = 0;
  std::size_t mapped_bytes = 0;
  CUmemGenericAllocationHandle handle = 0;
  bool uses_vmm = false;

  explicit GuardPageBuffer(std::size_t n) : size(n) {
    const auto& vmm = CudaVmmApi::instance();
    const std::size_t raw_bytes = n * sizeof(T);
    const std::size_t tail_bytes = ((raw_bytes + 15) / 16) * 16;
    if (!vmm.available || tail_bytes == 0) {
      check(cudaMalloc(&p, std::max<std::size_t>(raw_bytes, 16)));
      return;
    }
    const std::size_t gran = vmm.granularity;
    mapped_bytes = ((tail_bytes + gran - 1) / gran) * gran;
    total_va = mapped_bytes + gran;
    require(vmm.addr_reserve(&va_base, total_va, gran, 0, 0) == CUDA_SUCCESS, "guard page cuMemAddressReserve");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = vmm.device;
    require(vmm.create(&handle, mapped_bytes, &prop, 0) == CUDA_SUCCESS, "guard page cuMemCreate");
    require(vmm.map(va_base, mapped_bytes, 0, handle, 0) == CUDA_SUCCESS, "guard page cuMemMap");
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    require(vmm.set_access(va_base, mapped_bytes, &access, 1) == CUDA_SUCCESS, "guard page cuMemSetAccess");
    uses_vmm = true;
    p = reinterpret_cast<T*>(va_base + (mapped_bytes - tail_bytes));
  }

  explicit GuardPageBuffer(const std::vector<T>& v) : GuardPageBuffer(v.size()) { set(v); }
  ~GuardPageBuffer() {
    if (uses_vmm) {
      const auto& vmm = CudaVmmApi::instance();
      vmm.unmap(va_base, mapped_bytes);
      vmm.release(handle);
      vmm.addr_free(va_base, total_va);
    } else if (p != nullptr) {
      cudaFree(p);
    }
  }
  GuardPageBuffer(const GuardPageBuffer&) = delete;
  GuardPageBuffer& operator=(const GuardPageBuffer&) = delete;

  void set(const std::vector<T>& v) {
    require(v.size() == size, "guard buffer size");
    check(cudaMemcpy(p, v.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> v(size);
    check(cudaMemcpy(v.data(), p, size * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

void guard_page_tail_safety() {
  (void)CudaVmmApi::instance();

  const auto dev_info = rwkv7_w8a16_device_info();
  const bool sm80_plus = dev_info.compute_major >= 8;

  // Exercise guard-page safety on both default Albatross WKV and opt-in chunk DPLR partial tails.
  auto set_dplr_env = [](const char* val) {
#ifdef _WIN32
    _putenv_s("RWKV_WKV_DPLR", val ? val : "");
#else
    if (val) setenv("RWKV_WKV_DPLR", val, 1);
    else unsetenv("RWKV_WKV_DPLR");
#endif
  };
  for (int enable_dplr : {0, 1}) {
    if (enable_dplr && !sm80_plus) continue;
    set_dplr_env(enable_dplr ? "1" : "0");
    if (enable_dplr) {
      require(rwkv7_wkv_fp16_uses_chunk_dplr(1, 47, 4), "guard page test must exercise chunk DPLR partial tail");
    } else {
      require(!rwkv7_wkv_fp16_uses_chunk_dplr(1, 47, 4), "default WKV must stay on Albatross dithered path");
    }
    for (int T : {1, 7, 17, 31, 41, 47, 55, 63}) {
      constexpr int B = 1, H = 4, C = H * 64;
      const auto r_host = pattern(std::size_t(B) * T * C, 0.02f);
      const auto w_host = pattern(std::size_t(B) * T * C, 0.02f);
      const auto k_host = pattern(std::size_t(B) * T * C, 0.02f);
      const auto v_host = pattern(std::size_t(B) * T * C, 0.03f);
      const auto a_host = pattern(std::size_t(B) * T * C, 0.015f);
      const auto b_host = pattern(std::size_t(B) * T * C, 0.015f);
      const auto w0_host = pattern(C, 0.01f);
      const auto init_state = pattern(std::size_t(B) * H * 64 * 64, 0.001f);

      GuardPageBuffer<half> r(r_host), w(w_host), k(k_host), v(v_host), a(a_host), b(b_host);
      GuardPageBuffer<half> w0(w0_host), state(init_state), y(r_host.size());
      Buffer<int> elapsed(std::vector<int>(B, 0));

      rwkv7_wkv_fp16_seq_launch(nullptr, B, T, C, H, state.p, r.p, w.p, k.p, v.p, a.p, b.p, y.p, elapsed.p);
      check(cudaDeviceSynchronize());

      state.set(init_state);
      rwkv7_wkv_fp16_seq_w0_launch(nullptr, B, T, C, H, state.p, r.p, w.p, w0.p, k.p, v.p, a.p, b.p, y.p, elapsed.p);
      check(cudaDeviceSynchronize());
      const auto y_out = y.get();
      for (half hv : y_out) require(std::isfinite(__half2float(hv)), "guard page WKV output finite");
    }
  }
  set_dplr_env(nullptr);

  {
    constexpr int K = 256, N = 128;
    std::vector<std::int8_t> q_host(std::size_t(N) * K, 1);
    std::vector<half> s_host(N, __float2half(0.125f));
    GuardPageBuffer<std::int8_t> q_kn(q_host), q_packed(q_host.size());
    GuardPageBuffer<half> scales(s_host);
    rwkv7_v4_i8_pack_launch(nullptr, q_kn.p, q_packed.p, N, K);
    check(cudaDeviceSynchronize());

    for (int M : {1, 5, 17, 33, 65}) {
      GuardPageBuffer<half> x0(std::vector<half>(std::size_t(M) * K, __float2half(0.125f)));
      GuardPageBuffer<half> y0(std::size_t(M) * N);
      Buffer<float> ws(std::size_t(M) * N);
      rwkv7_w8a16_linear_launch(nullptr, M, K, N, x0.p, q_kn.p, scales.p, W8BLayout::KN, y0.p, ws.p,
                                std::size_t(M) * N * sizeof(float), 1);
      check(cudaDeviceSynchronize());
      for (half hv : y0.get()) require(__half2float(hv) == 4.0f, "guard page W8 KN");

      if (sm80_plus) {
        rwkv7_w8a16_linear_launch(nullptr, M, K, N, x0.p, q_packed.p, scales.p, W8BLayout::PackedNK, y0.p, ws.p,
                                  std::size_t(M) * N * sizeof(float), 1);
        check(cudaDeviceSynchronize());
        for (half hv : y0.get()) require(__half2float(hv) == 4.0f, "guard page W8 PackedNK");

        GuardPageBuffer<half> x1(std::vector<half>(std::size_t(M) * K, __float2half(0.125f)));
        GuardPageBuffer<half> x2(std::vector<half>(std::size_t(M) * K, __float2half(0.125f)));
        GuardPageBuffer<half> y1(std::size_t(M) * N), y2(std::size_t(M) * N);
        rwkv7_w8a16_linear_3way_launch(nullptr, M, K, N, x0.p, x1.p, x2.p,
                                       q_packed.p, q_packed.p, q_packed.p,
                                       scales.p, scales.p, scales.p,
                                       y0.p, y1.p, y2.p, ws.p, std::size_t(M) * N * sizeof(float));
        check(cudaDeviceSynchronize());
        for (const auto* buf : {&y0, &y1, &y2}) {
          for (half hv : buf->get()) require(__half2float(hv) == 4.0f, "guard page W8 3-way");
        }
      }
    }
  }

  {
    constexpr int C = 256, R = 64;
    GuardPageBuffer<half> w1_t(pattern(std::size_t(R) * C, 0.02f));
    GuardPageBuffer<half> w2_t(pattern(std::size_t(C) * R, 0.02f));
    GuardPageBuffer<half> v0(pattern(C, 0.01f));
    for (int M : {5, 17, 33}) {
      GuardPageBuffer<half> x(pattern(std::size_t(M) * C, 0.02f));
      GuardPageBuffer<half> lat_w(std::size_t(M) * R), lat_a(std::size_t(M) * R),
                            lat_g(std::size_t(M) * R), lat_v(std::size_t(M) * R);
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          nullptr, M, C, R, R, R, R,
          x.p, x.p, x.p, x.p, w1_t.p, w1_t.p, w1_t.p, w1_t.p,
          lat_w.p, lat_a.p, lat_g.p, lat_v.p);
      check(cudaDeviceSynchronize());

      GuardPageBuffer<half> ow(std::size_t(M) * C), oa(std::size_t(M) * C),
                            og(std::size_t(M) * C), ov(std::size_t(M) * C);
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          nullptr, M, C, R, R, R, R,
          lat_w.p, lat_a.p, lat_g.p, lat_v.p,
          w2_t.p, w2_t.p, w2_t.p, w2_t.p,
          x.p, x.p, v0.p, ow.p, oa.p, og.p, ov.p);
      check(cudaDeviceSynchronize());
      for (half hv : ov.get()) require(std::isfinite(__half2float(hv)), "guard page low-rank MMA finite");
    }
  }
}
}
int main() {
  try {
    ptx_inline_asm_audit();
    int count=0; if (cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    sampling();
    state_slices<std::uint16_t>(); state_slices<float>();
    for (auto bt : {std::pair<int,int>{1,8},{1,5},{1,16},{1,64},{4,4},{3,3},{8,1},{65,1},{129,1}}) wkv(bt.first,bt.second);
    wkv_albatross_large_fp16();
    sparse(256,512,2); sparse(768,384,2); sparse(512,1024,2);
    odd_linear(); sliced_exact_output(); odd_elementwise(); normalization_tiles(); quantized_batch(); concurrent_linear();
    guard_page_tail_safety();
    std::cout << "kernel safety regressions passed (ptx_audit=ok guard_page_vmm="
              << (CudaVmmApi::instance().available ? "on" : "fallback") << ")\n";
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
