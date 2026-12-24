#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include <cmath>
#include <iostream>
using namespace rwkv_bf16_training;

template <class T> DeviceBuffer<T> upload(const std::vector<T> &v) {
  DeviceBuffer<T> b;
  b.resize(v.size(), "native test tensor");
  gpu_check(cudaMemcpy(b.p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice), "upload");
  return b;
}
int main() {
  int n=0;
  if (cudaGetDeviceCount(&n)!=cudaSuccess || !n) return 77;
  constexpr int C=64, R=16, T=73;
  auto make=[](int size, int key) {
    std::vector<bf16> x(size);
    for(int i=0;i<size;i++) x[i]=to_bf16(float((i*key+i/7)%15-7)/16);
    return x;
  };
  auto x=make(T*C,7), shift=make(3*C,3), mix=make(C,2), first=make(C*R,4),
       dh=make(T*R,5), dy=make(T*C,6), h=make(T*R,8);
  auto X=upload(x), S=upload(shift), M=upload(mix), F=upload(first),
       DH=upload(dh), DY=upload(dy), H=upload(h);
  std::vector<uint8_t> doc(T);
  doc[33]=1;
  auto D=upload(doc);
  auto O=upload<int>({0,21,21,T});
  BlockTapeView tape{};
  tape.batch=3; tape.time=T; tape.offsets=O.p; tape.doc_start=D.p;
  tape.ln1=X.p; tape.nora_att_shift=S.p;
  DeviceBuffer<bf16> scratch,input;
  scratch.resize(T*R,"hidden");input.resize(T*C,"mix");
  tape.nora_input=input.p;
  for (bool consistent : {false, true}) {
    set_consistent_forward(consistent, true);
    for (bool cached : {false, true}) {
      std::vector<float> ref(2*C*R,0.125f),got(ref.size());
      auto grad=upload(ref);
      for(int t=0;t<T;t++) {
        std::vector<float> z(C);
        for(int i=0;i<C;i++) {
          float v=to_float(x[t*C+i]);
          float last=doc[t]?0:t==0?to_float(shift[i]):t==21?to_float(shift[2*C+i]):to_float(x[(t-1)*C+i]);
          z[i]=to_float(to_bf16(v+(last-v)*to_float(mix[i])));
        }
        for(int j=0;j<R;j++) {
          float y=0;
          for(int i=0;i<C;i++) y+=z[i]*to_float(first[i*R+j]);
          y=cached?to_float(h[t*R+j]):to_float(to_bf16(y));
          for(int i=0;i<C;i++) {
            ref[i*R+j]+=2*z[i]*to_float(dh[t*R+j]);
            ref[C*R+j*C+i]+=2*y*to_float(dy[t*C+i]);
          }
        }
      }
      for(int repeat=0;repeat<2;repeat++)
        rwkv_bf16_nora::gate_backward(nullptr,tape,C,R,M.p,F.p,cached?H.p:nullptr,
                                      DH.p,DY.p,scratch.p,grad.p);
      gpu_check(cudaMemcpy(got.data(),grad.p,got.size()*sizeof(float),cudaMemcpyDeviceToHost),"read");
      double err=0;
      for(size_t i=0;i<got.size();i++) {
        if (!std::isfinite(got[i])) return 1;
        err=std::max(err,double(std::abs(got[i]-ref[i])));
      }
      std::cout<<"consistent="<<consistent<<" cached="<<cached<<" max_abs="<<err<<"\n";
      if(err>1e-5) return 1;
    }
  }
}
