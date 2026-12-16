// OpenMOSE RWKV7-G1l-7.2B sidecar v1. Architecture and commit protocol:
// https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md
#include "drafter.cuh"
#include "rwkv7_fast_v4_kernels.cuh"
#include "rwkv_asym_a16.cuh"
#include "rwkv/io/mtp_sidecar.hpp"
#include <iostream>

namespace rwkv7_server::modeling {
namespace {
using namespace mtp;

// Gather only the selected vocabulary, inverting i8_pack_kernel's tile
// permutation when the main head uses the packed W8A16 representation.
__global__ void gather_head(const int32_t* ids, const int8_t* bytes, bool packed, const half* scale,
                            half* out) {
  int row = ids[blockIdx.x];
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    int q;
    if (packed) {
      int word = ((row / 64 * (C / 16) + c / 16) * 64 + row % 64) * 4 + c % 8 / 2;
      q = reinterpret_cast<const uint8_t*>(bytes)[word * 4 + c % 16 / 8 * 2 + c % 2] - 128;
    } else {
      q = bytes[row * C + c];
    }
    out[blockIdx.x * C + c] = __float2half(q * __half2float(scale[row]));
  }
}

}  // namespace

std::shared_ptr<MtpWeights> load_mtp(const MtpOptions& options, const CudaWeights& main) {
  const auto& path = options.path;
  if (main.dims.layers != Layers || main.dims.channels != C || main.dims.vocab != V ||
      main.dims.head_size != HeadSize || !main.gpu_emb_ln0_f16.p)
    throw std::runtime_error("MTP requires RWKV7 7.2B dimensions and RWKV_GPU_EMBEDDING=1");
  auto m = std::make_shared<MtpWeights>();
  m->depth = options.depth;
  m->stats = options.stats;
  rwkv::mtp_io::Sidecar file(path);
  auto ids = rwkv::mtp_io::read_vocab(file, V);

  const auto& head = *main.head_w;
  m->ids.resize(DraftVocab, "MTP vocab");
  std::vector<int32_t> shortlist(ids.begin(), ids.begin() + DraftVocab);
  check_cuda(cudaMemcpy(m->ids.p, shortlist.data(), DraftVocab * sizeof(int32_t), cudaMemcpyHostToDevice),
             "MTP vocab");
  m->head.resize(DraftVocab * C, "MTP head");
  if (!head.is_quantized()) {
    rwkv7_v4_gather_emb_f16_launch(nullptr, DraftVocab, C, m->ids.p, hp(&head), m->head.p);
  } else if (head.is_asym()) {
    constexpr std::size_t groups = V * (C / 32);
    if (head.quant_group_size != 32 || (head.quant_bits != 4 && head.quant_bits != 6) ||
        head.planes.n != groups * (4 * head.quant_bits) || head.scale.n != groups * 2)
      throw std::runtime_error("invalid SB6 main head for MTP");
    rwkv7_asym_gather_rows_launch(nullptr, DraftVocab, C, m->ids.p, head.planes.p,
                                 reinterpret_cast<const half2*>(head.scale.p), m->head.p, head.quant_bits);
  } else {
    if (!head.is_int8() || head.i8_transposed || head.scale.n != V)
      throw std::runtime_error("invalid W8A16 main head for MTP");
    gather_head<<<DraftVocab, 256>>>(m->ids.p, head.i8.p, head.i8_packed,
                                     reinterpret_cast<const half*>(head.scale.p), m->head.p);
  }
  check_cuda(cudaGetLastError(), "gather MTP head");
  DeviceBuffer<uint16_t> staging;
  auto load = [&](MtpWeights::Buffer& w, const std::string& key, std::initializer_list<int> shape) {
    auto data = file.read<uint16_t>(key, shape);
    staging.resize(data.size(), "stage MTP weights");
    check_cuda(cudaMemcpy(staging.p, data.data(), data.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
               "upload MTP weights");
    w.resize(data.size(), "MTP weights");
    rwkv7_v4_bf16_to_f16_launch(nullptr, staging.p, reinterpret_cast<uint16_t*>(w.p), data.size());
  };
  auto norm = [&](MtpWeights::Norm& dst, const std::string& name) {
    load(dst.weight, name + ".weight", {C});
    load(dst.bias, name + ".bias", {C});
  };
  norm(m->hidden, "lh");
  norm(m->tap0, "lf.0");
  norm(m->tap1, "lf.1");
  norm(m->embedding, "le");
  norm(m->recurrent, "lhd");
  norm(m->output, "lo");
  norm(m->ln0, "blk.ln0");
  norm(m->ln1, "blk.ln1");
  norm(m->ln2, "blk.ln2");
  load(m->fusion, "fproj.weight", {C, 3 * C});
  load(m->projection, "proj.weight", {C, 2 * C});
  load(m->depth_bias, "dep", {MaxDepth, C});
  load(m->q, "attn.q.weight", {H * D, C});
  load(m->gate, "attn.g.weight", {H * D, C});
  load(m->k, "attn.k.weight", {KV * D, C});
  load(m->v, "attn.v.weight", {KV * D, C});
  load(m->out, "attn.o.weight", {C, H * D});
  load(m->q_norm, "attn.q_norm.weight", {D});
  load(m->k_norm, "attn.k_norm.weight", {D});
  load(m->mix, "blk.ffn.x_k", {1, 1, C});
  load(m->key, "blk.ffn.key.weight", {4 * C, C});
  load(m->value, "blk.ffn.value.weight", {C, 4 * C});
  check_cuda(cudaDeviceSynchronize(), "initialize MTP");
  std::cerr << "[mtp] " << path << " K=" << m->depth << " taps=" << FirstTap << ',' << SecondTap
            << " head=" << (head.is_asym() ? (head.quant_bits == 4 ? "SB6-W4" : "SB6-W6")
                                            : (head.is_int8() ? "W8A16" : "FP16")) << '\n';
  return m;
}

}  // namespace rwkv7_server::modeling
