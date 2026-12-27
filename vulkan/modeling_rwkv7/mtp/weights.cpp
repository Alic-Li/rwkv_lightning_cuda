// OpenMOSE RWKV7-G1l-7.2B sidecar v1. Architecture and commit protocol:
// https://github.com/OpenMOSE/RWKV-Infer-Next/blob/b22a905/docs/mtp.md
#include "forward.hpp"
#include "mtp_config.hpp"
#include "mtp_kernels.vk.hpp"
#include "rwkv/io/mtp_sidecar.hpp"
#include "rwkv/runtime/mtp_adaptive.hpp"
#include "transform.vk.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// Forward declaration for SB6 W4/W6 asymmetric quantization gather launcher.
namespace rwkv::vk {
void rwkv7_asym_gather_rows_launch(
    cudaStream_t stream, int rows, int K,
    const std::int32_t* ids, const std::uint8_t* q, const half2* sm, half* out, int bits);
}  // namespace rwkv::vk

namespace rwkv7_server::modeling {

struct MtpWeights {
  using Buffer = DeviceBuffer<half>;
  struct Norm {
    Buffer weight, bias;
  };
  struct W8Matrix {
    DeviceBuffer<std::int8_t> i8;
    DeviceBuffer<half> scale;
  };
  int depth = mtp::DefaultDepth;  // proposals reserved per sweep
  int draft = mtp::DefaultDepth;  // longest drafted proposal
  float min_confidence = 0;
  int copy_match = 0;
  bool use_w8 = false;
  bool use_sparse_value = false;
  int effective_depth(int batch_size) const {
    return rwkv7_server::mtp::effective_depth(batch_size, depth, draft, min_confidence);
  }
  mutable std::mutex idle_mu;
  mutable std::shared_ptr<void> idle;
  bool stats = false;
  Norm hidden, tap0, tap1, embedding, recurrent, output, ln0, ln1, ln2;
  Buffer fusion, projection, depth_bias;
  Buffer q, k, v, gate, out, q_norm, k_norm;
  Buffer mix, key, value, value_kn, head;
  W8Matrix fusion_w8, projection_w8, q_w8, k_w8, v_w8, gate_w8, out_w8, key_w8, value_w8, head_w8;
  DeviceBuffer<std::int32_t> ids;
};

namespace {
using namespace mtp;

void quantize_nk(const MtpWeights::Buffer& src, MtpWeights::W8Matrix& dst, int N, int K) {
  dst.scale.resize(static_cast<std::size_t>(N), "MTP W8 scale");
  dst.i8.resize(static_cast<std::size_t>(N) * K, "MTP W8 nk");
  quantize_f16_to_i8_nk_launch(nullptr, N, K, src.p, dst.i8.p, dst.scale.p);
}

}  // namespace

std::shared_ptr<MtpWeights> load_mtp(const MtpOptions& options, const VulkanWeights& main) {
  const auto& path = options.path;
  if (main.dims.layers != Layers || main.dims.channels != C || main.dims.vocab != V ||
      main.dims.head_size != HeadSize || !main.gpu_emb_ln0_f16.p) {
    throw std::runtime_error("MTP requires RWKV7 7.2B dimensions and GPU embeddings");
  }
  auto m = std::make_shared<MtpWeights>();
  m->depth = options.max_proposals();
  m->draft = options.depth;
  m->min_confidence = options.min_confidence;
  m->copy_match = options.copy_match;
  m->stats = options.stats;
  const char* sp_env = std::getenv("RWKV_MTP_SPARSE");
  m->use_sparse_value = (sp_env && *sp_env != '0');
  const char* w8_env = std::getenv("RWKV_MTP_W8");
  m->use_w8 = (w8_env && *w8_env != '0');

  rwkv::mtp_io::Sidecar file(path);
  auto ids = rwkv::mtp_io::read_vocab(file, V);

  const auto& head = *main.head_w;
  m->ids.resize(DraftVocab, "MTP vocab");
  std::vector<std::int32_t> shortlist(ids.begin(), ids.begin() + DraftVocab);
  check_cuda(
      cudaMemcpy(m->ids.p, shortlist.data(), DraftVocab * sizeof(std::int32_t), cudaMemcpyHostToDevice),
      "MTP vocab");

  m->head.resize(static_cast<std::size_t>(DraftVocab) * C, "MTP head");
  if (!head.is_quantized()) {
    rwkv7_v4_gather_emb_f16_launch(nullptr, DraftVocab, C, m->ids.p, hp(&head), m->head.p);
  } else if (head.is_asym()) {
    constexpr std::size_t groups = static_cast<std::size_t>(V) * (C / 32);
    if (head.quant_group_size != 32 || (head.quant_bits != 4 && head.quant_bits != 6) ||
        head.planes.n != groups * (4 * head.quant_bits) || head.scale.n != groups * 2) {
      throw std::runtime_error("invalid SB6 main head for MTP");
    }
    rwkv::vk::rwkv7_asym_gather_rows_launch(
        nullptr, DraftVocab, C, m->ids.p, head.planes.p,
        reinterpret_cast<const half2*>(head.scale.p), m->head.p, head.quant_bits);
  } else {
    if (!head.is_int8() || head.i8_transposed || head.i8_packed || head.scale.n != V) {
      throw std::runtime_error("invalid W8A16 main head for MTP");
    }
    gather_head_f16_launch(
        nullptr, m->ids.p, head.i8.p,
        reinterpret_cast<const half*>(head.scale.p), m->head.p);
  }
  check_cuda(cudaGetLastError(), "gather MTP head");

  DeviceBuffer<std::uint16_t> staging;
  auto load = [&](MtpWeights::Buffer& w, const std::string& key, std::initializer_list<int> shape) {
    auto data = file.read<std::uint16_t>(key, shape);
    staging.resize(data.size(), "stage MTP weights");
    check_cuda(
        cudaMemcpy(staging.p, data.data(), data.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
        "upload MTP weights");
    w.resize(data.size(), "MTP weights");
    rwkv7_v4_bf16_to_f16_launch(
        nullptr, staging.p, reinterpret_cast<std::uint16_t*>(w.p),
        static_cast<long long>(data.size()));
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

  if (m->use_sparse_value) {
    m->value_kn.resize(static_cast<std::size_t>(4 * C) * C, "MTP value KN");
    transpose_f16_launch(nullptr, C, 4 * C, m->value.p, m->value_kn.p);
  }

  if (m->use_w8) {
    quantize_nk(m->fusion, m->fusion_w8, C, 3 * C);
    quantize_nk(m->projection, m->projection_w8, C, 2 * C);
    quantize_nk(m->q, m->q_w8, H * D, C);
    quantize_nk(m->k, m->k_w8, KV * D, C);
    quantize_nk(m->v, m->v_w8, KV * D, C);
    quantize_nk(m->gate, m->gate_w8, H * D, C);
    quantize_nk(m->out, m->out_w8, C, H * D);
    quantize_nk(m->key, m->key_w8, 4 * C, C);
    quantize_nk(m->value, m->value_w8, C, 4 * C);
    m->head_w8.scale.resize(DraftVocab, "MTP head W8 scale");
    m->head_w8.i8.resize(static_cast<std::size_t>(DraftVocab) * C, "MTP head W8 nk");
    if (head.is_int8() && !head.i8_transposed && !head.i8_packed && head.scale.n == V) {
      gather_head_i8_nk_launch(
          nullptr, m->ids.p, head.i8.p,
          reinterpret_cast<const half*>(head.scale.p),
          m->head_w8.i8.p, m->head_w8.scale.p);
    } else {
      quantize_f16_to_i8_nk_launch(
          nullptr, DraftVocab, C, m->head.p,
          m->head_w8.i8.p, m->head_w8.scale.p);
    }
    m->fusion = {};
    m->projection = {};
    m->q = {};
    m->k = {};
    m->v = {};
    m->gate = {};
    m->out = {};
    m->key = {};
    m->value = {};
    m->head = {};
  }

  check_cuda(cudaDeviceSynchronize(), "initialize MTP");
  std::cerr << "[mtp] " << path << " K=" << m->draft
            << " min_confidence=" << m->min_confidence
            << " copy_match=" << m->copy_match
            << " w8=" << (m->use_w8 ? "on" : "off")
            << " sparse=" << (m->use_sparse_value ? "on" : "off")
            << " taps=" << FirstTap << ',' << SecondTap
            << " head=" << (head.is_asym() ? (head.quant_bits == 4 ? "SB6-W4" : "SB6-W6")
                                            : (head.is_int8() ? "W8A16" : "FP16"))
            << '\n';
  return m;
}

}  // namespace rwkv7_server::modeling
