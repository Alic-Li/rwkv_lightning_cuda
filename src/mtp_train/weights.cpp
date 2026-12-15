#include "mtp.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/io/mtp_sidecar.hpp"
#include <cmath>
#include <filesystem>
#include <functional>
#include <numeric>

namespace mtp_train {
using namespace rwkv_bf16_training;
namespace fs = std::filesystem;

Weights::Weights(const std::string &path) {
  rwkv::mtp_io::Sidecar file(path);
  vocab = rwkv::mtp_io::read_vocab(file, V);
  size_t total = 0;
  auto add = [&](const std::string &name, std::vector<int> dims) {
    size_t size = std::accumulate(dims.begin(), dims.end(), size_t(1),
                                  std::multiplies<size_t>());
    entries[name] = {total, size, dims};
    total += size;
  };
  for (std::string prefix : {"lh", "lf.0", "lf.1", "le", "lo", "lhd", "blk.ln0",
                             "blk.ln1", "blk.ln2"}) {
    add(prefix + ".weight", {C});
    add(prefix + ".bias", {C});
  }
  add("fproj.weight", {C, 3 * C});
  add("proj.weight", {C, 2 * C});
  add("dep", {MaxDepth, C});
  add("attn.q.weight", {H * D, C});
  add("attn.g.weight", {H * D, C});
  add("attn.k.weight", {KV * D, C});
  add("attn.v.weight", {KV * D, C});
  add("attn.o.weight", {C, H * D});
  add("attn.q_norm.weight", {D});
  add("attn.k_norm.weight", {D});
  add("blk.ffn.x_k", {1, 1, C});
  add("blk.ffn.key.weight", {4 * C, C});
  add("blk.ffn.value.weight", {C, 4 * C});
  value.resize(total, "MTP BF16");
  for (const auto &[name, e] : entries) {
    auto data = file.read<uint16_t>(name, e.shape);
    gpu_check(cudaMemcpy(value.p + e.offset, data.data(), e.size * 2,
                         cudaMemcpyHostToDevice),
              "load MTP");
  }
  master.resize(total, "MTP master");
  cast_bf16_to_f32(nullptr, value.p, master.p, total);
  for (auto *b : {&grad, &m, &v}) {
    b->resize(total, "MTP optimizer");
    b->zero("clear MTP optimizer");
  }
  norm.resize(1, "MTP gradient norm");
  bad.resize(1, "MTP gradient flag");
}

double Weights::update(float lr, uint64_t step, float clip) {
  gradient_norm_and_check_f32(nullptr, grad.p, grad.n, norm.p, bad.p);
  double sq;
  int invalid;
  gpu_check(cudaMemcpy(&sq, norm.p, sizeof(sq), cudaMemcpyDeviceToHost),
            "download gradient norm");
  gpu_check(
      cudaMemcpy(&invalid, bad.p, sizeof(invalid), cudaMemcpyDeviceToHost),
      "download gradient flag");
  if (invalid || !std::isfinite(sq))
    throw std::runtime_error("nonfinite MTP gradient");
  double magnitude = std::sqrt(sq);
  AdamConfig cfg;
  cfg.learning_rate = lr;
  cfg.beta1 = 0.9f;
  cfg.beta2 = 0.99f;
  cfg.weight_decay = 0.f;
  if (clip > 0 && magnitude > clip)
    cfg.grad_scale = float(clip / magnitude);
  adam_update_state_f32(nullptr, master.p, grad.p, m.p, v.p, grad.n, step, cfg,
                        true);
  cast_f32_to_bf16(nullptr, master.p, value.p, value.n);
  return magnitude;
}

static std::string compact(const Json::Value &value) {
  Json::StreamWriterBuilder b;
  b["indentation"] = "";
  return Json::writeString(b, value);
}

void Weights::save(const std::string &dir, const std::string &base_hash,
                   uint64_t step, size_t tokens) const {
  fs::create_directories(dir);
  Json::Value meta, header;
  meta["format"] = "rwkv-mtp";
  meta["version"] = 1;
  meta["kind"] = "attn";
  meta["target"] = "kl";
  meta["dd"] = true;
  meta["depth"] = K;
  meta["ctx"] = Window;
  meta["n_embd"] = C;
  meta["n_layer"] = Layers;
  meta["fuse_layers"].append(FirstTap);
  meta["fuse_layers"].append(SecondTap);
  meta["base_sha256"] = base_hash;
  meta["steps"] = Json::UInt64(step);
  meta["tokens"] = Json::UInt64(tokens);
  header["__metadata__"]["mtp_meta"] = compact(meta);
  size_t offset = 0;
  auto field = [&](const std::string &key, const std::vector<int> &shape,
                   size_t bytes, const char *dtype) {
    auto &item = header[key];
    item["dtype"] = dtype;
    for (int dim : shape)
      item["shape"].append(dim);
    item["data_offsets"].append(Json::UInt64(offset));
    offset += bytes;
    item["data_offsets"].append(Json::UInt64(offset));
  };
  field("draft_vocab", {V}, V * 8, "I64");
  for (const auto &[key, e] : entries)
    field(key, e.shape, e.size * 2, "BF16");
  auto json = compact(header);
  while (json.size() % 8)
    json += ' ';
  uint64_t size = json.size();
  auto path = fs::path(dir) / "mtp.safetensors";
  auto config = fs::path(dir) / "mtp.json";
  if (fs::exists(path) || fs::exists(config))
    throw std::runtime_error("MTP export already exists in " + dir);
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path.string() + ".tmp", std::ios::binary);
  out.write(reinterpret_cast<const char *>(&size), 8);
  out.write(json.data(), size);
  out.write(reinterpret_cast<const char *>(vocab.data()), V * 8);
  std::vector<uint16_t> buf;
  for (const auto &[key, e] : entries) {
    buf.resize(e.size);
    gpu_check(cudaMemcpy(buf.data(), value.p + e.offset, e.size * 2,
                         cudaMemcpyDeviceToHost),
              "export MTP");
    out.write(reinterpret_cast<const char *>(buf.data()), e.size * 2);
  }
  out.close();
  Json::Value wrapper;
  wrapper["meta"] = meta;
  out.open(config.string() + ".tmp");
  out << wrapper << '\n';
  out.close();
  fs::rename(config.string() + ".tmp", config);
  fs::rename(path.string() + ".tmp", path);
}
} // namespace mtp_train
