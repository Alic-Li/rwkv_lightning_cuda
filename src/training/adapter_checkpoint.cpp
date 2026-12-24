#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/bf16_training/checkpoint_config.hpp"
#include "rwkv/io/adapter_layout.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "gpu_check.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace rwkv_bf16_miss {
using detail::check;
void Trainer::checkpoint(const std::string &dir, uint64_t step, int epoch,
                         uint64_t row, const float *initial, size_t states,
                         const Json::Value *extra_meta) {
  if (std::filesystem::exists(dir) || std::filesystem::exists(dir + ".tmp"))
    throw std::runtime_error("checkpoint destination exists");
  std::filesystem::create_directories(dir + ".tmp");
  std::vector<llm_infer::WriteTensor> ts;
  auto add = [&](const std::string &n, const float *p, std::vector<int> shape,
                 size_t count) {
    llm_infer::WriteTensor t{n, shape, false, {}};
    t.data.resize(count * 4);
    check(cudaMemcpyAsync(t.data.data(), p, count * 4, cudaMemcpyDeviceToHost,
                          stream_));
    check(cudaStreamSynchronize(stream_));
    ts.push_back(std::move(t));
  };
  for (const auto &t : targets_)
    for (const auto &p : std::vector<std::pair<std::string, const float *>>{
             {"master", master_.p},
             {"gradient", gradient_.p},
             {"adam_m", m_.p},
             {"adam_v", v_.p}})
      rwkv_adapter_detail::components(
          t, nora_, target_names,
          [&](const std::string &name, int rows, int cols, size_t offset) {
            add(name + "." + p.first, p.second + offset, {rows, cols},
                size_t(rows) * cols);
          });
  for (const auto &g : native_)
    for (const auto &p : std::vector<std::pair<std::string, const float *>>{
             {"master", master_.p}, {"gradient", gradient_.p},
             {"adam_m", m_.p}, {"adam_v", v_.p}}) {
      size_t n = size_t(g.channels)*g.rank;
      add(g.name+"1."+p.first, p.second+g.offset, {g.channels,g.rank}, n);
      add(g.name+"2."+p.first, p.second+g.offset+n, {g.rank,g.channels}, n);
    }
  add("initial_state", initial, {int(states)}, states);
  std::vector<uint16_t> forward(forward_.n);
  check(cudaMemcpyAsync(forward.data(), forward_.p, forward.size() * 2,
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaStreamSynchronize(stream_));
  Json::Value manifest;
  if (nora_)
    manifest["method"] = "nora";
  manifest["dtype"] = "bfloat16";
  manifest["rank"] = rank_;
  manifest["alpha"] = alpha_;
  manifest["scale"] = alpha_ / rank_;
  manifest["base_fingerprint"] = config_["base_fingerprint"];
  manifest = adapter_manifest(manifest, targets_, forward);
  manifest["tensor_source"] = native_.empty() ? "master" : "patch_training_only";
  llm_infer::write_pth(dir + ".tmp/training.pth", ts,
                       Json::writeString(Json::StreamWriterBuilder{}, manifest),
                       nora_ ? "archive/nora.json" : "archive/miss.json");
  const bool has_reshaped_horizon =
      planned_steps_override_ > 0 &&
      (!config_.isMember("planned_steps") ||
       !config_["planned_steps"].isUInt64() ||
       config_["planned_steps"].asUInt64() != planned_steps_override_);
  const bool has_diverged_opt_step =
      extra_meta && extra_meta->isObject() &&
      extra_meta->isMember("optimizer_step") &&
      (*extra_meta)["optimizer_step"].isUInt64() &&
      (*extra_meta)["optimizer_step"].asUInt64() != step;
  Json::Value m;
  m["kind"] = nora_ ? "nora_training_checkpoint" : "miss_training_checkpoint";
  m["format_version"] = (has_diverged_opt_step || has_reshaped_horizon) ? 2 : 1;
  m["config"] = config_;
  m["step"] = Json::UInt64(step);
  m["epoch"] = epoch;
  m["row"] = Json::UInt64(row);
  m["tensor_digest"] = fingerprint_file(dir + ".tmp/training.pth");
  std::mt19937_64 rng(config_["seed"].asUInt64());
  std::ostringstream rng_state;
  rng_state << rng;
  m["rng"] = rng_state.str();
  m["scheduler"] = planned_steps_override_ > 0
                       ? Json::UInt64(planned_steps_override_)
                       : config_["planned_steps"];
  if (extra_meta && !extra_meta->isNull())
    m["session"] = *extra_meta;
  {
    std::ofstream f(dir + ".tmp/checkpoint.json");
    f << m;
    if (!f)
      throw std::runtime_error("checkpoint metadata write failed");
  }
  std::filesystem::rename(dir + ".tmp", dir);
}
void Trainer::resume(const std::string &dir, uint64_t &step, int &epoch,
                     uint64_t &row, float *initial, size_t states,
                     Json::Value *out_extra_meta) {
  Json::Value m;
  std::ifstream f(dir + "/checkpoint.json");
  if (!f)
    throw std::runtime_error("resume requires a training checkpoint directory");
  f >> m;
  const bool version_ok = m["format_version"].isInt() &&
                          (m["format_version"].asInt() == 1 ||
                           m["format_version"].asInt() == 2);
  if (m["kind"] !=
          (nora_ ? "nora_training_checkpoint" : "miss_training_checkpoint") ||
      !version_ok || m["config"]["training_dtype"] != "bfloat16" ||
      !checkpoint_config_matches(m["config"], config_))
    throw std::runtime_error(
        "resume requires a matching BF16 training checkpoint/config");
  if (m["tensor_digest"].asString() != fingerprint_file(dir + "/training.pth"))
    throw std::runtime_error("checkpoint digest mismatch");
  std::mt19937_64 rng;
  std::istringstream rs(m["rng"].asString());
  if (!(rs >> rng))
    throw std::runtime_error("invalid RNG state");
  auto a = llm_infer::PthArchive::open(dir + "/training.pth", true);
  if (!a.ok())
    throw std::runtime_error(a.status().message());
  auto records = llm_infer::parse_pth_tensor_records(a.value());
  if (!records.ok())
    throw std::runtime_error(records.status().message());
  if (records.value().size() != targets_.size() * (nora_ ? 8 : 4) + native_.size()*8 + 1)
    throw std::runtime_error("checkpoint tensor count");
  auto load = [&](const std::string &n, float *p, std::vector<int64_t> shape) {
    const llm_infer::TensorRecord *r = nullptr;
    for (const auto &t : records.value())
      if (t.name == n) {
        if (r)
          throw std::runtime_error("duplicate checkpoint tensor");
        r = &t;
      }
    if (!r || r->shape != shape || r->dtype != llm_infer::TensorDType::kFloat32)
      throw std::runtime_error("checkpoint tensor mismatch: " + n);
    auto d = llm_infer::load_tensor_select(a.value(), *r, false, false, true);
    if (!d.ok())
      throw std::runtime_error(d.status().message());
    for (float x : d.value().values)
      if (!std::isfinite(x))
        throw std::runtime_error("nonfinite checkpoint");
    check(cudaMemcpyAsync(p, d.value().values.data(),
                          d.value().values.size() * 4, cudaMemcpyHostToDevice,
                          stream_));
    check(cudaStreamSynchronize(stream_));
  };
  for (const auto &t : targets_)
    for (const auto &p :
         std::vector<std::pair<std::string, float *>>{{"master", master_.p},
                                                      {"gradient", gradient_.p},
                                                      {"adam_m", m_.p},
                                                      {"adam_v", v_.p}})
      rwkv_adapter_detail::components(
          t, nora_, target_names,
          [&](const std::string &name, int rows, int cols, size_t offset) {
            load(name + "." + p.first, p.second + offset, {rows, cols});
          });
  for (const auto &g : native_)
    for (const auto &p : std::vector<std::pair<std::string, float *>>{
             {"master", master_.p}, {"gradient", gradient_.p},
             {"adam_m", m_.p}, {"adam_v", v_.p}}) {
      size_t n = size_t(g.channels)*g.rank;
      load(g.name+"1."+p.first, p.second+g.offset, {g.channels,g.rank});
      load(g.name+"2."+p.first, p.second+g.offset+n, {g.rank,g.channels});
    }
  load("initial_state", initial, {int64_t(states)});
  if (nora_ && a_init_sample_layer_ >= 0 && !a_init_sample_.empty()) {
    for (const auto &t : targets_) {
      if (t.layer == a_init_sample_layer_ && t.target == 1 &&
          size_t(t.rank) * t.in == a_init_sample_.size()) {
        check(cudaMemcpyAsync(a_init_sample_.data(), master_.p + t.a_offset,
                              a_init_sample_.size() * 4,
                              cudaMemcpyDeviceToHost, stream_));
        check(cudaStreamSynchronize(stream_));
        break;
      }
    }
  }
  sync_forward_weights();
  if (m.isMember("scheduler") && m["scheduler"].isUInt64() &&
      m["scheduler"].asUInt64() > 0) {
    planned_steps_override_ = m["scheduler"].asUInt64();
  } else {
    planned_steps_override_ = 0;
  }
  step = m["step"].asUInt64();
  epoch = m["epoch"].asInt();
  row = m["row"].asUInt64();
  if (out_extra_meta)
    *out_extra_meta = m.isMember("session") ? m["session"] : Json::Value();
}
void Trainer::export_adapter(const std::string &dir) {
  std::vector<uint16_t> data(forward_.n);
  check(cudaMemcpyAsync(data.data(), forward_.p, data.size() * 2,
                        cudaMemcpyDeviceToHost, stream_));
  check(cudaStreamSynchronize(stream_));
  Json::Value m;
  if (nora_)
    m["method"] = "nora";
  m["dtype"] = "bfloat16";
  m["rank"] = rank_;
  m["alpha"] = alpha_;
  m["scale"] = alpha_ / rank_;
  m["base_fingerprint"] = config_["base_fingerprint"];
  if (!native_.empty()) {
    const std::string patch_path = dir + ".patch.pth";
    if (std::filesystem::exists(dir) || std::filesystem::exists(patch_path))
      throw std::runtime_error("weight patch export destination already exists");
    std::vector<llm_infer::WriteTensor> ts;
    for (const auto &g : native_) {
      const size_t n = size_t(g.channels)*g.rank;
      for (int j=0;j<2;++j) {
        llm_infer::WriteTensor t{g.name+std::to_string(j+1),
          {j ? g.rank : g.channels, j ? g.channels : g.rank}, false, {}, true};
        auto *start = reinterpret_cast<const uint8_t *>(data.data()+g.offset+j*n);
        t.data.assign(start,start+2*n);
        ts.push_back(std::move(t));
      }
    }
    llm_infer::write_pth(patch_path, ts);
    data.resize(native_.front().offset);
    m["patch_sha256"] = fingerprint_file(patch_path);
  }
  save_adapter_pth(dir, m, targets_, data);
}
} // namespace rwkv_bf16_miss
