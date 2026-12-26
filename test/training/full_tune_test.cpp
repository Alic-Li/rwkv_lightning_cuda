#include "rwkv/bf16_training/full_trainer.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("full_tune_test failed: ") + msg);
}

std::string make_tiny_pth(const std::filesystem::path &dir) {
  const int L = 2, C = 64, F = 128, V = 128, R = 16;
  std::vector<llm_infer::WriteTensor> ts;
  auto add = [&](const std::string &name, std::vector<int> shape, float val) {
    std::size_t n = 1;
    for (int d : shape)
      n *= static_cast<std::size_t>(d);
    llm_infer::WriteTensor t{name, shape, false, {}, true};
    t.data.resize(n * 2);
    const bf16 b = ::to_bf16(val);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    for (std::size_t i = 0; i < n; ++i) {
      t.data[2 * i] = static_cast<std::uint8_t>(bits & 0xffu);
      t.data[2 * i + 1] = static_cast<std::uint8_t>(bits >> 8);
    }
    ts.push_back(std::move(t));
  };
  add("emb.weight", {V, C}, 0.05f);
  add("head.weight", {V, C}, 0.02f);
  add("ln_out.weight", {C}, 1.0f);
  add("ln_out.bias", {C}, 0.0f);
  for (int l = 0; l < L; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    if (l == 0) {
      add(p + "ln0.weight", {C}, 1.0f);
      add(p + "ln0.bias", {C}, 0.0f);
    }
    add(p + "ln1.weight", {C}, 1.0f);
    add(p + "ln1.bias", {C}, 0.0f);
    add(p + "ln2.weight", {C}, 1.0f);
    add(p + "ln2.bias", {C}, 0.0f);
    for (const char *m : {"x_r", "x_w", "x_k", "x_v", "x_a", "x_g"})
      add(p + "att." + m, {1, 1, C}, 0.5f);
    for (const char *m : {"receptance", "key", "value", "output"})
      add(p + "att." + m + ".weight", {C, C}, 0.03f);
    for (const char *g : {"w", "a", "g"}) {
      add(p + "att." + g + "1", {C, R}, 0.02f);
      add(p + "att." + g + "2", {R, C}, 0.02f);
    }
    add(p + "att.w0", {1, 1, C}, 0.0f);
    add(p + "att.a0", {1, 1, C}, 0.0f);
    if (l > 0) {
      add(p + "att.v0", {1, 1, C}, 0.0f);
      add(p + "att.v1", {C, R}, 0.02f);
      add(p + "att.v2", {R, C}, 0.02f);
    }
    add(p + "att.k_k", {1, 1, C}, 1.0f);
    add(p + "att.k_a", {1, 1, C}, 1.0f);
    add(p + "att.r_k", {1, 64}, 0.1f);
    add(p + "att.ln_x.weight", {C}, 1.0f);
    add(p + "att.ln_x.bias", {C}, 0.0f);
    add(p + "ffn.x_k", {1, 1, C}, 0.5f);
    add(p + "ffn.key.weight", {F, C}, 0.02f);
    add(p + "ffn.value.weight", {C, F}, 0.02f);
  }
  const auto out = dir / "tiny_sharding.pth";
  llm_infer::write_pth(out.string(), ts);
  return out.string();
}

void test_zero1_8rank_partition(const std::string &model_path) {
  constexpr int kWorld = 8;
  cudaStream_t stream = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
  std::map<std::string, std::size_t> owned_counts;
  std::size_t expected_total = 0;
  std::size_t sum_shards = 0;
  for (int r = 0; r < kWorld; ++r) {
    rwkv_bf16_training::Model model(model_path, /*keep_gpu_emb=*/true);
    auto view = model.state_tuning_model_view();
    rwkv_bf16_training::FullTrainerConfig cfg;
    cfg.dp_rank = r;
    cfg.dp_world_size = kWorld;
    cfg.w0_lr_scale = 0.1f;
    cfg.ln0_lr_scale = 0.2f;
    cfg.weight_decay = 0.01f;
    Json::Value meta(Json::objectValue);
    meta["training_dtype"] = "bfloat16";
    rwkv_bf16_training::FullTrainer trainer(model, view, cfg, meta, stream);
    if (r == 0)
      expected_total = trainer.total_params();
    require(trainer.total_params() == expected_total, "consistent total_params");
    sum_shards += trainer.total_shard_elems();
    for (const auto &s : trainer.slices()) {
      const auto &g = trainer.groups()[s.group_idx];
      const std::size_t lo = std::max(s.offset, g.owned_begin);
      const std::size_t hi = std::min(s.offset + s.numel, g.owned_end);
      if (lo < hi)
        owned_counts[s.name] += (hi - lo);
      if (s.name.find(".att.w0") != std::string::npos) {
        require(std::abs(s.lr_scale - 0.1f) < 1e-6f && !s.use_weight_decay,
                "w0 differential LR/WD");
      } else if (s.name == "emb.weight" ||
                 s.name.rfind("blocks.0.ln0.", 0) == 0) {
        require(std::abs(s.lr_scale - 0.2f) < 1e-6f && !s.use_weight_decay,
                "ln0/emb differential LR/WD");
      } else if (s.name.rfind("blocks.0.att.ln_x.", 0) == 0) {
        require(std::abs(s.lr_scale - 1.0f) < 1e-6f && !s.use_weight_decay,
                "block0 att.ln_x uncoupled from ln0_lr_scale");
      } else if (s.name == "blocks.0.att.receptance.weight" ||
                 s.name == "head.weight" ||
                 s.name.find("ffn.key.weight") != std::string::npos ||
                 s.name.find("ffn.value.weight") != std::string::npos) {
        require(std::abs(s.lr_scale - 1.0f) < 1e-6f && s.use_weight_decay,
                "2D weight decay");
      }
    }
    if (r == 0)
      require(sum_shards * kWorld == trainer.total_padded_elems(),
              "exact padded_elems == world * shard_elems");
  }
  std::size_t total_covered = 0;
  for (const auto &[name, cnt] : owned_counts) {
    require(cnt > 0, "slice covered");
    total_covered += cnt;
  }
  require(total_covered == expected_total,
          "8-rank ZeRO-1 shards cover 100% of parameters with 0 gaps/overlaps");
  cudaStreamDestroy(stream);
  std::cout << "[PASS] 8-rank ZeRO-1 partition covers " << total_covered
            << " params exactly with differential LR/WD\n";
}

} // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    std::cout << "SKIP: no CUDA device\n";
    return 77;
  }
  const auto tmp =
      std::filesystem::temp_directory_path() / "rwkv_full_tune_unit_test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);
  try {
    const auto pth = make_tiny_pth(tmp);
    test_zero1_8rank_partition(pth);
  } catch (...) {
    std::filesystem::remove_all(tmp);
    throw;
  }
  std::filesystem::remove_all(tmp);
  return 0;
}
