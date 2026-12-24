#include "server.hpp"
#include "rwkv/bf16_training/anchor_opd.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/inference/prefix_cache_pool.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/inference/text_stop_matcher.hpp"
#include "rwkv/inference/utf8.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/version.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <unordered_map>
#ifdef RWKV_NCCL_DP
#include "../training/nccl_dp.hpp"
#endif
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <json/json.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#else
#include <drogon/drogon.h>
#endif
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace rwkv_online_rl {
namespace {
using namespace rwkv_bf16_training;
using Clock = std::chrono::steady_clock;
struct HttpError : std::runtime_error {
  int status;
  HttpError(int code, const std::string &s)
      : std::runtime_error(s), status(code) {}
};
void require(bool value, const std::string &s) {
  if (!value)
    throw HttpError(400, s);
}
int number(const Json::Value &v, const char *key, int fallback, int low,
           int high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isInt(), std::string(key) + " must be an integer");
  int n = v[key].asInt();
  require(n >= low && n <= high, std::string(key) + " out of range");
  return n;
}
float real(const Json::Value &v, const char *key, float fallback, float low,
           float high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isNumeric(), std::string(key) + " must be numeric");
  float f = v[key].asFloat();
  require(std::isfinite(f) && f >= low && f <= high,
          std::string(key) + " out of range");
  return f;
}
bool flag(const Json::Value &v, const char *key, bool fallback) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isBool(), std::string(key) + " must be boolean");
  return v[key].asBool();
}
std::vector<std::string> text_stops(const Json::Value &value) {
  Json::Value list = value;
  if (value.isString()) {
    list = Json::Value(Json::arrayValue);
    list.append(value);
  }
  require(list.isArray() && list.size() <= 16,
          "stop must be a string or an array of at most 16 strings");
  std::vector<std::string> result;
  for (const auto &s : list) {
    require(s.isString() && !s.asString().empty() &&
                s.asString().size() <= 256,
            "each stop string must be 1..256 bytes");
    result.push_back(s.asString());
  }
  return result;
}
constexpr int kOnlineRlPinnedRows = 512;
constexpr int kOnlineRlHipTileRows = 32;

struct Options {
  std::string model, adapter, state, resume, host = "127.0.0.1",
                                             output = "online-rl-output";
  std::string role = "colocated"; // colocated | actor | learner
  std::string weights_shm;        // optional /dev/shm path for fast delta sync
#ifdef RWKV_NCCL_DP
  std::string devices;
#endif
  std::string vocab = RWKV_STATE_TUNE_DEFAULT_VOCAB, targets = "all";
  std::string gemm_mode = "bf16";
  std::string lora_init = "ortho";
  std::vector<std::string> stop = {"</tool_call>", "</answer>", "\n\nUser:"};
  int port = 8848, chunk = 64, ctx = 4096, batch = 32, versions = 2,
      rank = 16, max_tokens = 1024, micro_bsz = 1, max_policy_lag = 0;
  rwkv7_server::PrefixCacheCapacity cache_capacity;
  float alpha = 16;
  float lr_a_mult = 2.0f;
  float adam_eps = 1.0e-10f;
  float max_grad_norm = 1.0f;
  bool rank_set = false, alpha_set = false, targets_set = false,
       lora_init_set = false, lr_a_mult_set = false, adam_eps_set = false,
       continuous_batching = false;
  float ppo_clip_low = 0.0f, ppo_clip_high = 0.0f, ppo_dual_clip = 3.0f,
        tis_cap = 0.0f;
  float kl_beta = 0.0f, kl_exp_cap = 10.0f;
  AnchorOpdConfig opd;
};
Options parse(int argc, char **argv, bool miss, bool nora) {
  Options o;
  if (!miss)
    o.port = 8849;
  if (nora)
    o.port = 8850;
  if (const char *env = std::getenv("RWKV_MAX_GRAD_NORM"); env && *env) {
    size_t used = 0;
    float n = std::stof(env, &used);
    if (used != std::string(env).size() || !std::isfinite(n) || n < 0.0f)
      throw std::invalid_argument("invalid RWKV_MAX_GRAD_NORM");
    o.max_grad_norm = n;
  }
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " --model MODEL.pth [--adapter ADAPTER.pth] [--state STATE.pth]\n"
#ifdef RWKV_NCCL_DP
             "  [--devices 0,1,... (per-rank HTTP port = port + rank)]\n"
#endif
             "  --host 127.0.0.1 --port "
          << o.port
          << " --chunk 64 --ctx 4096 --max-batch 32\n"
             "  --micro-bsz 1 (train samples packed per pass without padding;\n"
             "    learner activation memory scales with micro-bsz * chunk)\n"
             "  --prefix-cache-capacity vram:0G,ram:2G --keep-versions 2 --output online-rl-output\n"
             "  learning_rate is required in every POST /v1/train request\n"
             "  --gemm-mode bf16|auto|strict (default: bf16 pinned Tensor Cores; auto = dynamic)\n"
             "  --role colocated|actor|learner (default: colocated; actor/learner splits GPUs)\n"
             "  --max-policy-lag INT (allow stale rollouts up to N steps behind learner, default 0)\n"
             "  --weights-shm PATH (optional /dev/shm binary file for millisecond delta weight sync)\n"
             "  --continuous-batching (merge concurrent /v1/completions dynamically; auto-on in actor)\n"
             "  --ppo-clip-low FLOAT --ppo-clip-high FLOAT --ppo-dual-clip FLOAT (default 3.0; 0 disables)\n"
             "  --tis-cap FLOAT (off-policy IS/PPO/GRPO)\n"
             "  --kl-beta FLOAT --kl-exp-cap FLOAT (exact Schulman k3 KL penalty when ref_logprobs given)\n"
             "  --opd-lambda FLOAT (default 0; e.g. 0.35 enables native RWKV-AnchorOPD modulation)\n"
             "  --opd-z-clip FLOAT --opd-min-std FLOAT --opd-min-factor FLOAT --opd-max-factor FLOAT\n"
             "  --opd-pmi-clip FLOAT --opd-min-class-tokens INT [--opd-no-class-wise]\n"
             "  --max-grad-norm FLOAT (global FP32 L2 gradient clip, default 1.0; 0 disables; or RWKV_MAX_GRAD_NORM)\n"
             "  --max-tokens 1024 (generation safety cap, not a target length)\n"
             "  --stop JSON (default: [\"</tool_call>\",\"</answer>\",\"\\n\\nUser:\"])\n"
             "  --vocab PATH --rank 16 --alpha 16 --targets all (inferred from "
             "cold adapter)\n"
             "  --version, -v prints the version and exits\n";
      if (nora)
        std::cout << "  NoRA-init: zero B; trains A and B. alpha must equal rank.\n"
                  << "  --lora-init ortho|scaled|paper (default: ortho; inferred on --resume)\n"
                  << "  --lr-a-mult FLOAT (default: 2.0 for ortho/scaled, 1.0 for paper; 0 freezes A)\n"
                  << "  --adam-eps FLOAT (default: 1e-10 for ortho/scaled, 1e-8 for paper)\n";
      std::exit(0);
    }
    if (rwkv::is_version_flag(key))
      std::exit(rwkv::print_version(
#ifdef RWKV_NCCL_DP
          nora   ? "rwkv_nora_tune_server_dp"
          : miss ? "rwkv_miss_tune_server_dp"
                 : "rwkv_state_tune_server_dp"
#else
          nora   ? "rwkv_nora_tune_server"
          : miss ? "rwkv_miss_tune_server"
                 : "rwkv_state_tune_server"
#endif
          ));
    if (key == "--lr")
      throw std::invalid_argument(
          "--lr was removed; send learning_rate in every POST /v1/train request");
    if (key == "--continuous-batching") {
      o.continuous_batching = true;
      continue;
    }
    if (key == "--opd-no-class-wise") {
      o.opd.class_wise = false;
      continue;
    }
    if (++i >= argc)
      throw std::invalid_argument("missing value for " + key);
    std::string v = argv[i];
    auto integer = [&] {
      size_t used = 0;
      int n = std::stoi(v, &used);
      if (used != v.size())
        throw std::invalid_argument(key);
      return n;
    };
    auto floating = [&] {
      size_t used = 0;
      float n = std::stof(v, &used);
      if (used != v.size() || !std::isfinite(n))
        throw std::invalid_argument(key);
      return n;
    };
    if (key == "--model")
      o.model = v;
    else if (key == "--adapter")
      o.adapter = v;
    else if (key == "--state")
      o.state = v;
    else if (key == "--resume")
      o.resume = v;
    else if (key == "--vocab")
      o.vocab = v;
#ifdef RWKV_NCCL_DP
    else if (key == "--devices")
      o.devices = v;
#endif
    else if (key == "--host")
      o.host = v;
    else if (key == "--output")
      o.output = v;
    else if (key == "--gemm-mode")
      o.gemm_mode = v;
    else if (key == "--role")
      o.role = v;
    else if (key == "--weights-shm")
      o.weights_shm = v;
    else if (key == "--max-policy-lag")
      o.max_policy_lag = integer();
    else if (key == "--ppo-clip-low")
      o.ppo_clip_low = floating();
    else if (key == "--ppo-clip-high")
      o.ppo_clip_high = floating();
    else if (key == "--ppo-dual-clip")
      o.ppo_dual_clip = floating();
    else if (key == "--tis-cap")
      o.tis_cap = floating();
    else if (key == "--kl-beta")
      o.kl_beta = floating();
    else if (key == "--kl-exp-cap")
      o.kl_exp_cap = floating();
    else if (key == "--opd-lambda")
      o.opd.lambda = floating();
    else if (key == "--opd-z-clip")
      o.opd.z_clip = floating();
    else if (key == "--opd-min-std")
      o.opd.min_std = floating();
    else if (key == "--opd-min-factor")
      o.opd.min_factor = floating();
    else if (key == "--opd-max-factor")
      o.opd.max_factor = floating();
    else if (key == "--opd-pmi-clip")
      o.opd.pmi_clip = floating();
    else if (key == "--opd-min-class-tokens")
      o.opd.min_class_tokens = integer();
    else if (key == "--max-grad-norm")
      o.max_grad_norm = floating();
    else if (key == "--max-tokens")
      o.max_tokens = integer();
    else if (key == "--stop") {
      Json::Value stops;
      std::istringstream input(v);
      if (!(input >> stops))
        throw std::invalid_argument("--stop requires JSON strings");
      o.stop = text_stops(stops);
    }
    else if (key == "--port")
      o.port = integer();
    else if (key == "--chunk")
      o.chunk = integer();
    else if (key == "--ctx")
      o.ctx = integer();
    else if (key == "--max-batch")
      o.batch = integer();
    else if (key == "--micro-bsz")
      o.micro_bsz = integer();
    else if (key == "--prefix-cache-capacity")
      o.cache_capacity = rwkv7_server::parse_prefix_cache_capacity(v);
    else if (key == "--keep-versions")
      o.versions = integer();
    else if (key == "--rank") {
      o.rank = integer();
      o.rank_set = true;
    } else if (key == "--alpha") {
      o.alpha = floating();
      o.alpha_set = true;
    } else if (key == "--targets") {
      o.targets = v;
      o.targets_set = true;
    } else if (key == "--lora-init") {
      if (!nora)
        throw std::invalid_argument("--lora-init is only valid in NoRA mode");
      o.lora_init = v;
      o.lora_init_set = true;
    } else if (key == "--lr-a-mult") {
      if (!nora)
        throw std::invalid_argument("--lr-a-mult is only valid in NoRA mode");
      o.lr_a_mult = floating();
      o.lr_a_mult_set = true;
    } else if (key == "--adam-eps") {
      if (!nora)
        throw std::invalid_argument("--adam-eps is only valid in NoRA mode");
      o.adam_eps = floating();
      o.adam_eps_set = true;
    } else
      throw std::invalid_argument("unknown option: " + key);
  }
  if (const char *env = std::getenv("RWKV_RL_CONTINUOUS_BATCH");
      env && *env) {
    const std::string val(env);
    if (val == "1" || val == "true" || val == "on")
      o.continuous_batching = true;
  }
  if (o.role == "actor")
    o.continuous_batching = true;
  if (o.max_policy_lag > 0 && o.versions < o.max_policy_lag + 2)
    o.versions = std::min(32, o.max_policy_lag + 2);
  if (o.model.empty() || o.port < 1 || o.port > 65535 || o.chunk < 1 ||
      o.ctx < 2 || o.chunk > o.ctx || o.chunk > 65535 || o.ctx > 1048576 ||
      o.batch < 1 || o.batch > 1024 || o.micro_bsz < 1 ||
      int64_t(o.chunk) * o.micro_bsz > 65535 || o.versions < 1 ||
      o.versions > 32 || o.rank < 1 || o.rank > 1024 ||
      (o.gemm_mode != "bf16" && o.gemm_mode != "auto" && o.gemm_mode != "strict") ||
      (o.role != "colocated" && o.role != "actor" && o.role != "learner") ||
      o.max_policy_lag < 0 || o.max_policy_lag > 30 ||
      o.ppo_clip_low < 0.0f || o.ppo_clip_low >= 1.0f ||
      o.ppo_clip_high < 0.0f ||
      (o.ppo_dual_clip != 0.0f && o.ppo_dual_clip <= 1.0f) ||
      o.tis_cap < 0.0f ||
      o.kl_beta < 0.0f || o.kl_exp_cap < 1.0f ||
      o.max_tokens < 1 || o.max_tokens > 1048576 || o.max_grad_norm < 0.0f)
    throw std::invalid_argument(
        "invalid model/port/chunk/ctx/batch/micro-bsz/versions/rank/gemm-mode/role/lag/max-tokens/max-grad-norm");
  o.opd.validate();
  if (!o.alpha_set)
    o.alpha = float(o.rank);
  if (nora) {
    if (o.lora_init != "ortho" && o.lora_init != "scaled" &&
        o.lora_init != "paper")
      throw std::invalid_argument(
          "lora-init must be ortho, scaled, or paper");
    if (!o.lr_a_mult_set)
      o.lr_a_mult = (o.lora_init == "paper") ? 1.0f : 2.0f;
    if (!o.adam_eps_set)
      o.adam_eps = (o.lora_init == "paper") ? 1.0e-8f : 1.0e-10f;
    if (o.lr_a_mult < 0.0f)
      throw std::invalid_argument("lr-a-mult must be non-negative");
    if (o.adam_eps <= 0.0f)
      throw std::invalid_argument("adam-eps must be positive");
  }
  if (nora && o.alpha_set &&
      (o.rank_set || (o.adapter.empty() && o.resume.empty())) &&
      o.alpha != o.rank)
    throw std::invalid_argument("NoRA requires alpha/rank = 1");
  return o;
}
struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    gpu_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
              "RL stream");
  }
  ~Stream() { rwkv_gpu::check_cleanup(cudaStreamDestroy(value), "cudaStreamDestroy"); }
};
template <class T>
std::vector<T> download(const DeviceBuffer<T> &d, cudaStream_t s) {
  std::vector<T> h(d.n);
  gpu_check(cudaMemcpyAsync(h.data(), d.p, d.n * sizeof(T),
                            cudaMemcpyDeviceToHost, s),
            "download snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot ready");
  return h;
}
template <class T>
void upload(DeviceBuffer<T> &d, const std::vector<T> &h, cudaStream_t s) {
  d.resize(h.size(), "upload snapshot");
  gpu_check(cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(T),
                            cudaMemcpyHostToDevice, s),
            "upload snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot uploaded");
}
struct Policy {
  std::string version, directory;
  uint64_t step = 0;
  FrozenModelView view;
  DeviceBuffer<float> initial;
  DeviceBuffer<bf16> adapter;
  bool cache_enabled = true;
};
struct WeightBlobHeader {
  static constexpr uint64_t kMagic = 0x52574B56524C5731ULL; // "RWKVRLW1"
  uint64_t magic = kMagic;
  uint64_t version_seq = 0;
  uint64_t step = 0;
  uint64_t initial_elems = 0;
  uint64_t adapter_elems = 0;
  uint64_t reserved = 0;
  char version_str[64]{};
};
struct Sample {
  std::vector<int> tokens;
  std::vector<float> weights;
  std::vector<TokenRlMeta> rl_meta;
  bool has_rl_meta = false;
  std::string episode_id;
  std::vector<float> teacher_pmi;
  std::vector<int> token_classes;
  bool has_opd = false;
  bool has_token_classes = false;
  float temperature;
};
// Stop conditions of one completions request. A row stops on the token that
// completes a match; that token stays in tokens/logprobs and the cache.
struct StopRules {
  std::set<int> ids;
  std::vector<std::vector<int>> sequences;
  std::vector<std::string> strings;
};
// One prompt of a completions request, decoded in its own BatchDecoder row.
struct Rollout {
  std::vector<int> prompt, generated;
  std::vector<int64_t> prefix;
  std::vector<float> logprobs;
  std::string stop_tail; // same bounded byte suffix as the inference engine
  std::mt19937_64 rng;
  size_t cached = 0;
  int limit = 0;
  bool active = true;
  std::string finish = "length";
  Json::Value matched;
  int next = 0;
  float next_logprob = 0;
  uint64_t weight_epoch = 0;
  std::string policy_version;
};
std::pair<int, float> sample(const float *logits, int vocab, float temperature,
                             std::mt19937_64 &rng) {
  float maximum = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite rollout logits");
    if (v > maximum)
      maximum = v;
  }
  thread_local std::vector<double> cdf;
  if (static_cast<int>(cdf.size()) != vocab)
    cdf.resize(vocab);
  const float inv_t = 1.0f / temperature;
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) {
    sum += std::exp(double(logits[i] - maximum) * inv_t);
    cdf[i] = sum;
  }
  const double target = std::generate_canonical<double, 53>(rng) * sum;
  auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
  int id = it == cdf.end() ? (vocab - 1) : int(it - cdf.begin());
  float logprob =
      float(double(logits[id] - maximum) * inv_t - std::log(sum));
  return {id, logprob};
}
[[maybe_unused]] std::pair<int, float> sample_bf16(const bf16 *logits, int vocab,
                                  float temperature, std::mt19937_64 &rng) {
  float maximum = -std::numeric_limits<float>::infinity();
  thread_local std::vector<float> f32;
  if (static_cast<int>(f32.size()) != vocab)
    f32.resize(vocab);
  for (int i = 0; i < vocab; ++i) {
    const float v = to_float(logits[i]);
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite rollout logits");
    f32[i] = v;
    if (v > maximum)
      maximum = v;
  }
  return sample(f32.data(), vocab, temperature, rng);
}
// Runs f(0..n-1) on up to hardware_concurrency threads; rethrows the first
// exception after all threads finish. f must only touch its own index.
template <class F> void parallel_for(size_t n, const F &f) {
  const size_t workers =
      std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  auto work = [&] {
    for (size_t i; (i = next++) < n;) {
      try {
        f(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
          error = std::current_exception();
      }
    }
  };
  std::vector<std::thread> pool;
  for (size_t w = 1; w < workers; ++w)
    pool.emplace_back(work);
  work();
  for (auto &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

class Runtime {
  Options o_;
  bool miss_, nora_;
#ifdef RWKV_NCCL_DP
  rwkv_dp::Group *dp_ = nullptr;
#endif
  // Exactly one Model owns all backbone allocations. Views only borrow them.
  Model model_;
  Stream stream_;
  FrozenModelView learner_;
  DeviceBuffer<float> initial_, gradient_, adam_m_, adam_v_;
  DeviceBuffer<bf16> fixed_adapter_;
  std::shared_ptr<const rwkv7_miss::Package> fixed_package_;
  std::unique_ptr<rwkv_bf16_miss::Trainer> trainer_;
  std::unique_ptr<Executor> actor_exec_, learner_exec_;
  // Batched decode rows of the current completions request size; rebuilt only
  // when a request has a different number of prompts.
  FrozenModelView actor_view_;
  // Fixed-address mirror of the active rollout policy so BatchDecoder CUDA
  // Graphs never need re-capture across publish() or /v1/weights/sync updates.
  DeviceBuffer<float> active_initial_;
  DeviceBuffer<bf16> active_adapter_;
  FrozenModelView active_view_;
  std::vector<rwkv_bf16_miss::HostTensor> actor_adapter_targets_;
  size_t adapter_elems_ = 0;
  uint8_t *pinned_weights_ = nullptr;
  size_t pinned_weights_bytes_ = 0;
  std::unique_ptr<BatchDecoder> decoder_;
  rwkv7_server::TrieTokenizer tokenizer_;
  std::unique_ptr<rwkv7_server::PrefixCachePool> cache_;
  std::deque<std::shared_ptr<Policy>> policies_;
  // Startup policy; never retired, so clients can score against it (KL).
  std::shared_ptr<Policy> reference_;
  std::string run_id_ = rwkv7_miss::new_runtime_identity();
  uint64_t step_ = 0, version_ = 0, active_weight_epoch_ = 0;

  bool is_actor_only() const { return o_.role == "actor"; }
  bool is_learner_only() const { return o_.role == "learner"; }
  void ensure_pinned_weights(size_t bytes) {
    if (pinned_weights_bytes_ >= bytes)
      return;
    if (pinned_weights_) {
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_weights_), "cudaFreeHost");
      pinned_weights_ = nullptr;
      pinned_weights_bytes_ = 0;
    }
    gpu_check(cudaHostAlloc(reinterpret_cast<void **>(&pinned_weights_), bytes,
                            cudaHostAllocDefault),
              "alloc pinned weight sync staging");
    pinned_weights_bytes_ = bytes;
  }
  void sync_active_policy_inplace() {
    if (is_learner_only())
      return;
    if (active_initial_.n == initial_.n)
      copy(active_initial_.p, initial_.p, initial_.n * sizeof(float));
    if (trainer_ && adapter_elems_ > 0 && active_adapter_.n == adapter_elems_)
      copy(active_adapter_.p, trainer_->forward_data(),
           adapter_elems_ * sizeof(bf16));
    sync();
    ++active_weight_epoch_;
  }
  size_t write_weights_shm_file(const std::string &path) {
    const auto &cur = *policies_.back();
    const size_t init_bytes = initial_.n * sizeof(float);
    const size_t adap_bytes = adapter_elems_ * sizeof(bf16);
    const size_t total_bytes = sizeof(WeightBlobHeader) + init_bytes + adap_bytes;
    ensure_pinned_weights(total_bytes);
    WeightBlobHeader hdr{};
    hdr.magic = WeightBlobHeader::kMagic;
    hdr.version_seq = version_;
    hdr.step = step_;
    hdr.initial_elems = initial_.n;
    hdr.adapter_elems = adapter_elems_;
    std::snprintf(hdr.version_str, sizeof(hdr.version_str), "%s",
                  cur.version.c_str());
    std::memcpy(pinned_weights_, &hdr, sizeof(hdr));
    gpu_check(cudaMemcpyAsync(pinned_weights_ + sizeof(hdr), initial_.p,
                              init_bytes, cudaMemcpyDeviceToHost,
                              stream_.value),
              "D2H initial state for shm sync");
    if (adap_bytes > 0) {
      const bf16 *src = trainer_ ? trainer_->forward_data() : active_adapter_.p;
      gpu_check(cudaMemcpyAsync(pinned_weights_ + sizeof(hdr) + init_bytes, src,
                                adap_bytes, cudaMemcpyDeviceToHost,
                                stream_.value),
                "D2H adapter weights for shm sync");
    }
    sync();
    const std::string tmp =
        path + ".tmp." +
        std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f)
      throw std::runtime_error("failed to open weight shm temp file: " + tmp);
    f.write(reinterpret_cast<const char *>(pinned_weights_),
            static_cast<std::streamsize>(total_bytes));
    f.close();
    if (!f)
      throw std::runtime_error("failed to write weight shm file: " + tmp);
    std::filesystem::rename(tmp, path);
    return total_bytes;
  }
  size_t read_weights_shm_file(const std::string &path) {
    if (is_learner_only())
      throw HttpError(400, "weights/sync import is disabled in learner role");
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
      throw HttpError(400, "failed to open weight shm file: " + path);
    const auto sz = f.tellg();
    if (sz < static_cast<std::streamoff>(sizeof(WeightBlobHeader)))
      throw HttpError(400, "weight shm file too small");
    const size_t total_bytes = static_cast<size_t>(sz);
    ensure_pinned_weights(total_bytes);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char *>(pinned_weights_),
           static_cast<std::streamsize>(total_bytes));
    if (!f)
      throw std::runtime_error("failed to read weight shm file: " + path);
    WeightBlobHeader hdr{};
    std::memcpy(&hdr, pinned_weights_, sizeof(hdr));
    if (hdr.magic != WeightBlobHeader::kMagic)
      throw HttpError(400, "invalid weight shm magic");
    if (hdr.initial_elems != active_initial_.n ||
        hdr.adapter_elems != adapter_elems_)
      throw HttpError(400, "weight shm tensor shape mismatch");
    const size_t init_bytes = active_initial_.n * sizeof(float);
    const size_t adap_bytes = adapter_elems_ * sizeof(bf16);
    if (total_bytes != sizeof(hdr) + init_bytes + adap_bytes)
      throw HttpError(400, "weight shm payload length mismatch");
    // In-place H2D copy into fixed GPU addresses: CUDA Graphs stay 100% valid!
    gpu_check(cudaMemcpyAsync(active_initial_.p, pinned_weights_ + sizeof(hdr),
                              init_bytes, cudaMemcpyHostToDevice,
                              stream_.value),
              "H2D initial state from shm sync");
    if (adap_bytes > 0) {
      gpu_check(cudaMemcpyAsync(active_adapter_.p,
                                pinned_weights_ + sizeof(hdr) + init_bytes,
                                adap_bytes, cudaMemcpyHostToDevice,
                                stream_.value),
                "H2D adapter weights from shm sync");
    }
    sync();
    ++active_weight_epoch_;
    std::string new_ver(hdr.version_str,
                        strnlen(hdr.version_str, sizeof(hdr.version_str)));
    if (new_ver.empty())
      new_ver = run_id_ + ":" + std::to_string(hdr.version_seq);
    const std::string prev_ver =
        policies_.empty() ? std::string{} : policies_.back()->version;
    if (!prev_ver.empty() && prev_ver != new_ver) {
      cache_->erase_identity(prev_ver);
    }
    step_ = hdr.step;
    version_ = hdr.version_seq;
    if (!policies_.empty()) {
      policies_.back()->version = new_ver;
      policies_.back()->step = hdr.step;
      policies_.back()->view = active_view_;
      if (reference_ && reference_->step == 0 && hdr.step == 0 &&
          policies_.size() == 1) {
        reference_->version = new_ver;
      }
    }
    return total_bytes;
  }

  void copy(void *to, const void *from, size_t n) {
    gpu_check(
        cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, stream_.value),
        "copy policy");
  }
  void sync() {
    gpu_check(cudaStreamSynchronize(stream_.value), "RL synchronize");
  }
  std::vector<int> tokens(const Json::Value &v, size_t max) const {
    require(v.isArray() && !v.empty() && v.size() <= max,
            "tokens must be a nonempty bounded array");
    std::vector<int> result;
    result.reserve(v.size());
    for (const auto &t : v) {
      require(t.isInt() && t.asInt() >= 0 && t.asInt() < learner_.vocab,
              "token out of vocabulary");
      result.push_back(t.asInt());
    }
    return result;
  }
  std::shared_ptr<Policy> policy(const Json::Value &r) const {
    if (!r.isMember("policy_version"))
      return policies_.back();
    require(r["policy_version"].isString(), "policy_version must be a string");
    for (const auto &p : policies_)
      if (p->version == r["policy_version"].asString())
        return p;
    if (reference_->version == r["policy_version"].asString())
      return reference_;
    throw HttpError(409, "policy version is unknown or retired");
  }
  std::shared_ptr<Policy> snapshot() {
    auto p = std::make_shared<Policy>();
    p->version = run_id_ + ":" + std::to_string(version_);
    p->step = step_;
    p->view = learner_;
    p->initial.resize(initial_.n, "actor initial state");
    copy(p->initial.p, initial_.p, initial_.n * 4);
    if (trainer_)
      p->adapter = trainer_->snapshot(p->view);
    sync();
    return p;
  }
  // row < 0 caches the actor executor's state, otherwise that decoder row.
  void write_snapshot(unsigned char* slot, bool gpu, const float* logits, int row) {
    const auto& state = actor_exec_->state();
    const auto& shifts = actor_exec_->shifts();
    const size_t state_bytes = state.n * sizeof(float);
    const size_t shift_bytes = shifts.n * sizeof(bf16);
    if (row < 0) {
      sync();
      rwkv7_server::copy_cache_bytes(slot, gpu, state.p, true, state_bytes);
      rwkv7_server::copy_cache_bytes(slot + state_bytes, gpu, shifts.p, true, shift_bytes);
    } else {
      decoder_->copy_snapshot_row(row, slot, slot + state_bytes, gpu);
    }
    rwkv7_server::copy_cache_bytes(slot + state_bytes + shift_bytes, gpu, logits, false,
                                   learner_.vocab * sizeof(float));
    rwkv7_server::check_cache_copy(cudaStreamSynchronize(nullptr));
  }
  void cache_put(Policy &p, const std::vector<int64_t> &prefix,
                 const float *logits, int row = -1) {
    if (p.cache_enabled)
      cache_->put(p.version, prefix, [&](unsigned char* slot, bool gpu) {
        write_snapshot(slot, gpu, logits, row);
      });
  }
  StopRules stop_rules(const Json::Value &r) const {
    StopRules rules;
    const bool numeric = r.isMember("stop_token_ids") ||
                         r.isMember("stop_token_sequences");
    require(!r.isMember("stop") || !numeric,
            "stop and token stop rules are mutually exclusive");
    if (r.isMember("stop_token_ids")) {
      require(r["stop_token_ids"].isArray(), "stop_token_ids must be an array");
      for (const auto &id : r["stop_token_ids"]) {
        require(id.isInt() && id.asInt() >= 0 && id.asInt() < learner_.vocab,
                "invalid stop token");
        rules.ids.insert(id.asInt());
      }
    }
    if (r.isMember("stop_token_sequences")) {
      const auto &list = r["stop_token_sequences"];
      require(list.isArray() && list.size() <= 16,
              "stop_token_sequences must be an array of at most 16 sequences");
      for (const auto &sequence : list) {
        require(sequence.isArray() && !sequence.empty() && sequence.size() <= 64,
                "each stop token sequence must hold 1..64 tokens");
        rules.sequences.push_back(tokens(sequence, 64));
      }
    }
    if (r.isMember("stop"))
      rules.strings = text_stops(r["stop"]);
    else if (!numeric)
      rules.strings = o_.stop;
    return rules;
  }
  // Checks the newest generated token; matches only generated tokens/text.
  bool stopped(const StopRules &rules,
               const rwkv7_server::TextStopMatcher &matcher, Rollout &row) const {
    const int id = row.generated.back();
    if (rules.ids.count(id)) {
      row.matched = id;
      return true;
    }
    for (const auto &sequence : rules.sequences)
      if (row.generated.size() >= sequence.size() &&
          std::equal(sequence.rbegin(), sequence.rend(),
                     row.generated.rbegin())) {
        row.matched = Json::Value(Json::arrayValue);
        for (int t : sequence)
          row.matched.append(t);
        return true;
      }
    // Reuse inference semantics exactly: match only the generated suffix at
    // a token boundary, preserving raw UTF-8 bytes and request order.
    auto matched = matcher.append(row.stop_tail, tokenizer_.decode(id));
    if (!matched.empty()) {
      row.matched = std::move(matched);
      row.stop_tail.clear();
      return true;
    }
    return false;
  }

  // State-mode optimizer checkpoint: the FP32 trainable state, both Adam
  // moments and the step. MiSS mode uses Trainer::checkpoint() instead.
  std::vector<std::pair<const char *, DeviceBuffer<float> *>>
  state_training_tensors() {
    return {{"initial_state", &initial_}, {"adam_m", &adam_m_},
            {"adam_v", &adam_v_}};
  }
  void save_state_training(const std::string &dir) {
    const auto temp = dir + ".tmp";
    if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
      throw HttpError(409, "checkpoint destination exists");
    std::filesystem::create_directories(temp);
    try {
      std::vector<llm_infer::WriteTensor> ts;
      for (auto [name, buffer] : state_training_tensors()) {
        llm_infer::WriteTensor t{name, {int(buffer->n)}, false, {}};
        t.data.resize(buffer->n * 4);
        gpu_check(cudaMemcpyAsync(t.data.data(), buffer->p, buffer->n * 4,
                                  cudaMemcpyDeviceToHost, stream_.value),
                  "download checkpoint");
        sync();
        ts.push_back(std::move(t));
      }
      llm_infer::write_pth(temp + "/training.pth", ts);
      Json::Value m;
      m["kind"] = "online_rl_state_checkpoint";
      m["format_version"] = 1;
      m["step"] = Json::UInt64(step_);
      m["base_fingerprint"] = model_.base_fingerprint();
      m["tensor_digest"] =
          rwkv_bf16_miss::fingerprint_file(temp + "/training.pth");
      std::ofstream f(temp + "/checkpoint.json");
      f << m;
      f.close();
      if (!f)
        throw std::runtime_error("failed to write checkpoint metadata");
      std::filesystem::rename(temp, dir);
    } catch (...) {
      std::filesystem::remove_all(temp);
      throw;
    }
  }
  uint64_t load_state_training(const std::string &dir) {
    Json::Value m;
    std::ifstream f(dir + "/checkpoint.json");
    if (!f || !(f >> m) || m["kind"] != "online_rl_state_checkpoint" ||
        m["format_version"] != 1 || !m["step"].isUInt64())
      throw std::runtime_error("--resume needs a state-mode online RL checkpoint");
    if (m["base_fingerprint"].asString() != model_.base_fingerprint())
      throw std::runtime_error("checkpoint backbone fingerprint mismatch");
    if (m["tensor_digest"].asString() !=
        rwkv_bf16_miss::fingerprint_file(dir + "/training.pth"))
      throw std::runtime_error("checkpoint digest mismatch");
    auto a = llm_infer::PthArchive::open(dir + "/training.pth", true);
    if (!a.ok())
      throw std::runtime_error(a.status().message());
    auto records = llm_infer::parse_pth_tensor_records(a.value());
    if (!records.ok())
      throw std::runtime_error(records.status().message());
    for (auto [name, buffer] : state_training_tensors()) {
      const llm_infer::TensorRecord *record = nullptr;
      for (const auto &t : records.value())
        if (t.name == name)
          record = &t;
      if (!record || record->shape != std::vector<int64_t>{int64_t(buffer->n)} ||
          record->dtype != llm_infer::TensorDType::kFloat32)
        throw std::runtime_error(std::string("checkpoint tensor mismatch: ") +
                                 name);
      auto d = llm_infer::load_tensor_select(a.value(), *record, false, false,
                                             true);
      if (!d.ok())
        throw std::runtime_error(d.status().message());
      for (float x : d.value().values)
        if (!std::isfinite(x))
          throw std::runtime_error("nonfinite checkpoint");
      upload(*buffer, d.value().values, stream_.value);
    }
    return m["step"].asUInt64();
  }

public:
#ifdef RWKV_NCCL_DP
  Runtime(Options o, bool miss, bool nora, rwkv_dp::Group *dp = nullptr)
      : o_(std::move(o)), miss_(miss), nora_(nora), dp_(dp), model_(o_.model),
        learner_(model_.state_tuning_model_view()) {
#else
  Runtime(Options o, bool miss, bool nora)
      : o_(std::move(o)), miss_(miss), nora_(nora), model_(o_.model),
        learner_(model_.state_tuning_model_view()) {
#endif
    if (tokenizer_.load(o_.vocab) != rwkv7_server::kTokenizerSuccess)
      throw std::runtime_error("failed to load vocabulary");
    const size_t states = size_t(learner_.layers) * learner_.heads * 4096;
    const size_t shifts = size_t(learner_.layers) * 2 * learner_.channels;
    const size_t vocab = learner_.vocab;
    const size_t entry_bytes = (states + vocab) * sizeof(float) +
                               shifts * sizeof(bf16);
    cache_ = std::make_unique<rwkv7_server::PrefixCachePool>(
        o_.cache_capacity, entry_bytes);
    if (!o_.resume.empty()) {
      const auto dir = std::filesystem::path(o_.resume);
      if (!std::filesystem::is_directory(dir / "training"))
        throw std::invalid_argument(
            "--resume needs a publish directory saved with checkpoint:true");
      if (o_.adapter.empty() && std::filesystem::exists(dir / "adapter.pth"))
        o_.adapter = (dir / "adapter.pth").string();
      if (o_.state.empty() && std::filesystem::exists(dir / "state.pth"))
        o_.state = (dir / "state.pth").string();
    }
    initial_.resize(size_t(learner_.layers) * learner_.heads * 4096,
                    "learner initial state");
    initial_.zero("zero initial state");
    if (!o_.state.empty())
      initial_ = model_.load_state(o_.state);
    std::shared_ptr<const rwkv7_miss::Package> package;
    if (!o_.adapter.empty()) {
      package = rwkv7_miss::load_package(o_.adapter);
      if (package->base != model_.base_fingerprint())
        throw std::invalid_argument("adapter backbone fingerprint mismatch");
      if (!o_.rank_set)
        o_.rank = package->manifest["rank"].asInt();
      if (!o_.alpha_set)
        o_.alpha = package->manifest["alpha"].asFloat();
      if (!o_.targets_set) {
        std::set<int> selected;
        for (const auto &t : package->tensors)
          selected.insert(t.target);
        o_.targets.clear();
        for (int t : selected) {
          if (!o_.targets.empty())
            o_.targets += ",";
          o_.targets += rwkv_bf16_miss::target_names[t];
        }
      }
    }
    if (miss_ && !o_.resume.empty()) {
      // A fresh run may save "all" (or a user-ordered list), whereas an
      // exported package enumerates targets in canonical order. Restore the
      // original spelling before the trainer's exact config comparison.
      // For NoRA, also infer lora_init/lr_a_mult/adam_eps from checkpoint.json
      // when not explicitly set on the CLI (legacy checkpoints default to
      // paper / 1.0 / 1e-8).
      std::ifstream file(std::filesystem::path(o_.resume) / "training" /
                         "checkpoint.json");
      Json::Value checkpoint;
      if (!file || !(file >> checkpoint) ||
          !checkpoint["config"].isObject())
        throw std::invalid_argument("invalid adapter resume checkpoint metadata");
      const auto &cfg = checkpoint["config"];
      if (!o_.targets_set) {
        if (!cfg["targets"].isString())
          throw std::invalid_argument("invalid adapter resume target metadata");
        o_.targets = cfg["targets"].asString();
      }
      if (nora_) {
        if (!o_.lora_init_set) {
          o_.lora_init = (cfg.isMember("lora_init") && cfg["lora_init"].isString())
                             ? cfg["lora_init"].asString()
                             : "paper";
        }
        if (!o_.lr_a_mult_set) {
          o_.lr_a_mult = (cfg.isMember("lr_a_mult") && cfg["lr_a_mult"].isNumeric())
                             ? cfg["lr_a_mult"].asFloat()
                             : 1.0f;
        }
        if (!o_.adam_eps_set) {
          o_.adam_eps = (cfg.isMember("adam_eps") && cfg["adam_eps"].isNumeric())
                            ? cfg["adam_eps"].asFloat()
                            : 1.0e-8f;
        }
        if (o_.lora_init != "ortho" && o_.lora_init != "scaled" &&
            o_.lora_init != "paper")
          throw std::invalid_argument("invalid NoRA lora_init in checkpoint");
        if (!std::isfinite(o_.lr_a_mult) || o_.lr_a_mult < 0.0f)
          throw std::invalid_argument("invalid NoRA lr_a_mult in checkpoint");
        if (!std::isfinite(o_.adam_eps) || o_.adam_eps <= 0.0f)
          throw std::invalid_argument("invalid NoRA adam_eps in checkpoint");
      }
    }
    if (is_actor_only()) {
      // Dedicated Actor role skips Trainer/Optimizer/Learner allocations,
      // saving ~3-5 GiB VRAM per GPU and enabling higher rollout concurrency.
      active_initial_.resize(initial_.n, "actor active initial state");
      copy(active_initial_.p, initial_.p, initial_.n * sizeof(float));
      active_view_ = learner_;
      if (miss_) {
        adapter_elems_ = rwkv_bf16_miss::Trainer::build_layout(
            learner_, o_.rank, o_.targets, nora_, actor_adapter_targets_);
        active_adapter_.resize(adapter_elems_, "actor active BF16 adapter");
        active_adapter_.zero("zero actor active adapter");
        if (package) {
          if ((package->manifest["method"] == "nora") != nora_ ||
              package->base != model_.base_fingerprint() ||
              package->manifest["rank"].asInt() != o_.rank ||
              package->scale != o_.alpha / o_.rank ||
              package->tensors.size() != actor_adapter_targets_.size())
            throw std::invalid_argument(
                "actor adapter base/rank/scale/targets mismatch");
          const bool is_bf16 = package->manifest["dtype"] == "bfloat16";
          std::vector<bf16> values(adapter_elems_, to_bf16(0.0f));
          for (const auto &t : actor_adapter_targets_) {
            auto it = std::find_if(
                package->tensors.begin(), package->tensors.end(),
                [&](const auto &pt) {
                  return t.layer == pt.layer && t.target == pt.target;
                });
            if (it == package->tensors.end() || it->in != t.in ||
                it->out != t.out || it->rank != t.rank)
              throw std::invalid_argument("actor adapter tensor mismatch");
            const size_t nB = size_t(t.out) * t.rank;
            for (size_t j = 0; j < nB; ++j) {
              const auto bits = package->data.at(it->offset + j);
              values[t.offset + j] = to_bf16(
                  is_bf16 ? llm_infer::bf16_bits_to_float(bits)
                          : llm_infer::f16_bits_to_float(bits));
            }
            if (nora_) {
              const size_t nA = size_t(t.rank) * t.in;
              for (size_t j = 0; j < nA; ++j) {
                const auto bits = package->data.at(it->a_offset + j);
                values[t.a_offset + j] = to_bf16(
                    is_bf16 ? llm_infer::bf16_bits_to_float(bits)
                            : llm_infer::f16_bits_to_float(bits));
              }
            }
          }
          upload(active_adapter_, values, stream_.value);
        }
        rwkv_bf16_miss::Trainer::bind_layout_to_view(
            active_view_, actor_adapter_targets_, o_.rank, o_.alpha, nora_,
            active_adapter_.p);
      } else if (package) {
        fixed_package_ = package;
        std::vector<bf16> values(package->data.size());
        for (size_t i = 0; i < values.size(); ++i)
          values[i] =
              to_bf16(package->manifest["dtype"] == "bfloat16"
                          ? llm_infer::bf16_bits_to_float(package->data[i])
                          : llm_infer::f16_bits_to_float(package->data[i]));
        upload(fixed_adapter_, values, stream_.value);
        for (const auto &t : package->tensors) {
          auto &b = active_view_.blocks[t.layer];
          b.miss[t.target] = {t.in,
                              t.out,
                              t.rank,
                              package->scale,
                              fixed_adapter_.p + t.offset,
                              nullptr,
                              package->manifest["method"] == "nora"
                                  ? fixed_adapter_.p + t.a_offset
                                  : nullptr,
                              nullptr};
        }
      }
      actor_view_ = active_view_;
      actor_exec_ =
          std::make_unique<Executor>(actor_view_, o_.chunk, stream_.value);
      decoder_ =
          std::make_unique<BatchDecoder>(active_view_, o_.batch, stream_.value);
      auto p = std::make_shared<Policy>();
      p->version = run_id_ + ":0";
      p->step = 0;
      p->view = active_view_;
      p->initial.resize(active_initial_.n, "actor policy state");
      copy(p->initial.p, active_initial_.p, active_initial_.n * sizeof(float));
      sync();
      policies_.push_back(p);
      reference_ = p;
      if (!o_.weights_shm.empty() && std::filesystem::exists(o_.weights_shm)) {
        read_weights_shm_file(o_.weights_shm);
      }
      return;
    }
    if (miss_) {
      Json::Value config;
      config["base_fingerprint"] = model_.base_fingerprint();
      // Trainer::resume() compares this whole object with the checkpoint's.
      config["training_dtype"] = "bfloat16";
      config["kind"] = "online_rl";
      if (nora_) {
        config["method"] = "nora";
        config["initialization"] = "nora_init";
        if (o_.lora_init != "paper")
          config["lora_init"] = o_.lora_init;
        if (std::abs(o_.lr_a_mult - 1.0f) > 1.0e-6f)
          config["lr_a_mult"] = o_.lr_a_mult;
        if (std::abs(o_.adam_eps - 1.0e-8f) > 1.0e-12f)
          config["adam_eps"] = o_.adam_eps;
      }
      config["rank"] = o_.rank;
      config["alpha"] = o_.alpha;
      config["targets"] = o_.targets;
      trainer_ = std::make_unique<rwkv_bf16_miss::Trainer>(
          learner_, o_.rank, o_.alpha, o_.targets, o_.chunk * o_.micro_bsz,
          config,
          stream_.value);
      if (package)
        trainer_->load_adapter(*package);
      adapter_elems_ = trainer_->forward_size();
    } else {
      for (auto *d : {&gradient_, &adam_m_, &adam_v_}) {
        d->resize(initial_.n, "state Adam");
        d->zero("zero state Adam");
      }
      if (package) {
        fixed_package_ = package;
        std::vector<bf16> values(package->data.size());
        for (size_t i = 0; i < values.size(); ++i)
          values[i] =
              to_bf16(package->manifest["dtype"] == "bfloat16"
                          ? llm_infer::bf16_bits_to_float(package->data[i])
                          : llm_infer::f16_bits_to_float(package->data[i]));
        upload(fixed_adapter_, values, stream_.value);
        for (const auto &t : package->tensors) {
          if (t.layer >= learner_.layers)
            throw std::invalid_argument("adapter layer mismatch");
          auto &b = learner_.blocks[t.layer];
          if (t.in !=
                  (t.target == rwkv_bf16_miss::FfnValue ? b.ffn : b.channels) ||
              t.out !=
                  (t.target == rwkv_bf16_miss::FfnKey ? b.ffn : b.channels))
            throw std::invalid_argument("adapter dimensions mismatch");
          b.miss[t.target] = {t.in,
                              t.out,
                              t.rank,
                              package->scale,
                              fixed_adapter_.p + t.offset,
                              nullptr,
                              package->manifest["method"] == "nora"
                                  ? fixed_adapter_.p + t.a_offset
                                  : nullptr,
                              nullptr};
        }
      }
    }
    learner_exec_ = std::make_unique<Executor>(learner_, o_.chunk,
                                               stream_.value, o_.micro_bsz);
    auto actor_view = learner_;
    for (auto &b : actor_view.blocks)
      for (auto &linear : b.miss) {
        linear.gradient = nullptr;
        linear.gradient_a = nullptr;
      }
    actor_exec_ =
        std::make_unique<Executor>(actor_view, o_.chunk, stream_.value);
    actor_view_ = actor_view;
    if (!is_learner_only()) {
      active_initial_.resize(initial_.n, "active rollout initial state");
      active_view_ = actor_view_;
      if (trainer_ && adapter_elems_ > 0) {
        active_adapter_.resize(adapter_elems_, "active rollout BF16 adapter");
        trainer_->bind_buffer_to_view(active_view_, active_adapter_.p);
      }
    }
    if (trainer_)
      trainer_->bind_tapes(learner_exec_->tapes());
    if (!o_.resume.empty()) {
      const auto dir = (std::filesystem::path(o_.resume) / "training").string();
      if (trainer_) {
        int epoch = 0;
        uint64_t row = 0;
        trainer_->resume(dir, step_, epoch, row, initial_.p, initial_.n);
      } else
        step_ = load_state_training(dir);
      std::cout << "Resumed optimizer state at step " << step_ << std::endl;
    }
    policies_.push_back(snapshot());
    reference_ = policies_.back();
    sync_active_policy_inplace();
    if (!o_.weights_shm.empty()) {
#ifdef RWKV_NCCL_DP
      const bool primary = !dp_ || rwkv_dp::rank() == 0;
#else
      const bool primary = true;
#endif
      if (primary)
        write_weights_shm_file(o_.weights_shm);
    }
  }
  ~Runtime() {
    if (pinned_weights_) {
      rwkv_gpu::check_cleanup(cudaFreeHost(pinned_weights_), "cudaFreeHost");
    }
  }
  Json::Value health() const {
    Json::Value r;
    r["status"] = "ok";
    r["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
    r["role"] = o_.role;
    r["continuous_batching"] = o_.continuous_batching;
    r["max_policy_lag"] = o_.max_policy_lag;
    r["dtype"] = "bfloat16";
    r["wkv_kernel"] = "rwkv7_statepassing_clampw";
    r["wkv_io_dtype"] = "bfloat16";
    r["wkv_state_dtype"] = "float32";
    r["gemm_mode"] = o_.gemm_mode;
    r["max_grad_norm"] = o_.max_grad_norm;
    r["ppo_dual_clip"] = o_.ppo_dual_clip;
    {
      auto &opd = r["anchor_opd"];
      opd["supported"] = true;
      opd["lambda"] = o_.opd.lambda;
      opd["z_clip"] = o_.opd.z_clip;
      opd["min_std"] = o_.opd.min_std;
      opd["min_factor"] = o_.opd.min_factor;
      opd["max_factor"] = o_.opd.max_factor;
      opd["pmi_clip"] = o_.opd.pmi_clip;
      opd["min_class_tokens"] = o_.opd.min_class_tokens;
      opd["class_wise"] = o_.opd.class_wise;
    }
    if (nora_) {
      r["lora_init"] = o_.lora_init;
      r["lr_a_mult"] = o_.lr_a_mult;
      r["adam_eps"] = o_.adam_eps;
    }
#ifdef RWKV_USE_HIP
    r["gemm_tile_rows"] = (o_.gemm_mode != "auto") ? kOnlineRlHipTileRows : 0;
#else
    r["gemm_pinned_rows"] = (o_.gemm_mode != "auto") ? kOnlineRlPinnedRows : 0;
#endif
    r["backbone_loads"] = 1;
    r["step"] = Json::UInt64(step_);
    r["policy_version"] = policies_.back()->version;
    r["published_step"] = Json::UInt64(policies_.back()->step);
    r["reference_version"] = reference_->version;
    r["reference_step"] = Json::UInt64(reference_->step);
    r["reference_cache_enabled"] =
        reference_->cache_enabled && cache_->capacity() > 0;
    r["reference_cached_prefixes"] =
        Json::UInt64(cache_->size(reference_->version));
    r["reference_cache_bytes"] =
        Json::UInt64(cache_->size(reference_->version) * cache_->entry_bytes());
    auto &cache = r["cache"];
    cache["scope"] = "global";
    cache["eviction_policy"] = "lru";
    cache["capacity"] = Json::UInt64(cache_->capacity());
    cache["effective_capacity"] = Json::UInt64(cache_->capacity());
    cache["ram_bytes"] = Json::UInt64(o_.cache_capacity.ram);
    cache["vram_bytes"] = Json::UInt64(o_.cache_capacity.vram);
    cache["memory_limit_bytes"] = Json::UInt64(o_.cache_capacity.ram + o_.cache_capacity.vram);
    cache["entry_bytes"] = Json::UInt64(cache_->entry_bytes());
    cache["cached_prefixes"] = Json::UInt64(cache_->size());
    cache["used_bytes"] = Json::UInt64(cache_->size() * cache_->entry_bytes());
    cache["allocated_slots"] = Json::UInt64(cache_->capacity());
    cache["allocated_bytes"] = Json::UInt64(o_.cache_capacity.ram + o_.cache_capacity.vram);
    cache["free_slots"] = Json::UInt64(cache_->capacity() - cache_->size());
    cache["hits"] = Json::UInt64(cache_->hits());
    cache["misses"] = Json::UInt64(cache_->misses());
    cache["evictions"] = Json::UInt64(cache_->evictions());
    cache["retired_prefixes"] = Json::UInt64(cache_->retired());
    cache["skipped_inserts"] = Json::UInt64(0);
    r["chunk"] = o_.chunk;
    r["ctx"] = o_.ctx;
    r["vocab_size"] = learner_.vocab;
#ifdef RWKV_NCCL_DP
    r["dp_rank"] = dp_ ? rwkv_dp::rank() : 0;
    r["dp_world_size"] = dp_ ? rwkv_dp::size() : 1;
#else
    r["dp_rank"] = 0;
    r["dp_world_size"] = 1;
#endif
    r["max_batch"] = o_.batch;
    r["micro_bsz"] = o_.micro_bsz;
    r["default_max_tokens"] = o_.max_tokens;
    r["default_stop"] = Json::Value(Json::arrayValue);
    for (const auto &stop : o_.stop)
      r["default_stop"].append(stop);
    r["policies"] = Json::Value(Json::arrayValue);
    for (const auto &p : policies_) {
      Json::Value v;
      v["version"] = p->version;
      v["step"] = Json::UInt64(p->step);
      v["cache_enabled"] = p->cache_enabled && cache_->capacity() > 0;
      v["cached_prefixes"] = Json::UInt64(cache_->size(p->version));
      v["cache_bytes"] =
          Json::UInt64(cache_->size(p->version) * cache_->entry_bytes());
      r["policies"].append(v);
    }
    return r;
  }
  Json::Value tokenize(const Json::Value &r) {
    require(r["text"].isString(), "text must be a string");
    Json::Value out;
    out["tokens"] = Json::Value(Json::arrayValue);
    for (int t : tokenizer_.encode(r["text"].asString()))
      out["tokens"].append(t);
    return out;
  }
  Json::Value detokenize(const Json::Value &r) {
    Json::Value out;
    auto text = tokenizer_.decode(tokens(r["tokens"], o_.ctx));
    out["text"] = rwkv7_server::take_complete_utf8(text, true);
    return out;
  }
  // Helper: group-deduplicated prompt prefill for a list of (slot, row*) pairs.
  // Identical prompts within the batch (e.g. GRPO G=8 rollouts) are prefilled
  // ONCE and scattered D2D directly into every matching BatchDecoder slot.
  void prefill_dedup_into_decoder(
      Policy &p, const FrozenModelView &view, const float *init_ptr,
      bool use_cache, const std::vector<std::pair<int, Rollout *>> &items,
      std::vector<std::vector<float>> &out_logits, bool load_decoder) {
    const int V = learner_.vocab;
    out_logits.resize(items.size());
    // Group indices by identical prompt token sequence.
    std::vector<bool> visited(items.size(), false);
    for (size_t i = 0; i < items.size(); ++i) {
      if (visited[i])
        continue;
      std::vector<size_t> group{i};
      visited[i] = true;
      const auto &ref_prompt = items[i].second->prompt;
      for (size_t j = i + 1; j < items.size(); ++j) {
        if (!visited[j] && items[j].second->prompt == ref_prompt) {
          visited[j] = true;
          group.push_back(j);
        }
      }
      auto &lead = *items[i].second;
      lead.prefix.assign(lead.prompt.begin(), lead.prompt.end());
      auto hit = use_cache ? cache_->find(p.version, lead.prefix)
                           : rwkv7_server::PrefixCachePool::none;
      size_t cached = cache_->length(hit);
      std::vector<float> last;
      if (cached) {
        last.resize(V);
        auto *slot = cache_->data(hit);
        bool gpu = cache_->gpu(hit);
        auto &state = actor_exec_->state();
        auto &shifts = actor_exec_->shifts();
        sync();
        rwkv7_server::copy_cache_bytes(state.p, true, slot, gpu,
                                       state.n * sizeof(float));
        slot += state.n * sizeof(float);
        rwkv7_server::copy_cache_bytes(shifts.p, true, slot, gpu,
                                       shifts.n * sizeof(bf16));
        slot += shifts.n * sizeof(bf16);
        rwkv7_server::copy_cache_bytes(last.data(), false, slot, gpu,
                                       V * sizeof(float));
        rwkv7_server::check_cache_copy(cudaStreamSynchronize(nullptr));
        cache_->promote(hit, [&](unsigned char *hot) {
          write_snapshot(hot, true, last.data(), -1);
        });
      } else {
        actor_exec_->reset(init_ptr);
      }
      for (size_t off = cached; off < lead.prompt.size(); off += o_.chunk) {
        actor_exec_->prefill(
            view, lead.prompt.data() + off,
            int(std::min(size_t(o_.chunk), lead.prompt.size() - off)),
            off + o_.chunk >= lead.prompt.size() ? LogitsMode::Last
                                                 : LogitsMode::None);
      }
      if (cached < lead.prompt.size()) {
        last = actor_exec_->last_logits();
        if (use_cache)
          cache_put(p, lead.prefix, last.data());
      }
      for (size_t idx : group) {
        auto &r = *items[idx].second;
        r.prefix.assign(r.prompt.begin(), r.prompt.end());
        r.cached = cached;
        out_logits[idx] = last;
        if (load_decoder) {
          decoder_->load(items[idx].first, actor_exec_->state().p,
                         actor_exec_->shifts().p);
        }
      }
    }
  }
  Json::Value format_completions_response(
      const std::string &policy_ver, uint64_t policy_step,
      uint64_t policy_step_end, float temperature, int requested_max_new,
      const std::vector<Rollout> &rows, Clock::time_point started) const {
    Json::Value out;
    out["policy_version"] = policy_ver;
    out["step"] = Json::UInt64(policy_step);
    if (policy_step_end != policy_step)
      out["policy_step_end"] = Json::UInt64(policy_step_end);
    out["temperature"] = temperature;
    out["max_tokens"] = requested_max_new;
    out["completions"] = Json::Value(Json::arrayValue);
    size_t cached = 0, prefilled = 0, generated = 0;
    for (const auto &row : rows) {
      Json::Value item;
      item["tokens"] = Json::Value(Json::arrayValue);
      item["logprobs"] = Json::Value(Json::arrayValue);
      for (size_t k = 0; k < row.generated.size(); ++k) {
        item["tokens"].append(row.generated[k]);
        item["logprobs"].append(row.logprobs[k]);
      }
      item["cached_prompt_tokens"] = Json::UInt64(row.cached);
      item["prefill_tokens"] = Json::UInt64(row.prompt.size() - row.cached);
      item["finish_reason"] = row.finish;
      item["max_tokens"] = row.limit;
      const bool truncated = requested_max_new > 0 && row.finish == "length";
      item["truncated"] = truncated;
      if (truncated)
        item["truncation_reason"] =
            row.limit < requested_max_new ? "context_length" : "max_tokens";
      if (!row.matched.isNull())
        item["matched_stop"] = row.matched;
      auto text = tokenizer_.decode(row.generated);
      item["text"] = rwkv7_server::take_complete_utf8(text, true);
      out["completions"].append(item);
      cached += row.cached;
      prefilled += row.prompt.size() - row.cached;
      generated += row.generated.size();
    }
    out["cached_prompt_tokens"] = Json::UInt64(cached);
    out["prefill_tokens"] = Json::UInt64(prefilled);
    out["generated_tokens"] = Json::UInt64(generated);
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  Json::Value weights_export(const Json::Value &r) {
    if (is_actor_only())
      throw HttpError(400, "weights/export is disabled in actor role");
    std::string path = o_.weights_shm;
    if (r.isMember("shm_path")) {
      require(r["shm_path"].isString() && !r["shm_path"].asString().empty(),
              "shm_path must be a nonempty string");
      path = r["shm_path"].asString();
    }
    require(!path.empty(),
            "weights/export requires shm_path or --weights-shm");
    auto started = Clock::now();
    const size_t bytes = write_weights_shm_file(path);
    Json::Value out;
    out["shm_path"] = path;
    out["policy_version"] = policies_.back()->version;
    out["step"] = Json::UInt64(step_);
    out["bytes"] = Json::UInt64(bytes);
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  Json::Value weights_sync(const Json::Value &r) {
    if (is_learner_only())
      throw HttpError(400, "weights/sync is disabled in learner role");
    std::string path = o_.weights_shm;
    if (r.isMember("shm_path")) {
      require(r["shm_path"].isString() && !r["shm_path"].asString().empty(),
              "shm_path must be a nonempty string");
      path = r["shm_path"].asString();
    }
    require(!path.empty(),
            "weights/sync requires shm_path or --weights-shm");
    auto started = Clock::now();
    const size_t bytes = read_weights_shm_file(path);
    Json::Value out;
    out["shm_path"] = path;
    out["policy_version"] = policies_.back()->version;
    out["step"] = Json::UInt64(step_);
    out["bytes"] = Json::UInt64(bytes);
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  // Structured request object for continuous-batching rollout across concurrent
  // HTTP /v1/completions calls.
  struct ContinuousReq {
    std::vector<Rollout> rows;
    StopRules rules;
    std::unique_ptr<rwkv7_server::TextStopMatcher> matcher;
    float temperature = 1.0f;
    bool use_cache = true;
    int requested_max_new = 0;
    size_t remaining_rows = 0;
    std::string policy_version;
    uint64_t policy_step_start = 0;
    uint64_t policy_step_end = 0;
    Clock::time_point started = Clock::now();
    std::promise<Json::Value> promise;
    std::function<void(const Json::Value &, int)> on_done;
    void resolve(const Json::Value &out) {
      if (on_done) {
        on_done(out, 200);
        on_done = nullptr;
      } else {
        promise.set_value(out);
      }
    }
    void reject(std::exception_ptr e) {
      if (on_done) {
        Json::Value err;
        int code = 500;
        try {
          std::rethrow_exception(e);
        } catch (const HttpError &he) {
          err["error"] = he.what();
          code = he.status;
        } catch (const std::exception &se) {
          err["error"] = se.what();
        } catch (...) {
          err["error"] = "unknown error";
        }
        on_done(err, code);
        on_done = nullptr;
      } else {
        promise.set_exception(e);
      }
    }
  };
  bool can_continuous_batch(const Json::Value &r) const {
    if (!o_.continuous_batching || is_learner_only())
      return false;
    if (r.isMember("policy_version"))
      return false; // pinned historical policy uses legacy single-request path
    const int req_max = r.isMember("max_tokens") && r["max_tokens"].isInt()
                            ? r["max_tokens"].asInt()
                            : o_.max_tokens;
    return req_max > 0;
  }
  std::shared_ptr<ContinuousReq> parse_continuous_req(const Json::Value &r) const {
    if (is_learner_only())
      throw HttpError(400, "completions disabled in learner role");
    const auto &prompts = r["prompts"];
    require(prompts.isArray() && !prompts.empty() &&
                prompts.size() <= unsigned(o_.batch),
            "invalid prompts batch");
    auto req = std::make_shared<ContinuousReq>();
    req->requested_max_new = number(r, "max_tokens", o_.max_tokens, 0, 1048576);
    req->temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    req->use_cache = flag(r, "use_cache", true) && cache_->capacity() > 0;
    req->rules = stop_rules(r);
    req->matcher = std::make_unique<rwkv7_server::TextStopMatcher>(req->rules.strings);
    require(!r.isMember("seed") || r["seed"].isUInt64(),
            "seed must be a nonnegative integer");
    const uint64_t seed =
        r.isMember("seed")
            ? r["seed"].asUInt64()
            : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    req->rows.resize(prompts.size());
    req->remaining_rows = 0;
    for (size_t i = 0; i < req->rows.size(); ++i) {
      auto &row = req->rows[i];
      row.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
      row.limit =
          std::min(req->requested_max_new, o_.ctx - int(row.prompt.size()));
      row.active = row.limit > 0;
      if (row.active)
        ++req->remaining_rows;
      std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
      row.rng.seed(seq);
    }
    req->started = Clock::now();
    return req;
  }
  struct ActiveSlot {
    std::shared_ptr<ContinuousReq> req;
    int row_idx = 0;
  };
  int max_batch() const { return o_.batch; }
  void continuous_admit_and_step(std::vector<ActiveSlot> &active_slots,
                                 std::deque<ActiveSlot> &pending_slots,
                                 float &active_temp) {
    auto &p = *policies_.back();
    const FrozenModelView &view = active_view_;
    const float *init_ptr = active_initial_.p;
    const int V = learner_.vocab;
    // 1. Determine surviving slots and admit newly waiting rows up to o_.batch.
    std::vector<int> keep_indices;
    std::vector<ActiveSlot> next_active;
    keep_indices.reserve(active_slots.size());
    next_active.reserve(size_t(o_.batch));
    for (size_t s = 0; s < active_slots.size(); ++s) {
      auto &slot = active_slots[s];
      if (slot.req->rows[slot.row_idx].active) {
        keep_indices.push_back(int(s));
        next_active.push_back(slot);
      }
    }
    const int kept = int(next_active.size());
    if (kept == 0 && !pending_slots.empty())
      active_temp = pending_slots.front().req->temperature;
    std::vector<ActiveSlot> admitted;
    for (auto it = pending_slots.begin();
         it != pending_slots.end() &&
         kept + int(admitted.size()) < o_.batch;) {
      if (std::abs(it->req->temperature - active_temp) <= 1e-6f) {
        admitted.push_back(*it);
        it = pending_slots.erase(it);
      } else {
        ++it;
      }
    }
    const int total_B = kept + int(admitted.size());
    if (total_B == 0) {
      active_slots.clear();
      return;
    }
    if (!decoder_ || decoder_->capacity() < o_.batch) {
      decoder_.reset();
      decoder_ = std::make_unique<BatchDecoder>(active_view_, o_.batch,
                                                stream_.value);
    }
    // Single compact/resize pass: keeps surviving rows in [0..kept) and opens
    // [kept..total_B) for newly admitted rows.
    if (kept == 0) {
      decoder_->reset_rows(total_B);
    } else if (kept != int(active_slots.size()) || !admitted.empty()) {
      decoder_->compact(keep_indices, total_B);
    }
    if (!admitted.empty()) {
      std::vector<std::pair<int, Rollout *>> prefill_items;
      prefill_items.reserve(admitted.size());
      bool any_cache = false;
      for (size_t a = 0; a < admitted.size(); ++a) {
        auto &req = *admitted[a].req;
        auto &row = req.rows[admitted[a].row_idx];
        row.weight_epoch = active_weight_epoch_;
        row.policy_version = p.version;
        if (req.policy_version.empty()) {
          req.policy_version = p.version;
          req.policy_step_start = p.step;
          req.policy_step_end = p.step;
        }
        any_cache |= (req.use_cache && p.cache_enabled && cache_->capacity() > 0);
        prefill_items.push_back({kept + int(a), &row});
      }
      std::vector<std::vector<float>> init_logits;
      prefill_dedup_into_decoder(p, view, init_ptr, any_cache, prefill_items,
                                 init_logits, true);
      sync();
      parallel_for(admitted.size(), [&](size_t a) {
        auto &row = admitted[a].req->rows[admitted[a].row_idx];
        std::tie(row.next, row.next_logprob) =
            sample(init_logits[a].data(), V, active_temp, row.rng);
      });
      for (auto &a : admitted)
        next_active.push_back(std::move(a));
    }
    active_slots = std::move(next_active);

    // 2. Run ONE decode step across all active_slots simultaneously (Full CUDA
    // Graph + fused GPU online-softmax sampler when sampling).
    const int cur_slots = int(active_slots.size());
    std::vector<int> feed(cur_slots, 0);
    std::vector<float> u01(cur_slots, 0.0f);
    std::vector<int> next_tok(cur_slots, 0);
    std::vector<float> next_lp(cur_slots, 0.0f);
    std::vector<float> cache_logits_f32;
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);
    std::vector<int> finished_cache_slots;
    std::vector<std::shared_ptr<ContinuousReq>> completed_reqs;
    int still_active = 0;
    for (int s = 0; s < cur_slots; ++s) {
      auto &req = *active_slots[s].req;
      auto &row = req.rows[active_slots[s].row_idx];
      row.generated.push_back(row.next);
      row.logprobs.push_back(row.next_logprob);
      row.prefix.push_back(row.next);
      feed[s] = row.next;
      const bool stop = stopped(req.rules, *req.matcher, row);
      if (stop)
        row.finish = "stop";
      if (stop || int(row.generated.size()) == row.limit) {
        row.active = false;
        req.policy_step_end = p.step;
        if (req.use_cache && p.cache_enabled && cache_->capacity() > 0 &&
            row.weight_epoch == active_weight_epoch_ &&
            row.policy_version == p.version)
          finished_cache_slots.push_back(s);
        if (--req.remaining_rows == 0)
          completed_reqs.push_back(active_slots[s].req);
      } else {
        u01[s] = unif(row.rng);
        ++still_active;
      }
    }
    const bool need_sample = (still_active > 0);
    if (need_sample || !finished_cache_slots.empty()) {
      decoder_->forward_and_sample(view, feed.data(), active_temp, u01.data(),
                                   next_tok.data(), next_lp.data(),
                                   need_sample);
      for (int s : finished_cache_slots) {
        auto &row = active_slots[s].req->rows[active_slots[s].row_idx];
        decoder_->row_logits_f32(s, cache_logits_f32);
        cache_put(p, row.prefix, cache_logits_f32.data(), s);
      }
      if (need_sample) {
        for (int s = 0; s < cur_slots; ++s) {
          auto &row = active_slots[s].req->rows[active_slots[s].row_idx];
          if (row.active) {
            row.next = next_tok[s];
            row.next_logprob = next_lp[s];
          }
        }
      }
    }
    // Resolve completed HTTP requests immediately while other requests keep
    // decoding on the very next iteration!
    for (auto &req : completed_reqs) {
      try {
        req->resolve(format_completions_response(
            req->policy_version, req->policy_step_start, req->policy_step_end,
            req->temperature, req->requested_max_new, req->rows, req->started));
      } catch (...) {
        req->reject(std::current_exception());
      }
    }
  }
  Json::Value completions(const Json::Value &r) {
    if (is_learner_only())
      throw HttpError(400, "completions disabled in learner role");
    auto p = policy(r);
    const auto &prompts = r["prompts"];
    require(prompts.isArray() && !prompts.empty() &&
                prompts.size() <= unsigned(o_.batch),
            "invalid prompts batch");
    const int requested_max_new =
        number(r, "max_tokens", o_.max_tokens, 0, 1048576);
    int max_new = 0, active = 0;
    float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    bool use_cache = flag(r, "use_cache", true) && p->cache_enabled &&
                     cache_->capacity() > 0;
    const StopRules rules = stop_rules(r);
    const rwkv7_server::TextStopMatcher matcher(rules.strings);
    require(!r.isMember("seed") || r["seed"].isUInt64(),
            "seed must be a nonnegative integer");
    // Row i draws from its own stream seeded by (seed, i), so a prompt's
    // sample does not depend on the other prompts in the request.
    const uint64_t seed =
        r.isMember("seed")
            ? r["seed"].asUInt64()
            : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::vector<Rollout> rows(prompts.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      auto &row = rows[i];
      row.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
      // A safety cap need not fit in the remaining context. Stop each row
      // at its own capacity, without truncating any existing history.
      row.limit = std::min(requested_max_new, o_.ctx - int(row.prompt.size()));
      row.active = row.limit > 0;
      active += row.active;
      max_new = std::max(max_new, row.limit);
      std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
      row.rng.seed(seq);
    }
    auto started = Clock::now();
    const int V = learner_.vocab, B = int(rows.size());
    // Use fixed-address active_view_ for latest policy so BatchDecoder CUDA
    // Graphs survive across publish() without re-capture!
    const bool use_active_mirror =
        (p == policies_.back() && active_initial_.n == initial_.n);
    const FrozenModelView &run_view = use_active_mirror ? active_view_ : p->view;
    const float *run_init =
        use_active_mirror ? active_initial_.p : p->initial.p;
    if (max_new > 0) {
      if (!decoder_ || decoder_->capacity() < B) {
        decoder_.reset();
        decoder_ = std::make_unique<BatchDecoder>(run_view, B, stream_.value);
      } else {
        decoder_->reset_rows(B);
      }
    }
    std::vector<std::pair<int, Rollout *>> prefill_items;
    prefill_items.reserve(B);
    for (int i = 0; i < B; ++i)
      prefill_items.push_back({i, &rows[i]});
    std::vector<std::vector<float>> row_logits;
    prefill_dedup_into_decoder(*p, run_view, run_init, use_cache, prefill_items,
                               row_logits, max_new > 0);
    sync();
    std::vector<int> slot_to_row(B);
    std::iota(slot_to_row.begin(), slot_to_row.end(), 0);
    std::vector<int> feed(B, 0);
    std::vector<float> u01(B, 0.0f);
    std::vector<int> next_tok(B, 0);
    std::vector<float> next_lp(B, 0.0f);
    std::vector<float> cache_logits_f32;
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);
    parallel_for(slot_to_row.size(), [&](size_t s) {
      const int i = slot_to_row[s];
      auto &row = rows[i];
      if (!row.active)
        return;
      std::tie(row.next, row.next_logprob) =
          sample(row_logits[i].data(), V, temperature, row.rng);
    });
    for (int j = 0; j < max_new && active; ++j) {
      const int cur_slots = int(slot_to_row.size());
      feed.resize(cur_slots);
      u01.resize(cur_slots);
      next_tok.resize(cur_slots);
      next_lp.resize(cur_slots);
      std::vector<int> finished_slots;
      int next_active = active;
      for (int s = 0; s < cur_slots; ++s) {
        auto &row = rows[slot_to_row[s]];
        if (!row.active) {
          feed[s] = row.next;
          u01[s] = 0.0f;
          continue;
        }
        row.generated.push_back(row.next);
        row.logprobs.push_back(row.next_logprob);
        row.prefix.push_back(row.next);
        feed[s] = row.next;
        const bool stop = stopped(rules, matcher, row);
        if (stop)
          row.finish = "stop";
        if (stop || int(row.generated.size()) == row.limit) {
          row.active = false;
          --next_active;
          if (use_cache)
            finished_slots.push_back(s);
        } else if (j + 1 < max_new) {
          u01[s] = unif(row.rng);
        }
      }
      active = next_active;
      const bool need_sample = (j + 1 < max_new && active > 0);
      // Advance through the FINAL generated token too when caching or still
      // decoding so cached state & logits describe the entire returned history.
      if (need_sample || !finished_slots.empty() || use_cache) {
        decoder_->forward_and_sample(run_view, feed.data(), temperature,
                                     u01.data(), next_tok.data(),
                                     next_lp.data(), need_sample);
        for (int s : finished_slots) {
          auto &row = rows[slot_to_row[s]];
          decoder_->row_logits_f32(s, cache_logits_f32);
          cache_put(*p, row.prefix, cache_logits_f32.data(), s);
        }
      }
      if (!need_sample)
        break;
      for (int s = 0; s < cur_slots; ++s) {
        auto &row = rows[slot_to_row[s]];
        if (row.active) {
          row.next = next_tok[s];
          row.next_logprob = next_lp[s];
        }
      }
      // Compact finished rows out of BatchDecoder so short sequences stop
      // wasting dense GEMM/WKV compute.
      if (active > 0 && active < cur_slots &&
          (cur_slots - active >= 2 || active <= 4)) {
        std::vector<int> keep_slots;
        std::vector<int> next_slot_to_row;
        keep_slots.reserve(active);
        next_slot_to_row.reserve(active);
        for (int s = 0; s < cur_slots; ++s) {
          if (rows[slot_to_row[s]].active) {
            keep_slots.push_back(s);
            next_slot_to_row.push_back(slot_to_row[s]);
          }
        }
        decoder_->compact(keep_slots);
        slot_to_row = std::move(next_slot_to_row);
      }
    }
    return format_completions_response(p->version, p->step, p->step,
                                       temperature, requested_max_new, rows,
                                       started);
  }
  // Teacher-forced log probabilities under one policy, e.g. the reference
  // policy for a client-side KL penalty.
  Json::Value logprobs(const Json::Value &r) {
    auto p = policy(r);
    const auto &sequences = r["sequences"];
    require(sequences.isArray() && !sequences.empty() &&
                sequences.size() <= unsigned(o_.batch),
            "invalid sequences batch");
    float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    std::vector<std::vector<int>> batch;
    for (const auto &v : sequences) {
      batch.push_back(tokens(v, o_.ctx));
      require(batch.back().size() >= 2, "each sequence needs two tokens");
    }
    auto started = Clock::now();
    Json::Value out;
    out["policy_version"] = p->version;
    out["step"] = Json::UInt64(p->step);
    out["temperature"] = temperature;
    out["logprobs"] = Json::Value(Json::arrayValue);
    const bool use_active_mirror =
        (p == policies_.back() && active_initial_.n > 0 && !is_learner_only());
    const FrozenModelView &score_view =
        use_active_mirror ? active_view_ : p->view;
    const float *score_init =
        use_active_mirror ? active_initial_.p : p->initial.p;
    for (const auto &ids : batch) {
      Json::Value row(Json::arrayValue);
      for (float v : actor_exec_->score(score_view, ids, score_init, temperature))
        row.append(v);
      out["logprobs"].append(row);
    }
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  float accumulate_gradients(const std::vector<Sample> &batch, size_t global_kept,
                             const BackwardOptions &bwd_opts,
                             RlBackwardStats *rl_stats = nullptr) {
    float loss = 0;
    if (trainer_)
      trainer_->zero_gradient();
    else
      gpu_check(cudaMemsetAsync(gradient_.p, 0, gradient_.n * sizeof(float),
                                stream_.value), "clear state gradient");
    // One CE temperature per packed pass: group equal temperatures, keeping
    // request order within each group.
    std::vector<size_t> order(batch.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return batch[a].temperature < batch[b].temperature;
    });
    const size_t lanes = size_t(learner_exec_->lanes());
    for (size_t first = 0; first < order.size();) {
      const float temperature = batch[order[first]].temperature;
      size_t last = first;
      while (last < order.size() && last - first < lanes &&
             batch[order[last]].temperature == temperature)
        ++last;
      if (lanes == 1) {
        const auto &s = batch[order[first]];
        loss += learner_exec_->backward(
            learner_, s.tokens, s.weights, initial_.p, global_kept, temperature,
            nullptr, nullptr, bwd_opts,
            s.has_rl_meta ? &s.rl_meta : nullptr,
            s.has_rl_meta ? rl_stats : nullptr);
      } else {
        std::vector<std::vector<int>> tokens;
        std::vector<std::vector<float>> weights;
        std::vector<std::vector<TokenRlMeta>> rl_meta;
        bool any_rl = false;
        for (size_t i = first; i < last; ++i)
          any_rl |= batch[order[i]].has_rl_meta;
        for (size_t i = first; i < last; ++i) {
          tokens.push_back(batch[order[i]].tokens);
          weights.push_back(batch[order[i]].weights);
          if (any_rl) {
            if (batch[order[i]].has_rl_meta)
              rl_meta.push_back(batch[order[i]].rl_meta);
            else
              rl_meta.emplace_back(batch[order[i]].tokens.size());
          }
        }
        loss += learner_exec_->backward_packed(
            learner_, tokens, weights, initial_.p, global_kept, temperature,
            nullptr, nullptr, bwd_opts, any_rl ? &rl_meta : nullptr,
            any_rl ? rl_stats : nullptr);
      }
      // In consistent mode add samples in request order, one lane at a time;
      // in auto mode (LPT virtual-stream packing), state_gradient() already
      // holds the exact reduced sum across all virtual streams.
      if (!miss_) {
        const size_t lane = size_t(learner_.heads) * 4096;
        if (lanes == 1 || !consistent_forward_enabled()) {
          for (int l = 0; l < learner_.layers; ++l)
            reduce_state_gradient_f32(
                stream_.value, 1, learner_.heads, 64,
                learner_exec_->state_gradient() + size_t(l) * lane,
                gradient_.p + size_t(l) * lane, true);
        } else {
          for (size_t b = 0; b < last - first; ++b)
            for (int l = 0; l < learner_.layers; ++l)
              reduce_state_gradient_f32(
                  stream_.value, 1, learner_.heads, 64,
                  learner_exec_->lane_state_gradients() +
                      (size_t(l) * lanes + b) * lane,
                  gradient_.p + size_t(l) * lane, true);
        }
      }
      first = last;
    }
    return loss;
  }
  Json::Value train(const Json::Value &r) {
    if (is_actor_only())
      throw HttpError(400, "train is disabled in actor role");
#ifdef RWKV_NCCL_DP
    const bool dp_active = dp_ != nullptr;
#else
    const bool dp_active = false;
#endif
    std::exception_ptr validation_error;
    std::shared_ptr<Policy> p;
    uint64_t policy_lag = 0;
    float lr = 0.0f;
    float temperature = 1.0f;
    float max_grad_norm = o_.max_grad_norm;
    BackwardOptions bwd_opts;
    bwd_opts.ppo_clip_low = o_.ppo_clip_low;
    bwd_opts.ppo_clip_high = o_.ppo_clip_high;
    bwd_opts.ppo_dual_clip = o_.ppo_dual_clip;
    bwd_opts.tis_cap = o_.tis_cap;
    bwd_opts.kl_beta = o_.kl_beta;
    bwd_opts.kl_exp_cap = o_.kl_exp_cap;
    AnchorOpdConfig opd_cfg = o_.opd;
    AnchorOpdStats opd_stats;
    bool any_opd_input = false;
    std::vector<Sample> batch;
    size_t kept = 0, positions = 0;
    size_t global_kept = 0;
    bool any_weight = false;
    try {
      require(r["policy_version"].isString(),
              "train requires policy_version from rollout");
      p = policy(r);
      if (o_.max_policy_lag == 0) {
        if (p != policies_.back() || p->step != step_)
          throw HttpError(409, "stale rollout: publish the learner and collect a "
                               "new on-policy batch");
      } else {
        if (p->step > step_ || (step_ - p->step) > uint64_t(o_.max_policy_lag))
          throw HttpError(409, "rollout exceeds --max-policy-lag (" +
                               std::to_string(o_.max_policy_lag) + ")");
      }
      policy_lag = step_ >= p->step ? (step_ - p->step) : 0;
      const auto &rows = r["samples"];
      require(rows.isArray() && (dp_active || !rows.empty()) &&
                  rows.size() <= unsigned(o_.batch),
              "invalid training batch");
      require(r.isMember("learning_rate"),
              "train requires learning_rate for every step");
      lr = real(r, "learning_rate", 0.0f, 1e-12f, 10.0f);
      temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
      max_grad_norm = real(r, "max_grad_norm", o_.max_grad_norm, 0.0f, 1e6f);
      bwd_opts.ppo_clip_low =
          real(r, "ppo_clip_low", o_.ppo_clip_low, 0.0f, 0.9999f);
      bwd_opts.ppo_clip_high =
          real(r, "ppo_clip_high", o_.ppo_clip_high, 0.0f, 100.0f);
      bwd_opts.ppo_dual_clip =
          real(r, "ppo_dual_clip", o_.ppo_dual_clip, 0.0f, 1e6f);
      require(bwd_opts.ppo_dual_clip == 0.0f || bwd_opts.ppo_dual_clip > 1.0f,
              "ppo_dual_clip must be 0 (disabled) or > 1.0");
      bwd_opts.tis_cap = real(r, "tis_cap", o_.tis_cap, 0.0f, 1e6f);
      bwd_opts.kl_beta = real(r, "kl_beta", o_.kl_beta, 0.0f, 100.0f);
      bwd_opts.kl_exp_cap = real(r, "kl_exp_cap", o_.kl_exp_cap, 1.0f, 1e6f);
      if (r.isMember("anchor_opd") && !r["anchor_opd"].isNull()) {
        const auto &ao = r["anchor_opd"];
        require(ao.isObject(), "anchor_opd must be an object");
        opd_cfg.lambda = real(ao, "lambda", opd_cfg.lambda, 0.0f, 100.0f);
        opd_cfg.z_clip = real(ao, "z_clip", opd_cfg.z_clip, 1e-6f, 100.0f);
        opd_cfg.min_std = real(ao, "min_std", opd_cfg.min_std, 1e-6f, 100.0f);
        opd_cfg.min_factor =
            real(ao, "min_factor", opd_cfg.min_factor, 1e-6f, 1.0f);
        opd_cfg.max_factor =
            real(ao, "max_factor", opd_cfg.max_factor, 1.0f, 100.0f);
        opd_cfg.pmi_clip =
            real(ao, "pmi_clip", opd_cfg.pmi_clip, 1e-6f, 100.0f);
        if (ao.isMember("min_class_tokens") &&
            !ao["min_class_tokens"].isNull()) {
          require(ao["min_class_tokens"].isInt() &&
                      ao["min_class_tokens"].asInt() >= 1,
                  "anchor_opd.min_class_tokens must be integer >= 1");
          opd_cfg.min_class_tokens = ao["min_class_tokens"].asInt();
        }
        if (ao.isMember("class_wise") && !ao["class_wise"].isNull()) {
          require(ao["class_wise"].isBool(),
                  "anchor_opd.class_wise must be boolean");
          opd_cfg.class_wise = ao["class_wise"].asBool();
        }
      }
      opd_cfg.validate();
      for (const auto &row : rows) {
        require(row.isObject(), "sample must be an object");
        Sample s;
        s.temperature = real(row, "temperature", temperature, 0.01f, 100.0f);
        if (row.isMember("episode_id") && !row["episode_id"].isNull()) {
          if (row["episode_id"].isString())
            s.episode_id = row["episode_id"].asString();
          else if (row["episode_id"].isInt64())
            s.episode_id = std::to_string(row["episode_id"].asInt64());
          else
            throw HttpError(400, "episode_id must be a string or integer");
        }
        auto append = [&](const Json::Value &turn, const Json::Value &fallback) {
          require(turn.isObject(), "turn must be an object");
          auto ids = tokens(turn["tokens"], o_.ctx);
          const auto &mask = turn["loss_mask"];
          require(mask.isArray() && mask.size() == ids.size(),
                  "loss_mask must align with tokens");
          const auto &adv =
              turn.isMember("advantages") ? turn["advantages"] : fallback;
          require(adv.isNumeric() || (adv.isArray() && adv.size() == ids.size()),
                  "advantages must be a signed scalar or token-aligned array");
          const char *beh_key = turn.isMember("behavior_logprobs")
                                    ? "behavior_logprobs"
                                    : (turn.isMember("old_logprobs")
                                           ? "old_logprobs"
                                           : nullptr);
          const bool has_beh = beh_key != nullptr && !turn[beh_key].isNull();
          if (has_beh) {
            require(turn[beh_key].isArray() && turn[beh_key].size() == ids.size(),
                    std::string(beh_key) + " must align with tokens");
          }
          const bool has_ref =
              turn.isMember("ref_logprobs") && !turn["ref_logprobs"].isNull();
          if (has_ref) {
            require(turn["ref_logprobs"].isArray() &&
                        turn["ref_logprobs"].size() == ids.size(),
                    "ref_logprobs must align with tokens");
          }
          const bool has_pmi =
              turn.isMember("teacher_pmi") && !turn["teacher_pmi"].isNull();
          const bool has_priv = turn.isMember("teacher_priv_logprobs") &&
                                !turn["teacher_priv_logprobs"].isNull();
          const bool has_blind = turn.isMember("teacher_blind_logprobs") &&
                                 !turn["teacher_blind_logprobs"].isNull();
          require(!(has_pmi && (has_priv || has_blind)),
                  "use either teacher_pmi or teacher_priv_logprobs+teacher_blind_logprobs");
          require(has_priv == has_blind,
                  "teacher_priv_logprobs and teacher_blind_logprobs must be provided together");
          if (has_pmi) {
            require(turn["teacher_pmi"].isArray() &&
                        turn["teacher_pmi"].size() == ids.size(),
                    "teacher_pmi must align with tokens");
          }
          if (has_priv) {
            require(turn["teacher_priv_logprobs"].isArray() &&
                        turn["teacher_priv_logprobs"].size() == ids.size() &&
                        turn["teacher_blind_logprobs"].isArray() &&
                        turn["teacher_blind_logprobs"].size() == ids.size(),
                    "teacher_priv_logprobs/teacher_blind_logprobs must align with tokens");
          }
          const bool has_cls =
              turn.isMember("token_classes") && !turn["token_classes"].isNull();
          if (has_cls) {
            require(turn["token_classes"].isArray() &&
                        turn["token_classes"].size() == ids.size(),
                    "token_classes must align with tokens");
          }
          require(s.tokens.size() + ids.size() <= size_t(o_.ctx),
                  "training history of " +
                      std::to_string(s.tokens.size() + ids.size()) +
                      " tokens exceeds ctx " + std::to_string(o_.ctx) +
                      "; no truncation is performed (raise --ctx)");
          const float nan_val = std::numeric_limits<float>::quiet_NaN();
          for (size_t i = 0; i < ids.size(); ++i) {
            const auto &m = mask[Json::ArrayIndex(i)];
            require(m.isBool() ||
                        (m.isInt() && (m.asInt() == 0 || m.asInt() == 1)),
                    "loss_mask entries must be boolean or 0/1");
            const auto &a = adv.isArray() ? adv[Json::ArrayIndex(i)] : adv;
            require(a.isNumeric() && std::isfinite(a.asFloat()) &&
                        std::abs(a.asFloat()) <= 1e6f,
                    "invalid signed advantage");
            bool selected = m.asBool() && !s.tokens.empty();
            if (selected)
              ++kept;
            float weight = selected ? a.asFloat() : 0.0f;
            TokenRlMeta rm;
            if (selected && has_beh) {
              const auto &bv = turn[beh_key][Json::ArrayIndex(i)];
              if (!bv.isNull()) {
                require(bv.isNumeric() && std::isfinite(bv.asFloat()) &&
                            bv.asFloat() <= 1e-4f,
                        "behavior_logprobs entries must be finite <= 0");
                rm.behavior_logp = bv.asFloat();
                s.has_rl_meta = true;
              }
            }
            if (selected && has_ref) {
              const auto &rv = turn["ref_logprobs"][Json::ArrayIndex(i)];
              if (!rv.isNull()) {
                require(rv.isNumeric() && std::isfinite(rv.asFloat()) &&
                            rv.asFloat() <= 1e-4f,
                        "ref_logprobs entries must be finite <= 0");
                rm.ref_logp = rv.asFloat();
                s.has_rl_meta = true;
              }
            }
            float pmi_v = nan_val;
            if (selected && has_pmi) {
              const auto &pv = turn["teacher_pmi"][Json::ArrayIndex(i)];
              if (!pv.isNull()) {
                require(pv.isNumeric() && std::isfinite(pv.asFloat()) &&
                            std::abs(pv.asFloat()) <= 1e4f,
                        "teacher_pmi entries must be finite");
                pmi_v = pv.asFloat();
                s.has_opd = true;
              }
            } else if (selected && has_priv) {
              const auto &pr =
                  turn["teacher_priv_logprobs"][Json::ArrayIndex(i)];
              const auto &bl =
                  turn["teacher_blind_logprobs"][Json::ArrayIndex(i)];
              if (!pr.isNull() && !bl.isNull()) {
                require(pr.isNumeric() && std::isfinite(pr.asFloat()) &&
                            pr.asFloat() <= 1e-4f && bl.isNumeric() &&
                            std::isfinite(bl.asFloat()) && bl.asFloat() <= 1e-4f,
                        "teacher_priv_logprobs/teacher_blind_logprobs entries must be finite <= 0");
                pmi_v = static_cast<float>(pr.asDouble() - bl.asDouble());
                s.has_opd = true;
              }
            }
            int cls_v = 1;
            if (has_cls) {
              s.has_token_classes = true;
              const auto &cv = turn["token_classes"][Json::ArrayIndex(i)];
              if (cv.isNull()) {
                cls_v = 0;
              } else {
                require(cv.isInt() && cv.asInt() >= 0,
                        "token_classes entries must be non-negative integers or null");
                cls_v = cv.asInt();
              }
            }
            if (!selected) {
              rm.behavior_logp = nan_val;
              rm.ref_logp = nan_val;
              pmi_v = nan_val;
              cls_v = 0;
            }
            any_weight |= (weight != 0.0f) ||
                          (bwd_opts.kl_beta > 0.0f && std::isfinite(rm.ref_logp));
            s.tokens.push_back(ids[i]);
            s.weights.push_back(weight);
            s.rl_meta.push_back(rm);
            s.teacher_pmi.push_back(pmi_v);
            s.token_classes.push_back(cls_v);
          }
        };
        if (row.isMember("turns")) {
          require(!row.isMember("tokens") && row["turns"].isArray() &&
                      !row["turns"].empty(),
                  "use tokens or nonempty turns");
          require(!row["advantages"].isArray(),
                  "multi-turn sample-level advantages must be scalar; put arrays "
                  "inside each turn");
          for (const auto &turn : row["turns"])
            append(turn, row["advantages"]);
        } else
          append(row, Json::Value());
        require(s.tokens.size() >= 2,
                "training sample needs at least two tokens");
        positions += s.tokens.size() - 1;
        any_opd_input |= s.has_opd;
        batch.push_back(std::move(s));
      }
      if (any_opd_input) {
        // Group slices sharing an episode_id (e.g. folded multi-epoch rollouts)
        // in deterministic first-seen order so within-episode zero-mean
        // standardization covers the entire episode.
        std::vector<std::string> ep_order;
        std::unordered_map<std::string, std::vector<size_t>> ep_groups;
        for (size_t idx = 0; idx < batch.size(); ++idx) {
          if (!batch[idx].has_opd)
            continue;
          const std::string key =
              batch[idx].episode_id.empty()
                  ? ("__sample_" + std::to_string(idx))
                  : ("ep:" + batch[idx].episode_id);
          auto &vec = ep_groups[key];
          if (vec.empty())
            ep_order.push_back(key);
          vec.push_back(idx);
        }
        for (const auto &key : ep_order) {
          std::vector<AnchorOpdSlice> slices;
          for (size_t idx : ep_groups[key]) {
            auto &s = batch[idx];
            slices.push_back(AnchorOpdSlice{
                &s.weights, &s.teacher_pmi,
                s.has_token_classes ? &s.token_classes : nullptr});
          }
          apply_anchor_opd_episode(slices, opd_cfg, &opd_stats);
        }
      }
      global_kept = kept;
      if (dp_active) {
        require(r.isMember("global_trained_tokens") &&
                    r["global_trained_tokens"].isUInt64(),
                "DP train requires global_trained_tokens");
        global_kept = r["global_trained_tokens"].asUInt64();
        require(global_kept > 0, "global_trained_tokens must be > 0");
      } else {
        require(kept > 0, "batch has no selected prediction targets");
      }
    } catch (...) {
      if (!dp_active)
        throw;
      validation_error = std::current_exception();
    }
#ifdef RWKV_NCCL_DP
    if (dp_) {
      // Synchronize validation outcome across all DP ranks before entering
      // backward/AllReduce so a single-rank 400/409 can never deadlock NCCL.
      const float local_err = validation_error ? 1.0f : 0.0f;
      const float global_err = dp_->sum_loss(local_err, stream_.value);
      if (validation_error)
        std::rethrow_exception(validation_error);
      if (global_err > 0.0f)
        throw HttpError(
            400,
            "peer DP rank rejected /v1/train request; aborted before backward");
      any_weight = dp_->sum_loss(any_weight ? 1.0f : 0.0f, stream_.value) > 0;
    }
#endif
    Json::Value out;
    out["policy_version"] = p->version;
    out["policy_lag"] = Json::UInt64(policy_lag);
    out["trained_tokens"] = Json::UInt64(kept);
    out["total_tokens"] = Json::UInt64(positions);
    out["learning_rate"] = lr;
    out["max_grad_norm"] = max_grad_norm;
    auto started = Clock::now();
    float loss = 0;
    double grad_norm = 0;
    RlBackwardStats rl_stats;
    if (any_weight) {
#ifdef RWKV_NCCL_DP
      if (dp_) {
        std::exception_ptr failure;
        try {
          loss = accumulate_gradients(batch, global_kept, bwd_opts, &rl_stats);
          sync();
        } catch (...) {
          // Peers must reach the same collective even if a local window OOMs.
          failure = std::current_exception();
          loss = std::numeric_limits<float>::quiet_NaN();
        }
        loss = dp_->sum_loss(loss, stream_.value);
        if (failure)
          std::rethrow_exception(failure);
        if (!std::isfinite(loss))
          throw std::runtime_error("DP backward failed or produced nonfinite loss; optimizer not executed");
        if (trainer_)
          dp_->sum(trainer_->gradient_data(), trainer_->gradient_size(), stream_.value);
        else
          dp_->sum(gradient_.p, gradient_.n, stream_.value);
      } else
#endif
      {
        loss = accumulate_gradients(batch, global_kept, bwd_opts, &rl_stats);
        if (!std::isfinite(loss))
          throw std::runtime_error("nonfinite batch loss; optimizer not executed");
      }
      if (trainer_)
        grad_norm = trainer_->update(lr, step_ + 1, max_grad_norm);
      else {
        // Accumulate samples on GPU and transfer only once for validation.
        const auto accumulated = download(gradient_, stream_.value);
        for (float v : accumulated) {
          if (!std::isfinite(v) || std::abs(v) > 1e18f)
            throw std::runtime_error(
                "nonfinite/overflow state gradient; optimizer not executed");
          grad_norm += double(v) * v;
        }
        grad_norm = std::sqrt(grad_norm);
        AdamConfig adam;
        adam.learning_rate = lr;
        if (max_grad_norm > 0.0f && grad_norm > double(max_grad_norm))
          adam.grad_scale = float(double(max_grad_norm) / grad_norm);
        adam_update_state_f32(stream_.value, initial_.p, gradient_.p, adam_m_.p,
                              adam_v_.p, initial_.n, step_ + 1, adam, true);
      }
      sync();
      ++step_;
    }
    out["updated"] = any_weight;
    out["publish_required"] = any_weight;
    out["step"] = Json::UInt64(step_);
    out["loss"] = loss;
    const bool clipped =
        (any_weight && max_grad_norm > 0.0f && grad_norm > double(max_grad_norm));
    const double grad_clip_scale =
        clipped ? (double(max_grad_norm) / grad_norm) : 1.0;
    const double grad_norm_post_clip =
        any_weight ? (grad_norm * grad_clip_scale) : 0.0;
    out["grad_norm"] = grad_norm;
    out["grad_norm_clipped"] = clipped;
    out["grad_clip_scale"] = grad_clip_scale;
    out["grad_norm_post_clip"] = grad_norm_post_clip;
    if (trainer_ && trainer_->is_nora()) {
      out["grad_norm_b"] = any_weight ? trainer_->last_grad_norm_b() : 0.0;
      out["grad_norm_a"] = any_weight ? trainer_->last_grad_norm_a() : 0.0;
    }
    if (rl_stats.is_tokens > 0) {
      out["mean_is_ratio"] = rl_stats.is_ratio_sum / double(rl_stats.is_tokens);
      out["clip_fraction"] =
          double(rl_stats.clipped_tokens) / double(rl_stats.is_tokens);
      out["tis_capped_fraction"] =
          double(rl_stats.tis_capped_tokens) / double(rl_stats.is_tokens);
    }
    if (rl_stats.kl_tokens > 0) {
      out["mean_kl_k3"] = rl_stats.kl_k3_sum / double(rl_stats.kl_tokens);
    }
    if (any_opd_input || opd_cfg.lambda > 0.0f) {
      auto &ao = out["anchor_opd"];
      ao["enabled"] = (any_opd_input && opd_cfg.lambda > 0.0f);
      ao["lambda"] = opd_cfg.lambda;
      ao["episodes"] = Json::UInt64(opd_stats.episodes);
      ao["active_tokens"] = Json::UInt64(opd_stats.active_tokens);
      ao["neutral_tokens"] = Json::UInt64(opd_stats.neutral_tokens);
      ao["max_zero_mean_residual"] = opd_stats.max_zero_mean_residual;
      ao["sign_violations"] = Json::UInt64(opd_stats.sign_violations);
      if (opd_stats.pmi_pos_count > 0)
        ao["mean_pmi_pos"] =
            opd_stats.pmi_pos_sum / double(opd_stats.pmi_pos_count);
      if (opd_stats.pmi_neg_count > 0)
        ao["mean_pmi_neg"] =
            opd_stats.pmi_neg_sum / double(opd_stats.pmi_neg_count);
      if (opd_stats.pmi_pos_count > 0 && opd_stats.pmi_neg_count > 0) {
        ao["pass_minus_fail_pmi"] =
            (opd_stats.pmi_pos_sum / double(opd_stats.pmi_pos_count)) -
            (opd_stats.pmi_neg_sum / double(opd_stats.pmi_neg_count));
      }
      if (opd_stats.factor_count > 0) {
        ao["mean_factor"] =
            opd_stats.factor_sum / double(opd_stats.factor_count);
        ao["clamp_low_fraction"] =
            double(opd_stats.clamp_low) / double(opd_stats.factor_count);
        ao["clamp_high_fraction"] =
            double(opd_stats.clamp_high) / double(opd_stats.factor_count);
      }
    }
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  Json::Value publish(const Json::Value &r) {
    if (is_actor_only())
      throw HttpError(400, "publish is disabled in actor role");
    require(r["expected_step"].isUInt64(), "publish requires expected_step");
    if (r["expected_step"].asUInt64() != step_)
      throw HttpError(409, "learner step changed");
    // checkpoint:true implies save and adds the optimizer state.
    bool checkpoint = flag(r, "checkpoint", false);
    bool save = flag(r, "save", false) || checkpoint;
    const bool changed = policies_.back()->step != step_;
    std::shared_ptr<Policy> next;
    if (changed) {
      ++version_;
      next = snapshot();
    } else
      next = policies_.back();
    Json::Value out;
    if (!next->directory.empty())
      out["directory"] = next->directory;
#ifdef RWKV_NCCL_DP
    const bool primary = !dp_ || rwkv_dp::rank() == 0;
#else
    const bool primary = true;
#endif
    if (save && next->directory.empty() && primary) {
      auto file_id = run_id_;
      std::replace(file_id.begin(), file_id.end(), ':', '_');
      const auto dir = std::filesystem::path(o_.output) /
                       (file_id + "-step-" + std::to_string(step_));
      const auto temp = dir.string() + ".tmp";
      if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
        throw HttpError(409, "policy export destination exists");
      std::filesystem::create_directories(temp);
      try {
        save_state_checkpoint_pth(temp + "/state.pth", stream_.value,
                                  learner_.layers, learner_.heads, 64,
                                  initial_.p);
        if (trainer_)
          trainer_->export_adapter(temp + "/adapter.pth");
        else if (fixed_package_) {
          rwkv7_miss::save_adapter_pth(
              temp + "/adapter.pth", fixed_package_->manifest,
              fixed_package_->tensors, fixed_package_->data);
        }
        Json::Value meta;
        meta["policy_version"] = next->version;
        meta["step"] = Json::UInt64(step_);
        meta["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
        meta["gemm_mode"] = o_.gemm_mode;
        meta["base_fingerprint"] = model_.base_fingerprint();
        std::ofstream f(temp + "/policy.json");
        f << meta;
        f.close();
        if (!f)
          throw std::runtime_error("failed to write policy metadata");
        std::filesystem::rename(temp, dir);
        next->directory = dir.string();
        out["directory"] = next->directory;
      } catch (...) {
        std::filesystem::remove_all(temp);
        throw;
      }
    }
    if (checkpoint && primary) {
      const auto dir = std::filesystem::path(next->directory) / "training";
      if (!std::filesystem::exists(dir)) {
        if (trainer_)
          trainer_->checkpoint(dir.string(), step_, 0, 0, initial_.p,
                               initial_.n);
        else
          save_state_training(dir.string());
      }
      out["checkpoint"] = dir.string();
    }
    // The single worker finishes old requests before this atomic publication.
    // Retained versions share one bounded cache. Reference weights survive
    // retirement for KL scoring, but their rollout prefixes must not survive
    // or repopulate an otherwise retired namespace.
    if (changed) {
      // Update fixed-address rollout mirror in-place only after any save/
      // checkpoint succeeded so active weights stay atomic with policies_.
      sync_active_policy_inplace();
      if (decoder_ && policies_.size() >= size_t(o_.versions))
        decoder_->invalidate_graphs();
      policies_.push_back(std::move(next));
    }
    while (policies_.size() > size_t(o_.versions)) {
      auto &retired = policies_.front();
      retired->cache_enabled = false;
      cache_->erase_identity(retired->version);
      policies_.pop_front();
    }
    if (!o_.weights_shm.empty() && primary) {
      auto w_start = Clock::now();
      const size_t bytes = write_weights_shm_file(o_.weights_shm);
      out["weights_shm_path"] = o_.weights_shm;
      out["weights_shm_bytes"] = Json::UInt64(bytes);
      out["weight_export_seconds"] =
          std::chrono::duration<double>(Clock::now() - w_start).count();
    }
    out["policy_version"] = policies_.back()->version;
    out["step"] = Json::UInt64(step_);
    return out;
  }
};

// Bounded single GPU worker: IO threads only enqueue/deliver JSON. Supports
// both legacy serialized mode and continuous-batching async rollout mode where
// concurrent /v1/completions dynamically merge into BatchDecoder and refill
// freed slots on every single decode step (while sub-15ms /v1/weights/sync runs
// atomically between decode steps with zero graph re-capture).
class Worker {
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::deque<std::shared_ptr<Runtime::ContinuousReq>> comp_queue_;
  bool stop_ = false;
  bool continuous_ = false;
  Runtime *runtime_ = nullptr;
  std::thread thread_;

public:
  Worker(const std::string &gemm_mode, Runtime *runtime = nullptr,
         bool continuous_batching = false)
      : continuous_(continuous_batching && runtime != nullptr),
        runtime_(runtime) {
    int dev = 0;
    gpu_check(cudaGetDevice(&dev), "Worker query device");
    const bool consistent = (gemm_mode != "auto");
    const bool tensor_cores = (gemm_mode == "bf16");
    thread_ = std::thread([this, consistent, tensor_cores, dev] {
      gpu_check(cudaSetDevice(dev), "Worker bind device");
      set_consistent_forward(consistent, tensor_cores, kOnlineRlPinnedRows);
      if (!continuous_) {
        for (;;) {
          std::function<void()> job;
          {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty())
              return;
            job = std::move(queue_.front());
            queue_.pop_front();
          }
          job();
        }
      }
      // Continuous-batching GPU owner loop.
      std::vector<Runtime::ActiveSlot> active_slots;
      std::deque<Runtime::ActiveSlot> pending_slots;
      float active_temp = 1.0f;
      for (;;) {
        std::deque<std::function<void()>> ctrl_jobs;
        std::deque<std::shared_ptr<Runtime::ContinuousReq>> new_reqs;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (queue_.empty() && comp_queue_.empty() && active_slots.empty() &&
              pending_slots.empty()) {
            cv_.wait(lock, [&] {
              return stop_ || !queue_.empty() || !comp_queue_.empty();
            });
          }
          if (stop_ && queue_.empty() && comp_queue_.empty() &&
              active_slots.empty() && pending_slots.empty())
            return;
          ctrl_jobs.swap(queue_);
          new_reqs.swap(comp_queue_);
        }
        // 1. Run high-priority control jobs (e.g. /v1/weights/sync, /health,
        // /v1/logprobs, /v1/train, /v1/publish) cleanly between decode steps.
        while (!ctrl_jobs.empty()) {
          auto job = std::move(ctrl_jobs.front());
          ctrl_jobs.pop_front();
          job();
        }
        // 2. Admit newly arrived continuous-batching completion requests.
        while (!new_reqs.empty()) {
          auto req = std::move(new_reqs.front());
          new_reqs.pop_front();
          if (req->remaining_rows == 0) {
            try {
              const auto h = runtime_->health();
              req->resolve(runtime_->format_completions_response(
                  h["policy_version"].asString(), h["published_step"].asUInt64(),
                  h["published_step"].asUInt64(), req->temperature,
                  req->requested_max_new, req->rows, req->started));
            } catch (...) {
              req->reject(std::current_exception());
            }
            continue;
          }
          for (size_t i = 0; i < req->rows.size(); ++i) {
            if (req->rows[i].active)
              pending_slots.push_back({req, int(i)});
          }
        }
        // 3. Step all active + newly admitted rows together by 1 decode token.
        if (!active_slots.empty() || !pending_slots.empty()) {
          try {
            runtime_->continuous_admit_and_step(active_slots, pending_slots,
                                                active_temp);
          } catch (...) {
            auto err = std::current_exception();
            std::set<Runtime::ContinuousReq *> failed;
            for (auto &s : active_slots) {
              if (failed.insert(s.req.get()).second) {
                try {
                  s.req->reject(err);
                } catch (...) {
                }
              }
            }
            active_slots.clear();
          }
        }
      }
    });
  }
  ~Worker() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  bool enqueue(std::function<void()> job) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || queue_.size() >= 64)
      return false;
    queue_.push_back(std::move(job));
    cv_.notify_one();
    return true;
  }
  bool enqueue_completion(std::shared_ptr<Runtime::ContinuousReq> req) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || !continuous_ || comp_queue_.size() >= 256)
      return false;
    comp_queue_.push_back(std::move(req));
    cv_.notify_one();
    return true;
  }
};
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
std::string status_text(int status) {
  switch (status) {
  case 200:
    return "OK";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 405:
    return "Method Not Allowed";
  case 409:
    return "Conflict";
  case 500:
    return "Internal Server Error";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}

bool write_all(int fd, const char *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, buf + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

void send_json(int fd, const Json::Value &body, int status = 200) {
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  std::string payload = Json::writeString(wb, body);
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << ' ' << status_text(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string h = hdr.str();
  if (write_all(fd, h.data(), h.size()))
    write_all(fd, payload.data(), payload.size());
  ::shutdown(fd, SHUT_WR);
  ::close(fd);
}

std::string to_lower_ascii(std::string s) {
  for (char &c : s)
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c - 'A' + 'a');
  return s;
}

bool read_exact(int fd, std::string &out, size_t needed) {
  while (out.size() < needed) {
    char tmp[65536];
    size_t want = std::min(sizeof(tmp), needed - out.size());
    ssize_t n = ::recv(fd, tmp, want, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR)
        continue;
      return false;
    }
    out.append(tmp, static_cast<size_t>(n));
  }
  return true;
}
#else
void respond(const std::function<void(const drogon::HttpResponsePtr &)> &cb,
             const Json::Value &body, int status = 200) {
  auto response = drogon::HttpResponse::newHttpJsonResponse(body);
  response->setStatusCode(static_cast<drogon::HttpStatusCode>(status));
  cb(response);
}
#endif
} // namespace
int run(int argc, char **argv, bool miss, bool nora) {
  try {
    Options o = parse(argc, argv, miss, nora);
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
    std::signal(SIGPIPE, SIG_IGN);
#ifdef RWKV_NCCL_DP
    std::unique_ptr<rwkv_dp::Group> dp_group;
    if (!o.devices.empty()) {
      const int launch_status = rwkv_dp::launch(o.devices);
      if (launch_status >= 0)
        return launch_status;
      dp_group = std::make_unique<rwkv_dp::Group>();
      o.port += rwkv_dp::rank();
    }
    Runtime runtime(o, miss, nora, dp_group.get());
#else
    Runtime runtime(o, miss, nora);
#endif
    Worker worker(o.gemm_mode, &runtime, o.continuous_batching);

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0)
      throw std::runtime_error("socket() failed");
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(o.port));
    if (o.host == "0.0.0.0" || o.host.empty())
      addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
      ::close(server_fd);
      throw std::runtime_error("invalid IPv4 host: " + o.host);
    }
    if (::bind(server_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) <
        0) {
      ::close(server_fd);
      throw std::runtime_error("bind() failed on " + o.host + ":" +
                               std::to_string(o.port));
    }
    if (::listen(server_fd, 128) < 0) {
      ::close(server_fd);
      throw std::runtime_error("listen() failed");
    }

#ifdef RWKV_NCCL_DP
    if (dp_group) {
      std::cout << "Online RL " << (nora ? "NoRA" : miss ? "MiSS" : "state")
                << " DP rank=" << rwkv_dp::rank() << '/' << rwkv_dp::size()
                << " ready http://" << o.host << ':' << o.port << std::endl;
    } else
#endif
    {
      std::cout << "Online RL " << (nora ? "NoRA" : miss ? "MiSS" : "state")
                << " ready http://" << o.host << ':' << o.port << std::endl;
    }

    auto handle_client = [&](int cfd) {
      int nodelay = 1;
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
      std::string buf;
      buf.reserve(8192);
      size_t hdr_end = std::string::npos;
      while (buf.size() < 65536) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos)
          break;
        char tmp[4096];
        ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR)
            continue;
          ::close(cfd);
          return;
        }
        buf.append(tmp, static_cast<size_t>(n));
      }
      if (hdr_end == std::string::npos) {
        Json::Value err;
        err["error"] = "malformed HTTP header";
        send_json(cfd, err, 400);
        return;
      }
      std::string header_block = buf.substr(0, hdr_end);
      std::string body_str = buf.substr(hdr_end + 4);
      std::istringstream hs(header_block);
      std::string method, path, proto;
      hs >> method >> path >> proto;
      size_t qpos = path.find('?');
      if (qpos != std::string::npos)
        path = path.substr(0, qpos);

      size_t content_len = 0;
      bool expect_continue = false;
      std::string line;
      std::getline(hs, line);
      while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos)
          continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
          v.erase(v.begin());
        if (k == "content-length") {
          try {
            content_len = std::stoull(v);
          } catch (...) {
            Json::Value err;
            err["error"] = "invalid Content-Length";
            send_json(cfd, err, 400);
            return;
          }
        } else if (k == "expect" &&
                   to_lower_ascii(v).find("100-continue") !=
                       std::string::npos) {
          expect_continue = true;
        }
      }
      if (content_len > 64ULL * 1024ULL * 1024ULL) {
        Json::Value err;
        err["error"] = "request body exceeds 64 MiB";
        send_json(cfd, err, 400);
        return;
      }
      if (expect_continue) {
        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
        write_all(cfd, cont, 25);
      }
      if (!read_exact(cfd, body_str, content_len)) {
        ::close(cfd);
        return;
      }
      body_str.resize(content_len);

      Json::Value value(Json::objectValue);
      if (method == "POST") {
        Json::CharReaderBuilder rb;
        std::string errs;
        std::unique_ptr<Json::CharReader> reader(rb.newCharReader());
        if (body_str.empty() ||
            !reader->parse(body_str.data(), body_str.data() + body_str.size(),
                           &value, &errs) ||
            !value.isObject()) {
          Json::Value err;
          err["error"] = "expected a JSON object";
          send_json(cfd, err, 400);
          return;
        }
      } else if (method != "GET") {
        Json::Value err;
        err["error"] = "method not allowed";
        send_json(cfd, err, 405);
        return;
      }

      // Tokenize / detokenize are pure CPU const operations — never stall them
      // behind GPU decode or training!
      if (method == "POST" && path == "/v1/tokenize") {
        try {
          send_json(cfd, runtime.tokenize(value), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }
      if (method == "POST" && path == "/v1/detokenize") {
        try {
          send_json(cfd, runtime.detokenize(value), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }
      if (method == "POST" && path == "/v1/completions" &&
          runtime.can_continuous_batch(value)) {
        try {
          auto req = runtime.parse_continuous_req(value);
          auto fut = req->promise.get_future();
          if (!worker.enqueue_completion(std::move(req))) {
            Json::Value err;
            err["error"] = "GPU rollout queue is full";
            send_json(cfd, err, 503);
            return;
          }
          send_json(cfd, fut.get(), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }

      std::function<Json::Value(const Json::Value &)> action;
      if (method == "GET" && path == "/health")
        action = [&](const Json::Value &) { return runtime.health(); };
      else if (method == "POST" && path == "/v1/completions")
        action = [&](const Json::Value &r) { return runtime.completions(r); };
      else if (method == "POST" && path == "/v1/logprobs")
        action = [&](const Json::Value &r) { return runtime.logprobs(r); };
      else if (method == "POST" && path == "/v1/train")
        action = [&](const Json::Value &r) { return runtime.train(r); };
      else if (method == "POST" && path == "/v1/publish")
        action = [&](const Json::Value &r) { return runtime.publish(r); };
      else if (method == "POST" && path == "/v1/weights/export")
        action = [&](const Json::Value &r) { return runtime.weights_export(r); };
      else if (method == "POST" && path == "/v1/weights/sync")
        action = [&](const Json::Value &r) { return runtime.weights_sync(r); };
      else {
        Json::Value err;
        err["error"] = "not found: " + path;
        send_json(cfd, err, 404);
        return;
      }

      if (!worker.enqueue([cfd, action = std::move(action),
                           value = std::move(value)] {
            try {
              send_json(cfd, action(value), 200);
            } catch (const HttpError &e) {
              Json::Value err;
              err["error"] = e.what();
              send_json(cfd, err, e.status);
            } catch (const std::exception &e) {
              Json::Value err;
              err["error"] = e.what();
              send_json(cfd, err, 500);
            }
          })) {
        Json::Value err;
        err["error"] = "GPU work queue is full";
        send_json(cfd, err, 503);
      }
    };

    for (;;) {
      int cfd = ::accept(server_fd, nullptr, nullptr);
      if (cfd < 0) {
        if (errno == EINTR)
          continue;
        break;
      }
      std::thread(handle_client, cfd).detach();
    }
    ::close(server_fd);
    return 0;
#else
    Runtime runtime(o, miss, nora);
    Worker worker(o.gemm_mode, &runtime, o.continuous_batching);
    auto route = [&](const std::string &path, drogon::HttpMethod method,
                     auto action) {
      drogon::app().registerHandler(
          path,
          [&, action, method](
              const drogon::HttpRequestPtr &req,
              std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
            auto body = req->getJsonObject();
            if (method == drogon::Post && (!body || !body->isObject())) {
              Json::Value error;
              error["error"] = "expected a JSON object";
              respond(callback, error, 400);
              return;
            }
            Json::Value value = body ? *body : Json::Value(Json::objectValue);
            auto cb = std::move(callback);
            if (!worker.enqueue([&, action, value = std::move(value), cb] {
                  try {
                    respond(cb, action(value));
                  } catch (const HttpError &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, e.status);
                  } catch (const std::exception &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, 500);
                  }
                })) {
              Json::Value error;
              error["error"] = "GPU work queue is full";
              respond(cb, error, 503);
            }
          },
          {method});
    };
    route("/health", drogon::Get,
          [&](const Json::Value &) { return runtime.health(); });
    drogon::app().registerHandler(
        "/v1/tokenize",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          try {
            respond(callback, runtime.tokenize(*body));
          } catch (const HttpError &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, e.status);
          } catch (const std::exception &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, 500);
          }
        },
        {drogon::Post});
    drogon::app().registerHandler(
        "/v1/detokenize",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          try {
            respond(callback, runtime.detokenize(*body));
          } catch (const HttpError &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, e.status);
          } catch (const std::exception &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, 500);
          }
        },
        {drogon::Post});
    drogon::app().registerHandler(
        "/v1/completions",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          Json::Value value = *body;
          auto cb = std::move(callback);
          if (runtime.can_continuous_batch(value)) {
            try {
              auto creq = runtime.parse_continuous_req(value);
              creq->on_done = [cb](const Json::Value &res, int status) {
                respond(cb, res, status);
              };
              if (!worker.enqueue_completion(std::move(creq))) {
                Json::Value error;
                error["error"] = "GPU rollout queue is full";
                respond(cb, error, 503);
              }
            } catch (const HttpError &e) {
              Json::Value error;
              error["error"] = e.what();
              respond(cb, error, e.status);
            } catch (const std::exception &e) {
              Json::Value error;
              error["error"] = e.what();
              respond(cb, error, 500);
            }
            return;
          }
          if (!worker.enqueue([&, value = std::move(value), cb] {
                try {
                  respond(cb, runtime.completions(value));
                } catch (const HttpError &e) {
                  Json::Value error;
                  error["error"] = e.what();
                  respond(cb, error, e.status);
                } catch (const std::exception &e) {
                  Json::Value error;
                  error["error"] = e.what();
                  respond(cb, error, 500);
                }
              })) {
            Json::Value error;
            error["error"] = "GPU work queue is full";
            respond(cb, error, 503);
          }
        },
        {drogon::Post});
    route("/v1/logprobs", drogon::Post,
          [&](const Json::Value &r) { return runtime.logprobs(r); });
    route("/v1/train", drogon::Post,
          [&](const Json::Value &r) { return runtime.train(r); });
    route("/v1/publish", drogon::Post,
          [&](const Json::Value &r) { return runtime.publish(r); });
    route("/v1/weights/export", drogon::Post,
          [&](const Json::Value &r) { return runtime.weights_export(r); });
    route("/v1/weights/sync", drogon::Post,
          [&](const Json::Value &r) { return runtime.weights_sync(r); });
    std::cout << "Online RL "
              << (nora   ? "NoRA"
                  : miss ? "MiSS"
                         : "state")
              << " ready http://" << o.host << ':' << o.port << std::endl;
    drogon::app()
        // GPU jobs can run for minutes without socket traffic. Drogon's default
        // 60-second idle timeout otherwise closes a live training request.
        .setIdleConnectionTimeout(0)
        .setClientMaxBodySize(64 * 1024 * 1024)
        .setThreadNum(4)
        .addListener(o.host, o.port)
        .run();
    return 0;
#endif
  } catch (const std::exception &e) {
    std::cerr << "online RL server: " << e.what() << '\n';
    return 1;
  }
}
} // namespace rwkv_online_rl
