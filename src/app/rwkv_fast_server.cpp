#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

#include <drogon/drogon.h>

#include "rwkv/server/rwkv_api_service.hpp"
#include "rwkv/server/router/route_helpers.hpp"
#include "rwkv/inference/rwkv_inference_engine.hpp"
#include "rwkv/server/rwkv_model_router.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include "rwkv/server/rwkv_state_cache.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/server/rwkv_uploaded_state_store.hpp"
#include "rwkv/version.hpp"

namespace {

std::atomic<bool> g_shutdown{false};

constexpr const char* kDefaultHost = "127.0.0.1";

void print_usage(const char* program) {
  std::cout
      << "Usage: " << program << " --model-path <path> --vocab-path <path> [options]\n"
      << "\n"
      << "Options:\n"
      << "  --model-path <path>     Path to an RWKV .pth or .rwkvq model file. Required.\n"
      << "  --vocab-path <path>     Path to rwkv_vocab_v20230424.txt. Required.\n"
      << "  --host <addr>           Host/interface to bind. Default: 127.0.0.1.\n"
      << "                          Use 0.0.0.0 explicitly to listen on all IPv4 interfaces.\n"
      << "  --port <port>           TCP port to bind. Default: 8000.\n"
      << "  --decode-batch-size <rows> Maximum active continuous decode rows. Default: 64.\n"
      << "  --mtp-path <path>       Enable MTP with an OpenMOSE .safetensors file. Default: off.\n"
      << "  --mtp-max-batch-size <rows> MTP active row limit, inclusive (1-128). Default: 32.\n"
      << "  --mtp-k <depth>         Draft tokens per MTP sweep (1-8). Default: 6.\n"
      << "  --mtp-min-confidence <p> One row: stop drafting when the joint confidence is below p. Default: 0.4 (0 = off).\n"
      << "  --mtp-copy-match <n>    One row: copy up to 8 tokens after an n-token match in the text so far. Default: 4 (0 = off).\n"
      << "  --mtp-stats             Log MTP acceptance for each decode segment.\n"
      << "  --chunk-size <tokens>   Prefill chunk size. Default: 128.\n"
      << "  --prefix-cache-capacity vram:XG,ram:XG (default vram:0G,ram:2G)\n"
      << "  --state-db-path <path>  SQLite state cache path. Default: rwkv_sessions.db in cwd.\n"
      << "  --password <token>      Require a bearer token or JSON password field.\n"
      << "  --wkv32                 Use fp32 WKV state with fp16 IO.\n"
      << "  --chunk-load            Stream model tensors from disk while loading.\n"
      << "  --cmix-sparse <mode>    Cmix sparse mode: no-fc (default, alias on) or off.\n"
      << "  --tune-cache <path>     W8A16 tuning cache file (default: alongside state DB).\n"
      << "                          Cache is per-service local state; keep it with the state DB.\n"
      << "  --retune                Force W8A16 tuning even when cache exists.\n"
      << "  --enable-dynamic-loading Treat --model-path as a directory of .pth/.rwkvq models.\n"
      << "  --initial-model <id>    Preload this model ID at startup in dynamic-loading mode.\n"
      << "  --help, -h              Show this help text.\n"
      << "  --version, -v           Print the version and exit.\n";
}

uint16_t parse_port(const std::string& value) {
  std::size_t parsed = 0;
  int port = 0;
  try {
    port = std::stoi(value, &parsed);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid value for --port: " + value);
  }
  if (parsed != value.size() || port < 1 || port > std::numeric_limits<uint16_t>::max()) {
    throw std::runtime_error("invalid value for --port: " + value);
  }
  return static_cast<uint16_t>(port);
}

int parse_positive_int(const std::string& option, const std::string& value) {
  std::size_t parsed = 0;
  int result = 0;
  try {
    result = std::stoi(value, &parsed);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid value for " + option + ": " + value);
  }
  if (parsed != value.size() || result <= 0) {
    throw std::runtime_error("invalid value for " + option + ": " + value);
  }
  return result;
}

std::string parse_cmix_sparse(const std::string& value) {
  if (value == "on") return "no-fc";
  if (value != "no-fc" && value != "off") {
    throw std::runtime_error("invalid value for --cmix-sparse: " + value);
  }
  return value;
}

std::string format_url_host(const std::string& host) {
  if (host.find(':') != std::string::npos &&
      !(host.size() >= 2 && host.front() == '[' && host.back() == ']')) {
    return "[" + host + "]";
  }
  return host;
}

void handle_signal(int) {
  g_shutdown = true;
  try {
    rwkv7_server::StateCacheManager::instance().shutdown();
  } catch (...) {
  }
  drogon::app().quit();
}

#ifdef _WIN32
void configure_windows_dll_search_path() {
  char exe_path[MAX_PATH] = {0};
  const DWORD n = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) {
    return;
  }

  std::filesystem::path lib_dir = std::filesystem::path(exe_path).parent_path() / "lib";
  if (!std::filesystem::exists(lib_dir)) {
    return;
  }

  // Ensure bundled DLLs in ./lib are discoverable regardless of the launch cwd.
  SetDllDirectoryA(lib_dir.string().c_str());
}
#endif

}  // namespace

int run_server(int argc, char* argv[]) {
#ifdef _WIN32
  configure_windows_dll_search_path();
#endif
  trantor::Logger::setLogLevel(trantor::Logger::kInfo);
  std::string model_path;
  std::string vocab_path;
  std::string host = kDefaultHost;
  std::string state_db_path = "rwkv_sessions.db";
  uint16_t port = 8000;
  int prefill_chunk_size = 128;
  rwkv7_server::PrefixCacheCapacity cache_capacity;
  int max_decode_batch_size = 64;
  rwkv7_server::MtpOptions mtp;
  bool use_wkv32 = false;
  bool chunk_load = false;
  bool enable_dynamic_loading = false;
  std::string initial_model;
  std::string cmix_sparse = "no-fc";
  std::string tune_cache;
  bool retune = false;
  std::optional<std::string> password;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto require_value = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + name);
      }
      return argv[++i];
    };
    if (arg == "--model-path") {
      model_path = require_value(arg);
    } else if (arg == "--prefix-cache-capacity") {
      cache_capacity = rwkv7_server::parse_prefix_cache_capacity(require_value(arg));
    } else if (arg == "--decode-batch-size") {
      max_decode_batch_size = parse_positive_int(arg, require_value(arg));
    } else if (arg == "--mtp-path") {
      mtp.path = require_value(arg);
      if (mtp.path.empty() || mtp.path.rfind("--", 0) == 0)
        throw std::runtime_error("missing value for --mtp-path");
    } else if (arg == "--mtp-max-batch-size") {
      mtp.max_batch_size = parse_positive_int(arg, require_value(arg));
    } else if (arg == "--mtp-k") {
      mtp.depth = parse_positive_int(arg, require_value(arg));
    } else if (arg == "--mtp-min-confidence") {
      mtp.min_confidence = std::stof(require_value(arg));
    } else if (arg == "--mtp-copy-match") {
      mtp.copy_match = std::stoi(require_value(arg));
    } else if (arg == "--mtp-stats") {
      mtp.stats = true;
    } else if (arg == "--vocab-path") {
      vocab_path = require_value(arg);
    } else if (arg == "--host") {
      host = require_value(arg);
    } else if (arg == "--state-db-path") {
      state_db_path = require_value(arg);
    } else if (arg == "--port") {
      port = parse_port(require_value(arg));
    } else if (arg == "--chunk-size") {
      prefill_chunk_size = parse_positive_int(arg, require_value(arg));
    } else if (arg == "--password") {
      password = require_value(arg);
    } else if (arg == "--wkv32") {
      use_wkv32 = true;
    } else if (arg == "--chunk-load") {
      chunk_load = true;
    } else if (arg == "--cmix-sparse") {
      cmix_sparse = parse_cmix_sparse(require_value(arg));
    } else if (arg == "--tune-cache") {
      tune_cache = require_value(arg);
    } else if (arg == "--retune") {
      retune = true;
    } else if (arg == "--enable-dynamic-loading") {
      enable_dynamic_loading = true;
    } else if (arg == "--initial-model") {
      initial_model = require_value(arg);
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (rwkv::is_version_flag(arg)) {
      return rwkv::print_version("rwkv_lighting_cuda");
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }

  if (model_path.empty()) {
    throw std::runtime_error("--model-path is required");
  }
  if (vocab_path.empty()) {
    throw std::runtime_error("--vocab-path is required");
  }
  if (host.empty()) {
    throw std::runtime_error("--host must not be empty");
  }
  if (!initial_model.empty() && !enable_dynamic_loading) {
    throw std::runtime_error("--initial-model requires --enable-dynamic-loading");
  }

  mtp.validate(use_wkv32);
  if (!mtp.path.empty() && !std::filesystem::is_regular_file(mtp.path))
    throw std::runtime_error("--mtp-path is not a regular file: " + mtp.path);

  const std::filesystem::path state_db_parent = std::filesystem::path(state_db_path).parent_path();
  const std::string tune_cache_directory = state_db_parent.empty()
      ? std::filesystem::current_path().string()
      : state_db_parent.string();

  auto tokenizer = std::make_shared<rwkv7_server::TrieTokenizer>();
  if (tokenizer->load(vocab_path) != rwkv7_server::kTokenizerSuccess) {
    throw std::runtime_error("failed to load tokenizer vocab: " + vocab_path);
  }

  std::unique_ptr<rwkv7_server::ModelRouter> models;
  int effective_decode_batch_size = max_decode_batch_size;
  if (enable_dynamic_loading) {
    models = std::make_unique<rwkv7_server::ModelRouter>(
        model_path, tokenizer, prefill_chunk_size, use_wkv32, chunk_load, cmix_sparse,
        tune_cache, retune, tune_cache_directory, max_decode_batch_size, cache_capacity, mtp);
    if (!initial_model.empty()) {
      models->load(initial_model);
      if (auto lease = models->try_acquire(); lease.has_value()) {
        effective_decode_batch_size = lease->engine().max_decode_batch_size();
      }
    }
  } else {
    auto model = std::make_shared<rwkv7_server::ModelBackend>(
        model_path, use_wkv32, chunk_load, cmix_sparse, tune_cache, retune,
        tune_cache_directory, mtp);
    auto engine = std::make_shared<rwkv7_server::InferenceEngine>(model, tokenizer, model->model_name(), prefill_chunk_size, cache_capacity, max_decode_batch_size);
    effective_decode_batch_size = engine->max_decode_batch_size();
    models = std::make_unique<rwkv7_server::ModelRouter>(std::move(engine));
  }
  rwkv7_server::StateCacheManager::instance().initialize(16, 32, state_db_path);

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  rwkv7_server::router::configure_generation_workers(std::max(64, effective_decode_batch_size));
  rwkv7_server::register_api_routes(*models, password);
  if (enable_dynamic_loading) {
    std::cout << "rwkv_lighting_cuda dynamic_model_directory=" << model_path
              << " initial_model=" << (models->current_model_id().empty() ? "none" : models->current_model_id())
              << std::endl;
  } else {
    std::cout << "rwkv_lighting_cuda model_name=" << models->current_model_id()
              << " model_path=" << model_path << std::endl;
  }
  std::cout << "rwkv_lighting_cuda vocab_path=" << vocab_path
            << " state_db_path=" << state_db_path
            << " host=" << host
            << " port=" << port
            << " decode_batch_size=" << effective_decode_batch_size
            << " mtp=" << (mtp.path.empty() ? "off" : "enabled")
            << " mtp_max_batch_size=" << mtp.max_batch_size
            << " mtp_k=" << mtp.depth
            << " mtp_min_confidence=" << mtp.min_confidence
            << " mtp_copy_match=" << mtp.copy_match
            << " mtp_stats=" << (mtp.stats ? "on" : "off")
            << " prefill_chunk_size=" << prefill_chunk_size
            << " wkv=" << (use_wkv32 ? "fp32io16" : "fp16")
            << " chunk_load=" << (chunk_load ? "enabled" : "disabled")
            << " cmix_sparse=" << cmix_sparse
            << " tune_cache=" << (tune_cache.empty() ? "default" : tune_cache)
            << " retune=" << (retune ? "enabled" : "disabled")
            << " dynamic_loading=" << (enable_dynamic_loading ? "enabled" : "disabled")
            << " password=" << (password.has_value() ? "enabled" : "disabled") << std::endl;
  const std::string url_host = format_url_host(host);
  for (const std::string& endpoint : std::vector<std::string>{
           "/v1/batch/completions",
           "/v1/score",
           "/translate/v1/batch-translate",
           "/state/chat/completions",
           "/state/status",
           "/state/delete",
           "/v1/server/status",
           "/v1/server/stop",
           "/v1/server/pause",
           "/v1/server/resume",
           "/v1/tokens/count",
           "/v1/chat/completions",
           "/v1/completions",
           "/v1/responses",
           "/v1/state/upload",
           "/v1/state/delete",
           "/v1/state/list",
           "/v1/models"}) {
      std::cout << "||      http://" << url_host << ":" << port << endpoint << std::endl;
  }
  std::cout << "listening on " << host << ":" << port << std::endl;
  std::cout << "Mamba Out!!! Nvidia Fuck You !!!" << std::endl;
  std::cout << "ROCm RWKV Is All You Need !!!" << std::endl;
  std::cout << "Boom Has Been Planted !!!" << std::endl;

  drogon::app()
      .addListener(host, port)
#ifndef _WIN32
      .setAfterAcceptSockOptCallback([](int fd) {
        int on = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
      })
#endif
      .setThreadNum(4)
      .setIdleConnectionTimeout(600)
      .enableCompressedRequest(true)
      .setClientMaxBodySize(rwkv7_server::kMaxUploadedStateBytes + (1ull << 20))
      .run();

  rwkv7_server::router::shutdown_generation_workers();
  rwkv7_server::UploadedStateStore::instance().shutdown();
  rwkv7_server::StateCacheManager::instance().shutdown();
  return 0;
}

int main(int argc, char* argv[]) {
  try {
    return run_server(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "rwkv_lighting_cuda: " << error.what() << std::endl;
    std::cerr << "Try '--help' for usage." << std::endl;
    return EXIT_FAILURE;
  }
}
