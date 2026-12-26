#pragma once
#include "../actor_decode.hpp"
#include "rwkv/bf16_training/advantage_equilibrium.hpp"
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
#include <iomanip>
#include <openssl/sha.h>
#include <unordered_map>
#ifdef RWKV_NCCL_DP
#include "../../training/nccl_dp.hpp"
#endif
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <json/json.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace rwkv_online_rl::detail {
using namespace rwkv_bf16_training;
using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return double(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                    .count()) /
         1e6;
}
struct HttpError : std::runtime_error {
  int status;
  HttpError(int code, const std::string &s)
      : std::runtime_error(s), status(code) {}
};
inline void require(bool value, const std::string &s) {
  if (!value)
    throw HttpError(400, s);
}
inline int number(const Json::Value &v, const char *key, int fallback, int low,
                  int high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isInt(), std::string(key) + " must be an integer");
  int n = v[key].asInt();
  require(n >= low && n <= high, std::string(key) + " out of range");
  return n;
}
inline float real(const Json::Value &v, const char *key, float fallback,
                  float low, float high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isNumeric(), std::string(key) + " must be numeric");
  float f = v[key].asFloat();
  require(std::isfinite(f) && f >= low && f <= high,
          std::string(key) + " out of range");
  return f;
}
inline bool flag(const Json::Value &v, const char *key, bool fallback) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isBool(), std::string(key) + " must be boolean");
  return v[key].asBool();
}
inline constexpr int kOnlineRlPinnedRows = 512;
inline constexpr int kOnlineRlHipTileRows = 32;
inline constexpr std::size_t kMaxStopSequences = 64;

inline std::vector<std::string> text_stops(const Json::Value &value) {
  Json::Value list = value;
  if (value.isString()) {
    list = Json::Value(Json::arrayValue);
    list.append(value);
  }
  require(list.isArray() && list.size() <= kMaxStopSequences,
          "stop must be a string or an array of at most 64 strings");
  std::vector<std::string> result;
  for (const auto &s : list) {
    require(s.isString() && !s.asString().empty() && s.asString().size() <= 256,
            "each stop string must be 1..256 bytes");
    result.push_back(s.asString());
  }
  return result;
}

} // namespace rwkv_online_rl::detail
