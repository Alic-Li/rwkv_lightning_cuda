#pragma once

#include "rwkv/inference/rwkv_inference_engine.hpp"
#include "rwkv/inference/prefix_cache_pool.hpp"

namespace rwkv7_server {

struct InferenceEngine::PromptCache {
  PrefixRowLayout layout;
  std::mutex mutex;
  PrefixCachePool index;
  static constexpr size_t key_bytes = 65;  // effective_model_key is hex SHA-256
  PromptCache(PrefixCacheCapacity capacity, const IModelBackend& model);
  void transfer(unsigned char* slot, bool gpu, GenerationState& state, size_t row, float* logits,
                size_t vocab, bool save);
};

}  // namespace rwkv7_server
