#pragma once

#include <memory>

#include <json/json.h>

#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace rwkv7_server {

std::shared_ptr<TokenConstraint> make_json_schema_constraint(
    std::shared_ptr<TrieTokenizer> tokenizer,
    int vocab_size,
    const Json::Value& schema);

}  // namespace rwkv7_server
