#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rwkv/server/router/route_helpers.hpp"

namespace rwkv7_server::router {

struct NormalizedResponseRequest {
  std::string system;
  std::vector<std::pair<std::string, std::string>> dialogue_messages;
  std::optional<int> max_output_tokens;
  ThinkType think_type = ThinkType::None;
  bool explicit_think_type = false;
  Json::Value text_format = Json::objectValue;
  Json::Value instructions = Json::nullValue;
  Json::Value metadata = Json::objectValue;
};

NormalizedResponseRequest parse_response_request(const Json::Value& body);

Json::Value initial_response(
    const NormalizedResponseRequest& parsed,
    const std::string& id,
    const std::string& model,
    const GenerateOptions& options);

Json::Value finish_response(
    Json::Value response,
    const std::string& text,
    int prompt_tokens,
    const InferenceEngine::GenerationStats& stats);

void start_responses_stream(
    ResponseStreamPtr stream,
    StreamTransportOptions transport,
    Json::Value initial,
    int prompt_tokens,
    GenerationTask task,
    std::function<void()> on_done = {});

}  // namespace rwkv7_server::router
