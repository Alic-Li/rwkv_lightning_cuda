#include "responses.hpp"

#include <ctime>
#include <stdexcept>

namespace rwkv7_server::router {
namespace {

Json::Value make_message(const Json::Value& response) {
  Json::Value item;
  item["id"] = "msg_" + response["id"].asString();
  item["type"] = "message";
  item["status"] = response["status"];
  item["role"] = "assistant";
  item["content"] = Json::arrayValue;
  return item;
}

Json::Value make_text_part(const std::string& text) {
  Json::Value part;
  part["type"] = "output_text";
  part["text"] = text;
  part["annotations"] = part["logprobs"] = Json::arrayValue;
  return part;
}

void reject_if_enabled(const Json::Value& body, const char* key) {
  if (!body.isMember(key) || body[key].isNull()) return;
  const auto& value = body[key];
  if (!value.isBool()) {
    throw std::invalid_argument(std::string(key) + " must be a boolean");
  }
  if (value.asBool()) {
    throw std::invalid_argument("responses supports stateless text input only");
  }
}

}  // namespace

NormalizedResponseRequest parse_response_request(const Json::Value& body) {
  if (!body.isObject()) {
    throw std::invalid_argument("Invalid JSON");
  }
  if ((body.isMember("previous_response_id") && !body["previous_response_id"].isNull()) ||
      (body.isMember("conversation") && !body["conversation"].isNull())) {
    throw std::invalid_argument("responses supports stateless text input only");
  }
  reject_if_enabled(body, "store");
  reject_if_enabled(body, "background");
  if (body.isMember("tools") && !body["tools"].isNull()) {
    const auto& tools = body["tools"];
    if (!tools.isArray() || !tools.empty()) {
      throw std::invalid_argument("responses supports stateless text input only");
    }
  }
  if (body.isMember("messages") || body.isMember("contents") ||
      body.isMember("response_format") || body.isMember("max_completion_tokens")) {
    throw std::invalid_argument("use input and text.format with responses");
  }

  NormalizedResponseRequest parsed;
  parsed.text_format["type"] = "text";
  parsed.explicit_think_type = has_explicit_think_type(body);
  parsed.think_type = parsed.explicit_think_type ? parse_think_type(body) : ThinkType::None;

  if (body.isMember("max_output_tokens") && !body["max_output_tokens"].isNull()) {
    const auto& max_out = body["max_output_tokens"];
    if (!max_out.isInt() || max_out.asInt() < 0) {
      throw std::invalid_argument("max_tokens must be a nonnegative integer");
    }
    parsed.max_output_tokens = max_out.asInt();
  }

  std::vector<std::string> system_parts;
  if (body.isMember("instructions") && !body["instructions"].isNull()) {
    const auto& instructions = body["instructions"];
    if (!instructions.isString()) {
      throw std::invalid_argument("instructions must be text");
    }
    parsed.instructions = instructions;
    if (!instructions.asString().empty()) {
      system_parts.push_back(instructions.asString());
    }
  }

  if (body.isMember("metadata") && !body["metadata"].isNull()) {
    const auto& metadata = body["metadata"];
    if (!metadata.isObject()) {
      throw std::invalid_argument("metadata must be an object");
    }
    parsed.metadata = metadata;
  }

  if (!body.isMember("input")) {
    throw std::invalid_argument("input must be text or a nonempty message array");
  }
  const auto& input = body["input"];
  if (input.isString()) {
    if (!input.asString().empty()) {
      parsed.dialogue_messages.emplace_back("User", input.asString());
    }
  } else if (input.isArray() && !input.empty()) {
    for (const auto& item : input) {
      if (!item.isObject()) {
        throw std::invalid_argument("input must contain messages");
      }
      if (item.isMember("type") && !item["type"].isNull()) {
        if (!item["type"].isString() || item["type"].asString() != "message") {
          throw std::invalid_argument("input must contain messages");
        }
      }
      if (!item.isMember("role") || !item["role"].isString()) {
        throw std::invalid_argument("unsupported input message role");
      }
      auto role = item["role"].asString();
      if (role == "developer") role = "system";
      if (role != "user" && role != "assistant" && role != "system") {
        throw std::invalid_argument("unsupported input message role");
      }
      if (!item.isMember("content")) {
        throw std::invalid_argument("expected message content");
      }
      const auto& content = item["content"];
      std::string text;
      if (content.isString()) {
        text = content.asString();
      } else if (content.isArray() && !content.empty()) {
        for (const auto& part : content) {
          if (!part.isObject() || !part.isMember("type") || !part["type"].isString() ||
              (part["type"].asString() != "input_text" &&
               part["type"].asString() != "output_text") ||
              !part.isMember("text") || !part["text"].isString()) {
            throw std::invalid_argument("only text content parts are supported");
          }
          text += part["text"].asString();
        }
      } else {
        throw std::invalid_argument("expected message content");
      }
      if (text.empty()) continue;
      if (role == "system") {
        system_parts.push_back(std::move(text));
      } else {
        role[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(role[0])));
        parsed.dialogue_messages.emplace_back(std::move(role), std::move(text));
      }
    }
  } else {
    throw std::invalid_argument("input must be text or a nonempty message array");
  }

  for (const auto& part : system_parts) {
    if (!parsed.system.empty()) parsed.system += '\n';
    parsed.system += part;
  }
  if (parsed.dialogue_messages.empty()) {
    parsed.dialogue_messages.emplace_back("User", "");
  }

  if (body.isMember("text") && !body["text"].isNull()) {
    const auto& text_cfg = body["text"];
    if (!text_cfg.isObject()) {
      throw std::invalid_argument("text must be an object");
    }
    if (text_cfg.isMember("format") && !text_cfg["format"].isNull()) {
      const auto& format = text_cfg["format"];
      if (!format.isObject()) {
        throw std::invalid_argument("text.format must be an object");
      }
      parsed.text_format = format;
    }
  }

  return parsed;
}

Json::Value initial_response(
    const NormalizedResponseRequest& parsed,
    const std::string& id,
    const std::string& model,
    const GenerateOptions& options) {
  Json::Value r;
  r["id"] = "resp_" + id;
  r["object"] = "response";
  r["created_at"] = Json::Int64(std::time(nullptr));
  r["model"] = model;
  r["status"] = "in_progress";
  r["output"] = Json::arrayValue;
  r["usage"] = r["error"] = r["incomplete_details"] = Json::nullValue;
  r["store"] = r["parallel_tool_calls"] = false;
  r["tools"] = Json::arrayValue;
  r["tool_choice"] = "none";
  r["instructions"] = parsed.instructions;
  r["metadata"] = parsed.metadata;
  r["temperature"] = options.temperature;
  r["top_p"] = options.top_p;
  r["max_output_tokens"] = options.max_tokens;
  r["text"]["format"] = parsed.text_format;
  return r;
}

Json::Value finish_response(
    Json::Value response,
    const std::string& text,
    int prompt_tokens,
    const InferenceEngine::GenerationStats& stats) {
  const bool truncated = stats.finish_reasons.at(0) == "length";
  response["status"] = (truncated || stats.stopped) ? "incomplete" : "completed";
  if (truncated) response["incomplete_details"]["reason"] = "max_output_tokens";
  auto item = make_message(response);
  item["content"].append(make_text_part(text));
  response["output"].append(item);
  auto& usage = response["usage"];
  usage["input_tokens"] = prompt_tokens;
  usage["output_tokens"] = stats.generated_tokens;
  usage["total_tokens"] = Json::Int64(prompt_tokens) + stats.generated_tokens;
  usage["input_tokens_details"]["cached_tokens"] = 0;
  usage["input_tokens_details"]["cache_write_tokens"] = 0;
  usage["output_tokens_details"]["reasoning_tokens"] = 0;
  return response;
}

void start_responses_stream(
    ResponseStreamPtr stream,
    StreamTransportOptions transport,
    Json::Value initial,
    int prompt_tokens,
    GenerationTask task,
    std::function<void()> on_done) {
  auto sequence = std::make_shared<int>(0);
  auto emit_event = [sequence](
                        const std::function<bool(std::string)>& send_frame,
                        const std::string& event_name,
                        Json::Value data) {
    data["type"] = event_name;
    data["sequence_number"] = (*sequence)++;
    return send_frame(format_sse_json(data, event_name));
  };
  run_sse_stream(
      std::move(stream),
      std::move(transport),
      [initial = std::move(initial), prompt_tokens, task = std::move(task), emit_event](
          const std::function<bool(std::string)>& send_frame) mutable {
        auto emit = [&](const std::string& type, Json::Value data) {
          return emit_event(send_frame, "response." + type, std::move(data));
        };
        Json::Value snapshot, output, part, text;
        snapshot["response"] = initial;
        output["output_index"] = 0;
        output["item"] = make_message(initial);
        part["output_index"] = part["content_index"] = 0;
        part["item_id"] = output["item"]["id"];
        text = part;
        text["logprobs"] = Json::arrayValue;
        part["part"] = make_text_part("");
        if (!emit("created", snapshot) || !emit("in_progress", snapshot) ||
            !emit("output_item.added", output) || !emit("content_part.added", part)) {
          return;
        }

        std::string completion;
        const auto stats = task([&](int, const std::string& delta) {
          if (delta.empty()) return true;
          completion += delta;
          text["delta"] = delta;
          return emit("output_text.delta", text);
        });
        auto& final = snapshot["response"];
        final = finish_response(initial, completion, prompt_tokens, stats);
        output["item"] = final["output"][0];
        part["part"] = output["item"]["content"][0];
        text.removeMember("delta");
        text["text"] = completion;
        emit("output_text.done", text);
        emit("content_part.done", part);
        emit("output_item.done", output);
        emit(final["status"].asString(), snapshot);
      },
      std::move(on_done),
      [emit_event](const std::function<bool(std::string)>& send_frame, const std::exception& e) {
        Json::Value error;
        error["code"] = "server_error";
        error["message"] = e.what();
        emit_event(send_frame, "error", std::move(error));
      });
}

}  // namespace rwkv7_server::router
