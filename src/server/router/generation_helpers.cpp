#include "rwkv/server/router/route_helpers.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <future>
#include <mutex>
#include <unordered_set>
#include <trantor/net/EventLoop.h>
#include <trantor/utils/ConcurrentTaskQueue.h>
#include <trantor/utils/SerialTaskQueue.h>

#include "rwkv/server/rwkv_uploaded_state_store.hpp"

namespace rwkv7_server::router {

using namespace drogon;

namespace {
std::shared_ptr<trantor::ConcurrentTaskQueue> generation_workers;
std::shared_ptr<trantor::SerialTaskQueue> model_loader_worker;
int generation_device = 0;
}

void configure_generation_workers(size_t count) {
  rwkv7_fast_v4::check_cuda(cudaGetDevice(&generation_device), "get HTTP worker device");
  generation_workers = std::make_shared<trantor::ConcurrentTaskQueue>(count, "generation");
  model_loader_worker = std::make_shared<trantor::SerialTaskQueue>("model-loader");
}

void shutdown_generation_workers() {
  RequestRegistry::instance().stop_active();
  if (generation_workers) generation_workers->stop();
  if (model_loader_worker) model_loader_worker->stop();
}

GenerationHttpHandler asynchronous_generation(GenerationHttpHandler handler) {
  // Capture the pool lifetime with each registered route. Startup configuration
  // happens before registration and shutdown joins workers before model release.
  if (!generation_workers) configure_generation_workers(64);
  const auto workers = generation_workers;
  const int device = generation_device;
  return [handler = std::move(handler), workers, device](
      const HttpRequestPtr& req, std::function<void(const HttpResponsePtr&)>&& cb) {
    workers->runTaskInQueue([handler, req, cb = std::move(cb), device]() mutable {
      auto replied = std::make_shared<std::atomic<bool>>(false);
      auto reply = [cb = std::move(cb), replied](const HttpResponsePtr& response) {
        if (!replied->exchange(true)) cb(response);
      };
      try {
        rwkv7_fast_v4::check_cuda(cudaSetDevice(device), "select HTTP worker device");
        handler(req, std::function<void(const HttpResponsePtr&)>(reply));
      } catch (const std::exception& error) {
        reply(json_response(make_error(error.what()), k400BadRequest));
      }
    });
  };
}

GenerationHttpHandler asynchronous_model_load(GenerationHttpHandler handler) {
  // Isolate model switches onto a dedicated serial worker so draining/loading
  // never competes with generation_workers needed by in-flight SSE tasks.
  if (!model_loader_worker) configure_generation_workers(64);
  const auto loader = model_loader_worker;
  const int device = generation_device;
  return [handler = std::move(handler), loader, device](
      const HttpRequestPtr& req, std::function<void(const HttpResponsePtr&)>&& cb) {
    loader->runTaskInQueue([handler, req, cb = std::move(cb), device]() mutable {
      auto replied = std::make_shared<std::atomic<bool>>(false);
      auto reply = [cb = std::move(cb), replied](const HttpResponsePtr& response) {
        if (!replied->exchange(true)) cb(response);
      };
      try {
        rwkv7_fast_v4::check_cuda(cudaSetDevice(device), "select model-loader GPU device");
        handler(req, std::function<void(const HttpResponsePtr&)>(reply));
      } catch (const std::exception& error) {
        reply(json_response(make_error(error.what()), k400BadRequest));
      }
    });
  };
}

void record_prefill_metrics(
    const std::shared_ptr<RequestRegistry::ActiveRequest>& active,
    int prefill_tokens,
    std::chrono::steady_clock::time_point begin,
    std::chrono::steady_clock::time_point end) {
  active->prefilled_tokens.store(prefill_tokens);
  active->prefill_progress.store(1.0);
  const double prefill_seconds = std::chrono::duration<double>(end - begin).count();
  if (prefill_seconds > 0.0) {
    active->prefill_speed.store(prefill_tokens / prefill_seconds);
  }
}

void update_decode_metrics(
    const std::shared_ptr<RequestRegistry::ActiveRequest>& active,
    int generated_tokens,
    double decode_seconds) {
  if (generated_tokens > 0) {
    active->generated_tokens.store(generated_tokens);
  }
  if (decode_seconds > 0.0 && active->generated_tokens.load() > 0) {
    active->decode_speed.store(active->generated_tokens.load() / decode_seconds);
  }
}

void update_decode_metrics(
    const std::shared_ptr<RequestRegistry::ActiveRequest>& active,
    std::chrono::steady_clock::time_point begin) {
  const double decode_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  if (decode_seconds > 0.0 && active->generated_tokens.load() > 0) {
    active->decode_speed.store(active->generated_tokens.load() / decode_seconds);
  }
}

void record_generation_stats(
    const std::shared_ptr<RequestRegistry::ActiveRequest>& active,
    const InferenceEngine::GenerationStats& stats) {
  active->prefilled_tokens.store(stats.prompt_tokens);
  active->prefill_progress.store(1.0);
  if (stats.prefill_seconds > 0.0) {
    active->prefill_speed.store(stats.prompt_tokens / stats.prefill_seconds);
  }
  update_decode_metrics(active, stats.generated_tokens, stats.decode_seconds);
}

ThinkType parse_think_type(const Json::Value& body) {
  if (body.isMember("think_type")) {
    const auto value = body.get("think_type", "").asString();
    if (value == "none" || value == "off" || value == "disabled") {
      return ThinkType::None;
    }
    if (value == "fast") {
      return ThinkType::Fast;
    }
    if (value == "free") {
      return ThinkType::Free;
    }
    if (value == "preferChinese" || value == "prefer_chinese") {
      return ThinkType::PreferChinese;
    }
    if (value == "en") {
      return ThinkType::En;
    }
    if (value == "enShort" || value == "en_short") {
      return ThinkType::EnShort;
    }
    if (value == "enLong" || value == "en_long") {
      return ThinkType::EnLong;
    }
  }
  if (body.isMember("think") ? body.get("think", false).asBool()
                             : body.get("enable_think", false).asBool()) {
    return ThinkType::Free;
  }
  return ThinkType::Fast;
}

bool force_reasoning_for_think_type(ThinkType think_type) {
  return think_type != ThinkType::None && think_type != ThinkType::Fast;
}

bool has_explicit_think_type(const Json::Value& body) {
  return body.isMember("think_type") || body.isMember("think") ||
         body.isMember("enable_think");
}

Json::Value token_scores_json(const TokenScores& scores) {
  Json::Value out;
  out["prompt_token_ids"] = Json::arrayValue;
  out["token_ids"] = Json::arrayValue;
  out["token_logprobs"] = Json::arrayValue;
  for (int id : scores.prompt) out["prompt_token_ids"].append(id);
  for (int id : scores.ids) out["token_ids"].append(id);
  for (float lp : scores.logprobs) out["token_logprobs"].append(lp);
  return out;
}

namespace {

int optional_int(const Json::Value& body, const char* key, int fallback) {
  if (!body.isMember(key) || body[key].isNull()) return fallback;
  const auto& value = body[key];
  if (value.isBool() || !value.isInt()) {
    throw std::invalid_argument(std::string(key) + " must be an integer");
  }
  return value.asInt();
}

double optional_number(const Json::Value& body, const char* key, double fallback) {
  if (!body.isMember(key) || body[key].isNull()) return fallback;
  const auto& value = body[key];
  if (value.isBool() || !value.isNumeric()) {
    throw std::invalid_argument(std::string(key) + " must be numeric");
  }
  const double num = value.asDouble();
  if (!std::isfinite(num)) {
    throw std::invalid_argument(std::string(key) + " must be finite");
  }
  return num;
}

bool optional_bool(const Json::Value& body, const char* key, bool fallback) {
  if (!body.isMember(key) || body[key].isNull()) return fallback;
  const auto& value = body[key];
  if (!value.isBool()) {
    throw std::invalid_argument(std::string(key) + " must be a boolean");
  }
  return value.asBool();
}

}  // namespace

bool parse_stream_flag(const Json::Value& body) {
  return optional_bool(body, "stream", false);
}

GenerateOptions parse_options(
    const Json::Value& body,
    GenerateOptions options,
    bool allow_openai_stop) {
  if (options.constraint && (body.isMember("stop") || body.isMember("stop_tokens") ||
                             optional_bool(body, "force_reasoning", false)))
    throw std::invalid_argument("cannot override constrained decoding on resume");
  const bool has_stop = body.isMember("stop") && (!allow_openai_stop || !body["stop"].isNull());
  if (has_stop && body.isMember("stop_tokens"))
    throw std::invalid_argument("stop and stop_tokens are mutually exclusive");
  if (has_stop) {
    if (allow_openai_stop && body["stop"].isString()) {
      if (body["stop"].asString().empty())
        throw std::invalid_argument("stop must be a non-empty string or array of non-empty strings");
      options.stop = std::vector<std::string>{body["stop"].asString()};
      options.stop_tokens.clear();
    } else if (!body["stop"].isArray()) {
      throw std::invalid_argument("stop must be an array of non-empty strings");
    } else {
      options.stop.emplace();
      options.stop_tokens.clear();
      for (const auto& item : body["stop"]) {
        if (!item.isString() || item.asString().empty())
          throw std::invalid_argument("stop must be an array of non-empty strings");
        options.stop->push_back(item.asString());
      }
    }
  }
  if (body.isMember("adapter_scale") && !body["adapter_scale"].isNumeric())
    throw std::invalid_argument("adapter_scale must be numeric");
  if (body.isMember("adapter_id")) {
    const auto id = body["adapter_id"].asString();
    options.adapter_id = id;
    if (id.empty())
      options.adapter.reset();
    else {
      float scale = body.get("adapter_scale", 0).asFloat();
      options.adapter = rwkv7_miss::adapter_cache().resolve(
          id, body.get("adapter_version", "").asString(),
          body.isMember("adapter_scale") ? &scale : nullptr);
    }
  } else if (body.isMember("adapter_version") ||
             body.isMember("adapter_scale")) {
    throw std::invalid_argument(
        "adapter_id is required with adapter_version/adapter_scale");
  }
  options.max_tokens = optional_int(body, "max_tokens", options.max_tokens);
  if (options.max_tokens < 0)
    throw std::invalid_argument("max_tokens must be a nonnegative integer");
  options.temperature = optional_number(body, "temperature", options.temperature);
  if (options.temperature > 1000)
    throw std::invalid_argument("temperature must be finite and at most 1000");
  options.top_k = optional_int(body, "top_k", options.top_k);
  options.top_p = optional_number(body, "top_p", options.top_p);
  options.alpha_presence = optional_number(body, "alpha_presence", options.alpha_presence);
  options.alpha_frequency = optional_number(body, "alpha_frequency", options.alpha_frequency);
  options.alpha_decay = optional_number(body, "alpha_decay", options.alpha_decay);
  options.force_reasoning = optional_bool(body, "force_reasoning", options.force_reasoning);

  const auto& stop_tokens = body["stop_tokens"];
  if (stop_tokens.isArray()) {
    options.stop.reset();
    options.stop_tokens.clear();
    for (const auto& item : stop_tokens) {
      options.stop_tokens.push_back(item.asInt64());
    }
  }
  return options;
}

int parse_chunk_size(const Json::Value& body, int fallback) {
  return std::max(1, body.get("chunk_size", fallback).asInt());
}

bool parse_metrics_requested(const Json::Value& body) {
  const auto read_flag = [&body](const char* key) {
    const auto& value = body[key];
    return value.isBool() && value.asBool();
  };
  return read_flag("metrics") || read_flag("report_metrics") || read_flag("include_metrics");
}

std::string normalize_content(const Json::Value& content) {
  if (content.isString()) {
    return content.asString();
  }
  if (content.isArray()) {
    std::string text;
    for (const auto& item : content) {
      if (item.isObject() && item.get("type", "").asString() == "text") {
        text += item.get("text", "").asString();
      } else if (item.isString()) {
        text += item.asString();
      }
    }
    return text;
  }
  if (content.isNull()) {
    return "";
  }
  return content.asString();
}

std::vector<std::string> parse_contents(const Json::Value& body) {
  std::vector<std::string> prompts;
  if (body.isMember("contents") && body["contents"].isArray()) {
    for (const auto& item : body["contents"]) {
      prompts.push_back(item.asString());
    }
  }
  return prompts;
}

GenerationState create_request_state(
    const InferenceEngine& engine,
    const std::string& state_id,
    int batch_size) {
  if (state_id.empty()) {
    return engine.model()->create_state(batch_size);
  }
  auto uploaded = UploadedStateStore::instance().acquire(state_id);
  if (!uploaded.has_value()) {
    throw std::runtime_error("uploaded state not found: " + state_id);
  }
  return engine.model()->load_state_from_pth(uploaded->path.string(), batch_size);
}

std::string create_translation_prompt(
    const std::string& source_lang,
    const std::string& target_lang,
    const std::string& text) {
  return source_lang + ": " + text + "\n\n" + target_lang + ":";
}

Json::Value build_choices(const std::vector<std::string>& texts,
                          const InferenceEngine::GenerationStats& stats) {
  Json::Value choices = Json::arrayValue;
  for (size_t i = 0; i < texts.size(); ++i) {
    Json::Value choice;
    choice["index"] = static_cast<int>(i);
    choice["message"]["role"] = "assistant";
    choice["message"]["content"] = texts[i];
    choice["finish_reason"] = stats.finish_reasons.at(i);
    if (i < stats.matched_stops.size() && !stats.matched_stops[i].empty())
      choice["matched_stop"] = stats.matched_stops[i];
    choices.append(choice);
  }
  return choices;
}

HttpResponsePtr make_sse_response(const std::function<void(ResponseStreamPtr)>& producer) {
  auto resp = HttpResponse::newAsyncStreamResponse(
      [producer](ResponseStreamPtr stream) { producer(std::move(stream)); },
      true);
  resp->setContentTypeString("text/event-stream; charset=utf-8");
  resp->addHeader("Cache-Control", "no-cache");
  resp->addHeader("X-Accel-Buffering", "no");
  return resp;
}

namespace {
// Drogon creates the response stream on its connection's I/O loop. Keep the
// stream there through destruction: ResponseStream's destructor also sends.
class StreamLoop {
 public:
  static std::shared_ptr<StreamLoop> current() {
    thread_local auto owner = [] {
      auto loop = trantor::EventLoop::getEventLoopOfCurrentThread();
      auto owner = std::make_shared<StreamLoop>(loop);
      loop->runOnQuit([owner] {
        std::lock_guard lock(owner->mutex_);
        owner->loop_ = nullptr;
        owner->streams.clear();
      });
      return owner;
    }();
    return owner;
  }

  explicit StreamLoop(trantor::EventLoop* loop) : loop_(loop) {}

  bool post(std::function<void()> callback) {
    std::lock_guard lock(mutex_);
    if (!loop_) return false;
    loop_->queueInLoop(std::move(callback));
    return true;
  }

  // Only the I/O loop accesses this set. Workers hold weak stream handles.
  std::unordered_set<std::shared_ptr<ResponseStream>> streams;

 private:
  std::mutex mutex_;
  trantor::EventLoop* loop_;
};

class GenerationStream {
 public:
  GenerationStream(ResponseStreamPtr response, std::weak_ptr<trantor::TcpConnection> close_after)
      : owner_(StreamLoop::current()), close_after_(std::move(close_after)) {
    stream_ = *owner_->streams.emplace(std::move(response)).first;
  }

  bool send(std::string frame) const {
    if (stream_.expired()) return false;
    return owner_->post([owner = owner_, weak = stream_, frame = std::move(frame)] {
      if (auto stream = weak.lock(); stream && !stream->send(frame)) {
        owner->streams.erase(stream);
      }
    });
  }

  ~GenerationStream() {
    owner_->post([owner = owner_, weak = stream_, close_after = close_after_] {
      if (auto stream = weak.lock()) owner->streams.erase(stream);
      // ResponseStream destruction queues the final zero-length HTTP chunk.
      if (auto conn = close_after.lock()) conn->shutdown();
    });
  }

 private:
  std::shared_ptr<StreamLoop> owner_;
  std::weak_ptr<ResponseStream> stream_;
  std::weak_ptr<trantor::TcpConnection> close_after_;
};

}  // namespace

void register_sse_close_advice(HttpAppFramework& app) {
  // Drogon skips the async stream producer entirely when ifCloseConnection()
  // is set. Keep HTTP/1.1 chunking active and defer shutdown to GenerationStream.
  app.registerPreSendingAdvice([](const HttpRequestPtr& req, const HttpResponsePtr& resp) {
    if (req->version() == Version::kHttp11 && resp->ifCloseConnection() && resp->asyncStreamCallback()) {
      resp->setCloseConnection(false);
      resp->addHeader("Connection", "close");
    }
  });
}

std::string format_sse_json(const Json::Value& payload, const std::string& event) {
  Json::StreamWriterBuilder writer;
  writer["emitUTF8"] = true;
  writer["indentation"] = "";
  const std::string prefix = event.empty() ? "" : "event: " + event + "\n";
  return prefix + "data: " + Json::writeString(writer, payload) + "\n\n";
}

HttpResponsePtr validate_openai_model(const Json::Value& body, const std::string& model) {
  if (!body.isMember("model") || body["model"] == model) return {};
  if (!body["model"].isString())
    return json_response(make_error("model must be a string"), k400BadRequest);
  Json::Value out;
  out["error"]["message"] = "Requested model is not loaded. Check /v1/models.";
  out["error"]["type"] = "invalid_request_error";
  out["error"]["param"] = "model";
  out["error"]["code"] = "model_not_found";
  return json_response(out, k404NotFound);
}

StreamTransportOptions stream_transport_options(const HttpRequestPtr& req) {
  StreamTransportOptions options;
  const std::string header = request_header_value(req, "Connection");
  std::size_t pos = 0;
  while (pos <= header.size()) {
    const std::size_t comma = header.find(',', pos);
    std::string token = trim(header.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
    for (auto& c : token) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (token == "close") {
      options.close_after_stream = req->getConnectionPtr();
      break;
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return options;
}

CompletionStreamOptions completion_stream_options(
    const HttpRequestPtr& req,
    const Json::Value& body,
    int prompt_tokens,
    bool text_completion) {
  CompletionStreamOptions options;
  options.transport = stream_transport_options(req);
  options.prompt_tokens = prompt_tokens;
  options.text_completion = text_completion;
  if (!body.isMember("stream_options") || body["stream_options"].isNull()) return options;
  const auto& stream = body["stream_options"];
  if (!stream.isObject() ||
      (stream.isMember("include_usage") && !stream["include_usage"].isNull() &&
       !stream["include_usage"].isBool())) {
    throw std::invalid_argument("expected stream_options with boolean include_usage");
  }
  options.include_usage =
      stream.isMember("include_usage") && !stream["include_usage"].isNull() &&
      stream["include_usage"].asBool();
  return options;
}

void run_sse_stream(
    ResponseStreamPtr stream,
    StreamTransportOptions transport,
    std::function<void(const std::function<bool(std::string)>& send_frame)> runner,
    std::function<void()> on_done,
    std::function<void(const std::function<bool(std::string)>& send_frame,
                       const std::exception& error)> on_error) {
  auto output = std::make_shared<GenerationStream>(
      std::move(stream), std::move(transport.close_after_stream));
  auto job = std::make_shared<std::packaged_task<void()>>(
      [stream = std::move(output),
       runner = std::move(runner),
       on_done = std::move(on_done),
       on_error = std::move(on_error)]() mutable {
        auto send_frame = [&stream](std::string frame) {
          return stream->send(std::move(frame));
        };
        auto cleanup = std::shared_ptr<void>(nullptr, [&](void*) {
          stream.reset();
          if (on_done) {
            on_done();
          }
        });
        try {
          rwkv7_fast_v4::check_cuda(cudaSetDevice(generation_device), "select stream worker device");
          runner(send_frame);
        } catch (const std::exception& e) {
          if (on_error) {
            on_error(send_frame, e);
          }
        } catch (...) {
          if (on_error) {
            on_error(send_frame, std::runtime_error("unexpected streaming error"));
          }
        }
      });
  generation_workers->runTaskInQueue([job] { (*job)(); });
}

Json::Value completion_usage(int prompt, int generated) {
  Json::Value usage;
  usage["prompt_tokens"] = prompt;
  usage["completion_tokens"] = generated;
  usage["total_tokens"] = Json::Int64(prompt) + generated;
  return usage;
}

InferenceEngine::GenerationStats cancelled_generation(int choices) {
  InferenceEngine::GenerationStats stats;
  stats.stopped = true;
  stats.finish_reasons.assign(static_cast<size_t>(choices), "stop");
  return stats;
}

void start_streaming_task(
    ResponseStreamPtr stream,
    std::string id,
    std::string model,
    int choice_count,
    const GenerationTask& task,
    const std::function<void()>& on_done,
    std::shared_ptr<std::vector<std::string>> matched_stops,
    CompletionStreamOptions options) {
  run_sse_stream(
      std::move(stream),
      std::move(options.transport),
      [id = std::move(id),
       model = std::move(model),
       choice_count,
       task,
       matched_stops = std::move(matched_stops),
       include_usage = options.include_usage,
       prompt_tokens = options.prompt_tokens,
       text_completion = options.text_completion](
          const std::function<bool(std::string)>& send_frame) {
        auto send_json = [&send_frame](const Json::Value& payload) {
          return send_frame(format_sse_json(payload));
        };
        try {
          Json::Value base;
          base["id"] = id;
          base["model"] = model;
          base["created"] = Json::Int64(std::time(nullptr));
          base["object"] = text_completion ? "text_completion" : "chat.completion.chunk";
          base["choices"] = Json::arrayValue;
          if (include_usage) base["usage"] = Json::nullValue;
          std::vector<bool> finished(static_cast<size_t>(choice_count), false);
          auto choice_for = [&](int index, const std::string& text) {
            Json::Value choice;
            choice["index"] = index;
            choice["finish_reason"] = Json::nullValue;
            if (text_completion) {
              choice["text"] = text;
              choice["logprobs"] = Json::nullValue;
            } else {
              choice["delta"] = Json::objectValue;
              if (!text.empty()) choice["delta"]["content"] = text;
            }
            return choice;
          };
          const auto stats = task([&](int index, const std::string& chunk) {
            if (index < 0 || index >= choice_count)
              throw std::runtime_error("generation returned invalid choice index");
            if (finished[static_cast<size_t>(index)]) return true;
            auto payload = base;
            auto choice = choice_for(index, chunk);
            if (chunk.empty()) {
              finished[static_cast<size_t>(index)] = true;
              choice["finish_reason"] = "stop";
              if (matched_stops && !matched_stops->at(static_cast<size_t>(index)).empty())
                choice["matched_stop"] = matched_stops->at(static_cast<size_t>(index));
            }
            payload["choices"].append(choice);
            return send_json(payload);
          });
          if (stats.finish_reasons.size() != finished.size())
            throw std::runtime_error("generation returned incomplete finish reasons");
          auto terminal = base;
          for (size_t i = 0; i < finished.size(); ++i) {
            if (finished[i]) continue;
            auto choice = choice_for(static_cast<int>(i), "");
            choice["finish_reason"] = stats.finish_reasons[i];
            if (stats.scores) choice["logprobs"] = token_scores_json(*stats.scores);
            if (i < stats.matched_stops.size() && !stats.matched_stops[i].empty())
              choice["matched_stop"] = stats.matched_stops[i];
            terminal["choices"].append(choice);
          }
          if (!terminal["choices"].empty()) send_json(terminal);
          if (include_usage) {
            base["usage"] = completion_usage(prompt_tokens, stats.generated_tokens);
            send_json(base);
          }
        } catch (const PrefillBatchLimitExceeded& e) {
          send_json(prefill_limit_error(e));
        } catch (const std::exception& e) {
          send_json(make_error(e.what()));
        }
        send_frame("data: [DONE]\n\n");
      },
      on_done,
      [](const std::function<bool(std::string)>& send_frame, const std::exception& e) {
        if (const auto* limit = dynamic_cast<const PrefillBatchLimitExceeded*>(&e)) {
          send_frame(format_sse_json(prefill_limit_error(*limit)));
        } else {
          send_frame(format_sse_json(make_error(e.what())));
        }
        send_frame("data: [DONE]\n\n");
      });
}

std::string format_openai_prompt(
    const Json::Value& body,
    const InferenceEngine& engine,
    bool uploaded_state,
    std::optional<ThinkType> think_override) {
  std::vector<std::pair<std::string, std::string>> dialogue_messages;
  std::vector<std::string> system_parts;
  const auto system_field = body.get("system", "").asString();
  if (!system_field.empty()) {
    system_parts.push_back(system_field);
  }

  if (body.isMember("messages") && body["messages"].isArray()) {
    for (const auto& msg : body["messages"]) {
      auto role = msg.get("role", "user").asString();
      auto content = normalize_content(msg["content"]);
      if (content.empty()) {
        continue;
      }
      if (role == "system") {
        system_parts.push_back(content);
        continue;
      }
      if (!role.empty()) {
        role[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(role[0])));
      }
      dialogue_messages.emplace_back(role.empty() ? "User" : role, content);
    }
  }

  const auto contents = parse_contents(body);
  if (dialogue_messages.empty() && system_parts.empty() && !contents.empty() &&
      (contents.front().rfind("User:", 0) == 0 ||
       contents.front().find("\n\nAssistant:") != std::string::npos)) {
    // Compatibility clients may send an already formatted prompt through
    // contents. Do not wrap it in a second User/Assistant envelope.
    return contents.front();
  }
  if (!contents.empty()) {
    dialogue_messages.emplace_back("User", contents.front());
  }
  if (dialogue_messages.empty()) {
    dialogue_messages.emplace_back("User", "");
  }

  std::string system;
  for (const auto& part : system_parts) {
    if (!part.empty()) {
      if (!system.empty()) {
        system += '\n';
      }
      system += part;
    }
  }
  const auto think_type = think_override.has_value()
      ? *think_override
      : (uploaded_state && !has_explicit_think_type(body)
             ? ThinkType::None
             : parse_think_type(body));
  return engine.format_openai_prompt(system, dialogue_messages, think_type);
}

Json::Value build_options_debug(const InferenceEngine& engine, const GenerateOptions& options) {
  Json::Value out;
  out["max_tokens"] = options.max_tokens;
  out["temperature"] = options.temperature;
  out["top_k"] = options.top_k;
  out["top_p"] = options.top_p;
  out["alpha_presence"] = options.alpha_presence;
  out["alpha_frequency"] = options.alpha_frequency;
  out["alpha_decay"] = options.alpha_decay;
  out["force_reasoning"] = options.force_reasoning;
  if (options.stop) {
    out["stop"] = Json::arrayValue;
    for (const auto& stop : *options.stop) out["stop"].append(stop);
    return out;
  }
  out["stop_tokens"] = Json::arrayValue;
  out["stop_texts"] = Json::arrayValue;
  for (const auto token : options.stop_tokens) {
    out["stop_tokens"].append(static_cast<Json::Int64>(token));
    out["stop_texts"].append(engine.tokenizer()->decode(static_cast<int>(token)));
  }
  return out;
}

void print_chat_context_debug(
    const char* endpoint,
    const std::string& session_id,
    const std::string& prompt,
    int prompt_tokens,
    const GenerateOptions& options) {
  std::printf(
      "[debug_context] endpoint=%s session_id=%s prompt_tokens=%d max_tokens=%d temperature=%.4f top_k=%d top_p=%.4f alpha_presence=%.4f alpha_frequency=%.4f alpha_decay=%.4f force_reasoning=%s stop_tokens=",
      endpoint,
      session_id.empty() ? "<none>" : session_id.c_str(),
      prompt_tokens,
      options.max_tokens,
      options.temperature,
      options.top_k,
      options.top_p,
      options.alpha_presence,
      options.alpha_frequency,
      options.alpha_decay,
      options.force_reasoning ? "true" : "false");
  if (options.stop_tokens.empty()) {
    std::printf("[]\n");
  } else {
    for (size_t i = 0; i < options.stop_tokens.size(); ++i) {
      std::printf("%s%lld", i == 0 ? "[" : ",", static_cast<long long>(options.stop_tokens[i]));
    }
    std::printf("]\n");
  }
  std::printf("[debug_context] prompt_begin\n%s\n[debug_context] prompt_end\n", prompt.c_str());
  std::fflush(stdout);
}

}  // namespace rwkv7_server::router
