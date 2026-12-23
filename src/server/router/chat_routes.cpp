#include "rwkv/inference/json_schema_constraint.hpp"
#include "rwkv/server/router/route_helpers.hpp"
#include "rwkv/server/router/routes.hpp"
#include "rwkv/server/rwkv_state_cache.hpp"

#include "responses.hpp"

namespace rwkv7_server::router {
namespace {

std::shared_ptr<TokenConstraint> parse_schema_constraint(
    const Json::Value& format,
    bool flat_spec,
    bool has_stop,
    const InferenceEngine& engine) {
  if (format.isNull()) return nullptr;
  if (!format.isObject()) {
    throw std::invalid_argument("json_schema: response_format must be an object");
  }
  if (!format.isMember("type") || !format["type"].isString()) {
    throw std::invalid_argument("json_schema: expected text or json_schema");
  }
  const std::string type = format["type"].asString();
  if (type == "text") return nullptr;
  if (type != "json_schema") {
    throw std::invalid_argument("json_schema: expected text or json_schema");
  }
  const Json::Value* spec = &format;
  if (!flat_spec) {
    if (!format.isMember("json_schema") || !format["json_schema"].isObject()) {
      throw std::invalid_argument("json_schema: expected json_schema object");
    }
    spec = &format["json_schema"];
  }
  if (spec->isMember("strict") && !(*spec)["strict"].isNull() && !(*spec)["strict"].isBool()) {
    throw std::invalid_argument("json_schema: strict must be boolean");
  }
  if (!spec->isMember("schema") || !(*spec)["schema"].isObject()) {
    throw std::invalid_argument("json_schema: root must be an object");
  }
  if (has_stop) {
    throw std::invalid_argument("json_schema: stop sequences can truncate structured output");
  }
  return make_json_schema_constraint(
      engine.tokenizer(), engine.model()->vocab_size(), (*spec)["schema"]);
}

}  // namespace

using namespace drogon;

void register_chat_routes(
    HttpAppFramework& app, ModelRouter& models,
    const std::optional<std::string>& password) {
  auto register_route = [&](const char* path, bool responses) {
    app.registerHandler(
      path,
      asynchronous_generation([&models, password, responses](
          const HttpRequestPtr& req, std::function<void(const HttpResponsePtr&)>&& cb) {
        auto json = req->getJsonObject();
        if (!json || !json->isObject()) {
          cb(json_response(make_error("Invalid JSON"), k400BadRequest));
          return;
        }
        HttpResponsePtr auth_resp;
        if (!check_password(req, *json, password, auth_resp)) {
          cb(auth_resp);
          return;
        }
        std::shared_ptr<ModelRouter::Lease> lease;
        try {
          lease = std::make_shared<ModelRouter::Lease>(models.acquire());
        } catch (const std::exception& error) {
          cb(json_response(make_error(error.what()), k503ServiceUnavailable));
          return;
        }
        auto& engine = lease->engine();
        const auto model = models.current_model_id();
        const Json::Value& body = *json;
        if (auto error = validate_openai_model(body, model)) {
          cb(error);
          return;
        }
        const auto state_id = state_id_from_request(req, body);
        const bool has_stop = body.isMember("stop") || body.isMember("stop_tokens");
        std::optional<NormalizedResponseRequest> parsed_response;
        GenerateOptions options;
        std::string prompt;

        if (responses) {
          parsed_response = parse_response_request(body);
          options = parse_options(body);
          if (parsed_response->max_output_tokens.has_value()) {
            options.max_tokens = *parsed_response->max_output_tokens;
          }
          if (parsed_response->explicit_think_type) {
            options.force_reasoning =
                force_reasoning_for_think_type(parsed_response->think_type);
          }
          if (auto constraint = parse_schema_constraint(
                  parsed_response->text_format, true, has_stop, engine)) {
            options.constraint = std::move(constraint);
            options.stop_tokens.clear();
            options.force_reasoning = false;
            parsed_response->think_type = ThinkType::None;
          }
          prompt = engine.format_openai_prompt(
              parsed_response->system,
              parsed_response->dialogue_messages,
              parsed_response->think_type);
        } else {
          options = parse_options(body);
          if (body.isMember("max_completion_tokens") && !body["max_completion_tokens"].isNull()) {
            const auto& max_comp = body["max_completion_tokens"];
            if (max_comp.isBool() || !max_comp.isInt() || max_comp.asInt() < 0) {
              throw std::invalid_argument("max_tokens must be a nonnegative integer");
            }
            options.max_tokens = max_comp.asInt();
          }
          if (has_explicit_think_type(body)) {
            options.force_reasoning = force_reasoning_for_think_type(parse_think_type(body));
          }
          std::optional<ThinkType> think_override;
          if (body.isMember("response_format")) {
            if (auto constraint = parse_schema_constraint(
                    body["response_format"], false, has_stop, engine)) {
              options.constraint = std::move(constraint);
              options.stop_tokens.clear();
              options.force_reasoning = false;
              think_override = ThinkType::None;
            }
          }
          prompt = format_openai_prompt(body, engine, !state_id.empty(), think_override);
        }

        const int prompt_tokens = engine.count_tokens(prompt);
        const int chunk_size = parse_chunk_size(body, 2);
        const bool streaming = parse_stream_flag(body);
        std::optional<CompletionStreamOptions> chat_stream_opts;
        if (!responses) {
          chat_stream_opts = completion_stream_options(req, body, prompt_tokens, false);
        }
        auto active = RequestRegistry::instance().start(
            responses ? "responses" : "chat.completions", model, options.max_tokens, prompt_tokens);
        auto finish_guard = RequestRegistry::instance().scoped_finish(active);
        Json::Value response_snapshot;
        if (responses) {
          response_snapshot = initial_response(*parsed_response, active->id, model, options);
        }

        GenerationTask generate = [lease, active, prompt, prompt_tokens, state_id, options, chunk_size](
            const InferenceEngine::StreamCallback& emit) {
          auto& engine = lease->engine();
          auto cancelled = [active]() {
            return active->stop_requested.load() || active->pause_requested.load();
          };
          auto permit = lease->admission()->acquire(
              PrefillRequest{1, {std::max(1, prompt_tokens)}, true, active->endpoint}, cancelled);
          if (!permit.has_value()) return cancelled_generation(1);
          auto state = std::make_shared<GenerationState>(create_request_state(engine, state_id));
          auto logits = std::make_shared<DeviceLogits>();
          const auto begin = std::chrono::steady_clock::now();
          bind_adapter(*state, options.adapter);
          const int prefilled = engine.prefill_prompt(prompt, *state, *logits);
          const auto decode_begin = std::chrono::steady_clock::now();
          permit->release();
          record_prefill_metrics(active, prefilled, begin, decode_begin);
          auto stats = engine.generate_from_logits_stream(
              *state, *logits, options, chunk_size,
              [&](int index, const std::string& chunk) {
                active->generated_tokens.fetch_add(engine.count_tokens(chunk));
                update_decode_metrics(active, decode_begin);
                return emit(index, chunk);
              }, cancelled);
          update_decode_metrics(active, stats.generated_tokens, stats.decode_seconds);
          if (active->pause_requested.load() && (!options.constraint || stats.stopped)) {
            RequestRegistry::PausedRequest paused;
            paused.id = active->id;
            paused.endpoint = active->endpoint;
            paused.model = active->model;
            paused.created = active->created;
            paused.generated_tokens = active->generated_tokens.load();
            paused.chunk_size = chunk_size;
            paused.options = options;
            state->adapter_gpu.reset();
            rwkv7_miss::adapter_cache().trim();
            paused.state = state;
            paused.logits = logits;
            StateCacheManager::instance().put_state(paused.id, *state);
            RequestRegistry::instance().put_paused(std::move(paused));
          }
          return stats;
        };

        if (streaming) {
          if (responses) {
            auto transport = stream_transport_options(req);
            cb(make_sse_response([active, finish_guard, generate, transport, response_snapshot, prompt_tokens](
                                     ResponseStreamPtr stream) mutable {
              start_responses_stream(
                  std::move(stream),
                  std::move(transport),
                  std::move(response_snapshot),
                  prompt_tokens,
                  generate,
                  [active, finish_guard]() {
                    (void)finish_guard;
                    RequestRegistry::instance().finish(active);
                  });
            }));
          } else {
            auto stream_opts = std::move(*chat_stream_opts);
            cb(make_sse_response([active, finish_guard, generate, stream_opts](ResponseStreamPtr stream) mutable {
              start_streaming_task(
                  std::move(stream),
                  active->id,
                  active->model,
                  1,
                  generate,
                  [active, finish_guard]() {
                    (void)finish_guard;
                    RequestRegistry::instance().finish(active);
                  },
                  {},
                  std::move(stream_opts));
            }));
          }
          return;
        }
        std::string completion;
        InferenceEngine::GenerationStats stats;
        try {
          stats = generate([&](int, const std::string& chunk) {
            completion += chunk;
            return true;
          });
        } catch (const PrefillBatchLimitExceeded& error) {
          RequestRegistry::instance().finish(active);
          cb(json_response(prefill_limit_error(error), k400BadRequest));
          return;
        }
        if (stats.stopped && !stats.generated_tokens && !active->prefilled_tokens.load()) {
          RequestRegistry::instance().finish(active);
          cb(json_response(make_error("Request cancelled"), k409Conflict));
          return;
        }
        if (responses) {
          RequestRegistry::instance().finish(active);
          cb(json_response(finish_response(response_snapshot, completion, prompt_tokens, stats)));
          return;
        }
        Json::Value resp;
        resp["id"] = active->id;
        resp["object"] = "chat.completion";
        resp["created"] = active->created;
        resp["model"] = model;
        resp["choices"] = build_choices({completion}, stats);
        resp["usage"] = completion_usage(prompt_tokens, stats.generated_tokens);
        RequestRegistry::instance().finish(active);
        cb(json_response(std::move(resp)));
      }),
      {Post});
  };
  register_route("/v1/chat/completions", false);
  register_route("/v1/responses", true);
}

}  // namespace rwkv7_server::router
