#include "rwkv/server/router/route_helpers.hpp"
#include "rwkv/server/router/routes.hpp"

namespace rwkv7_server::router {
namespace {

void validate_text_completion_request(const Json::Value& body) {
  const bool invalid_format = body.isMember("response_format") && !body["response_format"].isNull();
  const bool invalid_logprobs = body.isMember("logprobs") && !body["logprobs"].isNull();
  const bool invalid_n =
      body.isMember("n") && !body["n"].isNull() &&
      (!body["n"].isInt() || body["n"].asInt() != 1);
  const bool invalid_best_of =
      body.isMember("best_of") && !body["best_of"].isNull() &&
      (!body["best_of"].isInt() || body["best_of"].asInt() != 1);
  const bool invalid_echo =
      body.isMember("echo") && !body["echo"].isNull() &&
      (!body["echo"].isBool() || body["echo"].asBool());
  const bool invalid_suffix = body.isMember("suffix") && !body["suffix"].isNull();
  if (invalid_format || invalid_logprobs || invalid_n || invalid_best_of || invalid_echo ||
      invalid_suffix) {
    throw std::invalid_argument("completions supports one plain text continuation per prompt");
  }
}

std::vector<std::string> parse_prompts(const Json::Value& body, bool scoring, bool text) {
  std::vector<std::string> prompts;
  if (text) {
    if (!body.isMember("prompt")) {
      throw std::invalid_argument("expected nonempty prompt string or array of strings");
    }
    const auto& input = body["prompt"];
    auto add = [&](const Json::Value& prompt) {
      if (!prompt.isString() || prompt.asString().empty()) {
        throw std::invalid_argument("expected nonempty prompt string or array of strings");
      }
      prompts.push_back(prompt.asString());
    };
    if (input.isArray()) {
      for (const auto& prompt : input) add(prompt);
    } else {
      add(input);
    }
    return prompts;
  }
  if (scoring) {
    if (!body.isMember("prompt") || !body["prompt"].isString() ||
        body["prompt"].asString().empty() || parse_stream_flag(body)) {
      throw std::invalid_argument("score requires nonempty prompt and stream=false");
    }
    prompts.push_back(body["prompt"].asString());
    return prompts;
  }
  return parse_contents(body);
}

void configure_scoring_options(
    const Json::Value& body,
    bool scoring,
    bool text,
    const std::vector<std::string>& prompts,
    const std::string& state_id,
    const InferenceEngine& engine,
    GenerateOptions& options) {
  if (text) return;
  if (!scoring && body.isMember("logprobs") && !body["logprobs"].isBool()) {
    throw std::invalid_argument("logprobs must be a boolean");
  }
  const bool want_scores =
      scoring || (body.isMember("logprobs") && body["logprobs"].isBool() && body["logprobs"].asBool());
  if (!want_scores) return;

  const int vocab = engine.model()->vocab_size();
  if (prompts.size() != 1 || prompts[0].empty() || !state_id.empty() ||
      options.temperature != 1 || options.top_p != 1 ||
      (options.top_k > 0 && options.top_k < vocab) ||
      options.alpha_presence != 0 || options.alpha_frequency != 0 ||
      options.force_reasoning) {
    throw std::invalid_argument(
        "scoring requires one stateless prompt, T=1, top_p=1, full top_k, no penalties or forcing");
  }
  auto& trace = options.scores;
  trace = std::make_shared<TokenScores>();
  trace->prompt = engine.tokenizer()->encode(prompts[0]);
  if (!scoring) return;

  if (body.isMember("token_ids") == body.isMember("completion")) {
    throw std::invalid_argument("provide exactly one of token_ids or completion");
  }
  if (body.isMember("token_ids")) {
    const auto& ids = body["token_ids"];
    if (!ids.isArray() || ids.empty() || ids.size() > 65536) {
      throw std::invalid_argument("expected 1..65536 token IDs");
    }
    for (const auto& id : ids) {
      if ((id.type() != Json::intValue && id.type() != Json::uintValue) ||
          !id.isInt() || id.asInt() < 0 || id.asInt() >= vocab) {
        throw std::invalid_argument("invalid token id");
      }
      trace->targets.push_back(id.asInt());
    }
  } else {
    if (!body["completion"].isString()) {
      throw std::invalid_argument("expected completion text");
    }
    trace->targets = engine.tokenizer()->encode(body["completion"].asString());
  }
  if (trace->targets.empty() || trace->targets.size() > 65536) {
    throw std::invalid_argument("expected 1..65536 target tokens");
  }
  options.max_tokens = static_cast<int>(trace->targets.size());
  options.stop.reset();
  options.stop_tokens.clear();
}

}  // namespace

using namespace drogon;

void register_batch_routes(
    HttpAppFramework& app, ModelRouter& models,
    const std::optional<std::string>& password) {
  auto register_route = [&](const char* path, bool scoring, bool text = false) {
    app.registerHandler(
      path,
      asynchronous_generation([&models, password, scoring, text](
          const HttpRequestPtr& req, std::function<void(const HttpResponsePtr&)>&& cb) {
        auto json = req->getJsonObject();
        if (!json || !json->isObject()) {
          cb(json_response(make_error("Invalid JSON"), k400BadRequest));
          return;
        }
        const Json::Value& body = *json;
        HttpResponsePtr auth_resp;
        if (!check_password(req, body, password, auth_resp)) {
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
        auto admission = lease->admission();

        const std::string model =
            text ? models.current_model_id() : body.get("model", engine.model_name()).asString();
        if (text) {
          if (auto error = validate_openai_model(body, model)) {
            cb(error);
            return;
          }
          validate_text_completion_request(body);
        }
        const std::string state_id = state_id_from_request(req, body);
        const std::vector<std::string> prompts = parse_prompts(body, scoring, text);
        if (prompts.empty()) {
          cb(json_response(make_error("Empty prompts list"), k400BadRequest));
          return;
        }
        GenerateOptions options;
        if (scoring) {
          options.top_k = 0;
          options.top_p = 1;
          options.alpha_presence = options.alpha_frequency = 0;
        }
        options = parse_options(body, options, /*allow_openai_stop=*/text);
        configure_scoring_options(body, scoring, text, prompts, state_id, engine, options);
        const bool metrics_requested = parse_metrics_requested(body);
        std::vector<int> prompt_lengths;
        prompt_lengths.reserve(prompts.size());
        int prompt_tokens = 0;
        for (const auto& prompt : prompts) {
          const int len = std::max(1, engine.count_tokens(prompt));
          prompt_lengths.push_back(len);
          prompt_tokens += len;
        }
        auto stream_opts = completion_stream_options(req, body, prompt_tokens, text);
        const bool streaming = parse_stream_flag(body);
        auto active = RequestRegistry::instance().start(
            text ? "completions" : "batch.completions",
            model,
            options.max_tokens,
            prompt_tokens);
        auto finish_guard = RequestRegistry::instance().scoped_finish(active);
        if (streaming) {
          cb(make_sse_response([lease, admission, active, finish_guard, prompts, prompt_lengths,
                                state_id, options, model, metrics_requested, stream_opts,
                                chunk_size = parse_chunk_size(body, 8)](
                                   ResponseStreamPtr stream) mutable {
            auto matched_stops = std::make_shared<std::vector<std::string>>(prompts.size());
            start_streaming_task(
                std::move(stream),
                active->id,
                model,
                static_cast<int>(prompts.size()),
                [lease, admission, active, prompts, prompt_lengths, state_id, options, chunk_size,
                 metrics_requested, matched_stops](const InferenceEngine::StreamCallback& emit) {
                  auto& engine = lease->engine();
                  auto permit = admission->acquire(
                      PrefillRequest{
                          static_cast<int>(prompts.size()),
                          prompt_lengths,
                          true,
                          active->endpoint},
                      [active]() {
                        return active->stop_requested.load() || active->pause_requested.load();
                      });
                  if (!permit.has_value()) {
                    return cancelled_generation(static_cast<int>(prompts.size()));
                  }
                  auto on_prefill_complete = [&permit, active, metrics_requested](
                                                 const InferenceEngine::GenerationStats& stats) {
                    permit->release();
                    if (metrics_requested) {
                      record_generation_stats(active, stats);
                    }
                  };
                  auto state = create_request_state(
                      engine, state_id, static_cast<int>(prompts.size()));
                  auto stats = engine.batch_generate_stream_with_state(
                      prompts,
                      state,
                      options,
                      chunk_size,
                      [&, metrics_requested](int index, const std::string& chunk) {
                        if (metrics_requested) {
                          active->generated_tokens.fetch_add(engine.count_tokens(chunk));
                        }
                        if (options.scores && chunk.empty()) return true;
                        return emit(index, chunk);
                      },
                      [active]() {
                        return active->stop_requested.load() || active->pause_requested.load();
                      },
                      on_prefill_complete, state_id,
                      [matched_stops](const InferenceEngine::GenerationStats& stats) {
                        *matched_stops = stats.matched_stops;
                      });
                  if (metrics_requested) {
                    record_generation_stats(active, stats);
                  }
                  stats.scores = options.scores;
                  return stats;
                },
                [active, finish_guard]() {
                  (void)finish_guard;
                  RequestRegistry::instance().finish(active);
                },
                matched_stops,
                std::move(stream_opts));
          }));
          return;
        }

        Json::Value resp;
        resp["id"] = "rwkv7-fast-batch";
        resp["object"] = "chat.completion";
        resp["model"] = model;
        std::optional<PrefillAdmissionController::Permit> permit;
        try {
          permit = admission->acquire(
              PrefillRequest{
                  static_cast<int>(prompts.size()),
                  prompt_lengths,
                  true,
                  active->endpoint},
              [active]() {
                return active->stop_requested.load() || active->pause_requested.load();
              });
        } catch (const PrefillBatchLimitExceeded& error) {
          RequestRegistry::instance().finish(active);
          cb(json_response(prefill_limit_error(error), k400BadRequest));
          return;
        }
        if (!permit.has_value()) {
          RequestRegistry::instance().finish(active);
          cb(json_response(make_error("Request cancelled"), k409Conflict));
          return;
        }
        std::vector<std::string> results(prompts.size());
        InferenceEngine::GenerationStats stats;
        try {
          auto state = create_request_state(
              engine, state_id, static_cast<int>(prompts.size()));
          stats = engine.batch_generate_stream_with_state(
              prompts,
              state,
              options,
              parse_chunk_size(body, 0),
              [&](int index, const std::string& chunk) {
                if (index >= 0 && index < static_cast<int>(results.size())) {
                  results[static_cast<size_t>(index)] += chunk;
                }
                return true;
              },
              [active]() {
                return active->stop_requested.load() || active->pause_requested.load();
              },
              [&permit](const InferenceEngine::GenerationStats&) {
                permit->release();
              },
              state_id);
        } catch (const std::exception& error) {
          RequestRegistry::instance().finish(active);
          cb(json_response(make_error(error.what()), k400BadRequest));
          return;
        }
        if (metrics_requested) {
          record_generation_stats(active, stats);
        }
        resp["choices"] = build_choices(results, stats);
        if (text) {
          resp["id"] = active->id;
          resp["object"] = "text_completion";
          resp["created"] = active->created;
          resp["usage"] = completion_usage(prompt_tokens, stats.generated_tokens);
          for (auto& choice : resp["choices"]) {
            choice["text"] = choice["message"]["content"];
            choice.removeMember("message");
            choice["logprobs"] = Json::nullValue;
          }
        }
        if (options.scores) {
          resp["choices"][0]["logprobs"] = token_scores_json(*options.scores);
          if (scoring) resp["object"] = "score";
        }
        RequestRegistry::instance().finish(active);
        cb(json_response(std::move(resp)));
      }),
      {Post});
  };
  register_route("/v1/batch/completions", false);
  register_route("/v1/score", true);
  register_route("/v1/completions", false, true);
}

}  // namespace rwkv7_server::router
