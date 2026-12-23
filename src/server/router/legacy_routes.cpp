#include "rwkv/server/router/route_helpers.hpp"
#include "rwkv/server/router/routes.hpp"

namespace rwkv7_server::router {

using namespace drogon;

void register_legacy_routes(
    HttpAppFramework& app, ModelRouter& models,
    const std::optional<std::string>& password) {
  register_sse_close_advice(app);

  app.registerPostHandlingAdvice([](const HttpRequestPtr&, const HttpResponsePtr& resp) {
    resp->addHeader("Access-Control-Allow-Origin", "*");
    resp->addHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    resp->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-RWKV-Session-Id, X-RWKV-State-Id");
  });

  auto handle_options = [](const HttpRequestPtr&, std::function<void(const HttpResponsePtr&)>&& cb) {
    auto resp = HttpResponse::newHttpResponse();
    resp->setStatusCode(k204NoContent);
    cb(resp);
  };

  for (const auto& path : {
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
           "/v1/models",
           "/v1/model/load"}) {
    app.registerHandler(path, handle_options, {Options});
  }
  register_uploaded_state_routes(app, password);
  register_adapter_routes(app, password);

  register_server_routes(app, models, password);
  register_token_routes(app, models, password);
  register_batch_routes(app, models, password);
  register_translation_routes(app, models);
  register_session_routes(app, models, password);
  register_chat_routes(app, models, password);
  register_model_routes(app, models, password);
  register_dynamic_routes(app, models, password);
}

}  // namespace rwkv7_server::router
