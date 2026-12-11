#include "rwkv/server/router/route_helpers.hpp"
#include "rwkv/server/router/routes.hpp"

namespace rwkv7_server::router {

using namespace drogon;

Json::Value build_models_response(const ModelRouter& models) {
  Json::Value resp;
  resp["object"] = "list";
  resp["data"] = Json::arrayValue;

  const std::string loaded_id = models.current_model_id();
  const auto created =
      static_cast<Json::Int64>(std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()));

  if (!models.dynamic_loading_enabled()) {
    if (!loaded_id.empty()) {
      Json::Value model;
      model["id"] = loaded_id;
      model["object"] = "model";
      model["created"] = created;
      model["owned_by"] = "rwkv_lighting_cuda";
      resp["data"].append(model);
    }
    return resp;
  }

  resp["loaded"] = loaded_id.empty() ? Json::Value(Json::nullValue) : Json::Value(loaded_id);
  resp["available"] = Json::arrayValue;
  for (const auto& id : models.model_ids()) {
    resp["available"].append(id);
    Json::Value model;
    model["id"] = id;
    model["object"] = "model";
    model["created"] = created;
    model["owned_by"] = "rwkv_lighting_cuda";
    model["status"] = id == loaded_id ? "loaded" : "available";
    resp["data"].append(model);
  }
  return resp;
}

void register_dynamic_routes(
    HttpAppFramework& app, ModelRouter& models,
    const std::optional<std::string>& password) {
  // Run model switching on a dedicated serial loader queue so draining/loading
  // never blocks Drogon's I/O event loops or competes with generation_workers.
  app.registerHandler(
      "/v1/model/load",
      asynchronous_model_load([&models, password](
                                  const HttpRequestPtr& req,
                                  std::function<void(const HttpResponsePtr&)>&& cb) {
        const auto json = req->getJsonObject();
        if (!json) {
          cb(json_response(make_error("Invalid JSON"), k400BadRequest));
          return;
        }
        HttpResponsePtr auth;
        if (!check_password(req, *json, password, auth)) {
          cb(auth);
          return;
        }
        try {
          const std::string loaded_id = models.load((*json).get("model", "").asString());
          Json::Value resp;
          resp["object"] = "model";
          resp["id"] = loaded_id;
          resp["loaded"] = true;
          cb(json_response(std::move(resp)));
        } catch (const std::exception& e) {
          cb(json_response(make_error(e.what()), k400BadRequest));
        }
      }),
      {Post});
}

}  // namespace rwkv7_server::router
