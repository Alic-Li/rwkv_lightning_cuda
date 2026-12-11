#include "rwkv/server/rwkv_api_service.hpp"

#include <drogon/drogon.h>

#include "rwkv/server/rwkv_model_router.hpp"
#include "rwkv/server/router/routes.hpp"

namespace rwkv7_server {

void register_api_routes(
    ModelRouter& models,
    const std::optional<std::string>& password) {
  // Register the full unified HTTP API surface for both static single-model
  // mode and --enable-dynamic-loading directory mode.
  router::register_legacy_routes(drogon::app(), models, password);
}

}  // namespace rwkv7_server
