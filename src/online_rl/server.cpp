#include "server.hpp"
#include "server_modules/http.hpp"

namespace rwkv_online_rl {
int run(int argc, char **argv, bool miss, bool nora) {
  return detail::serve(argc, argv, miss, nora);
}
} // namespace rwkv_online_rl
