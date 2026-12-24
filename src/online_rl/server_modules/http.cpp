#include "http.hpp"
#include "worker.hpp"
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <json/json.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#else
#include <drogon/drogon.h>
#endif

namespace rwkv_online_rl::detail {
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
std::string status_text(int status) {
  switch (status) {
  case 200:
    return "OK";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 405:
    return "Method Not Allowed";
  case 409:
    return "Conflict";
  case 500:
    return "Internal Server Error";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}

bool write_all(int fd, const char *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, buf + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

void send_json(int fd, const Json::Value &body, int status = 200) {
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  std::string payload = Json::writeString(wb, body);
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << ' ' << status_text(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string h = hdr.str();
  if (write_all(fd, h.data(), h.size()))
    write_all(fd, payload.data(), payload.size());
  ::shutdown(fd, SHUT_WR);
  ::close(fd);
}

std::string to_lower_ascii(std::string s) {
  for (char &c : s)
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c - 'A' + 'a');
  return s;
}

bool read_exact(int fd, std::string &out, size_t needed) {
  while (out.size() < needed) {
    char tmp[65536];
    size_t want = std::min(sizeof(tmp), needed - out.size());
    ssize_t n = ::recv(fd, tmp, want, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR)
        continue;
      return false;
    }
    out.append(tmp, static_cast<size_t>(n));
  }
  return true;
}
#else
void respond(const std::function<void(const drogon::HttpResponsePtr &)> &cb,
             const Json::Value &body, int status = 200) {
  auto response = drogon::HttpResponse::newHttpJsonResponse(body);
  response->setStatusCode(static_cast<drogon::HttpStatusCode>(status));
  cb(response);
}
#endif
int serve(int argc, char **argv, bool miss, bool nora) {
  try {
    Options o = parse(argc, argv, miss, nora);
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
    std::signal(SIGPIPE, SIG_IGN);
#ifdef RWKV_NCCL_DP
    std::unique_ptr<rwkv_dp::Group> dp_group;
    if (!o.devices.empty()) {
      const int launch_status = rwkv_dp::launch(o.devices);
      if (launch_status >= 0)
        return launch_status;
      dp_group = std::make_unique<rwkv_dp::Group>();
      o.port += rwkv_dp::rank();
    }
    Runtime runtime(o, miss, nora, dp_group.get());
#else
    Runtime runtime(o, miss, nora);
#endif
    Worker worker(o.gemm_mode, &runtime, o.continuous_batching);

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0)
      throw std::runtime_error("socket() failed");
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(o.port));
    if (o.host == "0.0.0.0" || o.host.empty())
      addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
      ::close(server_fd);
      throw std::runtime_error("invalid IPv4 host: " + o.host);
    }
    if (::bind(server_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) <
        0) {
      ::close(server_fd);
      throw std::runtime_error("bind() failed on " + o.host + ":" +
                               std::to_string(o.port));
    }
    if (::listen(server_fd, 128) < 0) {
      ::close(server_fd);
      throw std::runtime_error("listen() failed");
    }

#ifdef RWKV_NCCL_DP
    if (dp_group) {
      std::cout << "Online RL "
                << (nora   ? "NoRA"
                    : miss ? "MiSS"
                           : "state")
                << " DP rank=" << rwkv_dp::rank() << '/' << rwkv_dp::size()
                << " ready http://" << o.host << ':' << o.port << std::endl;
    } else
#endif
    {
      std::cout << "Online RL "
                << (nora   ? "NoRA"
                    : miss ? "MiSS"
                           : "state")
                << " ready http://" << o.host << ':' << o.port << std::endl;
    }

    auto handle_client = [&](int cfd) {
      int nodelay = 1;
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
      std::string buf;
      buf.reserve(8192);
      size_t hdr_end = std::string::npos;
      while (buf.size() < 65536) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos)
          break;
        char tmp[4096];
        ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR)
            continue;
          ::close(cfd);
          return;
        }
        buf.append(tmp, static_cast<size_t>(n));
      }
      if (hdr_end == std::string::npos) {
        Json::Value err;
        err["error"] = "malformed HTTP header";
        send_json(cfd, err, 400);
        return;
      }
      std::string header_block = buf.substr(0, hdr_end);
      std::string body_str = buf.substr(hdr_end + 4);
      std::istringstream hs(header_block);
      std::string method, path, proto;
      hs >> method >> path >> proto;
      size_t qpos = path.find('?');
      if (qpos != std::string::npos)
        path = path.substr(0, qpos);

      size_t content_len = 0;
      bool expect_continue = false;
      std::string line;
      std::getline(hs, line);
      while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos)
          continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
          v.erase(v.begin());
        if (k == "content-length") {
          try {
            content_len = std::stoull(v);
          } catch (...) {
            Json::Value err;
            err["error"] = "invalid Content-Length";
            send_json(cfd, err, 400);
            return;
          }
        } else if (k == "expect" && to_lower_ascii(v).find("100-continue") !=
                                        std::string::npos) {
          expect_continue = true;
        }
      }
      if (content_len > 256ULL * 1024ULL * 1024ULL) {
        Json::Value err;
        err["error"] = "request body exceeds 256 MiB";
        send_json(cfd, err, 400);
        return;
      }
      if (expect_continue) {
        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
        write_all(cfd, cont, 25);
      }
      if (!read_exact(cfd, body_str, content_len)) {
        ::close(cfd);
        return;
      }
      body_str.resize(content_len);

      Json::Value value(Json::objectValue);
      if (method == "POST") {
        Json::CharReaderBuilder rb;
        std::string errs;
        std::unique_ptr<Json::CharReader> reader(rb.newCharReader());
        if (body_str.empty() ||
            !reader->parse(body_str.data(), body_str.data() + body_str.size(),
                           &value, &errs) ||
            !value.isObject()) {
          Json::Value err;
          err["error"] = "expected a JSON object";
          send_json(cfd, err, 400);
          return;
        }
      } else if (method != "GET") {
        Json::Value err;
        err["error"] = "method not allowed";
        send_json(cfd, err, 405);
        return;
      }

      // Tokenize / detokenize are pure CPU const operations — never stall them
      // behind GPU decode or training!
      if (method == "POST" && path == "/v1/tokenize") {
        try {
          send_json(cfd, runtime.tokenize(value), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }
      if (method == "POST" && path == "/v1/detokenize") {
        try {
          send_json(cfd, runtime.detokenize(value), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }
      if (method == "POST" && path == "/v1/completions" &&
          runtime.can_continuous_batch(value)) {
        try {
          auto req = runtime.parse_continuous_req(value);
          auto fut = req->promise.get_future();
          if (!worker.enqueue_completion(std::move(req))) {
            Json::Value err;
            err["error"] = "GPU rollout queue is full";
            send_json(cfd, err, 503);
            return;
          }
          send_json(cfd, fut.get(), 200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }

      std::function<Json::Value(const Json::Value &)> action;
      if (method == "GET" && path == "/health")
        action = [&](const Json::Value &) { return runtime.health(); };
      else if (method == "POST" && path == "/v1/completions")
        action = [&](const Json::Value &r) { return runtime.completions(r); };
      else if (method == "POST" && path == "/v1/logprobs")
        action = [&](const Json::Value &r) { return runtime.logprobs(r); };
      else if (method == "POST" && path == "/v1/train")
        action = [&](const Json::Value &r) { return runtime.train(r); };
      else if (method == "POST" && path == "/v1/publish")
        action = [&](const Json::Value &r) { return runtime.publish(r); };
      else if (method == "POST" && path == "/v1/weights/export")
        action = [&](const Json::Value &r) {
          return runtime.weights_export(r);
        };
      else if (method == "POST" && path == "/v1/weights/sync")
        action = [&](const Json::Value &r) { return runtime.weights_sync(r); };
      else {
        Json::Value err;
        err["error"] = "not found: " + path;
        send_json(cfd, err, 404);
        return;
      }

      if (!worker.enqueue(
              [cfd, action = std::move(action), value = std::move(value)] {
                try {
                  send_json(cfd, action(value), 200);
                } catch (const HttpError &e) {
                  Json::Value err;
                  err["error"] = e.what();
                  send_json(cfd, err, e.status);
                } catch (const std::exception &e) {
                  Json::Value err;
                  err["error"] = e.what();
                  send_json(cfd, err, 500);
                }
              })) {
        Json::Value err;
        err["error"] = "GPU work queue is full";
        send_json(cfd, err, 503);
      }
    };

    for (;;) {
      int cfd = ::accept(server_fd, nullptr, nullptr);
      if (cfd < 0) {
        if (errno == EINTR)
          continue;
        break;
      }
      std::thread(handle_client, cfd).detach();
    }
    ::close(server_fd);
    return 0;
#else
    Runtime runtime(o, miss, nora);
    Worker worker(o.gemm_mode, &runtime, o.continuous_batching);
    auto route = [&](const std::string &path, drogon::HttpMethod method,
                     auto action) {
      drogon::app().registerHandler(
          path,
          [&, action, method](
              const drogon::HttpRequestPtr &req,
              std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
            auto body = req->getJsonObject();
            if (method == drogon::Post && (!body || !body->isObject())) {
              Json::Value error;
              error["error"] = "expected a JSON object";
              respond(callback, error, 400);
              return;
            }
            Json::Value value = body ? *body : Json::Value(Json::objectValue);
            auto cb = std::move(callback);
            if (!worker.enqueue([&, action, value = std::move(value), cb] {
                  try {
                    respond(cb, action(value));
                  } catch (const HttpError &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, e.status);
                  } catch (const std::exception &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, 500);
                  }
                })) {
              Json::Value error;
              error["error"] = "GPU work queue is full";
              respond(cb, error, 503);
            }
          },
          {method});
    };
    route("/health", drogon::Get,
          [&](const Json::Value &) { return runtime.health(); });
    drogon::app().registerHandler(
        "/v1/tokenize",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          try {
            respond(callback, runtime.tokenize(*body));
          } catch (const HttpError &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, e.status);
          } catch (const std::exception &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, 500);
          }
        },
        {drogon::Post});
    drogon::app().registerHandler(
        "/v1/detokenize",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          try {
            respond(callback, runtime.detokenize(*body));
          } catch (const HttpError &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, e.status);
          } catch (const std::exception &e) {
            Json::Value error;
            error["error"] = e.what();
            respond(callback, error, 500);
          }
        },
        {drogon::Post});
    drogon::app().registerHandler(
        "/v1/completions",
        [&](const drogon::HttpRequestPtr &req,
            std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
          auto body = req->getJsonObject();
          if (!body || !body->isObject()) {
            Json::Value error;
            error["error"] = "expected a JSON object";
            respond(callback, error, 400);
            return;
          }
          Json::Value value = *body;
          auto cb = std::move(callback);
          if (runtime.can_continuous_batch(value)) {
            try {
              auto creq = runtime.parse_continuous_req(value);
              creq->on_done = [cb](const Json::Value &res, int status) {
                respond(cb, res, status);
              };
              if (!worker.enqueue_completion(std::move(creq))) {
                Json::Value error;
                error["error"] = "GPU rollout queue is full";
                respond(cb, error, 503);
              }
            } catch (const HttpError &e) {
              Json::Value error;
              error["error"] = e.what();
              respond(cb, error, e.status);
            } catch (const std::exception &e) {
              Json::Value error;
              error["error"] = e.what();
              respond(cb, error, 500);
            }
            return;
          }
          if (!worker.enqueue([&, value = std::move(value), cb] {
                try {
                  respond(cb, runtime.completions(value));
                } catch (const HttpError &e) {
                  Json::Value error;
                  error["error"] = e.what();
                  respond(cb, error, e.status);
                } catch (const std::exception &e) {
                  Json::Value error;
                  error["error"] = e.what();
                  respond(cb, error, 500);
                }
              })) {
            Json::Value error;
            error["error"] = "GPU work queue is full";
            respond(cb, error, 503);
          }
        },
        {drogon::Post});
    route("/v1/logprobs", drogon::Post,
          [&](const Json::Value &r) { return runtime.logprobs(r); });
    route("/v1/train", drogon::Post,
          [&](const Json::Value &r) { return runtime.train(r); });
    route("/v1/publish", drogon::Post,
          [&](const Json::Value &r) { return runtime.publish(r); });
    route("/v1/weights/export", drogon::Post,
          [&](const Json::Value &r) { return runtime.weights_export(r); });
    route("/v1/weights/sync", drogon::Post,
          [&](const Json::Value &r) { return runtime.weights_sync(r); });
    std::cout << "Online RL "
              << (nora   ? "NoRA"
                  : miss ? "MiSS"
                         : "state")
              << " ready http://" << o.host << ':' << o.port << std::endl;
    drogon::app()
        // GPU jobs can run for minutes without socket traffic. Drogon's default
        // 60-second idle timeout otherwise closes a live training request.
        .setIdleConnectionTimeout(0)
        .setClientMaxBodySize(256 * 1024 * 1024)
        .setThreadNum(4)
        .addListener(o.host, o.port)
        .run();
    return 0;
#endif
  } catch (const std::exception &e) {
    std::cerr << "online RL server: " << e.what() << '\n';
    return 1;
  }
}

} // namespace rwkv_online_rl::detail
