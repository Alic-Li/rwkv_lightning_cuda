#include "scheduler.hpp"
#include "sampling.h"
#include "rwkv/inference/utf8.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace rwkv7_server {

namespace {
void mark_interrupted(InferenceEngine::GenerationStats& stats) {
  stats.stopped = true;
  for (auto& reason : stats.finish_reasons) {
    if (reason == "length") reason = "stop";
  }
}
}  // namespace

void InferenceEngine::Scheduler::AdapterMetrics::token() {
  if (!state.adapter) return;
  last = std::chrono::steady_clock::now();
  if (!tokens) first = last;
  ++tokens;
}

InferenceEngine::Scheduler::AdapterMetrics::~AdapterMetrics() {
  if (!state.adapter || !tokens) return;
  Json::Value m;
  m["event"] = "miss_request_metrics";
  m["adapter_version"] = state.adapter->package->version;
  m["gpu_cache"] = state.adapter_cold ? "cold" : "hot";
  m["h2d_ms"] = state.adapter_h2d_ms;
  m["ttft_ms"] = std::chrono::duration<double, std::milli>(first - state.request_started).count();
  m["tpot_ms"] =
      tokens > 1 ? std::chrono::duration<double, std::milli>(last - first).count() / (tokens - 1) : 0;
  m["sample_steps"] = tokens;
  Json::StreamWriterBuilder w;
  w["indentation"] = "";
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  std::clog << Json::writeString(w, m) << '\n';
}

bool InferenceEngine::Scheduler::decode_stats_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("RWKV_DECODE_STATS");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

InferenceEngine::GenerationStats InferenceEngine::Scheduler::generate(
    GenerationState& state, DeviceLogits& logits, const GenerateOptions& options, int chunk_size,
    const StreamCallback& emit, const ControlCallback& should_stop, const StatsCallback& on_row_stop) {
  if (state.batch_size != logits.rows || logits.rows <= 0)
    throw std::invalid_argument("continuous decode state/logits shape mismatch");
  // Validate before admitting the request so one bad request cannot fail its peers.
  rwkv_sampling::validate_temperature(options.temperature);
  if (options.constraint && logits.rows != 1)
    throw std::invalid_argument("token constraint requires a single output row");
  auto req = std::make_shared<Request>();
  req->state = &state;
  req->logits = &logits;
  req->options = options;
  req->text_stops = std::make_unique<TextStopMatcher>(options.stop.value_or(std::vector<std::string>{}));
  req->should_stop = should_stop;
  req->metrics = std::make_unique<AdapterMetrics>(state);
  req->chunk_size = chunk_size;
  req->notify_text_stop = bool(on_row_stop);
  req->remaining = logits.rows;
  req->stats.finish_reasons.assign(logits.rows, "length");
  req->stats.matched_stops.resize(logits.rows);
  std::exception_ptr callback_error;
  bool accepting = true;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (stopping) throw std::runtime_error("scheduler is shutting down");
    incoming.push_back(req);
    active_work.store(true, std::memory_order_release);
  }
  changed.notify_one();
  // Keep state/logits alive even if a callback throws. Cancellation is observed
  // by the owner before the next step, then all resident rows are exported.
  for (;;) {
    std::deque<Event> events;
    bool done;
    {
      std::unique_lock<std::mutex> lock(req->mutex);
      req->changed.wait_for(lock, std::chrono::milliseconds(10),
                            [&] { return req->done || !req->events.empty(); });
      events.swap(req->events);
      done = req->done;
    }
    changed.notify_one();
    try {
      if (!callback_error) {
        for (const auto& event : events) {
          if (event.stop_stats && on_row_stop) on_row_stop(*event.stop_stats);
          if (accepting && emit && !emit(event.row, event.text)) {
            accepting = false;
            req->cancelled = true;
          }
        }
      }
    } catch (...) {
      callback_error = std::current_exception();
      req->cancelled = true;
    }
    if (done) break;
  }
  if (callback_error) std::rethrow_exception(callback_error);
  if (req->error) std::rethrow_exception(req->error);
  if (req->cancelled) mark_interrupted(req->stats);
  return req->stats;
}

void InferenceEngine::Scheduler::event(Row& row, std::string text, bool stop) {
  auto& req = *row.request;
  std::lock_guard<std::mutex> lock(req.mutex);
  req.events.push_back(
      {row.index, std::move(text), stop ? std::optional<GenerationStats>(req.stats) : std::nullopt});
  req.changed.notify_one();
}

void InferenceEngine::Scheduler::flush(Row& row, bool final) {
  auto text = take_complete_utf8(row.pending, final);
  row.buffered_tokens = 0;
  if (!text.empty()) event(row, std::move(text));
}

void InferenceEngine::Scheduler::complete(Row& row) {
  if (row.completed) return;
  row.completed = true;
  auto& req = *row.request;
  if (req.cancelled) mark_interrupted(req.stats);
  flush(row, true);
  if (req.stats.finish_reasons[row.index] == "stop" && !req.cancelled &&
      (req.notify_text_stop || req.stats.matched_stops[row.index].empty()))
    event(row, {}, true);
  if (--req.remaining == 0) {
    req.metrics.reset();
    req.stats.decode_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - req.start).count();
    if (decode_stats_enabled())
      std::fprintf(stderr, "[decode-request] batch=%zu tokens=%d seconds=%.9f\n",
                   req.stats.finish_reasons.size(), int(req.stats.generated_tokens),
                   req.stats.decode_seconds);
    std::lock_guard<std::mutex> lock(req.mutex);
    req.done = true;
    req.changed.notify_one();
  }
}

bool InferenceEngine::Scheduler::backpressured(Request& req) {
  // The mutex also protects the event queue from the HTTP consumer.
  // A multi-row batch request legitimately enqueues up to rows events per
  // flush step, so scale the limit with row count to avoid self-backpressure.
  const std::size_t rows = std::max<std::size_t>(1, req.stats.finish_reasons.size());
  const std::size_t limit = std::max<std::size_t>(128, rows * 8);
  std::lock_guard<std::mutex> lock(req.mutex);
  return req.events.size() >= limit;
}

}  // namespace rwkv7_server
