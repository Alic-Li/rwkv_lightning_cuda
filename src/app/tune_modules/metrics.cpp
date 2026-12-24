#include "metrics.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <system_error>
#ifdef RWKV_NCCL_DP
#include "nccl_dp.hpp"
#endif

namespace rwkv_tune {

std::array<std::uint64_t, 2> make_session_parts() noexcept {
  const auto ms = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  std::uint64_t nonce = 0;
  try {
    std::random_device rd;
    nonce = static_cast<std::uint64_t>(rd());
  } catch (...) {
    nonce = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()) &
            0xffffffffULL;
  }
  return {ms, nonce};
}

namespace {
std::string format_session_id(const std::array<std::uint64_t, 2> &parts) {
  std::ostringstream oss;
  oss << parts[0] << '_' << std::hex << std::setw(8) << std::setfill('0')
      << (parts[1] & 0xffffffffULL);
  return oss.str();
}

Json::Value finite_json_number(double v, bool &had_nonfinite) {
  if (!std::isfinite(v)) {
    had_nonfinite = true;
    return Json::nullValue;
  }
  return Json::Value(v);
}

std::string serialize_compact_json(const Json::Value &root) {
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  builder["precision"] = std::numeric_limits<double>::max_digits10;
  builder["precisionType"] = "significant";
  return Json::writeString(builder, root);
}
} // namespace

// Single-writer append-only JSONL sink opened once per process.
// Never throws on I/O error so a rank-local logging failure cannot strand DP
// collectives.
bool JsonlMetricsWriter::open(const std::filesystem::path &path) {
  path_ = path;
  enabled_ = false;
  warned_ = false;
  if (path_.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(path_.parent_path(), ec);
    if (ec) {
      warn_once("create_directories failed: " + ec.message());
      return false;
    }
  }
  stream_.open(path_, std::ios::app);
  if (!stream_.is_open()) {
    warn_once("failed to open for append");
    return false;
  }
  enabled_ = true;
  return true;
}
void JsonlMetricsWriter::write(const Json::Value &record) {
  if (!enabled_)
    return;
  const std::string line = serialize_compact_json(record);
  stream_ << line << '\n';
  stream_.flush();
  if (!stream_.good()) {
    warn_once("write/flush failed; disabling metrics writer");
    enabled_ = false;
  }
}
void JsonlMetricsWriter::warn_once(const std::string &reason) {
  if (warned_)
    return;
  warned_ = true;
  std::fprintf(stderr, "warning: metrics writer (%s): %s\n",
               path_.string().c_str(), reason.c_str());
}

void Metrics::open(const Options &options, bool primary,
                   const std::array<std::uint64_t, 2> &session_parts,
                   bool resumed, std::uint64_t initial_step) {
  is_resumed = resumed;
  start_step = initial_step;
  session_id = format_session_id(session_parts);
  if (primary)
    train_metrics_writer.open(std::filesystem::path(options.output) /
                              "train_metrics.jsonl");
#ifdef RWKV_NCCL_DP

  const char *rank_metrics_env = std::getenv("RWKV_RANK_METRICS_DIR");
  if (options.dp_profile || (rank_metrics_env && rank_metrics_env[0])) {
    const std::filesystem::path rank_dir =
        (rank_metrics_env && rank_metrics_env[0])
            ? std::filesystem::path(rank_metrics_env)
            : (std::filesystem::path(options.output) / "rank_metrics");
    rank_metrics_writer.open(
        rank_dir / ("rank_" + std::to_string(rwkv_dp::rank()) + ".jsonl"));
  }
#endif
  started = std::chrono::steady_clock::now();
}

void Metrics::record(const Options &options, bool primary,
                     const StepMetrics &step, int epoch,
                     std::uint64_t global_step, std::uint64_t planned) {
#ifdef RWKV_NCCL_DP
  if (profile_rank()) {
    bool had_nonfinite = false;
    Json::Value rec(Json::objectValue);
    rec["session_id"] = session_id;
    rec["resumed_from_step"] =
        is_resumed ? Json::Value(static_cast<Json::UInt64>(start_step))
                   : Json::nullValue;
    rec["step"] = static_cast<Json::UInt64>(global_step);
    rec["rank"] = rwkv_dp::rank();
    rec["samples"] = static_cast<Json::UInt64>(step.local_samples);
    rec["positions"] = static_cast<Json::UInt64>(step.local_positions);
    rec["supervised_tokens"] =
        static_cast<Json::UInt64>(step.local_supervised_tokens);
    rec["compute_s"] = finite_json_number(step.local_compute_s, had_nonfinite);
    rec["reduce_and_sync_s"] =
        finite_json_number(step.reduce_and_sync_s, had_nonfinite);
    rec["used_mib"] = static_cast<Json::UInt64>(step.used_mib);
    if (had_nonfinite)
      rec["nonfinite"] = true;
    rank_metrics_writer.write(rec);
  }
#endif
  if (primary && train_metrics_writer.is_open()) {
    bool had_nonfinite = false;
    Json::Value rec(Json::objectValue);
    rec["session_id"] = session_id;
    rec["resumed_from_step"] =
        is_resumed ? Json::Value(static_cast<Json::UInt64>(start_step))
                   : Json::nullValue;
    rec["step"] = static_cast<Json::UInt64>(global_step);
    if (step.optimizer_step != global_step)
      rec["optimizer_step"] = static_cast<Json::UInt64>(step.optimizer_step);
    rec["epoch"] = epoch;
    rec["lr"] = finite_json_number(step.lr, had_nonfinite);
    rec["loss"] = finite_json_number(step.batch_loss, had_nonfinite);
    rec["grad_norm"] = finite_json_number(step.step_grad_norm, had_nonfinite);
    rec["batch_tokens"] = static_cast<Json::UInt64>(step.batch_tokens);
    rec["batch_positions"] = static_cast<Json::UInt64>(step.batch_positions);
    if (options.target_tokens > 0)
      rec["total_trained_tokens"] =
          static_cast<Json::UInt64>(step.total_trained_tokens);
    if (step.gnorm_median > 0.0)
      rec["gnorm_median"] =
          finite_json_number(step.gnorm_median, had_nonfinite);
    if (step.spike_skipped) {
      rec["spike_skipped"] = true;
      rec["spikes_total"] = static_cast<Json::UInt64>(step.spikes_total);
    }
    if (step.spike_damped) {
      rec["spike_damped"] = true;
      rec["spikes_total"] = static_cast<Json::UInt64>(step.spikes_total);
    }
    if (step.has_eval) {
      rec["eval_nll"] = finite_json_number(step.eval_nll, had_nonfinite);
      Json::Value eb(Json::objectValue);
      for (const auto &[bname, bval] : step.eval_buckets)
        eb[bname] = finite_json_number(bval, had_nonfinite);
      rec["eval_buckets"] = std::move(eb);
    }
    if (had_nonfinite)
      rec["nonfinite"] = true;
    train_metrics_writer.write(rec);
  }
  processed_tokens += step.batch_positions;
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  const std::uint64_t display_steps =
      options.max_steps ? std::min(planned, options.max_steps) : planned;
  const double fraction =
      std::min(1.0, static_cast<double>(global_step) / display_steps);
  const int filled = static_cast<int>(fraction * 24);
  const std::uint64_t steps_since_start =
      std::max<std::uint64_t>(1, global_step - start_step);
  if (primary) {
    std::cout << '\r' << '[' << std::string(filled, '=')
              << std::string(24 - filled, ' ') << "] " << global_step << '/'
              << display_steps << " epoch=" << epoch << '/' << options.epochs
              << " loss=" << std::fixed << std::setprecision(4)
              << step.batch_loss << " batch=" << step.global_batch_size
              << " tokens=" << step.batch_positions
              << " trained=" << step.batch_tokens
              << " lr=" << std::setprecision(6) << step.lr;
    if (step.spike_skipped)
      std::cout << " [SKIP]";
    else if (step.spike_damped)
      std::cout << " [DAMP]";
    if (step.has_eval)
      std::cout << " eval=" << std::setprecision(4) << step.eval_nll;
    std::cout << " tok/s=" << std::setprecision(1) << processed_tokens / elapsed
              << " ETA=" << std::setprecision(0)
              << elapsed / steps_since_start *
                     (display_steps > global_step ? display_steps - global_step
                                                  : 0)
              << "s   " << std::flush;
  }
}

void Metrics::record_eval_only(
    bool primary, std::uint64_t global_step, double eval_nll,
    const std::vector<std::pair<std::string, double>> &eval_buckets) {
  if (!primary)
    return;
  if (train_metrics_writer.is_open()) {
    bool had_nonfinite = false;
    Json::Value rec(Json::objectValue);
    rec["session_id"] = session_id;
    rec["resumed_from_step"] =
        is_resumed ? Json::Value(static_cast<Json::UInt64>(start_step))
                   : Json::nullValue;
    rec["step"] = static_cast<Json::UInt64>(global_step);
    rec["eval_nll"] = finite_json_number(eval_nll, had_nonfinite);
    Json::Value eb(Json::objectValue);
    for (const auto &[bname, bval] : eval_buckets)
      eb[bname] = finite_json_number(bval, had_nonfinite);
    rec["eval_buckets"] = std::move(eb);
    if (had_nonfinite)
      rec["nonfinite"] = true;
    train_metrics_writer.write(rec);
  }
  std::cout << "\n[EVAL step=" << global_step << "] eval_nll=" << std::fixed
            << std::setprecision(4) << eval_nll;
  for (const auto &[bname, bval] : eval_buckets)
    std::cout << ' ' << bname << '=' << std::setprecision(4) << bval;
  std::cout << '\n' << std::flush;
}

} // namespace rwkv_tune
