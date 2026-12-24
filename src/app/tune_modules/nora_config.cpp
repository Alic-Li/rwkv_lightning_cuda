#include "options.hpp"
#include "rwkv/bf16_training/opt_in.hpp"
#include "rwkv/bf16_training/format.hpp"
#include "rwkv/version.hpp"
#include <CLI/CLI.hpp>
#include <toml++/toml.hpp>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace rwkv_tune {
namespace {
namespace fs = std::filesystem;

// One schema drives CLI registration, strict TOML decoding and replay.
template <typename Visitor> void fields(Options &o, Visitor visit) {
#define FIELD(name, help) visit(#name, o.name, help)
  FIELD(model, "Base model path");
  FIELD(data, "Training JSONL path");
  FIELD(output, "Output directory");
  FIELD(vocab, "Vocabulary path");
  FIELD(state, "Initial state path");
  FIELD(resume, "Checkpoint directory");
  FIELD(chunk_load, "Compatibility flag for streaming BF16 loading");
#ifdef RWKV_NCCL_DP
  FIELD(devices, "Comma-separated GPU indices");
  FIELD(dp_profile, "Write per-rank metrics");
  FIELD(dp_partition, "packed_cost_v1, balanced_tokens_v1 or balanced_count_v1");
#endif
  FIELD(ctx, "Maximum tokens per sample");
  FIELD(chunk, "Recompute chunk length");
  FIELD(epochs, "Dataset passes");
  FIELD(batch_size, "Global samples per update");
  FIELD(micro_bsz, "Samples per microbatch per GPU");
  FIELD(max_steps, "Optimizer update limit");
  FIELD(target_tokens, "Stop after this many supervised tokens (0 disables)");
  FIELD(optimizer, "NoRA optimizer (adam)");
  FIELD(gemm_mode, "bf16, strict or auto");
  FIELD(rank, "NoRA rank (1..1024)");
  FIELD(alpha, "Must equal rank, defaults to rank");
  FIELD(targets, "all or comma-separated weight names");
  FIELD(native_gates, "Native gate subset of wagv");
  FIELD(lr_b_mult, "B learning rate multiplier");
  FIELD(lr_gate_mult, "Gate learning rate multiplier");
  FIELD(nora_fast_bf16, "Single-BF16 NoRA latent path (requires --gemm-mode auto)");
  FIELD(lora_init, "paper, scaled or ortho");
  FIELD(lr_a_mult, "A learning rate multiplier (paper: 1, ortho/scaled: 2, zero freezes A)");
  FIELD(adam_eps, "Adam epsilon (paper: 1e-8, ortho/scaled: 1e-10)");
  FIELD(lr, "Initial learning rate");
  FIELD(lr_final, "Final learning rate");
  FIELD(lr_schedule, "exp, cosine, wsd or wsd_1sqrt");
  FIELD(warmup_steps, "Linear warmup updates");
  FIELD(stable_steps, "Stable updates in WSD");
  FIELD(lr_steps, "Explicit step horizon for LR decay (0 uses dataset planned steps)");
  FIELD(weight_decay, "Decoupled AdamW weight decay (0 on pretrained native gates)");
  FIELD(save_every, "Checkpoint interval");
  FIELD(seed, "Deterministic seed");
  FIELD(shuffle, "Deterministic per-epoch shuffle keyed by (seed, epoch)");
  FIELD(rkl_clip, "Reverse-KL advantage clip");
  visit("opd_lambda", o.opd.lambda, "Native RWKV-AnchorOPD modulation strength (0 disables)");
  visit("opd_z_clip", o.opd.z_clip, "Within-episode z-score clip");
  visit("opd_min_std", o.opd.min_std, "Minimum PMI std floor");
  visit("opd_min_factor", o.opd.min_factor, "Sign-preserving lower factor");
  visit("opd_max_factor", o.opd.max_factor, "Sign-preserving upper factor");
  visit("opd_pmi_clip", o.opd.pmi_clip, "Raw PMI clamp");
  visit("opd_min_class_tokens", o.opd.min_class_tokens, "Minimum tokens per class for class-wise norm");
  visit("opd_class_wise", o.opd.class_wise, "Use class-wise PMI normalization");
  FIELD(max_grad_norm, "Global FP32 L2 gradient clip, 0 disables");
  FIELD(grad_spike_factor, "Gradient spike guard factor");
  FIELD(grad_spike_abs_max, "Absolute gradient spike floor");
  FIELD(grad_spike_mode, "skip or damp");
  FIELD(grad_spike_max_consecutive, "Maximum consecutive spike skips");
  FIELD(eval_data, "Held-out JSONL or bucket directory");
  FIELD(eval_every, "Held-out evaluation interval");
  FIELD(eval_at_start, "Evaluate before training");
#undef FIELD
}

std::string flag(std::string key) {
  std::replace(key.begin(), key.end(), '_', '-');
  return "--" + key;
}

float parse_finite_float(const std::string &text, const std::string &name) {
  if (text.empty() || std::isspace(static_cast<unsigned char>(text.front())))
    throw std::invalid_argument("invalid floating-point value for " + name);
  std::size_t used = 0;
  double parsed = 0.0;
  try {
    parsed = std::stod(text, &used);
  } catch (const std::exception &) {
    throw std::invalid_argument("invalid or out-of-range floating-point value for " + name);
  }
  if (used != text.size() || !std::isfinite(parsed) ||
      std::abs(parsed) > static_cast<double>(std::numeric_limits<float>::max()) ||
      (parsed != 0.0 && static_cast<float>(parsed) == 0.0f))
    throw std::invalid_argument("invalid or out-of-range floating-point value for " + name);
  return static_cast<float>(parsed);
}

template <typename T> T decode(const toml::node &node, const std::string &key) {
  if constexpr (std::is_same_v<T, std::string>) {
    if (node.is_string())
      return node.as_string()->get();
  } else if constexpr (std::is_same_v<T, bool>) {
    if (node.is_boolean())
      return node.as_boolean()->get();
  } else if constexpr (std::is_integral_v<T>) {
    if (node.is_integer()) {
      const auto n = node.as_integer()->get();
      if (n >= 0 && static_cast<std::uint64_t>(n) <=
                        static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
        return static_cast<T>(n);
    }
  } else if (node.is_number()) {
    const auto n = node.is_integer() ? static_cast<double>(node.as_integer()->get())
                                     : node.as_floating_point()->get();
    if (std::isfinite(n) && std::abs(n) <= std::numeric_limits<T>::max() &&
        (n == 0 || static_cast<T>(n) != 0))
      return static_cast<T>(n);
  }
  throw std::invalid_argument("invalid TOML type or range for nora." + key);
}

void load_toml(Options &out, Json::Value &sources, const std::string &file) {
  toml::table root;
  try {
    root = toml::parse_file(file);
  } catch (const toml::parse_error &error) {
    std::ostringstream message;
    message << error;
    throw std::invalid_argument(message.str());
  }
  auto *values = root["nora"].as_table();
  if (!values || root.size() != 2 || !root["schema_version"].is_integer() ||
      root["schema_version"].as_integer()->get() != 1)
    throw std::invalid_argument("expected schema_version = 1 and [nora] only");
  fields(out, [&](const std::string &key, auto &value, const char *) {
    if (auto *node = values->get(key)) {
      auto decoded = decode<std::decay_t<decltype(value)>>(*node, key);
      if (sources[key] != "cli") {
        value = decoded;
        sources[key] = "toml";
      }
      values->erase(key);
    }
  });
  if (!values->empty())
    throw std::invalid_argument("unknown TOML option nora." +
                                std::string(values->begin()->first.str()));
}

void resolve_paths(Options &o, const Json::Value &sources, const std::string &file) {
  auto resolve = [&](const char *key, std::string &path) {
    if (path.empty())
      return;
    const fs::path dir = sources[key] == "toml"
                             ? fs::absolute(file).parent_path()
                             : fs::current_path();
    path = (dir / fs::path(path)).string();
  };
  resolve("model", o.model);
  resolve("data", o.data);
  resolve("output", o.output);
  resolve("vocab", o.vocab);
  resolve("state", o.state);
  resolve("resume", o.resume);
  resolve("eval_data", o.eval_data);
}

void check_adapter(const Options &o) {
  if (o.targets.empty())
    throw std::invalid_argument("empty adapter targets");
  if (o.targets != "all") {
    if (o.targets.back() == ',')
      throw std::invalid_argument("invalid trailing comma in adapter targets");
    const auto &names = rwkv_bf16_miss::target_names;
    std::istringstream list(o.targets);
    std::set<std::string> selected;
    std::string target;
    while (std::getline(list, target, ',')) {
      if (std::find(names.begin(), names.end(), target) == names.end() ||
          !selected.insert(target).second)
        throw std::invalid_argument("unknown/duplicate adapter target: " + target);
    }
  }
  const auto &gates = o.native_gates;
  if (gates.find_first_not_of("wagv") != std::string::npos ||
      std::set<char>(gates.begin(), gates.end()).size() != gates.size() ||
      (!gates.empty() && o.targets != "all") ||
      o.lr_gate_mult <= 0 || o.lr_b_mult < 0 ||
      (o.lr_b_mult == 0 && gates.empty()))
    throw std::invalid_argument("invalid native gates or LR multipliers");
#ifdef RWKV_NCCL_DP
  if (!gates.empty() && rwkv_training_opt_in("RWKV_DP_ASYNC_ALLREDUCE"))
    throw std::invalid_argument("native gates require synchronous DP reduction");
#endif
}

void print_effective(Options &o, const Json::Value &sources) {
  Json::Value result;
  result["program"] = program_name;
  result["schema_version"] = 1;
  result["sources"] = sources;
  auto &args = result["trainer_argv"];
  fields(o, [&](const std::string &key, const auto &value, const char *) {
    using T = std::decay_t<decltype(value)>;
    auto &item = result["nora"][key];
    if constexpr (std::is_same_v<T, std::uint64_t>)
      item = Json::UInt64(value);
    else
      item = value;
    if (key == "model" || key == "data" || key == "output")
      return;
    if constexpr (std::is_same_v<T, bool>) {
      if (value)
        args.append(flag(key));
      else if (key == "nora_fast_bf16" || key == "opd_class_wise")
        args.append("--no-" + flag(key).substr(2));
    } else {
      if (item.isString() && item.asString().empty())
        return;
      args.append(flag(key));
      args.append(item.asString());
    }
  });
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  std::cout << Json::writeString(writer, result) << '\n';
}

#ifdef RWKV_NCCL_DP
void check_dp(const Options &o) {
  if (o.dp_partition != "packed_cost_v1" && o.dp_partition != "balanced_tokens_v1" &&
      o.dp_partition != "balanced_count_v1")
    throw std::invalid_argument("invalid --dp-partition");
  std::set<int> indices;
  std::istringstream input(o.devices);
  std::string id;
  while (std::getline(input, id, ',')) {
    if (id.empty() || id.find_first_not_of("0123456789") != std::string::npos ||
        !indices.insert(std::stoi(id)).second)
      throw std::invalid_argument("expected distinct GPU indices in --devices");
  }
  if (indices.empty() || o.devices.back() == ',')
    throw std::invalid_argument("invalid --devices");
}
#endif
} // namespace

Options parse(int argc, char **argv) {
  Options o;
  Json::Value sources;
  CLI::App app{"Train NoRA adapters and optional native gates"};
  std::string file, format;
  bool check = false, tape = false;
  app.set_version_flag("-v,--version", std::string(program_name) + " " + RWKV_LIGHTNING_VERSION);
  auto *config = app.add_option("--config", file, "TOML file (schema_version = 1, [nora])");
  auto *print = app.add_option("--print-effective-config", format, "Print resolved JSON and exit")
                    ->check(CLI::IsMember({"json"}));
  app.add_flag("--check-config", check, "Validate configuration before GPU initialization")
      ->disable_flag_override();
  app.add_flag("--wkv_tape", tape, "Compatibility flag, replay is always enabled");
  fields(o, [&](const std::string &key, auto &value, const char *help) {
    using T = std::decay_t<decltype(value)>;
    const auto name = flag(key);
    if constexpr (std::is_same_v<T, bool>) {
      const std::string spec =
          key == "opd_class_wise"
              ? (name + ",!--no-" + name.substr(2) + ",!--opd-no-class-wise")
              : (name + ",!--no-" + name.substr(2));
      app.add_flag(spec, value, help)
          ->multi_option_policy(CLI::MultiOptionPolicy::Throw);
    } else {
      auto *option = app.add_option(key == "batch_size" ? name + ",--batch" : name,
                                    value, help);
      if (key != "alpha" && key != "lr_a_mult" && key != "adam_eps")
        option->capture_default_str();
      if constexpr (std::is_integral_v<T>) {
        // The original trainer parsed decimal integers. CLI11 interprets
        // leading zeros as octal, including in zero-padded seeds.
        option->transform([name](std::string text) {
          if (!text.empty() && text.front() == '+')
            text.erase(0, 1);
          if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
            throw CLI::ValidationError(name, "expected a nonnegative decimal integer");
          const auto first = text.find_first_not_of('0');
          return first == std::string::npos ? std::string("0") : text.substr(first);
        });
      } else if constexpr (std::is_floating_point_v<T>) {
        option->transform([name](std::string text) {
          try {
            (void)parse_finite_float(text, name);
          } catch (const std::invalid_argument &error) {
            throw CLI::ValidationError(name, error.what());
          }
          return text;
        });
      }
    }
  });
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError &error) {
    std::exit(app.exit(error));
  }
  fields(o, [&](const std::string &key, auto &, const char *) {
    sources[key] = app.count(flag(key)) ? "cli" : "default";
  });
  if (config->count())
    load_toml(o, sources, file);
  if (sources["nora_fast_bf16"] == "default") {
    if (const char *env = std::getenv("RWKV_NORA_FAST_BF16"); env && *env) {
      o.nora_fast_bf16 = rwkv_training_opt_in("RWKV_NORA_FAST_BF16");
      sources["nora_fast_bf16"] = "env";
    }
  }
  if (sources["max_grad_norm"] == "default") {
    if (const char *env = std::getenv("RWKV_MAX_GRAD_NORM"); env && *env) {
      o.max_grad_norm = parse_finite_float(env, "RWKV_MAX_GRAD_NORM");
      sources["max_grad_norm"] = "env";
    }
  }
  fields(o, [&](const std::string &key, const auto &value, const char *) {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(value))
        throw std::invalid_argument("nonfinite value for " + flag(key));
    } else if constexpr (std::is_same_v<T, std::string>) {
      if (value.find_first_of("\n\r\0", 0, 3) != std::string::npos)
        throw std::invalid_argument("invalid control character in " + flag(key));
    }
  });
  o.lr_a_mult_set = sources["lr_a_mult"] != "default";
  o.adam_eps_set = sources["adam_eps"] != "default";
  if (!o.lr_a_mult_set)
    sources["lr_a_mult"] = "derived";
  if (!o.adam_eps_set)
    sources["adam_eps"] = "derived";
  o.alpha_set = sources["alpha"] != "default";
  if (!o.alpha_set)
    sources["alpha"] = "derived";
  if (o.micro_bsz > o.batch_size)
    sources["micro_bsz"] = "derived";
  validate_tune_options(o, argv[0]);
#ifdef RWKV_NCCL_DP
  check_dp(o);
#endif
  resolve_paths(o, sources, file);
  check_adapter(o);
  o.config_only = check || print->count();
  if (print->count())
    print_effective(o, sources);
  return o;
}
} // namespace rwkv_tune
