#include "rwkv/bf16_training/checkpoint_config.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

int main() {
  try {
    Json::Value config;
    config["base_fingerprint"] = "test-backbone";
    config["training_dtype"] = "bfloat16";
    config["kind"] = "online_rl";
    config["rank"] = 8;
    config["alpha"] = 8;
    config["targets"] = "all";
    const auto original = config;
    // Reproduce the old writer's ordering, including its second-write failure.
    const auto first = config;
    (void)config["seed"].asUInt64();
    (void)config["planned_steps"];
    require(first.size() == 6 && config.size() == 8,
            "missing-key reads did not reproduce config pollution");
    require(first != config, "polluted config unexpectedly equals clean config");
    using rwkv_bf16_miss::checkpoint_config_matches;
    require(checkpoint_config_matches(first, original), "clean config rejected");
    require(checkpoint_config_matches(config, original), "legacy null keys rejected");
    require(config.size() == 8 && original.size() == 6, "comparison mutated inputs");
    for (const char *key : {"seed", "planned_steps"}) {
      auto saved = original;
      saved[key] = Json::nullValue;
      require(checkpoint_config_matches(saved, original), "single null key rejected");
      saved[key] = 0;
      require(!checkpoint_config_matches(saved, original), "real optional value ignored");
      auto expected = saved;
      require(checkpoint_config_matches(saved, expected), "explicit value rejected");
      saved[key] = Json::nullValue;
      require(!checkpoint_config_matches(saved, expected), "required value ignored");
    }
    for (const char *key : {"base_fingerprint", "training_dtype", "kind", "rank", "alpha", "targets"}) {
      auto saved = config;
      saved[key] = "mismatch";
      require(!checkpoint_config_matches(saved, original), "config mismatch ignored");
    }
    auto extra = config;
    extra["unexpected"] = Json::nullValue;
    require(!checkpoint_config_matches(extra, original), "unrelated null key ignored");
    auto cli = original;
    cli.removeMember("kind");
    extra = cli;
    extra["seed"] = Json::nullValue;
    require(!checkpoint_config_matches(extra, cli), "CLI config validation relaxed");
    // Const reads used by Trainer must leave all five snapshots identical.
    const auto &readonly = original;
    for (int i = 0; i < 5; ++i) {
      auto saved = readonly;
      require(readonly["seed"].asUInt64() == 0, "missing seed default changed");
      require(readonly["planned_steps"].isNull(), "missing scheduler default changed");
      require(saved == readonly && saved.size() == 6, "const read mutated config");
    }
    Json::Value dp4 = original;
    dp4.removeMember("kind");
    dp4["batch_size"] = 64;
    dp4["dp_world_size"] = 4;
    dp4["dp_micro_bsz"] = 16;
    Json::Value dp2 = dp4;
    dp2["dp_world_size"] = 2;
    dp2["dp_micro_bsz"] = 8;
    require(checkpoint_config_matches(dp4, dp2), "DP world/micro reshape rejected");
    Json::Value dp_wrong_batch = dp2;
    dp_wrong_batch["batch_size"] = 32;
    require(!checkpoint_config_matches(dp4, dp_wrong_batch), "DP batch mismatch ignored");
    Json::Value clipped = dp2;
    clipped["max_grad_norm"] = 1.0;
    Json::Value unclipped = clipped;
    unclipped["max_grad_norm"] = 0.0;
    require(checkpoint_config_matches(dp4, clipped), "legacy default clip rejected");
    require(!checkpoint_config_matches(dp4, unclipped), "unknown legacy clip accepted as zero");
    require(!checkpoint_config_matches(clipped, unclipped), "clipping silently disabled");
    require(!checkpoint_config_matches(unclipped, clipped), "clipping silently enabled");
    require(checkpoint_config_matches(unclipped, unclipped), "same disabled clip rejected");
    Json::Value custom = clipped;
    custom["max_grad_norm"] = 0.25;
    require(checkpoint_config_matches(custom, custom), "same custom clip rejected");
    require(!checkpoint_config_matches(custom, clipped), "custom clip silently changed");
    for (const char *key : {"nora_fast_bf16", "dp_bf16_allreduce"}) {
      auto reduced_precision = clipped;
      reduced_precision[key] = true;
      require(checkpoint_config_matches(reduced_precision, reduced_precision),
              "unchanged precision setting rejected");
      require(!checkpoint_config_matches(clipped, reduced_precision),
              "precision setting silently enabled");
      require(!checkpoint_config_matches(reduced_precision, clipped),
              "precision setting silently disabled");
    }
    Json::Value legacy_nora = clipped;
    legacy_nora["method"] = "nora";
    legacy_nora["initialization"] = "nora_init";
    Json::Value paper_nora = legacy_nora;
    paper_nora["lora_init"] = "paper";
    paper_nora["lr_a_mult"] = 1.0f;
    paper_nora["adam_eps"] = 1.0e-8f;
    require(checkpoint_config_matches(legacy_nora, paper_nora),
            "legacy NoRA checkpoint rejected by default paper config");
    Json::Value ortho_nora = legacy_nora;
    ortho_nora["lora_init"] = "ortho";
    ortho_nora["lr_a_mult"] = 2.0f;
    ortho_nora["adam_eps"] = 1.0e-10f;
    require(!checkpoint_config_matches(legacy_nora, ortho_nora),
            "legacy NoRA checkpoint accepted by ortho config");
    require(checkpoint_config_matches(ortho_nora, ortho_nora),
            "matching ortho NoRA config rejected");
    auto ortho_diff_mult = ortho_nora;
    ortho_diff_mult["lr_a_mult"] = 2.5f;
    require(!checkpoint_config_matches(ortho_nora, ortho_diff_mult),
            "lr_a_mult mismatch ignored");
    auto ortho_diff_eps = ortho_nora;
    ortho_diff_eps["adam_eps"] = 1.0e-8f;
    require(!checkpoint_config_matches(ortho_nora, ortho_diff_eps),
            "adam_eps mismatch ignored");
    auto with_wd = ortho_nora;
    with_wd["weight_decay"] = 0.01f;
    require(!checkpoint_config_matches(ortho_nora, with_wd),
            "weight_decay mismatch ignored");
    require(checkpoint_config_matches(with_wd, with_wd),
            "matching weight_decay rejected");
    auto with_shuffle = ortho_nora;
    with_shuffle["shuffle"] = true;
    require(!checkpoint_config_matches(ortho_nora, with_shuffle),
            "shuffle mismatch ignored");
    require(checkpoint_config_matches(with_shuffle, with_shuffle),
            "matching shuffle rejected");
    auto with_lr_steps = ortho_nora;
    with_lr_steps["lr_steps"] = Json::UInt64(500);
    require(!checkpoint_config_matches(ortho_nora, with_lr_steps),
            "lr_steps mismatch ignored");
    require(checkpoint_config_matches(with_lr_steps, with_lr_steps),
            "matching lr_steps rejected");
#ifndef _WIN32
    // Regression: RWKV_ALLOW_BATCH_RESHAPE=1 must work on single-GPU configs
    // (without dp_world_size) as well as DP configs, including epochs/chunk/
    // gemm_mode/dp_bf16_allreduce, while still rejecting rank/base changes.
    {
      Json::Value single_a = original;
      single_a.removeMember("kind");
      single_a["batch_size"] = 8;
      single_a["epochs"] = 1;
      single_a["planned_steps"] = Json::UInt64(100);
      single_a["chunk"] = 64;
      single_a["gemm_mode"] = "bf16";
      single_a["lr"] = 1e-3f;
      single_a["weight_decay"] = 0.01f;
      Json::Value single_b = single_a;
      single_b["batch_size"] = 16;
      single_b["epochs"] = 2;
      single_b["planned_steps"] = Json::UInt64(150);
      single_b["chunk"] = 128;
      single_b["gemm_mode"] = "auto";
      single_b["lr"] = 2e-3f;
      single_b["weight_decay"] = 0.02f;
      unsetenv("RWKV_ALLOW_BATCH_RESHAPE");
      require(!checkpoint_config_matches(single_a, single_b),
              "single-GPU batch reshape accepted without opt-in env");
      setenv("RWKV_ALLOW_BATCH_RESHAPE", "1", 1);
      require(checkpoint_config_matches(single_a, single_b),
              "single-GPU RWKV_ALLOW_BATCH_RESHAPE=1 rejected");
      auto single_bad_rank = single_b;
      single_bad_rank["rank"] = 16;
      require(!checkpoint_config_matches(single_a, single_bad_rank),
              "RWKV_ALLOW_BATCH_RESHAPE=1 allowed rank mismatch");
      Json::Value dp_a = dp4;
      dp_a["dp_bf16_allreduce"] = false;
      Json::Value dp_b = dp2;
      dp_b["batch_size"] = 32;
      dp_b["dp_bf16_allreduce"] = true;
      require(checkpoint_config_matches(dp_a, dp_b),
              "DP RWKV_ALLOW_BATCH_RESHAPE=1 rejected dp_bf16_allreduce/batch change");
      unsetenv("RWKV_ALLOW_BATCH_RESHAPE");
    }
#endif
    std::cout << "Checkpoint config regression passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
