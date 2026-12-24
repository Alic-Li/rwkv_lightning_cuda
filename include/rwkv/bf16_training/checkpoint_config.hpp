#pragma once
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <json/json.h>

namespace rwkv_bf16_miss {
inline bool checkpoint_config_matches(Json::Value saved,
                                      const Json::Value &expected) {
  // Older online-RL writers inserted these absent CLI-only fields while
  // saving the preceding checkpoint. Accept only that null-key artifact;
  // real seed/schedule values and every other config field must still match.
  if (saved.isObject() && expected["kind"] == "online_rl") {
    for (const char *key : {"seed", "planned_steps"})
      if (!expected.isMember(key) && saved.isMember(key) && saved[key].isNull())
        saved.removeMember(key);
  }
  // Offline adapter checkpoints written before the threshold was recorded
  // are compatible with the CLI default of 1. A custom legacy threshold
  // cannot be recovered from the manifest.
  if (saved.isObject() && !saved.isMember("max_grad_norm") &&
      expected.isObject() && !expected.isMember("kind") &&
      expected.isMember("max_grad_norm"))
    saved["max_grad_norm"] = 1.0;
  // Backward compatibility for legacy NoRA checkpoints saved before Ortho-LoRA fields.
  if (saved.isObject() && expected.isObject() && expected["method"] == "nora") {
    if (!saved.isMember("lora_init") && expected.isMember("lora_init"))
      saved["lora_init"] = "paper";
    if (!saved.isMember("lr_a_mult") && expected.isMember("lr_a_mult"))
      saved["lr_a_mult"] = 1.0f;
    if (!saved.isMember("adam_eps") && expected.isMember("adam_eps"))
      saved["adam_eps"] = 1.0e-8f;
  }
  const char *reshape_env = std::getenv("RWKV_ALLOW_BATCH_RESHAPE");
  const bool allow_batch_reshape =
      reshape_env && std::strcmp(reshape_env, "1") == 0;
  // Allow a NCCL data-parallel run to resume on a different GPU count, micro-batch,
  // or chunk size when global batch_size, data order, and training config match,
  // and allow RWKV_ALLOW_BATCH_RESHAPE=1 to authorize elastic batch/schedule
  // reshaping on both single-GPU and DP runs.
  Json::Value want = expected;
  if (saved.isObject() && want.isObject()) {
    const bool has_dp =
        saved.isMember("dp_world_size") || want.isMember("dp_world_size");
    const bool same_batch = saved.isMember("batch_size") &&
                            want.isMember("batch_size") &&
                            saved["batch_size"] == want["batch_size"];
    if (has_dp && (allow_batch_reshape || same_batch)) {
      for (const char *key : {"dp_world_size", "dp_micro_bsz", "dp_partition",
                              "chunk", "gemm_mode"}) {
        saved.removeMember(key);
        want.removeMember(key);
      }
    }
    if (allow_batch_reshape) {
      for (const char *key :
           {"batch_size", "epochs", "planned_steps", "chunk", "gemm_mode",
            "lr", "lr_final", "warmup_steps", "lr_schedule", "stable_steps",
            "lr_steps", "target_tokens", "weight_decay", "dp_bf16_allreduce"}) {
        saved.removeMember(key);
        want.removeMember(key);
      }
    }
  }
  return Json::writeString(Json::StreamWriterBuilder{}, saved) ==
         Json::writeString(Json::StreamWriterBuilder{}, want);
}
} // namespace rwkv_bf16_miss
