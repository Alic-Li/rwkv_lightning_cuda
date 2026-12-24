#!/usr/bin/env python3
"""Acceptance for split NoRA actors on either CUDA or HIP, including weight sync.
Uses the existing HTTP fixture and terminates only processes it creates.
"""
import argparse
import concurrent.futures
import copy
import math
from pathlib import Path
import struct

from online_rl_http_test import server


def check(args, suffix):
    learner_args = copy.copy(args)
    learner_args.binary_suffix = suffix
    learner_args.extra_args = ["--role", "learner", "--rank", "16"]
    learner_args.cache_capacity = "vram:0G,ram:0G"
    actor_args = copy.copy(args)
    actor_args.binary_suffix = suffix
    actor_args.extra_args = ["--role", "actor", "--rank", "16", "--max-batch", "3",
                             "--cache-aligned-prefixes", "--decode-model", str(args.decode_model)]
    actor_args.cache_capacity = "vram:4M,ram:0G"
    label = "posix" if suffix else "drogon"
    with server(learner_args, "nora", label + "-learner") as learner:
        with server(actor_args, "nora", label + "-actor") as actor:
            assert not actor.call("/health")["decode_ready"]
            blob = args.work / (label + "-weights.bin")
            version = None
            for step in range(2):
                export = learner.call("/v1/weights/export", {"shm_path": str(blob)})
                previous = version
                version = export["policy_version"]
                sync = actor.call("/v1/weights/sync", {"shm_path": str(blob)})
                health = actor.call("/health")
                assert health["decode_ready"] and health["backbone_loads"] == 2
                assert sync["policy_version"] == health["policy_version"] == version
                prompt = [98, 99, 100] * 7
                request = dict(prompts=[prompt], policy_version=version, continuous=True,
                               max_tokens=8, temperature=.6, seed=1234, stop=[])
                cold = actor.call("/v1/completions", {**request, "use_cache": False})
                warm = actor.call("/v1/completions", request)
                hit = actor.call("/v1/completions", request)
                for result in [cold, warm, hit]:
                    assert result["continuous"] and result["policy_version"] == version
                    row = result["completions"][0]
                    assert len(row["tokens"]) == len(row["logprobs"]) == 8
                    assert all(math.isfinite(x) and x <= 0 for x in row["logprobs"])
                    assert row["tokens"] == cold["completions"][0]["tokens"]
                    assert row["logprobs"] == cold["completions"][0]["logprobs"]
                assert hit["cached_prompt_tokens"] > 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    futures = [pool.submit(actor.call, "/v1/completions",
                                           {**request, "seed": i, "max_tokens": 8 + i * 3})
                               for i in range(6)]
                    replies = [f.result() for f in futures]
                assert any(r["peak_width"] > 1 for r in replies)
                assert any(r["refilled"] for r in replies)
                if previous:
                    actor.call("/v1/completions", {**request, "policy_version": previous}, status=409)
                if step == 0:
                    raw = bytearray(blob.read_bytes())
                    # Legacy RWKVRLW1 header must be rejected fail-fast.
                    legacy_blob = args.work / (label + "-weights-v1.bin")
                    legacy_raw = bytearray(raw)
                    struct.pack_into("<Q", legacy_raw, 0, 0x52574B56524C5731)
                    legacy_blob.write_bytes(legacy_raw)
                    actor.call("/v1/weights/sync", {"shm_path": str(legacy_blob)}, status=400)
                    # Corrupt one adapter element to overflow FP16 during prepare_adapter.
                    _, _, _, init_elems, adap_elems, _ = struct.unpack_from("<6Q", raw, 0)
                    assert adap_elems > 0
                    adap_off = struct.calcsize("<6Q64s") + init_elems * 4
                    overflow_bf16 = struct.unpack("<I", struct.pack("<f", 100000.0))[0] >> 16
                    struct.pack_into("<H", raw, adap_off, overflow_bf16)
                    bad_blob = args.work / (label + "-weights-bad.bin")
                    bad_blob.write_bytes(raw)
                    actor.call("/v1/weights/sync", {"shm_path": str(bad_blob)}, status=500)
                    recovered_health = actor.call("/health")
                    assert recovered_health["decode_ready"], recovered_health
                    assert recovered_health["weights_consistent"], recovered_health
                    assert recovered_health["policy_version"] == version, recovered_health
                    after_fail = actor.call("/v1/completions", {**request, "use_cache": False})
                    assert after_fail["completions"][0]["tokens"] == cold["completions"][0]["tokens"]
                    assert after_fail["completions"][0]["logprobs"] == cold["completions"][0]["logprobs"]
                    row = cold["completions"][0]
                    sample = dict(tokens=prompt + row["tokens"],
                                  loss_mask=[0] * len(prompt) + [1] * len(row["tokens"]),
                                  advantages=1.)
                    update = learner.call("/v1/train", dict(policy_version=version,
                                          learning_rate=.001, temperature=.6, samples=[sample]))
                    assert update["updated"] and update["step"] == 1
                    learner.call("/v1/publish", {"expected_step": 1})
    print(label + ": sync, cold/warm cache, concurrent refill and publication passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "model", "decode-model", "vocab", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=8)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "_dp"):
        check(args, suffix)


if __name__ == "__main__":
    main()
