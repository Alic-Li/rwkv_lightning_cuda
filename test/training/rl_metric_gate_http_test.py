#!/usr/bin/env python3
"""RL coverage and zero-advantage accumulation regression (stdlib only).
Requires a tiny model/vocabulary, e.g. from rwkv_actor_decode_test.
The DP case uses one real NCCL rank on GPU 0; it is not a multi-GPU test.
"""
import argparse
import copy
import math
from pathlib import Path
import uuid

from online_rl_http_test import server


def near(a, b, label):
    assert math.isfinite(a) and math.isclose(a, b, rel_tol=2e-5, abs_tol=2e-6), (label, a, b)


def sample(api, version):
    # A long shared prefix also exercises the prefix-tree path.
    ids = [98, 99, 100] * 11 + [98, 99, 100, 101, 102, 103, 104, 105]
    lp = api.call("/v1/logprobs", dict(policy_version=version, sequences=[ids], temperature=.6))["logprobs"][0]
    return dict(tokens=ids, loss_mask=[0] * 33 + [1] * 8,
                advantages=[0.] * 33 + [1.] + [0.] * 7,
                behavior_logprobs=[None] + lp)


def request(api, rows, dp=False, **kw):
    health = api.call("/health")
    body = dict(policy_version=health["policy_version"], learning_rate=.001,
                max_grad_norm=0., temperature=.6, samples=rows, enforce_rl_metrics=True)
    if dp:
        body["global_trained_tokens"] = sum(sum(s["loss_mask"][1:]) for s in rows)
    return {**body, **kw}


def coverage(args, mode, suffix="", micro=1, tree=False):
    local = copy.copy(args)
    local.binary_suffix = suffix
    local.micro_bsz = micro
    label = f"{mode}-{suffix or 'http'}-micro{micro}-tree{int(tree)}"
    results = []
    for gate in (False, True):
        with server(local, mode, label + f"-gate{int(gate)}") as api:
            health = api.call("/health")
            assert not health["gradient_accumulation"], health
            v = health["policy_version"]
            row = sample(api, v)
            rows = [row, copy.deepcopy(row)] if tree or micro > 1 else [row]
            if gate:
                # The selected count must not hide missing active metadata.
                missing = copy.deepcopy(rows)
                missing[0]["behavior_logprobs"][33] = None
                api.call("/v1/train", request(api, missing), status=409)
                # Zero positions must not dilute the clipping denominator.
                clipped = copy.deepcopy(rows)
                for s in clipped:
                    s["behavior_logprobs"][33] -= math.log(2.)
                api.call("/v1/train", request(api, clipped, ppo_clip_low=.2, ppo_clip_high=.2), status=409)
                zero = copy.deepcopy(rows)
                for s in zero:
                    s["advantages"] = 0.
                    s.pop("behavior_logprobs")
                # KL is still required on ALL selected positions, even at A=0.
                api.call("/v1/train", request(api, zero, kl_beta=.03), status=409)
                noop = api.call("/v1/train", request(api, zero))
                assert not noop["updated"] and noop["step"] == 0
                assert noop["expected_is_tokens"] == noop["is_tokens"] == 0
                assert noop["expected_kl_tokens"] == noop["kl_tokens"] == 0
            result = api.call("/v1/train", request(api, rows, enforce_rl_metrics=gate, prefix_tree=tree))
            assert result["updated"] and result["step"] == 1
            if gate:
                assert result["trained_tokens"] == 8 * len(rows)
                assert result["expected_is_tokens"] == result["is_tokens"] == len(rows)
                assert result["expected_kl_tokens"] == result["kl_tokens"] == 0
                if tree:
                    assert result["prefix_saved_tokens"] > 0
            results.append(result)
    for key in ("loss", "grad_norm"):
        near(results[0][key], results[1][key], "gate preserves " + key)
    # Independent normalization reference: selecting only the active token
    # must multiply both loss and gradient norm by eight.
    with server(local, mode, label + "-single-target") as api:
        row = sample(api, api.call("/health")["policy_version"])
        row["loss_mask"] = [0] * 33 + [1] + [0] * 7
        rows = [row, copy.deepcopy(row)] if tree or micro > 1 else [row]
        reference = api.call("/v1/train", request(api, rows, prefix_tree=tree))
        for key in ("loss", "grad_norm"):
            near(reference[key], 8 * results[1][key], "normalization " + key)
    # KL-only positions retain reference coverage while IS coverage is zero.
    with server(local, mode, label + "-kl-only") as api:
        row = sample(api, api.call("/health")["policy_version"])
        row["advantages"] = 0.
        row["ref_logprobs"] = [None if x is None else x + .1 for x in row.pop("behavior_logprobs")]
        missing = copy.deepcopy(row)
        missing["ref_logprobs"][34] = None
        api.call("/v1/train", request(api, [missing], kl_beta=.03), status=409)
        result = api.call("/v1/train", request(api, [row], kl_beta=.03))
        assert result["updated"] and result["step"] == 1
        assert result["expected_is_tokens"] == result["is_tokens"] == 0
        assert result["expected_kl_tokens"] == result["kl_tokens"] == 8
    print(label + ": mixed/zero/KL coverage, missing metadata, clipping and normalization passed", flush=True)


def accumulation(args, pattern, abandon=False):
    local = copy.copy(args)
    local.binary_suffix = "_dp"
    local.extra_args = [*args.extra_args, "--devices", "0"]
    label = "dp-" + "".join(map(str, pattern)) + ("-restart" if abandon else "")
    results = []
    for split in (False, True):
        with server(local, "nora", label + f"-split{int(split)}") as api:
            health = api.call("/health")
            assert health["gradient_accumulation"], health
            row = sample(api, health["policy_version"])
            rows = []
            for active in pattern:
                s = copy.deepcopy(row)
                if not active:
                    s["advantages"] = 0.
                    s.pop("behavior_logprobs")
                rows.append(s)
            common = dict(global_trained_tokens=8 * len(rows), expected_step=0, policy_step=0)
            if split:
                if abandon:
                    abandoned = request(api, [row], dp=True, **common,
                                        accumulation=dict(id=uuid.uuid4().hex, index=0, count=len(rows)))
                    assert not api.call("/v1/train", abandoned)["updated"]
                update_id = uuid.uuid4().hex
                for i, s in enumerate(rows):
                    result = api.call("/v1/train", request(api, [s], dp=True, **common,
                                      accumulation=dict(id=update_id, index=i, count=len(rows))))
                    if i < len(rows) - 1:
                        assert not result["updated"] and result["step"] == 0
                        assert result["accumulated_tokens"] == 8 * (i + 1)
            else:
                result = api.call("/v1/train", request(api, rows, dp=True, **common))
            assert result["updated"] == bool(sum(pattern))
            assert result["step"] == int(bool(sum(pattern)))
            assert result["trained_tokens"] == 8 * len(rows)
            assert result["expected_is_tokens"] == result["is_tokens"] == sum(pattern)
            results.append(result)
    for key in ("loss", "grad_norm"):
        near(results[0][key], results[1][key], "split " + key)
    print(label + ": split/unsplit losses, gradients and update counts match", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "model", "vocab", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--skip-dp", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.chunk = 8
    args.cache_capacity = "vram:0G,ram:0G"
    args.extra_args = ["--role", "learner", "--rank", "16"]
    for mode in ("nora", "miss", "state"):
        coverage(args, mode)
    coverage(args, "nora", micro=2)
    coverage(args, "nora", tree=True)
    if not args.skip_dp:
        coverage(args, "nora", suffix="_dp")
        for pattern in ([1, 0], [0, 1], [1, 0, 1], [0, 0]):
            accumulation(args, pattern)
        accumulation(args, [0, 1], abandon=True)
        # Advantage Equilibrium works on single-part DP (via FP64 sum_doubles)
        # and cleanly rejects multi-part accumulation with HTTP 400.
        local_dp = copy.copy(args)
        local_dp.binary_suffix = "_dp"
        local_dp.extra_args = [*args.extra_args, "--devices", "0"]
        with server(local_dp, "nora", "dp-adv-eq") as api:
            health = api.call("/health")
            assert health["advantage_equilibrium"]["supported"] is True, health
            v = health["policy_version"]
            pos_row = sample(api, v)
            neg_row = copy.deepcopy(pos_row)
            neg_row["advantages"] = [0.] * 33 + [-1.] * 8
            # Multi-part accumulation with active advantage_equilibrium must fail with 400.
            api.call("/v1/train", request(
                api, [pos_row], dp=True,
                expected_step=0, policy_step=0,
                global_trained_tokens=16,
                accumulation=dict(id=uuid.uuid4().hex, index=0, count=2),
                advantage_equilibrium=dict(length_norm="seq", max_neg_pos_ratio=1.35),
            ), status=400)
            # Single-part DP with active advantage_equilibrium succeeds cleanly.
            res = api.call("/v1/train", request(
                api, [pos_row, neg_row], dp=True,
                expected_step=0, policy_step=0,
                advantage_equilibrium=dict(length_norm="seq", max_neg_pos_ratio=1.35, neg_damp_floor=0.35),
            ))
            assert res["updated"] is True and res["step"] == 1, res
            assert res["advantage_equilibrium"]["enabled"] is True, res["advantage_equilibrium"]
            assert res["advantage_equilibrium"]["eff_neg_pos_ratio"] <= 1.35 + 1e-4, res["advantage_equilibrium"]
        print("dp-adv-eq: DP single-part Advantage Equilibrium and multi-part guard passed", flush=True)


if __name__ == "__main__":
    main()
