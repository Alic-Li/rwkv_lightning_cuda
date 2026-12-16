#!/usr/bin/env python3
"""Compare the CUDA MTP trainer and NCCL trainer using a small masked dataset."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def sample(length):
    # Segments tokenize independently. Each supervised segment is one token.
    prompt = [{"text": "A masked prompt. " * length, "train": False}]
    answer = [{"text": str(i % 10), "train": True} for i in range(length)]
    return {"segments": prompt + answer}


def records(path):
    return [dict(field.split("=", 1) for field in line.split())
            for line in (path / "train.log").read_text().splitlines()]


def check(args, work):
    devices = args.devices.split(",")
    batch = 2 * len(devices)
    lengths = list(range(3, batch + 3))
    # First batch has no MTP targets. The final row only trains depth 1.
    data = work / "sample.jsonl"
    data.write_text("".join(json.dumps(sample(n)) + "\n"
                            for n in [2] * batch + lengths + [3]))
    common = ["--model", args.model, "--mtp-init", args.mtp, "--data", data,
              "--batch-size", str(batch), "--micro-bsz", "1", "--chunk", "64",
              "--lr", "1e-5", "--lr-final", "1e-6", "--save-every", "1"]
    single, dp = work / "single", work / "dp"
    env = dict(os.environ, RWKV_DP_BF16_ALLREDUCE="0")
    env.pop("RWKV_RANK_METRICS_DIR", None)
    visible = env.get("CUDA_VISIBLE_DEVICES")
    first = visible.split(",")[int(devices[0])] if visible else devices[0]
    subprocess.run([args.build / "rwkv_mtp_train", *common, "--output", single],
                   env=dict(env, CUDA_VISIBLE_DEVICES=first), check=True, timeout=600)
    subprocess.run([args.build / "rwkv_mtp_train_dp", *common, "--output", dp,
                    "--devices", args.devices, "--dp-profile"],
                   env=env, check=True, timeout=600)

    reference, actual = records(single), records(dp)
    assert len(reference) == len(actual) == 2, (reference, actual)
    targets = ",".join(str(sum(max(0, n - d - 2) for n in lengths)) for d in range(3))
    for step, (a, b) in enumerate(zip(reference, actual), 1):
        assert b["step"] == str(step) and b["row"] == str(2 * batch + step - 1)
        assert b["targets"] == (targets if step == 1 else "1,0,0")
        for key in ("step", "epoch", "row", "targets", "lr"):
            assert a[key] == b[key], (key, a, b)
        for key in ("loss", "kl", "grad_norm"):
            x, y = a[key].split(","), b[key].split(",")
            assert len(x) == len(y)
            # FP32 summation order changes. After AdamW the rounded BF16
            # parameters can also differ by one representable value.
            for left, right in zip(x, y):
                assert math.isclose(float(left), float(right), abs_tol=2e-5,
                                    rel_tol=1e-4 if step == 1 else 1e-2), (key, a, b)
        for name in ("mtp.json", "mtp.safetensors"):
            assert (dp / f"step-{step}" / name).stat().st_size > 0
    assert (single / "mtp.json").read_bytes() == (dp / "mtp.json").read_bytes()
    assert (dp / "mtp.safetensors").stat().st_size == (single / "mtp.safetensors").stat().st_size
    samples = [0, 0]
    for rank in range(len(devices)):
        path = dp / "rank_metrics" / f"rank_{rank}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert len(rows) == 2
        for i, row in enumerate(rows):
            assert row["rank"] == rank and row["step"] == i + 1
            samples[i] += row["samples"]
    assert samples == [batch, 1], samples
    print(f"MTP DP parity passed on {len(devices)} GPU(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--mtp", required=True)
    parser.add_argument("--devices", default="0,1,2,3")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rwkv-mtp-dp-") as tmp:
        check(options, Path(tmp))
