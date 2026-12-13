"""Run numerical checks across process boundaries with an isolated HIP tune cache."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def run(command, cache):
    env = dict(os.environ, RWKV_HIP_GEMM_CACHE=str(cache), RWKV_PROFILE_SUMMARY="1")
    proc = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    if proc.returncode == 77:
        raise SystemExit(77)
    if proc.returncode:
        raise RuntimeError(proc.stdout)
    match = re.search(r"hits=(\d+) misses=(\d+) invalidated=(\d+) saved=(\d+) total_entries=(\d+)",
                      proc.stdout)
    if not match:
        raise RuntimeError(f"No HIP tuning statistics for {command}\n{proc.stdout}")
    print(Path(command[0]).name, match.group())
    return tuple(map(int, match.groups()))


def check(build, cache):
    commands = [[build / "test/rwkv_bf16_training_test"],
                [build / "test/rwkv_nora_training_gemm_test", "--quick"]]
    total = 0
    counts = []
    for command in commands:
        hits, misses, invalid, saved, entries = run(command, cache)
        if hits or invalid or not saved or misses != saved or entries != total + saved:
            raise RuntimeError("Cold run did not persist every new plan")
        total = entries
        counts.append(saved)
    snapshot = cache.read_bytes()
    for command, count in zip(commands, counts):
        if run(command, cache) != (count, 0, 0, 0, total):
            raise RuntimeError("Warm run did not reuse all plans")
    if cache.read_bytes() != snapshot:
        raise RuntimeError("Warm run changed cache contents")

    # A truncated header must cause a fresh tune, followed by a usable cache.
    cache.write_bytes(snapshot[:4])
    count = counts[0]
    if run(commands[0], cache) != (0, count, 0, count, count):
        raise RuntimeError("Failed to rebuild a truncated cache")
    if run(commands[0], cache) != (count, 0, 0, 0, count):
        raise RuntimeError("Rebuilt plans could not be restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        check(args.build.resolve(), Path(work) / "plans.bin")
