"""Exercise MTP startup and active batch limits on a real model and GPU."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request


def exercise(args, root, name, limit, sizes):
    dynamic = name == "custom"
    model = args.model
    strict = name in ("default", "custom")
    extra = ["--strict-batch-parity"] if strict else ["--cmix-sparse", "off"]
    if dynamic:
        model = root / "models"
        model.mkdir()
        (model / "base.pth").symlink_to(args.model)
        extra += ["--enable-dynamic-loading", "--initial-model", "base",
                  "--mtp-max-batch-size", str(limit), "--mtp-k", "3"]
    if limit:
        extra += ["--mtp-path", args.mtp_path, "--mtp-stats"]
    cmd = [args.server, "--host", "127.0.0.1", "--port", str(args.port),
           "--model-path", model, "--vocab-path", args.vocab,
           "--decode-batch-size", "40", "--chunk-size", "2048",
           "--prefix-cache-capacity", "vram:0G,ram:0G",
           "--state-db-path", root / (name + ".db"), *extra]
    env = dict(os.environ, RWKV_MTP_PATH="/nonexistent", RWKV_MTP_K="invalid",
               RWKV_MTP_STATS="1")
    url = f"http://127.0.0.1:{args.port}/v1/"
    log = root / (name + ".log")
    with log.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=out, stderr=out)
        try:
            deadline = time.monotonic() + 240
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "models", timeout=2) as res:
                        json.load(res)
                    break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError("server failed to start")
            startup = log.read_text(errors="replace")
            status = "enabled" if limit else "off"
            stats = "on" if limit else "off"
            assert f"mtp={status} mtp_max_batch_size={limit or 32} mtp_k=3 mtp_stats={stats}" in startup
            assert "cmix_sparse=off" in startup
            assert "strict_batch_parity=" + ("on" if strict else "off") in startup
            for b in sizes:
                pos = log.stat().st_size
                body = dict(contents=["User: Write a story about Mars.\n\nAssistant:"] * b,
                            max_tokens=24, top_k=1, stream=False, stop_tokens=[],
                            alpha_presence=0, alpha_frequency=0)
                if dynamic:
                    body["model"] = "base"
                req = urllib.request.Request(url + "batch/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as res:
                    choices = json.load(res)["choices"]
                assert len(choices) == b and all(c["finish_reason"] == "length" for c in choices)
                segment = log.read_bytes()[pos:].decode(errors="replace")
                batches = re.findall(r"\[mtp\] sweeps=[1-9]\d* .*? batch=(\d+)", segment)
                assert (str(b) in batches if b <= limit else not batches), (b, batches)
                print(name, "BS", b, "MTP batches", batches, flush=True)
        except Exception:
            print(log.read_text(errors="replace")[-1800:])
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("server", "model", "mtp-path"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--port", type=int, default=19768)
    args = parser.parse_args()
    args.server = args.server.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    args.mtp_path = args.mtp_path.resolve(strict=True)
    args.vocab = Path(__file__).resolve().parents[2] / "assets/rwkv_vocab_v20230424.txt"
    for flags in (["--mtp-max-batch-size", "0"], ["--mtp-max-batch-size", "129"],
                  ["--mtp-k", "9"], ["--mtp-path", ""], ["--mtp-path", "/nonexistent"],
                  ["--strict-batch-parity", "--cmix-sparse", "on"],
                  ["--mtp-path", args.mtp_path, "--wkv32"]):
        result = subprocess.run([args.server, "--model-path", args.model, "--vocab-path",
                                 args.vocab, *flags], capture_output=True, text=True, timeout=10)
        assert result.returncode and flags[0] in result.stderr, result.stderr
    with tempfile.TemporaryDirectory() as tmp:
        exercise(args, Path(tmp), "off", 0, [1])
        exercise(args, Path(tmp), "default", 32, [32, 33])
        exercise(args, Path(tmp), "custom", 2, [2, 3])


if __name__ == "__main__":
    main()
