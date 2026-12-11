#!/usr/bin/env python3
"""Real-weight CUDA training, text continuation and continuous-batch acceptance."""
import argparse
import array
import concurrent.futures
import contextlib
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "e2e"))
from http_e2e_test import Suite
from string_stop_http_test import StringStopSuite

DATA = HERE / "train_segments.jsonl"
GOLDEN = HERE / "continuations.json"
STATUS = "/v1/server/status"
BATCH = "/v1/batch/completions"
OPTIONS = dict(max_tokens=24, temperature=1, top_k=1, top_p=0,
               alpha_presence=0, alpha_frequency=0, alpha_decay=1, stop=[])
SERVER_OPTIONS = ["--decode-batch-size", "16", "--chunk-size", "128",
                  "--prefix-cache-capacity", "vram:0G,ram:0G",
                  "--wkv32", "--chunk-load", "--cmix-sparse", "off"]
LAYERS, HEADS, HEAD_SIZE = 32, 64, 64


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs():
    manifest = read_json(HERE / "training_fixture.json")
    assert sha256(DATA) == manifest["fixture_sha256"], "training fixture checksum"
    rows = [json.loads(line)["segments"] for line in DATA.read_bytes().splitlines()]
    objectives = []
    for row in rows:
        assert row and not row[0]["train"] and any(s["train"] for s in row)
        teacher = [s for s in row if "teacher_logp" in s]
        assert all(s["train"] and math.isfinite(s["teacher_logp"]) and
                   s["teacher_logp"] <= 0 for s in teacher)
        objectives.append("reverse_kl" if teacher else "sft")
    assert len(rows) == len(set(manifest["source_lines"])) == 128
    assert {kind: objectives.count(kind) for kind in set(objectives)} == manifest["counts"]
    assert objectives[:2] == ["sft", "reverse_kl"]

    cases = read_json(HERE / "continuation_cases.json")
    prompts = {}
    for case in cases:
        if "fixture_row" in case:
            segment = rows[case["fixture_row"] - 1][0]
            assert not segment["train"]
            prompt = segment["text"]
        else:
            prompt = case["prompt"]
        assert prompt and case["id"] not in prompts
        prompts[case["id"]] = prompt
    return cases, prompts


def check_state(final, checkpoint):
    with zipfile.ZipFile(final) as state, zipfile.ZipFile(checkpoint) as saved:
        tensors = [name for name in state.namelist() if re.search(r"/data/\d+$", name)]
        assert len(tensors) == LAYERS, tensors
        nonzero = False
        for name in tensors:
            raw = state.read(name)
            assert len(raw) == HEADS * HEAD_SIZE * HEAD_SIZE * 2, (name, len(raw))
            assert raw == saved.read(name), name
            bits = array.array("H", raw)
            if sys.byteorder != "little":
                bits.byteswap()
            assert all((word & 0x7f80) != 0x7f80 for word in bits), name
            nonzero |= any(word & 0x7fff for word in bits)
        assert nonzero, "all exported state tensors are zero"


def train(args):
    steps, batch_size = (16, 8) if args.full_training else (1, 2)
    output = args.output / "training"
    log = args.output / "training.log"
    command = [str(args.build / "rwkv_state_tune"), "--model", str(args.model),
               "--vocab", str(args.vocab), "--data", str(DATA), "--output", str(output),
               "--ctx", "65536", "--chunk", "512", "--epochs", "1",
               "--batch-size", str(batch_size), "--micro-bsz", "2",
               "--seed", "20261211", "--lr", "0.01", "--lr-final", "0.01",
               "--warmup-steps", "0", "--save-every", str(steps)]
    if not args.full_training:
        command += ["--max-steps", "1"]
    print(f"Training {steps * batch_size} real rows ({steps} optimizer steps)", flush=True)
    started = time.monotonic()
    with log.open("w") as stream:
        subprocess.run(command, cwd=args.output, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=args.train_timeout, check=True)
    elapsed = time.monotonic() - started
    content = log.read_text(encoding="utf-8")
    assert f"complete: steps={steps} skipped_short_samples=0" in content, log
    assert "Micro-bsz: 2 packed lanes" in content and "GEMM mode: bf16" in content, log
    updates = [dict(step=int(step), loss=float(loss), rows=int(batch),
                    positions=int(positions), trained_tokens=int(trained))
               for step, loss, batch, positions, trained in re.findall(
                   r"(\d+)/\d+ epoch=\d+/\d+ loss=(\S+) batch=(\d+) tokens=(\d+) trained=(\d+)",
                   content)]
    assert [u["step"] for u in updates] == list(range(1, steps + 1)), updates
    assert all(math.isfinite(u["loss"]) and u["rows"] == batch_size and
               0 < u["trained_tokens"] < u["positions"] for u in updates), updates
    final = output / "state-final.pth"
    check_state(final, output / f"state-step-{steps:08d}.pth")
    return final, dict(seconds=elapsed, rows=steps * batch_size, updates=updates,
                       exported_state_sha256=sha256(final))


@contextlib.contextmanager
def serve(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.build / "rwkv_lighting_cuda"), "--model-path", str(args.model),
               "--vocab-path", str(args.vocab), "--port", str(port),
               "--state-db-path", str(args.output / "rwkv_sessions.db"), *SERVER_OPTIONS]
    log = args.output / "server.log"
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=args.output, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + args.timeout
            while True:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"inference server failed to start, see {log}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        break
                except OSError:
                    time.sleep(0.25)
            args.url = f"http://127.0.0.1:{port}"
            args.password = None
            yield Suite(args)
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def complete(api, prompts, stream=False, on_event=None, **options):
    body = OPTIONS | dict(contents=prompts, stream=stream, chunk_size=1) | options
    result = api.call(BATCH, body, on_event=on_event)
    texts, finishes = StringStopSuite.unpack(result, stream)
    assert [choice["index"] for choice in finishes] == list(range(len(prompts))), finishes
    outputs = []
    for text, choice in zip(texts, finishes):
        output = dict(text=text, finish_reason=choice["finish_reason"])
        if "matched_stop" in choice:
            output["matched_stop"] = choice["matched_stop"]
        outputs.append(output)
    return outputs


def alignment(api, cases, prompts, expected):
    measured = []
    for case in cases:
        name = case["id"]
        prompt = prompts[name]
        count = api.call("/v1/tokens/count", {"text": prompt})["tokens"]
        assert count >= case.get("min_prompt_tokens", 1), (name, count)
        output, = complete(api, [prompt])
        assert output["text"] and output["finish_reason"] == "length", (name, output)
        item = dict(id=name, prompt_tokens=count, **output)
        if expected is not None:
            assert item == expected[len(measured)], (name, item, expected[len(measured)])
        measured.append(item)

    baseline = {item["id"]: dict(text=item["text"], finish_reason=item["finish_reason"])
                for item in measured}
    for stream in (False, True):
        got = complete(api, list(prompts.values()), stream=stream)
        for name, actual in zip(prompts, got):
            assert actual == baseline[name], (stream, name, actual, baseline[name])
        # One row stops on a literal produced by the model while another keeps decoding.
        got = complete(api, [prompts["tool-call"], prompts["python-fibonacci"]],
                       stream=stream, chunk_size=8, stop=["</tool_call>"])
        assert got == [dict(text="</tool_call>", finish_reason="stop",
                            matched_stop="</tool_call>"), baseline["python-fibonacci"]], got
    return measured


def train_to_serve(api, final, prompt, base_text):
    data, headers = api.multipart({}, [("file", final.name, final.read_bytes())])
    uploaded = api.call("/v1/state/upload", raw=data, headers=headers)
    assert (uploaded["layers"], uploaded["heads"], uploaded["head_size"], uploaded["tensor_count"]) == (
        LAYERS, HEADS, HEAD_SIZE, LAYERS), uploaded
    state_id = uploaded["state_id"]
    result, = complete(api, [prompt], state_id=state_id)
    assert result["text"] and result["finish_reason"] == "length", result
    assert result["text"] != base_text, "trained state did not change the fixture continuation"
    assert complete(api, [prompt], state_id=state_id, stream=True) == [result], result
    return result


def idle_status(api):
    deadline = time.monotonic() + 10
    while True:
        status = api.call(STATUS)
        queue = status["prefill_queue"]
        if not (status["active_requests"] or queue["reserved_bsz"] or
                queue["reserved_vram_bytes"] or queue["queued_requests"]):
            return status
        assert time.monotonic() < deadline, status
        time.sleep(0.1)


def benchmark(api, prompts, baseline, repeats):
    capacity = idle_status(api)["prefill_queue"]
    # The reported hard_max_bsz sizes the default prefill chunk. Use a batch
    # whose FP32 recurrent state alone exceeds the entire GPU for rejection.
    state_bytes_per_row = LAYERS * HEADS * HEAD_SIZE**2 * 4
    oversized = capacity["total_vram_bytes"] // state_bytes_per_row + 1
    error = api.call(BATCH, OPTIONS | dict(contents=["Hi"] * oversized, max_tokens=1),
                     expected=400)
    assert 0 < error["max_bsz"] < error["request_bsz"] == oversized, error
    idle_status(api)
    profile_results = []
    report = dict(oversized_batch=error, startup_reference_bsz=capacity["hard_max_bsz"],
                  profiles=profile_results)
    prefixes = {item["id"]: item["text"] for item in baseline}
    short_ids = ["python-fibonacci", "en-to-zh", "zh-continuous-batching", "tool-call"]
    for name, clients, width, tokens in (("single", 1, 1, 64), ("wide", 1, 24, 64),
                                          ("concurrent", 4, 8, 64), ("mixed_prefill", 4, 4, 64)):
        inputs = [[short_ids[(i + j) % len(short_ids)] for j in range(width)]
                  for i in range(clients)]
        if name == "mixed_prefill":
            for request in inputs:
                request[-1] = "training-prompt"
        request_prompts = [[prompts[key] for key in request] for request in inputs]
        # Serial warmup gives each row a known output in the same request shape.
        expected = [complete(api, rows, stream=True, max_tokens=tokens) for rows in request_prompts]
        for ids, outputs in zip(inputs, expected):
            for key, output in zip(ids, outputs):
                assert output["finish_reason"] == "length" and output["text"].startswith(prefixes[key]), (
                    name, key, output)
        runs = []
        for _ in range(repeats):
            before = idle_status(api)
            barrier = threading.Barrier(clients + 1)

            def request(i):
                first = None

                def observe(event):
                    nonlocal first
                    if (first is None and isinstance(event, dict) and
                            any(choice["delta"].get("content") for choice in event.get("choices", []))):
                        first = time.monotonic()

                barrier.wait(timeout=15)
                start = time.monotonic()
                got = complete(api, request_prompts[i], stream=True, max_tokens=tokens, on_event=observe)
                end = time.monotonic()
                assert first is not None, (name, i)
                differences = []
                for j, (actual, reference) in enumerate(zip(got, expected[i])):
                    key = inputs[i][j]
                    text, prior = actual["text"], reference["text"]
                    assert actual["finish_reason"] == "length" and text.startswith(prefixes[key]), (
                        name, i, j, key, actual)
                    if text != prior:
                        offset = next((k for k, (a, b) in enumerate(zip(text, prior)) if a != b),
                                      min(len(text), len(prior)))
                        differences.append(dict(request=i, row=j, case=key, first_different_char=offset,
                                                serial_suffix=prior[offset:], actual_suffix=text[offset:]))
                return dict(start=start, first=first, end=end, text_differences=differences)

            with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
                futures = [pool.submit(request, i) for i in range(clients)]
                barrier.wait(timeout=15)
                peak_active, peak_queued, peak_reserved = 0, 0, 0
                while not all(job.done() for job in futures):
                    status = api.call(STATUS)
                    queue = status["prefill_queue"]
                    peak_active = max(peak_active, len(status["active_requests"] or []))
                    peak_queued = max(peak_queued, queue["queued_requests"])
                    peak_reserved = max(peak_reserved, queue["reserved_bsz"])
                    time.sleep(0.15)
                times = [job.result() for job in futures]
            after = idle_status(api)
            interval = max(t["end"] for t in times) - min(t["start"] for t in times)
            throughput = after["throughput"]
            sampled = throughput["generated_tokens"] - before["throughput"]["generated_tokens"]
            assert sampled >= clients * width * tokens, (name, sampled)
            runs.append(dict(wall_s=interval, generated_tokens=sampled, tokens_per_second=sampled / interval,
                             prompt_tokens=throughput["prompt_tokens"] - before["throughput"]["prompt_tokens"],
                             request_latency_s=[t["end"] - t["start"] for t in times],
                             ttft_s=[t["first"] - t["start"] for t in times],
                             overlapping_streams=any(max(a["first"], b["first"]) < min(a["end"], b["end"])
                                                     for i, a in enumerate(times) for b in times[i + 1:]),
                             peak_active_requests=peak_active, peak_queued_requests=peak_queued,
                             peak_reserved_rows=peak_reserved,
                             text_differences=[diff for t in times for diff in t["text_differences"]],
                             idle_before=before["prefill_queue"], idle_after=after["prefill_queue"]))
        if clients > 1:
            assert any(r["overlapping_streams"] for r in runs), (name, runs)
        profile = dict(profile=name, concurrent_requests=clients, rows_per_request=width, max_tokens=tokens,
                       median_tokens_per_second=statistics.median(r["tokens_per_second"] for r in runs), runs=runs)
        profile_results.append(profile)
        write_json(Path(api.args.output) / "batch_benchmark.json", report)
        print(f"{name}: {profile['median_tokens_per_second']:.1f} tok/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=ROOT / "assets/rwkv_vocab_v20230424.txt")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, required=True, help="new directory for logs and reports")
    parser.add_argument("--mode", choices=("all", "train", "inference", "bench", "capture"), default="all")
    parser.add_argument("--full-training", action="store_true", help="train all 128 rows for one epoch")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP and server startup timeout in seconds")
    parser.add_argument("--train-timeout", type=int, default=1800)
    parser.add_argument("--bench-repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.timeout, args.train_timeout, args.bench_repeats) < 1:
        parser.error("timeouts and repeat count must be positive")
    if not __debug__:
        parser.error("run without Python optimization so test assertions are enabled")
    for option in ("model", "vocab", "build", "output"):
        setattr(args, option, getattr(args, option).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    cases, prompts = load_inputs()
    model = dict(filename=args.model.name, bytes=args.model.stat().st_size,
                 sha256=sha256(args.model), vocab_sha256=sha256(args.vocab))
    golden = read_json(GOLDEN) if args.mode != "capture" else None
    if golden is not None:
        assert model == golden["model"], (model, golden["model"])
        assert OPTIONS == golden["generation"] and SERVER_OPTIONS == golden["server_options"]
        assert [c["id"] for c in cases] == [c["id"] for c in golden["cases"]]
        assert sha256(HERE / "continuation_cases.json") == golden["case_definitions_sha256"]
        assert sha256(DATA) == golden["training_fixture_sha256"]
    report = dict(model=model, mode=args.mode)
    final = None
    if args.mode in ("train", "all"):
        final, report["training"] = train(args)
        write_json(args.output / "report.json", report)
    if args.mode != "train":
        with serve(args) as api:
            status = api.call(STATUS)
            assert status["model"]["loaded"] and Path(status["model"]["path"]).resolve() == args.model
            report["server"] = {key: status[key] for key in ("engine_version", "api_version",
                                                            "prefill_chunk_size", "max_decode_batch_size")}
            if args.mode in ("all", "inference", "capture"):
                report["alignment"] = alignment(api, cases, prompts, golden["cases"] if golden else None)
                print(f"Aligned {len(cases)} text continuations", flush=True)
            if final:
                base_text = next(item["text"] for item in report["alignment"]
                                 if item["id"] == "training-prompt")
                report["trained_state_continuation"] = train_to_serve(
                    api, final, prompts["training-prompt"], base_text)
            write_json(args.output / "report.json", report)
            if args.mode == "capture":
                revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
                write_json(args.output / GOLDEN.name, dict(
                    schema_version=1, model=model, source_revision=revision, server=report["server"],
                    server_binary_sha256=sha256(args.build / "rwkv_lighting_cuda"),
                    generation=OPTIONS, server_options=SERVER_OPTIONS,
                    case_definitions_sha256=sha256(HERE / "continuation_cases.json"),
                    training_fixture_sha256=sha256(DATA), cases=report["alignment"]))
            if args.mode in ("all", "bench"):
                benchmark(api, prompts, golden["cases"], args.bench_repeats)
                report["benchmark"] = "batch_benchmark.json"
    write_json(args.output / "report.json", report)
    print(f"PASS: {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
