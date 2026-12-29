#!/usr/bin/env python3
"""Measure one local RWKV server via /v1/completions. Print one JSON record per run."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import sys
import threading
import time


def prompt(row, length):
    # 32 tokens plus 16 per additional sentence with rwkv_vocab_v20230424.
    project = chr(65 + row // 26) + "-" + chr(65 + row % 26)
    extra = " Each household needs enough power for heating and cooking during the long cold winter months."
    return (f"User: For project {project}, please explain clearly how a team could build a large "
            "solar power station and store energy for the night."
            + extra * ((length - 32) // 16) + "\n\nAssistant:")


def request(port, body, barrier, streaming, rows, length, tokens, preview=False):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    first = None
    usage = None
    texts = [[] for _ in range(rows)]
    finished = set()
    try:
        barrier.wait(timeout=30)
        start = time.perf_counter()
        connection.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read()[:512]))
        if streaming:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event["choices"]:
                    if choice["text"] and first is None:
                        first = time.perf_counter()
                    texts[choice["index"]].append(choice["text"])
                    if choice.get("finish_reason") == "length":
                        finished.add(choice["index"])
            else:
                raise RuntimeError("Missing SSE terminator")
            if first is None:
                raise RuntimeError("Missing generated text")
        else:
            result = json.load(response)
            usage = result["usage"]
            for choice in result["choices"]:
                texts[choice["index"]].append(choice["text"])
                if choice["finish_reason"] == "length":
                    finished.add(choice["index"])
        end = time.perf_counter()
    finally:
        connection.close()
    if (finished != set(range(rows)) or not usage or usage["prompt_tokens"] != rows * length
            or usage["completion_tokens"] != rows * tokens):
        raise RuntimeError(f"Incomplete response or unexpected token count {finished} {usage}")
    if preview:
        print(f"Warmup output: {''.join(texts[0])[:160]!r}", file=sys.stderr, flush=True)
    hashes = [hashlib.sha256("".join(parts).encode()).hexdigest() for parts in texts]
    return start, end, first, hashes


def measure(args, mode, length, count):
    clients, rows = (count, 1) if mode == "concurrent" else (1, count)
    streaming = mode in ("stream", "concurrent")
    bodies = []
    for i in range(clients):
        payload = dict(prompt=[prompt(i * rows + r, length) for r in range(rows)],
                       max_tokens=args.tokens, top_k=1, temperature=0, top_p=0, stop=[],
                       alpha_presence=0, alpha_frequency=0, stream=streaming)
        if mode == "sample":
            payload.update(top_k=500, temperature=1, top_p=0.5, alpha_presence=1,
                           alpha_frequency=0.1, alpha_decay=0.99)
        if streaming:
            payload.update(chunk_size=1, stream_options={"include_usage": True})
        bodies.append(json.dumps(payload).encode())
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        for run in range(args.repeats + 1):
            barrier = threading.Barrier(clients)
            jobs = [pool.submit(request, args.port, body, barrier, streaming, rows, length, args.tokens,
                                args.preview and run == 0 and i == 0)
                    for i, body in enumerate(bodies)]
            result = [job.result() for job in jobs]
            if not run:  # Warm the exact shape, including the HTTP path.
                continue
            wall = max(r[1] for r in result) - min(r[0] for r in result)
            print(json.dumps(dict(mode=mode, clients=clients, rows=rows, prompt_tokens=length,
                                  output_tokens=args.tokens, run=run, wall_ms=wall * 1000,
                                  tokens_per_s=count * args.tokens / wall,
                                  request_ms=[(e - s) * 1000 for s, e, _, _ in result],
                                  first_text_ms=[(f - s) * 1000 for s, _, f, _ in result if f is not None],
                                  sha256=[h for r in result for h in r[3]])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--preview", action="store_true",
                        help="Show the first warmup text on stderr for each shape to spot broken output.")
    parser.add_argument("--batches-only", type=int, nargs="+", metavar="ROWS",
                        help="Run only greedy single-request batches of the given sizes.")
    args = parser.parse_args()
    if min(args.repeats, args.tokens) <= 0:
        parser.error("repeats and tokens must be positive")
    if args.batches_only:
        if min(args.batches_only) <= 0:
            parser.error("batch sizes must be positive")
        for rows in args.batches_only:
            measure(args, "batch", 32, rows)
        return
    for length in (32, 128, 1024, 4096):
        measure(args, "stream", length, 1)
    for rows in (1, 4, 8, 16, 32, 64, 97, 112, 127, 128):
        measure(args, "batch", 32, rows)
    for clients in (8, 32):
        measure(args, "concurrent", 32, clients)
    for rows in (1, 32, 128):
        measure(args, "sample", 32, rows)


if __name__ == "__main__":
    main()
