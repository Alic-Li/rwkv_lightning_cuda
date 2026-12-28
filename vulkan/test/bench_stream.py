"""Measure first content and end-to-end latency on a running RWKV HTTP server."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen


def generate(url, prompt, tokens):
    body = dict(contents=[prompt], stream=True, chunk_size=1, stream_options={"include_usage": True},
                max_tokens=tokens, stop=[], top_k=1, top_p=0, temperature=1,
                alpha_presence=0, alpha_frequency=0)
    request = Request(url.rstrip("/") + "/v1/batch/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    first = usage = finish = None
    output = hashlib.sha256()
    start = perf_counter()
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                elapsed = perf_counter() - start
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                content = choice["delta"].get("content")
                if content:
                    if first is None:
                        first = perf_counter() - start
                    output.update(content.encode())
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        else:
            raise RuntimeError("Stream ended before [DONE]")
    if not usage or first is None or finish != "length" or usage["completion_tokens"] != tokens:
        raise RuntimeError(f"Incomplete generation, finish={finish}, usage={usage}")
    return dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=tokens, first_ms=1000 * first,
                elapsed_ms=1000 * elapsed, tokens_per_second=tokens / elapsed, sha256=output.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.tokens, args.repeats) <= 0:
        parser.error("tokens and repeats must be positive")
    report = []
    for repetitions in (0, 32):
        prompt = "User: " + "Keep counting and give an explanation for each new integer. " * repetitions
        prompt += "Count integers and explain each one.\n\nAssistant:"
        generate(args.url, prompt, args.tokens)
        runs = [generate(args.url, prompt, args.tokens) for _ in range(args.repeats)]
        summary = {key: median(run[key] for run in runs)
                   for key in ("first_ms", "elapsed_ms", "tokens_per_second")}
        print(json.dumps(dict(prompt_tokens=runs[0]["prompt_tokens"], **summary)), flush=True)
        report.append(dict(medians=summary, runs=runs))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
