"""Run paired CUDA decode benchmarks on one GPU with a fixed set of long prompts."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request

PROMPTS = [
    "User: 请写一部长篇科幻小说，讲述一位在火星上长大的地质学家，第一次回到地球的冒险。至少五千字，直接开始正文。\n\nAssistant:",
    "User: Write a detailed 4000 word guide to how operating systems manage virtual memory. Include examples and tradeoffs in each section.\n\nAssistant:",
    "User: Implement a complete Python library for managing a bookstore using SQLite, with a command line interface and extensive unit tests. Include the full source.\n\nAssistant:",
    "User: 请写一篇五千字的历史文章，详细描述从秦汉到明清中国交通运输的演变，举出具体的历史事例。\n\nAssistant:",
    "User: Write a 5000 word mystery story set in a remote fishing village. Begin with a letter discovered in an abandoned lighthouse.\n\nAssistant:",
    "User: 详细介绍现代数据库查询优化器的原理、实现细节与各种算法，用丰富的SQL示例说明，全文至少五千字。\n\nAssistant:",
    "User: Write a comprehensive tutorial on building a small compiler in Rust, with working code from lexer to code generation and tests.\n\nAssistant:",
    "User: 以一名自然摄影师的第一人称写长篇旅行日记，描述在非洲追踪野生动物的一个月，每一天都要有丰富的细节。\n\nAssistant:",
]


def endpoint(port):
    return f'http://127.0.0.1:{port}/v1/'


@contextlib.contextmanager
def serve(args, mtp):
    name = 'mtp' if mtp else 'plain'
    log = args.out / (name + '.log')
    port = args.port + int(mtp)
    cmd = [args.server, '--host', '127.0.0.1', '--port', str(port),
           '--model-path', args.model, '--vocab-path', args.vocab,
           '--chunk-load', '--cmix-sparse', 'no-fc', '--decode-batch-size', '128',
           '--chunk-size', '2048', '--prefix-cache-capacity', 'vram:0G,ram:0G',
           '--state-db-path', args.out / (name + '.db')]
    if mtp:
        cmd += ['--mtp-path', str(args.mtp), '--mtp-stats', '--mtp-max-batch-size', '128']
        if args.mtp_k is not None:
            cmd += ['--mtp-k', str(args.mtp_k)]
    env = dict(os.environ, RWKV_GPU_EMBEDDING='1', RWKV_DECODE_STATS='1')
    with log.open('xb') as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
        try:
            print(name, proc.pid, flush=True)
            deadline = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(endpoint(port) + 'models', timeout=2) as r:
                        json.load(r)
                    break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError(f'See {log}')
            startup = log.read_text(errors='replace')
            mode = 'mtp=enabled' if mtp else 'mtp=off'
            if not all(item in startup for item in ('wkv=fp16', 'cmix_sparse=no-fc', mode)):
                raise RuntimeError(f'Unexpected server configuration in {log}')
            yield port, log
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def measure(server, b, offset, length, mtp):
    """Read the whole decode request, including the tail as the batch shrinks."""
    port, log = server
    data = dict(contents=[PROMPTS[(j + offset) % len(PROMPTS)] for j in range(b)],
                max_tokens=length, top_k=1, stream=False, stop_tokens=[],
                alpha_presence=0, alpha_frequency=0)
    request = urllib.request.Request(endpoint(port) + 'batch/completions',
                                     json.dumps(data).encode(), {'Content-Type': 'application/json'})
    pos = log.stat().st_size
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as r:
        obj = json.load(r)
    wall = time.monotonic() - start
    if len(obj['choices']) != b or any(c['finish_reason'] != 'length' for c in obj['choices']):
        raise RuntimeError(f'Incomplete generation at batch {b}')
    segment = log.read_bytes()[pos:].decode(errors='replace')
    pairs = re.findall(r'\[decode-request\] batch=(\d+) tokens=(\d+) seconds=([\d.]+)', segment)
    if len(pairs) != 1:
        raise RuntimeError(f'Expected one decode record in {log}: {segment[-600:]}')
    batch, tokens, seconds = pairs[0]
    if int(batch) != b or int(tokens) != length * b or float(seconds) <= 0:
        raise RuntimeError(f'Unexpected decode record: {pairs[0]}')
    stats = re.findall(r'\[mtp\] sweeps=(\d+) accepted=(\d+) tokens=(\d+) '
                       r'hits_by_depth=([\d,]+) batch=(\d+)', segment)
    if mtp and (not stats or max(int(s[4]) for s in stats) != b):
        raise RuntimeError(f'MTP did not run at the requested batch {b}')
    if not mtp and stats:
        raise RuntimeError('Baseline used MTP')
    if mtp and (sum(int(s[2]) for s in stats) != b * length or
                any(int(n) != int(active) * int(sweeps) + int(hits)
                    or sum(map(int, depths.split(','))) > int(hits)
                    for sweeps, hits, n, depths, active in stats)):
        raise RuntimeError(f'Invalid MTP accounting at batch {b}')
    windows = re.findall(r'\[decode-window\] batch=(\d+) tokens=(\d+) seconds=([\d.]+)', segment)
    full = [(int(n), float(t)) for active, n, t in windows if int(active) == b]
    return dict(batch=b, offset=offset, mtp=int(mtp), tokens=int(tokens),
                seconds=float(seconds), wall=round(wall, 6), accepted=sum(int(s[1]) for s in stats),
                full_tokens=sum(n for n, _ in full), full_seconds=sum(t for _, t in full))


def rate(rows):
    return sum(row['tokens'] for row in rows) / sum(row['seconds'] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'model', 'vocab', 'mtp', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--port', type=int, default=19943)
    parser.add_argument('--batches', type=int, nargs='+', default=[1, 2, 4, 8, 16, 24, 32])
    parser.add_argument('--mtp-k', type=int, default=None)
    parser.add_argument('--offsets', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--length', type=int, default=1024)
    args = parser.parse_args()
    if args.length <= 0 or any(not 1 <= b <= 128 for b in args.batches):
        parser.error('Length must be positive and batch sizes must be in [1, 128]')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'runs.jsonl').open('x') as out, serve(args, False) as plain, serve(args, True) as mtp:
        print('batch   plain tok/s     MTP tok/s    speedup')
        servers = [plain, mtp]
        for i, batch in enumerate(args.batches):
            trials = [[], []]
            for flag in [0, 1]:
                measure(servers[flag], batch, 0, 48, flag)
            # Alternate execution order, keeping the paired prompt lists identical.
            for k, offset in enumerate(args.offsets):
                for flag in ([0, 1] if (i + k) % 2 == 0 else [1, 0]):
                    row = measure(servers[flag], batch, offset, args.length, flag)
                    print(json.dumps(row), file=out, flush=True)
                    trials[flag].append(row)
            base, spec = map(rate, trials)
            print(f'{batch:5} {base:13.1f} {spec:13.1f} {spec / base:9.3f}x', flush=True)


if __name__ == '__main__':
    main()
