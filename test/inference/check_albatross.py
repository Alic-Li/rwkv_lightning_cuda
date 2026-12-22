"""Compare a complete rwkv_sampler_trace recording with Albatross on CUDA or ROCm."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

# BlinkDL/Albatross 545dd1870ea6cf424d7f7d4da16b7f87491405db, faster3a_2607/app4b.py
APP_SHA256 = "8dfea9f1b381bcf14d3729e7142c5e45d537e76a90921c04d8d7a1219789a4e7"


def load_reference(path):
    # Extract only the pinned sampler, without loading Gradio or a second model.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != APP_SHA256:
        raise ValueError("expected faster3a_2607/app4b.py from BlinkDL/Albatross 545dd18")
    source = data.decode()
    body = source[source.index("def sample_logits_batch_cuda("):source.index("def get_decode_ctx(")]
    # Supply the exact native draw and expose intermediate values for diagnostics.
    body = body.replace("k: int):", "k: int, draw):")
    body = body.replace("torch.rand((logits.size(0), 1), device=logits.device)", "draw")
    body = body.replace("return ids.gather(1, out).view(-1)",
                        "return ids.gather(1, out).view(-1), ids, probs, cdf, keep")
    namespace = {"torch": torch}
    exec(body, namespace)
    return namespace["sample_logits_batch_cuda"]


def load_trace(path):
    with path.open("rb") as f:
        profile, vocab, prefill, steps, *parameters = f.readline(256).decode().split()
        offset = f.tell()
    expected = {"default": [1, 500, .5, 1, .1, .99], "strong": [1, 500, .75, .5, .8, .996]}
    if profile not in expected or list(map(float, parameters)) != expected[profile]:
        raise ValueError("unexpected sampling settings")
    if (vocab, prefill, steps) != ("65536", "24576", "8192"):
        raise ValueError("unexpected trace dimensions")
    v = int(vocab)
    dtype = np.dtype([("token", "<i4"), ("draw", "<f4"), ("logits", "<f4", v),
                      ("history", "<f2", (v, 2)), ("weights", "<f4", v)])
    if path.stat().st_size != offset + int(steps) * dtype.itemsize:
        raise ValueError("incomplete trace or incompatible record format")
    records = np.memmap(path, dtype=dtype, mode="c", offset=offset)
    return records, profile, expected[profile]


@torch.no_grad()
def check(path, sample):
    records, profile, (temp, k, p, presence, frequency, decay) = load_trace(path)
    count = torch.zeros((1, 65536), device="cuda", dtype=torch.float16)
    seen = torch.zeros_like(count)
    ranks = torch.arange(k, device="cuda")
    maxima = torch.zeros(3, device="cuda", dtype=torch.float64)
    for start in range(0, len(records), 64):
        block = records[start:start + 64]
        # Each step must use the one-row reference path, including FP16 rounding.
        x = torch.from_numpy(block["logits"]).cuda()
        if not (torch.isfinite(x) & (x == x.half())).all():
            raise ValueError(f"invalid FP16 logits in block starting at {start}")
        draws = torch.from_numpy(block["draw"]).cuda()
        if not ((draws >= 0) & (draws < 1)).all():
            raise ValueError(f"invalid random draw in block starting at {start}")
        history = torch.from_numpy(block["history"]).cuda()
        weights = torch.from_numpy(block["weights"]).cuda()
        if not (torch.isfinite(weights) & (weights >= 0)).all():
            raise ValueError(f"invalid weights in block starting at {start}")
        for j in range(len(block)):
            step = start + j
            row = x[j:j+1].half()
            row.sub_(count, alpha=frequency)
            row.sub_(seen)
            token, ids, probs, cdf, keep = sample(row, temp, p, k, draws[j].view(1, 1))
            actual = int(block["token"][j])
            if token.item() != actual:
                raise ValueError(f"step {step}: native={actual}, Albatross={token.item()}")
            count.mul_(decay)
            count[0, token] += 1
            seen[0, token] = presence
            for name, ref, field in (("presence", seen, 0), ("count", count, 1)):
                error = (ref[0] - history[j, :, field]).abs().max().item()
                if error != 0:
                    raise ValueError(f"step {step}: max {name} error {error}")

            # The kernel leaves unnormalized top-k weights in scratch space.
            # Align by token ID before comparing the two probability vectors.
            selected = weights[j, ids[0]]
            if torch.count_nonzero(weights[j]) != k or not (selected > 0).all():
                raise ValueError(f"step {step}: different top-k set or weight underflow")
            # Native radix selection breaks ties by ascending token ID.
            by_id = ids[0].sort().values
            order = weights[j, by_id].argsort(descending=True, stable=True)
            native_ids = by_id[order]
            mass = weights[j, native_ids].double()
            native = mass / mass.sum()
            native_cdf = native.cumsum(0)
            cutoff = (native_cdf.float() >= p).int().argmax()
            if cutoff != keep[0]:
                raise ValueError(f"step {step}: native cutoff={cutoff.item()}, reference={keep.item()}")
            if ((native_ids != ids[0]) & (ranks <= cutoff)).any():
                raise ValueError(f"step {step}: different token order inside top-p")
            delta = native / native_cdf[cutoff] - probs[0] / cdf[0, keep[0]]
            errors = torch.stack([(native - probs[0]).abs().max(),
                                  (native_cdf - cdf[0]).abs().max(),
                                  delta.masked_fill(ranks > cutoff, 0).abs().max()])
            maxima = torch.maximum(maxima, errors)
        if (start + len(block)) % 1024 == 0:
            print(f"{profile} matched {start + len(block)} steps", flush=True)
    if not (maxima < 1e-5).all():
        raise ValueError(f"probability error exceeds tolerance: {maxima.tolist()}")
    print(json.dumps(dict(profile=profile, matched=len(records), torch=torch.__version__,
                          device=torch.cuda.get_device_name(), max_history_error=0,
                          top_k_mismatches=0, cutoff_mismatches=0,
                          max_softmax_error=maxima[0].item(), max_cdf_error=maxima[1].item(),
                          max_top_p_error=maxima[2].item())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app4b", type=Path, help="pinned Albatross faster3a_2607/app4b.py")
    parser.add_argument("trace", type=Path, help="output from rwkv_sampler_trace")
    args = parser.parse_args()
    check(args.trace, load_reference(args.app4b))
