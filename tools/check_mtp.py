"""Compare the native K=3 drafter with PyTorch autograd on identical teacher features."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def check(root, model, mtp):
    def read(name, shape, dtype=torch.float32):
        return torch.from_file(str(root / name), dtype=dtype,
                               size=shape.numel()).view(shape).cuda().float()

    def bf(x):
        return x.bfloat16().float()

    w = {k: v.float().requires_grad_() for k, v in load_file(mtp, device="cuda").items()
         if k != "draft_vocab"}
    head = torch.load(model, map_location="cpu", mmap=True, weights_only=True)["head.weight"].cuda()
    first, second, hidden, emb = read("features", torch.Size([4, 15, 4096]), torch.bfloat16)
    weights = torch.ones(16, device="cuda")
    weights[7] = .5

    def linear(x, name):
        return F.linear(x.bfloat16(), w[name + ".weight"].bfloat16()).float()

    def ln(x, name):
        return bf(F.layer_norm(x, (4096,), w[name + ".weight"], w[name + ".bias"]))

    def rope(x, name, depth):
        x = x.view(len(x), -1, 128)
        x = F.rms_norm(x, (128,), w[name + ".weight"], eps=1e-6)
        freq = 1e6 ** (-torch.arange(16, device="cuda") / 16)
        phase = (torch.arange(len(x), device="cuda")[:, None, None] + depth) * freq
        a, b = x[..., :16], x[..., 16:32]
        return bf(torch.cat((a * phase.cos() - b * phase.sin(),
                             a * phase.sin() + b * phase.cos(), x[..., 32:]), -1))

    keys, values, losses = [], [], []
    for d in range(3):
        n = 14 - d
        if d == 0:
            f = [ln(x[:n], name) for x, name in
                 [(hidden, "lh"), (first, "lf.0"), (second, "lf.1")]]
            u = linear(torch.cat(f, -1), "fproj")
        else:
            u = ln(out[:n], "lhd")
        pair = torch.cat((u, ln(emb[1+d:], "le")), -1)
        x = ln(bf(linear(pair, "proj") + w["dep"][d]), "blk.ln0")
        z = ln(x, "blk.ln1")
        q = rope(linear(z, "attn.q"), "attn.q_norm", d)
        keys.append(rope(linear(z, "attn.k"), "attn.k_norm", d))
        values.append(linear(z, "attn.v").view(n, 4, 128))
        # Deliberately use a scalar anchor loop to check branch isolation.
        def visible(items, i):
            rows = torch.cat([items[0][:i+1]] + [t[i:i+1] for t in items[1:]])
            return rows[-512:].repeat_interleave(4, dim=1)

        attended = []
        for i in range(n):
            scores = (q[i] * visible(keys, i)).sum(-1) / 128**.5
            attended.append((scores.softmax(0)[..., None] * visible(values, i)).sum(0))
        gated = bf(torch.stack(attended).flatten(1) * linear(z, "attn.g").sigmoid())
        r = bf(x + linear(gated, "attn.o"))
        b = ln(r, "blk.ln2")
        prev = F.pad(b[:-1], (0, 0, 1, 0)) if d == 0 else shift[:n]
        shift = b
        mixed = bf(b + (prev - b) * w["blk.ffn.x_k"].flatten())
        ff = bf(linear(mixed, "blk.ffn.key").relu().square())
        out = ln(bf(r + linear(ff, "blk.ffn.value")), "lo")
        p = F.linear(hidden[1+d:].bfloat16(), head).float().softmax(-1)
        q_log = F.linear(out.bfloat16(), head).float().log_softmax(-1)
        losses.append((F.kl_div(q_log, p, reduction="none").sum(-1) * weights[2+d:]).mean())

    kl = torch.stack(losses)
    kl.mean().backward()
    native = torch.tensor([float(x) for x in (root / "kl").read_text().split()])
    print("KL native", native, "reference", kl.detach().cpu())
    torch.testing.assert_close(native, kl.detach().cpu(), rtol=.02, atol=.005)
    failures = []
    for key, param in w.items():
        grad = read(key, param.shape)
        err = ((grad - param.grad).norm() / param.grad.norm().clamp_min(1e-10)).item()
        print(f"{key:25s} relative L2 {err:.6f}")
        if not err < .05:
            failures.append(key)
    if failures:
        raise AssertionError(f"Gradient mismatch: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mtp", required=True)
    parser.add_argument("--test", default="build/test/rwkv_mtp_train_test")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([args.test, tmp], check=True,
                       env=dict(os.environ, RWKV_TEST_MODEL_PATH=args.model,
                                RWKV_TEST_MTP_PATH=args.mtp))
        check(Path(tmp), args.model, args.mtp)
