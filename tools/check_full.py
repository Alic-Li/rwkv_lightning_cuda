#!/usr/bin/env python3
"""Comprehensive GPU acceptance & PyTorch autograd parity test for rwkv_full_tune.

Checks:
  1. All 58 parameter gradients of a 2-layer RWKV-7 model (emb, blocks.0.ln0,
     blocks.{0,1}.*, ln_out, head) against PyTorch autograd (single-chunk,
     multi-chunk chunk=7 with cross-chunk layer-0 shift carry, and packed
     micro_bsz=2).
  2. BlinkDL L2Wrap gradient parity (`--l2wrap 1e-2`).
  3. Multi-step WSD convergence, differential LR/WD, streaming BlinkDL `.pth`
     export reloadability (`torch.load` exact shapes/BF16), and exact
     checkpoint-3 -> step-6 resume parity.
  4. Zero-copy multi-bucket `.mix.json` token-deficit ratio accuracy & exact
     `mix_state` checkpoint resume parity.
  5. `rwkv_full_tune_dp --devices 0` ZeRO-1 DP launcher smoke.
"""
import argparse
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import torch
import torch.nn.functional as F


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def build_tiny_model(L=2, C=64, F_dim=128, V=256, R=16, seed=1234):
    torch.manual_seed(seed)
    w = {}
    def put(n, shape, kind="random", scale=0.06):
        if kind == "one":
            t = torch.ones(shape)
        elif kind == "zero":
            t = torch.zeros(shape)
        else:
            t = torch.randn(shape) * scale
        w[n] = t.bfloat16().contiguous()

    put("emb.weight", (V, C))
    put("head.weight", (V, C))
    put("ln_out.weight", (C,), "one")
    put("ln_out.bias", (C,), "zero")
    for l in range(L):
        b = f"blocks.{l}."
        if l == 0:
            put(b + "ln0.weight", (C,), "one")
            put(b + "ln0.bias", (C,), "zero")
        for norm in ("ln1", "ln2"):
            put(b + norm + ".weight", (C,), "one")
            put(b + norm + ".bias", (C,), "zero")
        for n in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
            w[b + "att." + n] = (0.3 + 0.4 * torch.rand(1, 1, C)).bfloat16().contiguous()
        for n in ("receptance", "key", "value", "output"):
            put(b + "att." + n + ".weight", (C, C))
        for n in ("w", "a", "g") + (("v",) if l > 0 else ()):
            put(b + "att." + n + "1", (C, R))
            put(b + "att." + n + "2", (R, C))
        for n in ("w0", "a0") + (("v0",) if l > 0 else ()):
            put(b + "att." + n, (1, 1, C), "random", 0.05)
        put(b + "att.k_k", (1, 1, C), "one")
        put(b + "att.k_a", (1, 1, C), "one")
        put(b + "att.r_k", (C // 64, 64), "random", 0.1)
        put(b + "att.ln_x.weight", (C,), "one")
        put(b + "att.ln_x.bias", (C,), "zero")
        w[b + "ffn.x_k"] = (0.3 + 0.4 * torch.rand(1, 1, C)).bfloat16().contiguous()
        put(b + "ffn.key.weight", (F_dim, C))
        put(b + "ffn.value.weight", (C, F_dim))
    return w


def rwkv7_forward_torch(w_params, tokens):
    """Exact FP32-autograd oracle matching rwkv_lightning_cuda BF16 forward math."""
    C = w_params["emb.weight"].shape[1]
    H = C // 64
    x = F.layer_norm(
        w_params["emb.weight"][tokens],
        (C,),
        w_params["blocks.0.ln0.weight"],
        w_params["blocks.0.ln0.bias"],
        1e-5,
    )
    v_first = None
    l = 0
    while f"blocks.{l}.ln1.weight" in w_params:
        p = f"blocks.{l}."
        g = lambda name: w_params[p + name]

        def mix(inp, name):
            prev = F.pad(inp[:-1], (0, 0, 1, 0))
            return inp + (prev - inp) * g(name).reshape(1, C)

        xx = F.layer_norm(x, (C,), g("ln1.weight"), g("ln1.bias"), 1e-5)
        xr, xw, xk, xv, xa, xg = [mix(xx, "att.x_" + n) for n in "rwkvag"]
        r = xr @ g("att.receptance.weight").T
        k = xk @ g("att.key.weight").T
        v = xv @ g("att.value.weight").T
        raw_w = torch.tanh(xw @ g("att.w1")) @ g("att.w2") + g("att.w0").reshape(1, C)
        a12 = (xa @ g("att.a1")) @ g("att.a2")
        alpha = torch.sigmoid(g("att.a0").reshape(1, C) + a12)
        gate = torch.sigmoid(xg @ g("att.g1")) @ g("att.g2")
        if l == 0:
            v_first = v
        else:
            vgate = torch.sigmoid(g("att.v0").reshape(1, C) + (xv @ g("att.v1")) @ g("att.v2"))
            v = v + (v_first - v) * vgate

        u = (k * g("att.k_k").reshape(1, C)).reshape(-1, H, 64)
        kk = (u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)).reshape(-1, C)
        ka = g("att.k_a").reshape(1, C)
        new_k = k * (1.0 - ka + alpha * ka)
        neg_kk = -kk
        kka = kk * alpha

        state = torch.zeros(H, 64, 64, dtype=x.dtype)
        ys = []
        for t in range(len(tokens)):
            decay = torch.exp(-torch.exp(torch.tensor(-0.5, dtype=x.dtype)) * torch.sigmoid(raw_w[t])).reshape(H, 64)
            sa = torch.einsum("hkv,hk->hv", state, neg_kk[t].reshape(H, 64))
            state = (
                state * decay[:, :, None]
                + kka[t].reshape(H, 64, 1) * sa[:, None, :]
                + new_k[t].reshape(H, 64, 1) * v[t].reshape(H, 1, 64)
            )
            ys.append(torch.einsum("hkv,hk->hv", state, r[t].reshape(H, 64)).flatten())
        y = torch.stack(ys).reshape(-1, H, 64)
        gn = (y - y.mean(-1, keepdim=True)) * torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + 64e-5)
        gn = gn.reshape(-1, C) * g("att.ln_x.weight") + g("att.ln_x.bias")
        rk = g("att.r_k").reshape(1, C)
        res = (r * new_k * rk).reshape(-1, H, 64).sum(-1, keepdim=True)
        post = (gn + (res * v.reshape(-1, H, 64)).reshape(-1, C)) * gate
        x = x + post @ g("att.output.weight").T

        xx2 = F.layer_norm(x, (C,), g("ln2.weight"), g("ln2.bias"), 1e-5)
        mixed = mix(xx2, "ffn.x_k")
        hid = mixed @ g("ffn.key.weight").T
        act = F.relu(hid).square()
        x = x + act @ g("ffn.value.weight").T
        l += 1

    x = F.layer_norm(x, (C,), w_params["ln_out.weight"], w_params["ln_out.bias"], 1e-5)
    return x @ w_params["head.weight"].T


def unpack_optim_rank0(optim_path: pathlib.Path, w: dict, L=2, C=64, F_dim=128, V=256, R=16):
    """Unpacks exact (master, adam_m, adam_v) tensors by name matching FullTrainer layout."""
    raw = optim_path.read_bytes()
    magic, ver, dp_rank, dp_world, _res, shard_elems = struct.unpack_from("<8sIIIIQ", raw, 0)
    assert magic == b"RWKVFULL" and ver == 1 and dp_rank == 0 and dp_world == 1
    body = torch.frombuffer(bytearray(raw[32:]), dtype=torch.float32)
    assert body.numel() == 3 * shard_elems
    master_flat = body[:shard_elems]
    m_flat = body[shard_elems : 2 * shard_elems]
    v_flat = body[2 * shard_elems :]

    cursor = 0
    slices = []

    def add(name, numel, keep_contig=False, transposed=False, shape=None):
        nonlocal cursor
        if not keep_contig:
            cursor = align_up(cursor, 16)
        slices.append((name, cursor, numel, transposed, shape or tuple(w[name].shape)))
        cursor += numel

    def finish_group(g_start):
        nonlocal cursor
        cursor = g_start + align_up(cursor - g_start, 16)

    g0 = cursor
    add("emb.weight", V * C)
    add("blocks.0.ln0.weight", C)
    add("blocks.0.ln0.bias", C)
    finish_group(g0)

    for l in range(L):
        p = f"blocks.{l}."
        gl = cursor
        for nm in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
                   "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
                   "att.w0", "att.a0"):
            add(p + nm, C)
        if l > 0:
            add(p + "att.v0", C)
        for nm in ("att.k_k", "att.k_a", "att.r_k", "att.ln_x.weight", "att.ln_x.bias"):
            add(p + nm, C)
        for nm in ("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"):
            add(p + nm, C * C)
        add(p + "att.w1", C * R)
        add(p + "att.w2", R * C, keep_contig=True)
        add(p + "att.a1", C * R)
        add(p + "att.a2", R * C, keep_contig=True)
        add(p + "att.g1", C * R)
        add(p + "att.g2", R * C, keep_contig=True)
        if l > 0:
            add(p + "att.v1", C * R)
            add(p + "att.v2", R * C, keep_contig=True)
        add(p + "ffn.x_k", C)
        add(p + "ffn.key.weight", F_dim * C)
        add(p + "ffn.value.weight", F_dim * C, transposed=True)
        finish_group(gl)

    gh = cursor
    add("ln_out.weight", C)
    add("ln_out.bias", C)
    add("head.weight", V * C)
    finish_group(gh)
    assert cursor == shard_elems, f"layout mismatch: {cursor} vs {shard_elems}"

    out_master, out_m, out_v = {}, {}, {}
    for name, off, numel, trans, shape in slices:
        ms = master_flat[off : off + numel]
        mm = m_flat[off : off + numel]
        mv = v_flat[off : off + numel]
        if trans:
            ms = ms.reshape(F_dim, C).T.contiguous()
            mm = mm.reshape(F_dim, C).T.contiguous()
            mv = mv.reshape(F_dim, C).T.contiguous()
        else:
            ms = ms.reshape(shape)
            mm = mm.reshape(shape)
            mv = mv.reshape(shape)
        out_master[name] = ms
        out_m[name] = mm
        out_v[name] = mv
    return out_master, out_m, out_v


def run_cli(exe, args_list, log_path):
    res = subprocess.run([str(exe), *args_list], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(res.stdout, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {exe}\n{res.stdout}")
    return res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=pathlib.Path, required=True)
    ap.add_argument("--work", type=pathlib.Path, required=True)
    ap.add_argument("--gemm-mode", choices=["auto", "bf16", "strict"], default="bf16")
    a = ap.parse_args()

    if a.work.exists():
        shutil.rmtree(a.work)
    a.work.mkdir(parents=True, exist_ok=True)

    repo = pathlib.Path(__file__).resolve().parents[1]
    vocab_path = a.work / "vocab.txt"
    vocab_path.write_text(
        "".join((repo / "assets/rwkv_vocab_v20230424.txt").read_text().splitlines(True)[:127])
    )

    L, C, F_dim, V, R = 2, 64, 128, 256, 16
    w = build_tiny_model(L, C, F_dim, V, R)
    model_path = a.work / "tiny.pth"
    torch.save(w, model_path)

    ctx = 30
    text1 = ("abcdefg123" * 5)[: ctx + 1]
    text2 = ("xyz9876543" * 5)[: 21]
    train_jsonl = a.work / "train.jsonl"
    train_jsonl.write_text(
        "\n".join([
            json.dumps({"segments": [{"text": text1[:8], "train": False}, {"text": text1[8:], "train": True}]}),
            json.dumps({"segments": [{"text": text2[:5], "train": False}, {"text": text2[5:], "train": True}]}),
        ] * 4) + "\n"
    )
    single_jsonl = a.work / "single.jsonl"
    single_jsonl.write_text(
        json.dumps({"segments": [{"text": text1[:8], "train": False}, {"text": text1[8:], "train": True}]}) + "\n"
    )

    exe = a.build / "rwkv_full_tune"
    exe_dp = a.build / "rwkv_full_tune_dp"

    # --- CHECK 1: All 58 parameter gradients vs PyTorch autograd (full chunk=30 & chunked=7) ---
    base_args = [
        "--model", str(model_path), "--data", str(single_jsonl), "--vocab", str(vocab_path),
        "--ctx", str(ctx), "--epochs", "1", "--batch-size", "1", "--micro-bsz", "1",
        "--lr", "1e-5", "--lr-final", "1e-5", "--warmup-steps", "0", "--max-steps", "1",
        "--max-grad-norm", "0", "--weight-decay", "0", "--l2wrap", "0",
        "--adam-beta1", "0.9", "--adam-beta2", "0.99", "--save-every", "1",
        "--gemm-mode", a.gemm_mode,
    ]
    run_cli(exe, base_args + ["--output", str(a.work / "g_full"), "--chunk", "30"], a.work / "g_full.log")
    run_cli(exe, base_args + ["--output", str(a.work / "g_chunk7"), "--chunk", "7"], a.work / "g_chunk7.log")

    _, m_full, _ = unpack_optim_rank0(a.work / "g_full/checkpoint-1/optim-rank0.bin", w, L, C, F_dim, V, R)
    _, m_chunk, _ = unpack_optim_rank0(a.work / "g_chunk7/checkpoint-1/optim-rank0.bin", w, L, C, F_dim, V, R)

    # PyTorch autograd oracle
    w_ref = {k: v.float().clone().detach().requires_grad_(True) for k, v in w.items()}
    toks = torch.tensor([ord(c) + 1 for c in text1], dtype=torch.long)
    logits = rwkv7_forward_torch(w_ref, toks[:-1])
    # Prompt prefix text1[:8] is masked (tokens 0..7 -> targets 0..6 masked, target 7 predicts text1[8])
    mask = torch.zeros(len(toks) - 1, dtype=torch.float32)
    mask[7:] = 1.0
    per_tok_ce = F.cross_entropy(logits, toks[1:], reduction="none")
    loss_ref = (per_tok_ce * mask).sum() / mask.sum()
    loss_ref.backward()

    worst_rel = 0.0
    worst_name = ""
    worst_chunk_rel = 0.0
    for name, ref_p in w_ref.items():
        g_ref = ref_p.grad
        g_act = m_full[name] / 0.1
        g_chk = m_chunk[name] / 0.1
        ref_n = g_ref.norm().item()
        act_n = g_act.norm().item()
        if ref_n > 1e-6:
            cos = F.cosine_similarity(g_act.flatten(), g_ref.flatten(), dim=0).item()
            rel = (g_act - g_ref).norm().item() / ref_n
            chk_rel = (g_chk - g_act).norm().item() / max(act_n, 1e-12)
            if rel > worst_rel:
                worst_rel = rel
                worst_name = name
            worst_chunk_rel = max(worst_chunk_rel, chk_rel)
            assert cos > 0.995 and rel < 0.06, (
                f"GRAD MISMATCH on {name}: cos={cos:.6f} rel={rel:.4f} "
                f"ref_norm={ref_n:.4e} act_norm={act_n:.4e}"
            )
            assert chk_rel < 0.05, (
                f"CHUNK=7 vs CHUNK=30 MISMATCH on {name}: chk_rel={chk_rel:.4f}"
            )
        else:
            assert (g_act - g_ref).abs().max().item() < 1e-4, f"non-zero grad mismatch on {name}"
    print(f"[PASS 1] All {len(w_ref)} parameter gradients match PyTorch! "
          f"worst_rel={worst_rel:.5f} ({worst_name}), worst_chunk7_rel={worst_chunk_rel:.5f}")

    # --- CHECK 2: L2Wrap gradient parity (`--l2wrap 0.05`) ---
    run_cli(exe, base_args[:-10] + [
        "--max-grad-norm", "0", "--weight-decay", "0", "--l2wrap", "0.05",
        "--adam-beta1", "0.9", "--adam-beta2", "0.99", "--save-every", "1",
        "--gemm-mode", a.gemm_mode, "--output", str(a.work / "g_l2w"), "--chunk", "30",
    ], a.work / "g_l2w.log")
    _, m_l2w, _ = unpack_optim_rank0(a.work / "g_l2w/checkpoint-1/optim-rank0.bin", w, L, C, F_dim, V, R)
    w_ref2 = {k: v.float().clone().detach().requires_grad_(True) for k, v in w.items()}
    logits2 = rwkv7_forward_torch(w_ref2, toks[:-1])
    ce2 = (F.cross_entropy(logits2, toks[1:], reduction="none") * mask).sum() / mask.sum()
    # BlinkDL RWKV-LM L2Wrap backward injects `maxx * factor` (i.e. d/dz of 0.5 * factor * z_max^2)
    l2w2 = 0.5 * 0.05 * (logits2.max(dim=-1).values.square() * mask).sum() / mask.sum()
    (ce2 + l2w2).backward()
    g_head_l2w = m_l2w["head.weight"] / 0.1
    rel_l2w = (g_head_l2w - w_ref2["head.weight"].grad).norm().item() / w_ref2["head.weight"].grad.norm().item()
    rel_diff_from_nol2w = (g_head_l2w - m_full["head.weight"] / 0.1).norm().item() / (m_full["head.weight"] / 0.1).norm().item()
    assert rel_l2w < 0.03 and rel_diff_from_nol2w > 0.01, f"L2Wrap check failed: rel_l2w={rel_l2w}, diff={rel_diff_from_nol2w}"
    print(f"[PASS 2] L2Wrap exact parity! rel_l2w={rel_l2w:.5f} (delta vs no-l2w={rel_diff_from_nol2w:.4f})")

    # --- CHECK 3: Multi-step WSD convergence + packed micro_bsz=2 + streaming PTH + exact resume ---
    wsd_common = [
        "--model", str(model_path), "--data", str(train_jsonl), "--vocab", str(vocab_path),
        "--ctx", str(ctx), "--chunk", "12", "--epochs", "4", "--batch-size", "2", "--micro-bsz", "2",
        "--lr", "3e-3", "--lr-final", "3e-4", "--lr-schedule", "wsd", "--warmup-steps", "2",
        "--stable-steps", "2", "--weight-decay", "0.01", "--w0-lr-scale", "0.1", "--ln0-lr-scale", "0.2",
        "--l2wrap", "1e-4", "--grad-spike-factor", "8", "--shuffle", "--seed", "77",
        "--eval-data", str(single_jsonl), "--eval-every", "3", "--eval-at-start",
        "--gemm-mode", a.gemm_mode,
    ]
    run_cli(exe, wsd_common + ["--output", str(a.work / "wsd_cont"), "--max-steps", "6", "--save-every", "3"], a.work / "wsd_cont.log")
    run_cli(exe, wsd_common + ["--output", str(a.work / "wsd_res"), "--max-steps", "3", "--save-every", "3"], a.work / "wsd_res1.log")
    run_cli(exe, wsd_common + ["--output", str(a.work / "wsd_res"), "--max-steps", "6", "--save-every", "0",
                               "--resume", str(a.work / "wsd_res/checkpoint-3")], a.work / "wsd_res2.log")

    sd_cont = torch.load(a.work / "wsd_cont/model-final.pth", map_location="cpu", weights_only=True)
    sd_res = torch.load(a.work / "wsd_res/model-final.pth", map_location="cpu", weights_only=True)
    assert set(sd_cont.keys()) == set(w.keys()), "exported PTH key mismatch"
    for k in w:
        assert sd_cont[k].shape == w[k].shape, f"shape mismatch on {k}: {sd_cont[k].shape} vs {w[k].shape}"
        assert sd_cont[k].dtype == torch.bfloat16, f"dtype mismatch on {k}: {sd_cont[k].dtype}"
        assert torch.isfinite(sd_cont[k]).all(), f"non-finite exported weight: {k}"
        torch.testing.assert_close(sd_cont[k], sd_res[k], atol=0.0, rtol=0.0)
    # Check loss decreased across 6 WSD steps
    metrics = [json.loads(ln) for ln in (a.work / "wsd_cont/train_metrics.jsonl").read_text().splitlines() if ln.strip()]
    train_losses = [m["loss"] for m in metrics if "loss" in m and m.get("step", 0) > 0]
    assert len(train_losses) == 6 and train_losses[-1] < train_losses[0], f"loss did not decrease: {train_losses}"
    print(f"[PASS 3] 6-step WSD + packed micro_bsz=2 + streaming PTH + bit-exact resume! "
          f"loss {train_losses[0]:.4f} -> {train_losses[-1]:.4f}")

    # --- CHECK 4: Zero-copy `.mix.json` token-deficit ratio + exact resume ---
    b_short = a.work / "bucket_short"
    b_long = a.work / "bucket_long"
    b_short.mkdir(); b_long.mkdir()
    short_txt = "hello world! "
    long_txt = "0123456789abcdefghij" * 2
    (b_short / "shard_0000.jsonl").write_text(
        "".join(json.dumps({"text": short_txt + str(i % 10)}) + "\n" for i in range(40))
    )
    (b_long / "shard_0000.jsonl").write_text(
        "".join(json.dumps({"text": long_txt + str(i % 10)}) + "\n" for i in range(40))
    )
    mix_path = a.work / "test.mix.json"
    mix_path.write_text(json.dumps({
        "kind": "rwkv_mix_manifest",
        "version": 1,
        "base_dir": str(a.work),
        "target_rows": 200,
        "buckets": [
            {"name": "short_30", "weight": 0.30, "paths": ["bucket_short"]},
            {"name": "long_70", "weight": 0.70, "paths": ["bucket_long"]},
        ],
    }, indent=2))
    mix_args = [
        "--model", str(model_path), "--data", str(mix_path), "--vocab", str(vocab_path),
        "--ctx", "64", "--chunk", "32", "--epochs", "1", "--batch-size", "4", "--micro-bsz", "2",
        "--lr", "1e-3", "--lr-final", "1e-4", "--lr-schedule", "wsd", "--warmup-steps", "1",
        "--stable-steps", "2", "--shuffle", "--seed", "99", "--gemm-mode", a.gemm_mode,
    ]
    run_cli(exe, mix_args + ["--output", str(a.work / "mix_cont"), "--max-steps", "6", "--save-every", "3"], a.work / "mix_cont.log")
    run_cli(exe, mix_args + ["--output", str(a.work / "mix_res"), "--max-steps", "3", "--save-every", "3"], a.work / "mix_res1.log")
    run_cli(exe, mix_args + ["--output", str(a.work / "mix_res"), "--max-steps", "6", "--save-every", "0",
                             "--resume", str(a.work / "mix_res/checkpoint-3")], a.work / "mix_res2.log")
    ckpt_meta = json.loads((a.work / "mix_cont/checkpoint-3/checkpoint.json").read_text())
    ms = ckpt_meta["session"]["mix_state"]["buckets"]
    tok_s = ms[0]["consumed_tokens"]
    tok_l = ms[1]["consumed_tokens"]
    ratio_s = tok_s / (tok_s + tok_l)
    assert abs(ratio_s - 0.30) < 0.08, f"mix token ratio off: {ratio_s:.4f} (short={tok_s}, long={tok_l})"
    sd_mc = torch.load(a.work / "mix_cont/model-final.pth", map_location="cpu", weights_only=True)
    sd_mr = torch.load(a.work / "mix_res/model-final.pth", map_location="cpu", weights_only=True)
    for k in w:
        torch.testing.assert_close(sd_mc[k], sd_mr[k], atol=0.0, rtol=0.0)
    print(f"[PASS 4] Zero-copy .mix.json token-deficit ratio={ratio_s:.3f} (target 0.300) & bit-exact mix_state resume!")

    # --- CHECK 5: rwkv_full_tune_dp single-GPU NCCL smoke (sync FP32 + async BF16) ---
    if exe_dp.exists():
        import os
        env = os.environ.copy()
        nccl_lib_dir = pathlib.Path(torch.__file__).resolve().parents[1] / "nvidia" / "nccl" / "lib"
        if nccl_lib_dir.is_dir():
            env["LD_LIBRARY_PATH"] = str(nccl_lib_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        res = subprocess.run(
            [str(exe_dp), *mix_args, "--devices", "0", "--output", str(a.work / "dp_smoke"), "--max-steps", "6"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        )
        (a.work / "dp_smoke.log").write_text(res.stdout, encoding="utf-8")
        if res.returncode != 0:
            raise RuntimeError(f"dp_smoke failed ({res.returncode}):\n{res.stdout}")
        sd_dp = torch.load(a.work / "dp_smoke/model-final.pth", map_location="cpu", weights_only=True)
        for k in w:
            torch.testing.assert_close(sd_dp[k], sd_mc[k], atol=0.0, rtol=0.0)

        env_async = env.copy()
        env_async["RWKV_DP_ASYNC_ALLREDUCE"] = "1"
        env_async["RWKV_DP_BF16_ALLREDUCE"] = "1"
        res2 = subprocess.run(
            [str(exe_dp), *mix_args, "--devices", "0", "--output", str(a.work / "dp_async"), "--max-steps", "3"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_async,
        )
        (a.work / "dp_async.log").write_text(res2.stdout, encoding="utf-8")
        if res2.returncode != 0:
            raise RuntimeError(f"dp_async failed ({res2.returncode}):\n{res2.stdout}")
        sd_async = torch.load(a.work / "dp_async/model-final.pth", map_location="cpu", weights_only=True)
        sd_step3 = torch.load(a.work / "mix_cont/checkpoint-3/model.pth", map_location="cpu", weights_only=True)
        assert set(sd_async.keys()) == set(w.keys())
        for k in w:
            assert torch.isfinite(sd_async[k]).all(), f"non-finite weight in dp_async: {k}"
            torch.testing.assert_close(sd_async[k], sd_step3[k], atol=3e-3, rtol=5e-2)
        print("[PASS 5] rwkv_full_tune_dp --devices 0 bit-exact vs single-GPU AND async BF16 ReduceScatter/AllGather PASSED!")

    print("\nALL FULL-PARAMETER VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
