"""Validate the actual NoRA option sources without linking a GPU runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()
dp = binary.stem.endswith("_dp")
base = ["--model", "base", "--data", "pack", "--output", "out"]
env = {k: v for k, v in os.environ.items() if not k.startswith("RWKV_")}


def run(*args, ok=True, overrides=None, return_stderr=False):
    proc = subprocess.run([str(binary), *args], text=True, capture_output=True,
                          env={**env, **(overrides or {})})
    if (proc.returncode == 0) != ok:
        raise AssertionError((args, proc.returncode, proc.stdout, proc.stderr))
    return (proc.stdout, proc.stderr) if return_stderr else proc.stdout


def effective(*args, **kwargs):
    return json.loads(run(*args, "--print-effective-config=json", **kwargs))


def check_replay(obj):
    argv = obj["trainer_argv"]
    assert not {"--model", "--data", "--output", "--config"}.intersection(argv)
    o = obj["nora"]
    repeat = effective("--model", o["model"], "--data", o["data"], "--output", o["output"], *argv)
    assert o == repeat["nora"]
    assert argv == repeat["trainer_argv"]


assert "--config" in run("--help")
assert run("--version").startswith("rwkv_nora_tune")
assert run(*base, "--check-config") == ""
legacy = effective(*base, "--rank", "64", "--batch", "8", "--wkv_tape")
assert legacy["nora"]["batch_size"] == 8 and legacy["nora"]["alpha"] == 64
assert legacy["nora"]["adam_eps"] > 9e-9
check_replay(legacy)
padded = effective(*base, "--seed", "00010", "--epochs", "08")
assert padded["nora"]["seed"] == 10 and padded["nora"]["epochs"] == 8
check_replay(padded)
check_replay(effective(*base, "--targets", "att.key.weight,ffn.value.weight",
                       "--lr-a-mult", "0", "--lora-init", "scaled"))
check_replay(effective(*base, "--native-gates", "wa", "--lr-b-mult", "0"))
check_replay(effective(*base, "--chunk-load", "--native-gates", "wagv",
                       "--eval-data", "valid.jsonl", "--eval-at-start", "--lr-schedule", "wsd_1sqrt",
                       "--stable-steps", "4", "--lr-steps", "20", "--weight-decay", "0.01", "--shuffle",
                       "--target-tokens", "4294967297", "--grad-spike-mode", "damp"))
for rejected in [
    ["--seed", "0xff"], ["--ctx", "1_024"], ["--lr", "nan"], ["--lr", "inf"], ["--lr", "0"], ["--seed", "-1"],
    ["--lr", "1", "--lr", "2"], ["--rank", "32", "--alpha", "16"], ["--alpha", "-1"],
    ["--max-grad-norm", ""], ["--lr-a-mult", ""], ["--grad-spike-factor", ""],
    ["--max-grad-norm", "1e-50"], ["--lr-a-mult", "1e-50"], ["--max-grad-norm", "1e50"],
    ["--vocab", ""], ["--lr-gate-mult", "0"], ["--lr-gate-mult", "-1"],
    ["--optimizer", "muon"], ["--eval-at-start"], ["--grad-spike-mode", "invalid"],
    ["--lr-schedule", "bad"], ["--lr-schedule", "exp", "--stable-steps", "5"],
    ["--lr-schedule", "cosine", "--stable-steps", "5"],
    ["--lr", "1", "--weight-decay", "1"], ["--weight-decay", "-0.01"],
    ["--nora-fast-bf16"],
    ["--native-gates", "ww"], ["--native-gates", "x"],
    ["--lr-b-mult", "0"], ["--native-gates", "w", "--lr-gate-mult", "0"],
    ["--native-gates", "w", "--targets", "att.key.weight"],
    ["--targets", "att.key"], ["--targets", "att.key.weight,att.key.weight"],
    ["--targets", "att.key.weight,"],
    ["--print-effective-config=toml"],
    ["--devices", "0,0"] if dp else ["--devices", "0"],
]:
    run(*base, *rejected, "--check-config", ok=False)
run(*base, "--check-config", ok=False, overrides={"RWKV_MAX_GRAD_NORM": "abc"})
run(*base, "--check-config", ok=False, overrides={"RWKV_MAX_GRAD_NORM": "1e-50"})
zero_ok = effective(*base, "--max-grad-norm", "0", "--lr-a-mult", "0")
assert zero_ok["nora"]["max_grad_norm"] == 0 and zero_ok["nora"]["lr_a_mult"] == 0
check_replay(zero_ok)
assert effective("--model", "base", "--data", "pack", "--output", "[[xx]]")["nora"]["output"] == str(Path.cwd() / "[[xx]]")
run("--check-config", ok=False)
opd_cli = effective(*base, "--opd-lambda", "0.35", "--opd-no-class-wise")
assert abs(opd_cli["nora"]["opd_lambda"] - 0.35) < 1e-6
assert opd_cli["nora"]["opd_class_wise"] is False
assert "--no-opd-class-wise" in opd_cli["trainer_argv"]
check_replay(opd_cli)
run(*base, "--opd-min-class-tokens", "0", "--check-config", ok=False)
if dp:
    example = Path(__file__).resolve().parents[2] / "configs/training/nora-mi250.toml"
    check_replay(effective(*base, "--config", str(example)))
    run(*base, "--native-gates", "w", "--check-config", ok=False,
        overrides={"RWKV_DP_ASYNC_ALLREDUCE": "1"})

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    config = root / "train.toml"
    config.write_text("""schema_version = 1
[nora]
model = "model file.pth"
data = "pack.jsonl"
output = "new run"
rank = 32
batch_size = 16
micro_bsz = 2
gemm_mode = "auto"
native_gates = "wagv"
nora_fast_bf16 = true
lora_init = "ortho"
lr = 3e-6
max_grad_norm = 2
opd_lambda = 0.25
opd_class_wise = false
""")
    from_file = ["--config", str(config)]
    obj = effective(*from_file)
    assert obj["schema_version"] == 1
    assert obj["nora"]["model"] == str(root / "model file.pth")
    assert obj["nora"]["alpha"] == 32 and obj["nora"]["adam_eps"] < 2e-10
    assert obj["nora"]["native_gates"] == "wagv"
    assert obj["nora"]["lr_a_mult"] == 2
    assert abs(obj["nora"]["opd_lambda"] - 0.25) < 1e-6
    assert obj["nora"]["opd_class_wise"] is False
    check_replay(obj)
    overrides = {"RWKV_NORA_FAST_BF16": "1", "RWKV_MAX_GRAD_NORM": "7"}
    cli = ["--no-nora-fast-bf16", "--lora-init", "paper", "--rank", "64", "--lr", "1e-4"]
    updated = effective(*from_file, *cli, overrides=overrides)
    assert updated == effective(*cli, *from_file, overrides=overrides)
    assert updated["nora"]["max_grad_norm"] == 2
    assert not updated["nora"]["nora_fast_bf16"]
    assert updated["nora"]["adam_eps"] > 9e-9 and updated["nora"]["alpha"] == 64
    assert updated["sources"]["lr"] == "cli"
    assert updated["sources"]["max_grad_norm"] == "toml"
    assert updated["sources"]["alpha"] == "derived"
    run(*base, "--check-config", ok=False, overrides={"RWKV_NORA_FAST_BF16": "1"})
    assert effective(*base, "--gemm-mode", "auto", overrides=overrides)["sources"]["max_grad_norm"] == "env"
    check_replay(updated)
    assert effective(*from_file, "--model", "new.pth")["nora"]["model"] == str(Path.cwd() / "new.pth")
    for bad in ["nora_fast_bf16 = 1", "unknown = 1", "ctx = -1", 'lr = "0.1"', "lr = nan",
                "rank = 16\nrank = 32", "dp_profile = 1", "seed = -1", "ctx = 1.5",
                "alpha = -1", 'vocab = ""', "lr_gate_mult = 0", "lr_gate_mult = -1",
                'targets = "att.key.weight,"']:
        config.write_text("schema_version = 1\n[nora]\n" + bad + "\n")
        run(*base, *from_file, "--check-config", ok=False)
    for bad in ["[nora]", "schema_version = 2\n[nora]", "schema_version = 1\n[typo]"]:
        config.write_text(bad)
        run(*base, *from_file, "--check-config", ok=False)
    config.write_text("schema_version = [\n")
    _, err = run(*base, *from_file, "--check-config", ok=False, return_stderr=True)
    assert "line 1" in err and "column" in err, err
