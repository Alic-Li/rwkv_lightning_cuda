#!/usr/bin/env python3
"""CPU golden tests for C++ weight patch tooling (.patch.pth / legacy .gates.pth).

Usage:
  python3 test/training/weight_patch_test.py \
    --patch-binary build/rwkv_weight_patch \
    --merge-binary build/rwkv_peft_weight_merge \
    --quantize-binary build/rwkv_quantize -v
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--patch-binary", required=True, help="Path to rwkv_weight_patch")
parser.add_argument("--merge-binary", default="", help="Optional rwkv_peft_weight_merge")
parser.add_argument("--quantize-binary", default="", help="Optional rwkv_quantize")
parser.add_argument("--threads", type=int, default=2)
ARGS, REST = parser.parse_known_args()


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(m):
    return json.dumps(m, sort_keys=True, separators=(",", ":")).encode()


def f32_to_bf16_bits(val):
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def bf16_bytes(values):
    return b"".join(struct.pack("<H", f32_to_bf16_bits(v)) for v in values)


def encode_int(n):
    if 0 <= n < 256:
        return b"K" + bytes([n])
    if 0 <= n < 65536:
        return b"M" + struct.pack("<H", n)
    return b"J" + struct.pack("<i", n)


def encode_unicode(s):
    b = s.encode("utf-8")
    return b"X" + struct.pack("<I", len(b)) + b


def encode_global(mod, name):
    return b"c" + mod.encode("ascii") + b"\n" + name.encode("ascii") + b"\n"


def encode_tuple(items_bytes):
    return b"(" + b"".join(items_bytes) + b"t"


def write_pth(path, tensors, extra_files=None, shared_storage=False, alias=False, root="archive"):
    """Write an uncompressed little-endian PyTorch ZIP archive using only stdlib."""
    pkl = bytearray(b"\x80\x02}(")
    storages = {}
    if shared_storage:
        pad = b"\x00\x00" * 3
        packed_buf = bytearray(pad)
        packed_items, other_items = [], []
        for item in tensors:
            if item[2] == "BFloat16Storage":
                offset = len(packed_buf) // 2
                packed_buf.extend(item[3])
                packed_items.append((item, offset))
            else:
                other_items.append(item)
        total_elems = len(packed_buf) // 2
        storages["0"] = bytes(packed_buf)
        next_key = 1
        entries = []
        for (name, shape, dtype_cls, _), offset in packed_items:
            entries.append((name, shape, dtype_cls, "0", total_elems, offset))
        for name, shape, dtype_cls, raw in other_items:
            key = str(next_key)
            next_key += 1
            storages[key] = raw
            width = 2 if dtype_cls in ("BFloat16Storage", "HalfStorage") else 4
            entries.append((name, shape, dtype_cls, key, len(raw) // width, 0))
    else:
        entries = []
        for idx, (name, shape, dtype_cls, raw) in enumerate(tensors):
            key = str(idx)
            storages[key] = raw
            width = 2 if dtype_cls in ("BFloat16Storage", "HalfStorage") else 4
            entries.append((name, shape, dtype_cls, key, len(raw) // width, 0))

    if alias:
        first = entries[0]
        entries.append(("overlapping_alias", first[1], first[2], first[3], first[4], first[5]))

    for name, shape, dtype_cls, key, storage_size, offset in entries:
        strides = []
        s = 1
        for d in reversed(shape):
            strides.append(s)
            s *= d
        strides.reverse()
        pid = encode_tuple([
            encode_unicode("storage"),
            encode_global("torch", dtype_cls),
            encode_unicode(key),
            encode_unicode("cpu"),
            encode_int(storage_size),
        ]) + b"Q"
        rebuild_args = encode_tuple([
            pid,
            encode_int(offset),
            encode_tuple([encode_int(d) for d in shape]),
            encode_tuple([encode_int(d) for d in strides]),
            b"\x89",  # NEWFALSE
            b"}",     # EMPTY_DICT
        ])
        pkl.extend(encode_unicode(name))
        pkl.extend(encode_global("torch._utils", "_rebuild_tensor_v2"))
        pkl.extend(rebuild_args)
        pkl.extend(b"R")
    pkl.extend(b"u.")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr(f"{root}/data.pkl", bytes(pkl))
        z.writestr(f"{root}/byteorder", b"little")
        for key, raw in storages.items():
            z.writestr(f"{root}/data/{key}", raw)
        if extra_files:
            for k, v in extra_files.items():
                z.writestr(f"{root}/{k}", v)


def write_rwkvq(path, records):
    with path.open("wb") as f:
        f.write(b"RWKVQ\0\1\0")
        f.write(struct.pack("<II", 1, len(records)))
        for name, dtype_code, shape, raw, scales in records:
            nb = name.encode("utf-8")
            count = math.prod(shape)
            f.write(struct.pack("<IBBHQ", len(nb), dtype_code, len(shape), 0, count))
            f.write(nb)
            f.write(struct.pack("<" + "q" * len(shape), *shape))
            f.write(raw)
            if dtype_code == 2:
                f.write(struct.pack("<Q", len(scales) // 2))
                f.write(scales)


def read_rwkvq_records(path):
    table = {}
    with path.open("rb") as f:
        assert f.read(8) == b"RWKVQ\0\1\0"
        fmt, num = struct.unpack("<II", f.read(8))
        assert fmt == 1
        for _ in range(num):
            size, dtype, rank, _, count = struct.unpack("<IBBHQ", f.read(16))
            key = f.read(size).decode()
            shape = struct.unpack("<" + "q" * rank, f.read(8 * rank))
            nbytes = count * (1 if dtype == 2 else 2)
            raw = f.read(nbytes)
            if dtype == 2:
                nscales = struct.unpack("<Q", f.read(8))[0]
                f.seek(2 * nscales, 1)
            table[key] = (dtype, shape, raw)
    return table


def make_fixture(root, *, legacy=False, omit_tensor_source=False, shared_storage=False, alias=False, nonfinite_patch=False):
    w_proj = bf16_bytes([0.1 * (i + 1) for i in range(6 * 4)])
    w_w1_orig = bf16_bytes([0.25 + 0.01 * i for i in range(4 * 2)])
    w_w2_orig = bf16_bytes([-0.25 + 0.01 * i for i in range(2 * 4)])
    w_untouched = bf16_bytes([0.5, -0.5, 1.0, -1.0])

    base_pth = root / "base.pth"
    write_pth(
        base_pth,
        [
            ("blocks.0.att.w1", (4, 2), "BFloat16Storage", w_w1_orig),
            ("blocks.0.att.w2", (2, 4), "BFloat16Storage", w_w2_orig),
            ("blocks.0.att.receptance.weight", (6, 4), "BFloat16Storage", w_proj),
            ("blocks.0.att.w0", (4,), "BFloat16Storage", w_untouched),
        ],
        shared_storage=shared_storage,
        alias=alias,
    )
    base_sha = sha256_file(base_pth)

    base_rwkvq = root / "base.w8a16.rwkvq"
    write_rwkvq(
        base_rwkvq,
        [
            ("blocks.0.att.w1", 0, (4, 2), w_w1_orig, None),
            ("blocks.0.att.w2", 0, (2, 4), w_w2_orig, None),
            ("blocks.0.att.receptance.weight", 2, (6, 4), bytes([1] * 24), bf16_bytes([0.1] * 6)),
            ("blocks.0.att.w0", 0, (4,), w_untouched, None),
        ],
    )
    (root / "base.w8a16.rwkvq.source.json").write_text(
        json.dumps({"source_sha256": base_sha, "runtime_sha256": sha256_file(base_rwkvq)})
    )

    w_w1_new = bf16_bytes([1.5 + 0.05 * i for i in range(4 * 2)])
    if nonfinite_patch:
        w_w1_new = struct.pack("<H", 0x7FC0) + w_w1_new[2:]  # BF16 NaN
    w_w2_new = bf16_bytes([-1.5 + 0.05 * i for i in range(2 * 4)])

    adapter_pth = root / "adapter-final.pth"
    suffix = ".gates.pth" if legacy else ".patch.pth"
    patch_pth = Path(str(adapter_pth) + suffix)
    write_pth(
        patch_pth,
        [
            ("blocks.0.att.w1", (4, 2), "BFloat16Storage", w_w1_new),
            ("blocks.0.att.w2", (2, 4), "BFloat16Storage", w_w2_new),
        ],
    )
    patch_sha = sha256_file(patch_pth)

    b_raw = bf16_bytes([0.05 * (i + 1) for i in range(6 * 2)])
    a_raw = bf16_bytes([0.1 * ((i % 4) + 1) for i in range(2 * 4)])
    meta = {
        "format_version": 1,
        "method": "nora",
        "dtype": "bfloat16",
        "layout": "low_rank_ba",
        "initialization": "nora_init",
        "kind": "inference_adapter",
        "rank": 2,
        "alpha": 2,
        "scale": 1,
        "base_fingerprint": base_sha,
        ("native_sha256" if legacy else "patch_sha256"): patch_sha,
        "targets": [{
            "name": "blocks.0.att.receptance.weight.B",
            "a_name": "blocks.0.att.receptance.weight.A",
            "a_shape": [2, 4],
            "layer": 0,
            "target": "att.receptance.weight",
            "in_features": 4,
            "shape": [6, 2],
        }],
    }
    meta["content_version"] = hashlib.sha256(canonical(meta) + b_raw + a_raw).hexdigest()
    if not omit_tensor_source:
        meta["tensor_source"] = "native_bundle" if legacy else "patch_bundle"
    write_pth(
        adapter_pth,
        [
            ("blocks.0.att.receptance.weight.B", (6, 2), "BFloat16Storage", b_raw),
            ("blocks.0.att.receptance.weight.A", (2, 4), "BFloat16Storage", a_raw),
        ],
        extra_files={"nora.json": canonical(meta)},
    )
    return {
        "base_pth": base_pth,
        "base_rwkvq": base_rwkvq,
        "adapter_pth": adapter_pth,
        "patch_pth": patch_pth,
        "w_w1_new": w_w1_new,
        "w_w2_new": w_w2_new,
        "w_proj": w_proj,
        "w_untouched": w_untouched,
    }


class WeightPatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def run_patch(self, base, adapter, out_dir, ok=True):
        res = subprocess.run(
            [ARGS.patch_binary, "--base", str(base), "--adapter", str(adapter),
             "--output-dir", str(out_dir)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode == 0, ok, res.stdout + res.stderr)
        return res

    def test_patch_pth_packed_and_deterministic(self):
        for shared in (False, True):
            for legacy, omit_src in ((False, False), (True, False), (True, True)):
                sub = self.root / f"pth_{shared}_{legacy}_{omit_src}"
                sub.mkdir()
                fx = make_fixture(sub, legacy=legacy, omit_tensor_source=omit_src, shared_storage=shared)
                out1 = sub / "out1"
                out2 = sub / "out2"
                self.run_patch(fx["base_pth"], fx["adapter_pth"], out1)
                self.run_patch(fx["base_pth"], fx["adapter_pth"], out2)
                r1 = json.loads((out1 / "receipt.json").read_text())
                r2 = json.loads((out2 / "receipt.json").read_text())
                self.assertEqual(r1["kind"], "pth")
                self.assertEqual(r1["patched_tensors"], 2)
                self.assertEqual(r1["model_sha256"], r2["model_sha256"])
                self.assertEqual(r1["adapter"], r2["adapter"])
                self.assertEqual(sha256_file(out1 / "model.pth"), r1["model_sha256"])
                self.assertEqual(sha256_file(out1 / "adapter.pth"), r1["adapter"])

                with zipfile.ZipFile(out1 / "adapter.pth") as az:
                    m = json.loads(az.read("archive/nora.json"))
                    self.assertNotIn("patch_sha256", m)
                    self.assertNotIn("native_sha256", m)
                    self.assertNotIn("tensor_source", m)
                    self.assertEqual(m["base_fingerprint"], r1["model_sha256"])

    def test_patch_w8a16_rwkvq(self):
        for legacy, omit_src in ((False, False), (True, False), (True, True)):
            sub = self.root / f"rwkvq_{legacy}_{omit_src}"
            sub.mkdir()
            fx = make_fixture(sub, legacy=legacy, omit_tensor_source=omit_src)
            out = sub / "out"
            self.run_patch(fx["base_rwkvq"], fx["adapter_pth"], out)
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(receipt["kind"], "w8a16_rwkvq")
            self.assertEqual(receipt["patched_tensors"], 2)
            recs = read_rwkvq_records(out / "model.w8a16.rwkvq")
            self.assertEqual(recs["blocks.0.att.w1"][2], fx["w_w1_new"])
            self.assertEqual(recs["blocks.0.att.w2"][2], fx["w_w2_new"])
            self.assertEqual(recs["blocks.0.att.w0"][2], fx["w_untouched"])

    def test_rejects_tamper_overlap_and_nonfinite(self):
        s1 = self.root / "tamper"
        s1.mkdir()
        fx = make_fixture(s1)
        fx["patch_pth"].write_bytes(fx["patch_pth"].read_bytes() + b"\x00")
        self.run_patch(fx["base_pth"], fx["adapter_pth"], s1 / "out", ok=False)

        s2 = self.root / "alias"
        s2.mkdir()
        fx2 = make_fixture(s2, alias=True)
        self.run_patch(fx2["base_pth"], fx2["adapter_pth"], s2 / "out", ok=False)

        s3 = self.root / "nan"
        s3.mkdir()
        fx3 = make_fixture(s3, nonfinite_patch=True)
        self.run_patch(fx3["base_pth"], fx3["adapter_pth"], s3 / "out", ok=False)

    @unittest.skipUnless(ARGS.merge_binary, "pass --merge-binary to test rwkv_peft_weight_merge")
    def test_merge_one_step_matches_two_step_bit_exact(self):
        for legacy, omit_src in ((False, False), (True, True)):
            sub = self.root / f"merge_{legacy}_{omit_src}"
            sub.mkdir()
            fx = make_fixture(sub, legacy=legacy, omit_tensor_source=omit_src, shared_storage=True)
            merged1 = sub / "merged_one_step.pth"
            r1 = subprocess.run(
                [ARGS.merge_binary, "--method", "nora", "--model", str(fx["base_pth"]),
                 "--adapter", str(fx["adapter_pth"]), "--output", str(merged1),
                 "--threads", str(ARGS.threads)],
                capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            patched_dir = sub / "patched"
            self.run_patch(fx["base_pth"], fx["adapter_pth"], patched_dir)
            merged2 = sub / "merged_two_step.pth"
            r2 = subprocess.run(
                [ARGS.merge_binary, "--method", "nora", "--model", str(patched_dir / "model.pth"),
                 "--adapter", str(patched_dir / "adapter.pth"), "--output", str(merged2),
                 "--threads", str(ARGS.threads)],
                capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            # Both ZIP64 writers are deterministic: archives match byte-for-byte!
            self.assertEqual(sha256_file(merged1), sha256_file(merged2))

    @unittest.skipUnless(ARGS.quantize_binary, "pass --quantize-binary to test rwkv_quantize")
    def test_quantize_with_patch(self):
        for legacy, omit_src in ((False, False), (True, True)):
            sub = self.root / f"quant_{legacy}_{omit_src}"
            sub.mkdir()
            fx = make_fixture(sub, legacy=legacy, omit_tensor_source=omit_src)
            out_q = sub / "quantized.w8a16.rwkvq"
            rq = subprocess.run(
                [ARGS.quantize_binary, str(fx["base_pth"]), str(out_q),
                 "--adapter", str(fx["adapter_pth"]),
                 "--method", "nora", "--threads", str(ARGS.threads)],
                capture_output=True, text=True,
            )
            self.assertEqual(rq.returncode, 0, rq.stdout + rq.stderr)
            recs = read_rwkvq_records(out_q)
            self.assertEqual(recs["blocks.0.att.w1"][2], fx["w_w1_new"])
            self.assertEqual(recs["blocks.0.att.w2"][2], fx["w_w2_new"])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + REST)
