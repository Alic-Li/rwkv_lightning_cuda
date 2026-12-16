"""Materialize a native NoRA export on a source-pinned W8A16 runtime (Python 3.11+)."""
import argparse
import hashlib
import json
import math
import pickletools
from pathlib import Path
import re
import shutil
import struct
import tempfile
import zipfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(m):
    return json.dumps(m, sort_keys=True, separators=(",", ":")).encode()


def version(m, adapter):
    h = hashlib.sha256(canonical(m))
    for i in range(2 * len(m["targets"])):
        h.update(adapter.read(f"archive/data/{i}"))
    return h.hexdigest()


def gates(z):
    # Read only the fixed matrix records emitted by our native PTH writer.
    ops = [(op.name, v) for op, v, _ in pickletools.genops(z.read("archive/data.pkl"))]
    require([op for op, _ in ops[:3] + ops[-2:]] ==
            ["PROTO", "EMPTY_DICT", "MARK", "SETITEMS", "STOP"], "unexpected PTH header")
    pattern = ("BINUNICODE GLOBAL MARK MARK BINUNICODE GLOBAL BINUNICODE BINUNICODE "
               "INT TUPLE BINPERSID INT MARK INT INT TUPLE MARK INT INT TUPLE "
               "NEWFALSE EMPTY_DICT TUPLE REDUCE").split()
    matrices = {}
    for i in range(3, len(ops) - 2, len(pattern)):
        entry = ops[i:i + len(pattern)]
        names = ["INT" if op in ("BININT", "BININT1", "BININT2") else op for op, _ in entry]
        require(names == pattern, "unexpected PTH matrix layout")
        v = [val for _, val in entry]
        key, idx, shape = v[0], v[6], (v[13], v[14])
        require(re.fullmatch(r"blocks\.\d+\.att\.[wagv][12]", key) and key not in matrices
                and idx == str(len(matrices)) and v[5] == "torch BFloat16Storage"
                and v[8] == math.prod(shape) and v[11] == 0 and v[17:19] == [shape[1], 1],
                f"invalid native matrix {key}")
        matrices[key] = (shape, f"archive/data/{idx}")
    require(matrices, "empty gate sidecar")
    for key, (shape, _) in matrices.items():
        other = key[:-1] + ("2" if key.endswith("1") else "1")
        require(other in matrices and matrices[other][0] == shape[::-1], "missing gate partner")
    return matrices


def index(f):
    require(f.read(8) == b"RWKVQ\0\1\0", "not RWKVQ")
    fmt, num = struct.unpack("<II", f.read(8))
    require(fmt == 1, "unsupported RWKVQ version")
    table = {}
    for _ in range(num):
        size, dtype, rank, _, count = struct.unpack("<IBBHQ", f.read(16))
        key = f.read(size).decode()
        shape = struct.unpack("<" + "q" * rank, f.read(8 * rank))
        require(dtype in (0, 1, 2) and key not in table and math.prod(shape) == count,
                f"unsupported RWKVQ record {key}")
        table[key] = (shape, dtype, f.tell())
        f.seek(count * (1 if dtype == 2 else 2), 1)
        if dtype == 2:
            f.seek(2 * struct.unpack("<Q", f.read(8))[0], 1)
    require(f.tell() == f.seek(0, 2), "wrong RWKVQ length")
    return table


def build(base, adapter, output):
    source = json.loads(Path(str(base) + ".source.json").read_text())
    require(source["runtime_sha256"] == digest(base), "runtime digest mismatch")
    side = Path(str(adapter) + ".gates.pth")
    meta = "archive/nora.json"
    with zipfile.ZipFile(adapter) as a, zipfile.ZipFile(side) as z:
        m = json.loads(a.read(meta))
        require(m["method"] == "nora" and m["dtype"] == "bfloat16" and
                m["base_fingerprint"] == source["source_sha256"], "wrong base or method")
        old = m.pop("content_version")
        require(m.pop("tensor_source", "native_bundle") == "native_bundle" and
                old == version(m, a), "invalid adapter")
        require(m.pop("native_sha256") == digest(side), "sidecar digest mismatch")
        tensors = gates(z)
        out = output / "model.w8a16.rwkvq"
        shutil.copyfile(base, out)
        with out.open("r+b") as f:
            records = index(f)
            for key, (shape, name) in tensors.items():
                dims, dtype, pos = records[key]
                require(dtype == 0 and dims == shape, f"expected matching BF16 matrix {key}")
                buf = z.read(name)
                require(len(buf) == 2 * math.prod(shape), "invalid gate data")
                f.seek(pos)
                f.write(buf)
            for key, (_, name) in tensors.items():
                f.seek(records[key][2])
                require(f.read(z.getinfo(name).file_size) == z.read(name), "gate readback mismatch")
        m["base_fingerprint"] = digest(out)
        m["content_version"] = version(m, a)
        dest = output / "adapter.pth"
        with zipfile.ZipFile(dest, "x") as w:
            for name in a.namelist():
                w.writestr(name, canonical(m) if name == meta else a.read(name))
        return dict(runtime=m["base_fingerprint"], adapter=digest(dest), gates=len(tensors),
                    source=source, original=digest(adapter), sidecar=digest(side))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["base", "adapter", "output_dir"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    out = args.output_dir.resolve()
    require(not out.exists(), "output directory already exists")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        receipt = build(args.base, args.adapter, work)
        (work / "receipt.json").write_bytes(canonical(receipt))
        work.rename(out)
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
