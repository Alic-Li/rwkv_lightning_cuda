#!/usr/bin/env python3
"""Lightweight ROCm / AMDGPU ISA & resource static audit for hotspot HIP kernels.

Inspects a compiled AMDGPU code object (.co/.hsaco/.o) or fat HIP binary
(extracting the target offload bundle via clang-offload-bundler) and reports:
  - VGPR / AGPR / SGPR counts, LDS bytes, private_segment_fixed_size (scratch),
    and kernarg_segment_size from `llvm-readobj --notes`
  - Instruction mix (MFMA, DS, global/buffer, s_waitcnt, s_load, s_barrier,
    and explicit scratch_load/scratch_store spill instructions) from
    `llvm-objdump -d`
  - Optional regression check against a saved JSON baseline or `--fail-on-spill`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass
class KernelReport:
    symbol: str
    name: str
    vgpr: int = 0
    agpr: int = 0
    sgpr: int = 0
    lds_bytes: int = 0
    private_bytes: int = 0
    kernarg_bytes: int = 0
    max_wg_size: int = 0
    mfma_ops: int = 0
    ds_ops: int = 0
    vmem_ops: int = 0
    s_waitcnt: int = 0
    s_load: int = 0
    s_barrier: int = 0
    scratch_ops: int = 0


def find_tool(candidates: List[str]) -> Optional[str]:
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def demangle(sym: str) -> str:
    cxxfilt = find_tool(["c++filt", "llvm-cxxfilt"])
    if not cxxfilt:
        return sym
    try:
        out = subprocess.check_output([cxxfilt, sym], text=True, stderr=subprocess.DEVNULL).strip()
        return out or sym
    except Exception:
        return sym


def parse_readobj_notes(text: str) -> Dict[str, KernelReport]:
    """Parse AMDGPU MsgPack YAML kernel metadata from `llvm-readobj --notes`."""
    reports: Dict[str, KernelReport] = {}
    in_kernels = False
    kernel_indent: Optional[int] = None
    cur: Optional[KernelReport] = None
    key_map = {
        ".vgpr_count": "vgpr",
        ".agpr_count": "agpr",
        ".sgpr_count": "sgpr",
        ".group_segment_fixed_size": "lds_bytes",
        ".private_segment_fixed_size": "private_bytes",
        ".kernarg_segment_size": "kernarg_bytes",
        ".max_flat_workgroup_size": "max_wg_size",
    }

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if stripped.startswith("amdhsa.kernels:"):
            in_kernels = True
            kernel_indent = None
            continue
        if not in_kernels:
            continue
        if stripped.startswith("amdhsa.") and not stripped.startswith("amdhsa.kernels:"):
            in_kernels = False
            continue
        if stripped.startswith("- "):
            if kernel_indent is None:
                kernel_indent = indent
            if indent == kernel_indent:
                cur = KernelReport(symbol="", name="")
                stripped = stripped[2:].strip()
            else:
                # Nested list item (e.g. inside .args:); ignore.
                continue
        if cur is None or ":" not in stripped:
            continue
        if kernel_indent is not None and indent > kernel_indent + 4:
            # Nested mapping inside .args:; ignore.
            continue
        k, v = [p.strip() for p in stripped.split(":", 1)]
        v = v.strip("'\"")
        if k == ".symbol":
            sym = v[:-3] if v.endswith(".kd") else v
            cur.symbol = sym
            if not cur.name:
                cur.name = sym
            reports[sym] = cur
        elif k == ".name":
            cur.name = v
            if not cur.symbol:
                cur.symbol = v
                reports[v] = cur
        elif k in key_map:
            try:
                setattr(cur, key_map[k], int(v, 0))
            except ValueError:
                pass
    return reports


def parse_objdump_disasm(text: str, reports: Dict[str, KernelReport]) -> None:
    """Annotate KernelReport entries with instruction counts from `llvm-objdump -d`."""
    header_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
    insn_re = re.compile(r"^\s*([a-z0-9_]+)\b")
    cur: Optional[KernelReport] = None

    for raw_line in text.splitlines():
        m = header_re.match(raw_line)
        if m:
            sym = m.group(1)
            cur = reports.get(sym)
            if cur is None and sym.endswith(".kd"):
                cur = reports.get(sym[:-3])
            continue
        if cur is None:
            continue
        # llvm-objdump format: "\tv_mfma_f32_16x16x16f16 ... // addr: hex"
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith(";"):
            continue
        im = insn_re.match(stripped)
        if not im:
            continue
        op = im.group(1)
        if op.startswith("v_mfma_") or op.startswith("v_wmma_"):
            cur.mfma_ops += 1
        elif op.startswith("ds_"):
            cur.ds_ops += 1
        elif op.startswith("scratch_load") or op.startswith("scratch_store"):
            cur.scratch_ops += 1
        elif (
            op.startswith("global_load")
            or op.startswith("global_store")
            or op.startswith("buffer_load")
            or op.startswith("buffer_store")
            or op.startswith("flat_load")
            or op.startswith("flat_store")
        ):
            cur.vmem_ops += 1
        elif op == "s_waitcnt":
            cur.s_waitcnt += 1
        elif op.startswith("s_load_") or op.startswith("s_buffer_load_"):
            cur.s_load += 1
        elif op == "s_barrier":
            cur.s_barrier += 1


def extract_code_object(binary: str, arch: str, tmpdir: str) -> str:
    """Return a path to an AMDGPU code object ELF, unbundling fat binaries if needed."""
    readobj = find_tool(["/opt/rocm/llvm/bin/llvm-readobj", "llvm-readobj"])
    if readobj:
        probe = subprocess.run(
            [readobj, "--file-headers", binary],
            text=True,
            capture_output=True,
            check=False,
        )
        if "EM_AMDGPU" in probe.stdout:
            return binary

    bundler = find_tool(["/opt/rocm/llvm/bin/clang-offload-bundler", "clang-offload-bundler"])
    if not bundler:
        raise RuntimeError(
            f"{binary} is not a raw EM_AMDGPU code object and clang-offload-bundler was not found"
        )

    bundle_input = binary
    objcopy = find_tool(["/opt/rocm/llvm/bin/llvm-objcopy", "llvm-objcopy", "objcopy"])
    if objcopy:
        fatbin_path = os.path.join(tmpdir, "hip_fatbin.bin")
        dump_res = subprocess.run(
            [objcopy, "--dump-section", f".hip_fatbin={fatbin_path}", binary, os.devnull],
            text=True,
            capture_output=True,
            check=False,
        )
        if dump_res.returncode == 0 and os.path.exists(fatbin_path) and os.path.getsize(fatbin_path) > 0:
            bundle_input = fatbin_path

    # Discover exact bundle target (e.g. hipv4-amdgcn-amd-amdhsa--gfx90a or :sramecc+:xnack-)
    list_res = subprocess.run(
        [bundler, "--type=o", "--list", f"--input={bundle_input}"],
        text=True,
        capture_output=True,
        check=False,
    )
    candidates: List[str] = []
    if list_res.returncode == 0:
        for line in list_res.stdout.splitlines():
            t = line.strip()
            if "amdgcn" in t and arch in t:
                candidates.append(t)
    if not candidates:
        candidates = [
            f"hipv4-amdgcn-amd-amdhsa--{arch}",
            f"hip-amdgcn-amd-amdhsa--{arch}",
        ]

    out_co = os.path.join(tmpdir, f"bundle_{arch}.co")
    last_err = ""
    for target in candidates:
        res = subprocess.run(
            [
                bundler,
                "--type=o",
                f"--targets={target}",
                f"--input={bundle_input}",
                f"--output={out_co}",
                "--unbundle",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and os.path.exists(out_co) and os.path.getsize(out_co) > 0:
            return out_co
        last_err = res.stderr
    raise RuntimeError(f"Failed to unbundle {arch} code object from {binary}:\n{last_err}")


def format_table(items: List[KernelReport]) -> str:
    header = (
        f"{'kernel':<44} {'vgpr':>4} {'agpr':>4} {'sgpr':>4} "
        f"{'lds':>6} {'priv':>5} {'karg':>4} {'mfma':>4} {'ds':>4} "
        f"{'vmem':>4} {'wait':>4} {'s_ld':>4} {'bar':>3} {'spil':>4}"
    )
    lines = [header, "-" * len(header)]
    for r in items:
        short = r.name if len(r.name) <= 44 else (r.name[:41] + "...")
        lines.append(
            f"{short:<44} {r.vgpr:>4} {r.agpr:>4} {r.sgpr:>4} "
            f"{r.lds_bytes:>6} {r.private_bytes:>5} {r.kernarg_bytes:>4} "
            f"{r.mfma_ops:>4} {r.ds_ops:>4} {r.vmem_ops:>4} "
            f"{r.s_waitcnt:>4} {r.s_load:>4} {r.s_barrier:>3} {r.scratch_ops:>4}"
        )
    return "\n".join(lines)


def run_self_test() -> int:
    sample_notes = """
    amdhsa.kernels:
      - .agpr_count:     16
        .group_segment_fixed_size: 25088
        .kernarg_segment_size: 72
        .max_flat_workgroup_size: 256
        .name:           quant_gemm_mfma_gfx90a
        .private_segment_fixed_size: 0
        .sgpr_count:     48
        .symbol:         quant_gemm_mfma_gfx90a.kd
        .vgpr_count:     64
      - .agpr_count:     0
        .group_segment_fixed_size: 31488
        .kernarg_segment_size: 112
        .max_flat_workgroup_size: 256
        .name:           exact_backward_kernel_w4
        .private_segment_fixed_size: 16
        .sgpr_count:     56
        .symbol:         exact_backward_kernel_w4.kd
        .vgpr_count:     96
    amdhsa.version:
      - 1
      - 2
    """
    sample_disasm = """
0000000000001000 <quant_gemm_mfma_gfx90a>:
\ts_load_dwordx4 s[4:7], s[0:1], 0x0
\tglobal_load_dwordx4 v[0:3], v[4:5], off
\ts_waitcnt vmcnt(0)
\tds_write_b64 v6, v[0:1]
\ts_barrier
\tds_read_b64 v[8:9], v7
\ts_waitcnt lgkmcnt(0)
\tv_mfma_f32_16x16x16f16 a[0:3], v[8:9], v[10:11], a[0:3]
0000000000002000 <exact_backward_kernel_w4>:
\tscratch_store_dword off, v0, s32
\tscratch_load_dword v0, off, s32
    """
    reports = parse_readobj_notes(sample_notes)
    parse_objdump_disasm(sample_disasm, reports)
    assert len(reports) == 2
    q = reports["quant_gemm_mfma_gfx90a"]
    assert q.vgpr == 64 and q.agpr == 16 and q.lds_bytes == 25088
    assert q.mfma_ops == 1 and q.ds_ops == 2 and q.vmem_ops == 1
    assert q.s_waitcnt == 2 and q.s_load == 1 and q.s_barrier == 1 and q.scratch_ops == 0
    b = reports["exact_backward_kernel_w4"]
    assert b.private_bytes == 16 and b.scratch_ops == 2
    print(format_table(list(reports.values())))
    print("self-test OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ROCm / AMDGPU static ISA & resource audit")
    ap.add_argument("binary", nargs="?", help="Path to .co/.hsaco/.o or fat HIP binary")
    ap.add_argument("--arch", default="gfx90a", help="Target GPU arch for unbundling (default: gfx90a)")
    ap.add_argument("--filter", default="", help="Regex filter on kernel symbol/name")
    ap.add_argument("--fail-on-spill", action="store_true", help="Exit non-zero if any matched kernel spills")
    ap.add_argument("--json", dest="json_out", help="Write JSON report to path")
    ap.add_argument("--baseline", help="Compare against a baseline JSON report and flag spill/VGPR/LDS regressions")
    ap.add_argument("--self-test", action="store_true", help="Run built-in parser self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.binary:
        ap.error("binary path is required unless --self-test is specified")

    readobj = find_tool(["/opt/rocm/llvm/bin/llvm-readobj", "llvm-readobj"])
    objdump = find_tool(["/opt/rocm/llvm/bin/llvm-objdump", "llvm-objdump"])
    if not readobj or not objdump:
        print("error: llvm-readobj and llvm-objdump are required", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="rocm_isa_check_") as tmpdir:
        co_path = extract_code_object(args.binary, args.arch, tmpdir)
        notes = subprocess.check_output([readobj, "--notes", co_path], text=True)
        disasm = subprocess.check_output([objdump, "-d", co_path], text=True)

    reports = parse_readobj_notes(notes)
    parse_objdump_disasm(disasm, reports)

    pat = re.compile(args.filter) if args.filter else None
    matched: List[KernelReport] = []
    for rep in reports.values():
        rep.name = demangle(rep.name)
        if pat and not (pat.search(rep.symbol) or pat.search(rep.name)):
            continue
        matched.append(rep)
    matched.sort(key=lambda r: r.name)

    print(format_table(matched))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in matched], f, indent=2)

    exit_code = 0
    if args.fail_on_spill:
        spillers = [r for r in matched if r.private_bytes > 0 or r.scratch_ops > 0]
        if spillers:
            print("\nFAIL: register spill / private segment detected:", file=sys.stderr)
            for r in spillers:
                print(
                    f"  {r.name}: private_bytes={r.private_bytes}, scratch_ops={r.scratch_ops}",
                    file=sys.stderr,
                )
            exit_code = 1

    if args.baseline:
        with open(args.baseline, "r", encoding="utf-8") as f:
            base_rows = {row["symbol"]: row for row in json.load(f)}
        for r in matched:
            b = base_rows.get(r.symbol)
            if not b:
                continue
            diffs = []
            if r.private_bytes > b.get("private_bytes", 0) or r.scratch_ops > b.get("scratch_ops", 0):
                diffs.append(
                    f"spill {b.get('private_bytes', 0)}/{b.get('scratch_ops', 0)} -> {r.private_bytes}/{r.scratch_ops}"
                )
                exit_code = 1
            if r.lds_bytes != b.get("lds_bytes", 0):
                diffs.append(f"lds {b.get('lds_bytes', 0)} -> {r.lds_bytes}")
            if r.vgpr != b.get("vgpr", 0) or r.agpr != b.get("agpr", 0):
                diffs.append(
                    f"vgpr/agpr {b.get('vgpr', 0)}/{b.get('agpr', 0)} -> {r.vgpr}/{r.agpr}"
                )
            if diffs:
                print(f"DIFF {r.name}: " + ", ".join(diffs))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
