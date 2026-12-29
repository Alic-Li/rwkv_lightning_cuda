#!/usr/bin/env python3
"""Build and package CUDA releases on GitHub's Linux/Windows x64 runners."""
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = platform.system() == "Windows"
MACOS = platform.system() == "Darwin"
SUFFIX = ".exe" if WINDOWS else ""
BUILD = ROOT / "build"
VCPKG = ROOT / "third_party/vcpkg"
TRIPLET = "x64-windows" if WINDOWS else ("arm64-osx" if MACOS else "x64-linux")
ARCHS = os.environ.get("CUDA_ARCHITECTURES", "75;80;86;87;89;90;100;120")
CPU_TESTS = (
    "tokenizer", "pth_archive", "quantized_archive", "prefill_admission",
    "state_tuning_api", "uploaded_state_store", "prefix_cache_index",
    "checkpoint_config", "advantage_equilibrium", "mtp_windows", "nora_config",
) + (() if WINDOWS else ("nora_config_dp",))
BINARIES = (
    "rwkv_lighting_cuda", "rwkv_quantize", "rwkv_state_tune", "rwkv_miss_tune",
    "rwkv_miss_tune_server", "rwkv_state_tune_server",
    "rwkv_nora_tune", "rwkv_nora_tune_server", "rwkv_mtp_train",
) + (() if WINDOWS else (
    "rwkv_state_tune_dp", "rwkv_miss_tune_dp", "rwkv_nora_tune_dp", "rwkv_mtp_train_dp",
))

GO_BINARIES = ("rwkv_launcher", "rwkv_router")
PEFT_BINARY = "rwkv_peft_weight_merge"
WEIGHT_PATCH_BINARY = "rwkv_weight_patch"
PEFT_BINARIES = (PEFT_BINARY, WEIGHT_PATCH_BINARY)


def peft_merge_enabled():
    value = os.environ.get("RWKV_BUILD_PEFT_MERGE", "ON").strip().lower()
    if value in ("on", "true", "1"):
        return True
    if value in ("off", "false", "0"):
        return False
    raise ValueError("RWKV_BUILD_PEFT_MERGE must be ON/OFF, true/false or 1/0")


def release_binaries(include_peft):
    return BINARIES + (PEFT_BINARIES if include_peft else ())


def stage_release_resources(bundle):
    for readme in ("README.md", "README_zh.md"):
        shutil.copy2(ROOT / readme, bundle)
    shutil.copytree(ROOT / "docs", bundle / "docs",
                    ignore=shutil.ignore_patterns("RWKV-Infer4CUDA-LICENSE.txt"))
    # Keep module guides at their original paths for relative Markdown links.
    for pattern in (
        "rwkv_lightning_api_doc*.md", "RWKV_Lightning_CUDA_Launcher/README*.md",
        "RWKV_Lightning_CUDA_Launcher/docs/*.md", "RWKV_Lightning_CUDA_router/README*.md",
        "hip/README*.md", "hip/doc/**/*.md", "quant/*.md", "src/README*.md",
        "src/*/README*.md", "src/training/NCCL_DP*.md", "test/e2e_final_exam/README.md",
        "tools/calibration/README.md",
    ):
        for guide in ROOT.glob(pattern):
            dest = bundle / guide.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(guide, dest)
    skill = Path(".agents/skills/rwkv-lightning-cuda")
    shutil.copytree(ROOT / skill, bundle / skill,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Keep README and docs images separate from the launcher's dist/assets.
    (bundle / "assets").mkdir()
    for image in (ROOT / "assets").iterdir():
        if image.is_file() and image.suffix.lower() in {".png", ".svg"}:
            shutil.copy2(image, bundle / "assets")
    shutil.copy2(ROOT / "assets/rwkv_vocab_v20230424.txt", bundle)


def run(*args, cwd=ROOT, env=None):
    command = [str(arg) for arg in args]
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def check_version(binary, flag, expected, cwd, env):
    print("+", subprocess.list2cmdline([str(binary), flag]), flush=True)
    output = subprocess.run([str(binary), flag], cwd=cwd, env=env, check=True,
                            capture_output=True, text=True).stdout
    if output.strip() != expected or output.count("\n") != 1:
        raise RuntimeError(f"{binary.name} {flag}: expected {expected!r}, got {output!r}")


def package_version():
    value = os.environ.get(
        "RWKV_RELEASE_VERSION", os.environ.get("GITHUB_REF_NAME", "local")
    )
    return re.sub(r"[^A-Za-z0-9._-]", "-", value)


def main():
    include_peft = peft_merge_enabled()
    binaries = release_binaries(include_peft)
    if platform.system() not in ("Windows", "Linux"):
        raise SystemExit("CUDA release builds require Linux or Windows")
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise SystemExit("These release packages target x86-64")
    cuda = Path(os.environ["CUDA_PATH"])
    version = package_version()
    cuda_tag = "cuda" + ".".join(os.environ.get("CUDA_VERSION", "12.9.0").split(".")[:2])
    name = f"rwkv-lightning-{version}-{'windows' if WINDOWS else 'linux'}-x64-{cuda_tag}"
    bundle = BUILD / "bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    (ROOT / ".vcpkg-cache").mkdir(exist_ok=True)

    if WINDOWS:
        run("cmd", "/c", VCPKG / "bootstrap-vcpkg.bat", "-disableMetrics")
    else:
        run("bash", VCPKG / "bootstrap-vcpkg.sh", "-disableMetrics")
    configure = [
        "cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={ARCHS}",
        f"-DCMAKE_TOOLCHAIN_FILE={VCPKG / 'scripts/buildsystems/vcpkg.cmake'}",
        f"-DVCPKG_MANIFEST_DIR={ROOT / 'tools/ci'}",
        f"-DVCPKG_TARGET_TRIPLET={TRIPLET}",
        "-DRWKV7_FAST_BUILD_TESTS=ON", "-DRWKV7_STATE_TUNING=ON",
        f"-DRWKV_BUILD_PEFT_MERGE={'ON' if include_peft else 'OFF'}",
        "-DRWKV_PEFT_MERGE_ONLY=OFF",
        f"-DRWKV_NCCL_DP={'OFF' if WINDOWS else 'ON'}",
    ]
    if WINDOWS:
        # CUDA compiler probes otherwise use Debug (/Zi), whose shared PDB
        # cannot be replayed by sccache's nvcc/MSVC integration.
        configure += ["-DCMAKE_TRY_COMPILE_CONFIGURATION=Release"]
        configure += ["-DCMAKE_CXX_FLAGS=/Zc:preprocessor /EHsc /utf-8",
                      "-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor"]
    run(*configure)
    # Build every target, including GPU tests, to catch compile/link regressions.
    # Limit parallelism: multiple nvcc processes can exhaust hosted-runner memory.
    run("cmake", "--build", BUILD, "--config", "Release", "--parallel", "2")
    dependency_dirs = [BUILD / "vcpkg_installed" / TRIPLET / "bin", cuda / "bin"]
    # CUDA 13 installs Windows DLLs into bin/x64 instead of bin.
    if WINDOWS and (cuda / "bin" / "x64").is_dir():
        dependency_dirs.append(cuda / "bin" / "x64")
    test_env = os.environ.copy()
    if WINDOWS:
        test_env["PATH"] = os.pathsep.join(map(str, dependency_dirs)) + os.pathsep + test_env["PATH"]
    expression = "^rwkv_(" + "|".join(CPU_TESTS) + ")_test$"
    run("ctest", "--test-dir", BUILD, "-C", "Release", "--output-on-failure",
        "--no-tests=error", "-R", expression, env=test_env)

    # Windows loads DLLs beside the executables; Linux shares a lib directory.
    lib_dir = bundle if WINDOWS else bundle / "lib"
    for binary in binaries:
        run("cmake", f"-DINPUT_FILE={BUILD / (binary + SUFFIX)}",
            f"-DOUTPUT_DIR={bundle}", f"-DLIB_OUTPUT_DIR={lib_dir}",
            "-DCOPY_BINARY=ON", "-DSTRICT_RUNTIME_DEPS=ON",
            "-DDEPENDENCY_DIRS=" + ";".join(map(str, dependency_dirs)),
            "-P", ROOT / "cmake/packaging/CopyRuntimeDependencies.cmake", env=test_env)
    if WINDOWS:
        # GET_RUNTIME_DEPENDENCIES excludes System32; ship the redistributable CRT.
        redist = Path(os.environ["VCToolsRedistDir"]) / "x64"
        crt_files = list(redist.glob("Microsoft.VC*.CRT/*.dll"))
        if not crt_files:
            raise RuntimeError(f"MSVC runtime not found under {redist}")
        for dll in crt_files:
            shutil.copy2(dll, lib_dir / dll.name)
        # copy_runtime_deps resolves the DLLs the executables actually import;
        # these globs are a safety net covering the CUDA 12 (bin) and CUDA 13
        # (bin/x64) toolkit layouts.
        for sub in dependency_dirs[1:]:
            for pattern in ("cudart*.dll", "cublas*.dll"):
                for dll in sorted(sub.glob(pattern)):
                    shutil.copy2(dll, lib_dir / dll.name)
    # The launcher is a multi-file package now: build by package path. The
    # NVML metrics path (linux, cgo dlopen of libnvidia-ml) needs CGO on
    # Linux; Windows keeps CGO off (no NVML path there yet). The version
    # stamp feeds /api/v1/node's version field.
    launcher_env = dict(os.environ)
    launcher_env["CGO_ENABLED"] = "0" if WINDOWS else "1"
    launcher_ldflags = "-s -w"
    # package_version() sanitizes, and -ldflags is split on spaces: an
    # unsanitized value with a space in it silently breaks the flag apart.
    if os.environ.get("RWKV_RELEASE_VERSION"):
        launcher_ldflags += " -X main.launcherVersion=" + package_version()
    run("go", "build", "-trimpath", f"-ldflags={launcher_ldflags}", "-o",
        bundle / ("rwkv_launcher" + SUFFIX), ".",
        cwd=ROOT / "RWKV_Lightning_CUDA_Launcher", env=launcher_env)
    # The router is pure Go; keep it independent of host C/CUDA runtimes.
    router_env = dict(os.environ, CGO_ENABLED="0")
    router_ldflags = "-s -w"
    if os.environ.get("RWKV_RELEASE_VERSION"):
        router_ldflags += (" -X rwkv-lightning-cuda-router/internal/router.version="
                           + package_version())
    run("go", "build", "-trimpath", f"-ldflags={router_ldflags}", "-o",
        bundle / ("rwkv_router" + SUFFIX), ".",
        cwd=ROOT / "RWKV_Lightning_CUDA_router", env=router_env)
    shutil.copy2(ROOT / "RWKV_Lightning_CUDA_router/config.example.toml",
                 bundle / "router.config.example.toml")
    shutil.copytree(ROOT / "RWKV_Lightning_CUDA_Launcher/dist", bundle / "dist")
    stage_release_resources(bundle)
    (bundle / "tools").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "tools/online_rl.py", bundle / "tools")
    # Check relocated CLIs with a clean library path, without loading a model.
    smoke_env = os.environ.copy()
    smoke_env.pop("LD_LIBRARY_PATH", None)
    if WINDOWS:
        smoke_env["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    for binary in (*binaries, "rwkv_router"):
        run(bundle / (binary + SUFFIX), "--help", cwd=bundle, env=smoke_env)
    if include_peft:
        run(sys.executable, ROOT / "test/training/weight_patch_test.py",
            "--patch-binary", bundle / (WEIGHT_PATCH_BINARY + SUFFIX),
            "--merge-binary", bundle / (PEFT_BINARY + SUFFIX),
            "--quantize-binary", bundle / ("rwkv_quantize" + SUFFIX),
            "--threads", "1", "-v", cwd=bundle, env=smoke_env)
    # Exercise the packaged tokenizer and JSONL reader from outside the bundle.
    with tempfile.TemporaryDirectory() as work:
        sample = Path(work) / "train.jsonl"
        sample.write_text('{"text":"One two three four five six seven eight."}\n', encoding="utf-8")
        run(bundle / ("rwkv_mtp_train" + SUFFIX), "--check-data", "--data", sample,
            "--batch-size", "4", "--micro-batch-size", "2", cwd=work, env=smoke_env)
    # Every shipped binary answers -v/--version with exactly "<name> <version>".
    # The C++ binaries take the version from VERSION at configure time; the Go
    # ones only know it when stamped above.
    file_version = (ROOT / "VERSION").read_text().strip()
    go_version = (package_version().removeprefix("v")
                  if os.environ.get("RWKV_RELEASE_VERSION") else "dev")
    for binary in (*binaries, "rwkv_launcher", "rwkv_router"):
        expected = f"{binary} {go_version if binary in GO_BINARIES else file_version}"
        for flag in ("--version", "-v"):
            check_version(bundle / (binary + SUFFIX), flag, expected, bundle, smoke_env)

    archive_bundle(bundle, name)


def archive_bundle(bundle, name):
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    archive = Path(shutil.make_archive(str(dist / name), "zip" if WINDOWS else "gztar",
                                       root_dir=bundle.parent, base_dir=bundle.name))
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # Write bytes so Windows does not translate the LF to CRLF. GNU
    # sha256sum treats a trailing CR as part of the referenced filename.
    archive.with_name(archive.name + ".sha256").write_bytes(
        f"{digest}  {archive.name}\n".encode("ascii"))
    print(f"Package: {archive}")
    return archive


if __name__ == "__main__":
    main()
