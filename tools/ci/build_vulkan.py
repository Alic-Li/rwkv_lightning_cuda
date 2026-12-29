"""Package the inference-only Vulkan server on Linux/Windows x64 and macOS arm64."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from build_release import (MACOS, ROOT, SUFFIX, TRIPLET, VCPKG, WINDOWS, archive_bundle,
                           check_version, package_version, run)


def smoke_environment():
    env = os.environ.copy()
    for key in (
        "LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
        "VULKAN_SDK", "VK_LAYER_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES",
    ):
        env.pop(key, None)
    # Windows normalizes keys to uppercase. The copy is a case-sensitive dict.
    env["PATH"] = str(Path(env["SYSTEMROOT"]) / "System32") if WINDOWS else "/usr/bin:/bin"
    return env


def verify_macos_portable_deps(out):
    targets = [out / "rwkv_lighting_cuda", *sorted((out / "lib").glob("*.dylib"))]
    result = subprocess.run(["otool", "-L", *map(str, targets)],
                            capture_output=True, text=True, check=True)
    bad = [
        line.strip() for line in result.stdout.splitlines()
        if any(prefix in line for prefix in ("/opt/homebrew/", "/usr/local/", "/Users/runner/"))
    ]
    if bad:
        raise RuntimeError("Non-portable macOS library references:\n" + "\n".join(bad))


def package(build):
    bundle = build / "bundle"
    if WINDOWS:
        system, arch = "windows", "x64"
    elif MACOS:
        system, arch = "macos", "arm64"
    else:
        system, arch = "linux", "x64"
    name = f"rwkv-lightning-{package_version()}-{system}-{arch}-vulkan"
    archive = archive_bundle(bundle, name)
    env = smoke_environment()
    with tempfile.TemporaryDirectory(prefix="Vulkan smoke ") as work:
        shutil.unpack_archive(archive, work)
        out = Path(work) / "bundle"
        if not (out / "rwkv_vocab_v20230424.txt").stat().st_size:
            raise RuntimeError("Empty packaged vocabulary")
        if WINDOWS:
            runtimes = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
        elif MACOS:
            runtimes = (
                "lib/libvulkan.1.dylib",
                "lib/libvulkan_kosmickrisp.dylib",
                "share/vulkan/icd.d/libkosmickrisp_icd.json",
            )
        else:
            runtimes = ("lib/libvulkan.so.1",)
        for runtime in runtimes:
            if not (out / runtime).is_file():
                raise RuntimeError(f"Missing runtime library {runtime}")
        if MACOS:
            verify_macos_portable_deps(out)
        version = (ROOT / "VERSION").read_text().strip()
        check_version(out / ("rwkv_lighting_cuda" + SUFFIX), "--version",
                      f"rwkv_lighting_cuda {version}", work, env)
        if WINDOWS:
            cmd = [str(Path(env["PATH"]) / "cmd.exe"), "/d", "/c", r"bundle\start.cmd"]
            run(*cmd, "--help", cwd=work, env=env)
            # The server handles --version while parsing arguments, before GPU setup.
            model = Path(work) / "test model.pth"
            model.touch()
            result = subprocess.run([*cmd, model.name, "--port", "18001", "--version"],
                                    cwd=work, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=20, check=True)
            if result.stdout.strip() != f"rwkv_lighting_cuda {version}":
                raise RuntimeError(f"Unexpected start.cmd output: {result.stdout!r}")
        else:
            run(out / "start.sh", "--help", cwd=work, env=env)


def clean_staging_directory(bundle):
    if bundle.exists():
        for path in bundle.rglob("*"):
            if path.suffix.lower() in {".pth", ".rwkvq", ".db", ".sqlite", ".sqlite3"}:
                backup = Path(tempfile.mkdtemp(prefix="previous-", dir=bundle.parent)) / "bundle"
                bundle.rename(backup)
                print(f"Preserved previous bundle with user data at {backup}", flush=True)
                return
        shutil.rmtree(bundle)


def main():
    machine = platform.machine().lower()
    supported = (
        (platform.system() in ("Windows", "Linux") and machine in ("x86_64", "amd64"))
        or (MACOS and machine in ("arm64", "aarch64"))
    )
    if not supported:
        raise SystemExit("Vulkan releases require Linux/Windows x64 or macOS arm64")
    build = ROOT / "build-vulkan-release"
    clean_staging_directory(build / "bundle")
    (ROOT / ".vcpkg-cache").mkdir(exist_ok=True)
    if WINDOWS:
        run("cmd", "/c", VCPKG / "bootstrap-vcpkg.bat", "-disableMetrics")
    else:
        run("bash", VCPKG / "bootstrap-vcpkg.sh", "-disableMetrics")
    run("cmake", "-S", ROOT, "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DRWKV_GPU_BACKEND=VULKAN",
        "-DRWKV7_STATE_TUNING=OFF", "-DRWKV7_FAST_BUILD_TESTS=ON",
        "-DRWKV_BUILD_PEFT_MERGE=OFF",
        f"-DCMAKE_TOOLCHAIN_FILE={VCPKG / 'scripts/buildsystems/vcpkg.cmake'}",
        f"-DVCPKG_MANIFEST_DIR={ROOT / 'tools/ci'}", f"-DVCPKG_TARGET_TRIPLET={TRIPLET}",
        *(["-DCMAKE_CXX_FLAGS=/Zc:preprocessor /EHsc /utf-8 /bigobj"] if WINDOWS else []))
    # Build the GPU regressions on MSVC, Linux and macOS even on runners without a device.
    run("cmake", "--build", build, "--parallel", "2", "--target", "bundle_rwkv_lighting_cuda",
        "rwkv_vulkan_fp16_projection_test", "rwkv_vulkan_cmix_decode_test")
    run(build / ("rwkv_vulkan_cmix_decode_test" + SUFFIX), "--policy-only")
    package(build)


if __name__ == "__main__":
    main()
