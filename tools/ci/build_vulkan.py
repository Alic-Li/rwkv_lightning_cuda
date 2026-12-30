"""Package the inference-only Vulkan server on Linux and Windows x64."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from build_release import (ROOT, SUFFIX, TRIPLET, VCPKG, WINDOWS, archive_bundle,
                           check_version, package_version, run)


def smoke_environment():
    env = os.environ.copy()
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "VULKAN_SDK", "VK_LAYER_PATH"):
        env.pop(key, None)
    # Windows normalizes keys to uppercase. The copy is a case-sensitive dict.
    env["PATH"] = str(Path(env["SYSTEMROOT"]) / "System32") if WINDOWS else "/usr/bin:/bin"
    return env


def package(build):
    bundle = build / "bundle"
    system = "windows" if WINDOWS else "linux"
    name = f"rwkv-lightning-{package_version()}-{system}-x64-vulkan"
    archive = archive_bundle(bundle, name)
    env = smoke_environment()
    with tempfile.TemporaryDirectory(prefix="Vulkan smoke ") as work:
        shutil.unpack_archive(archive, work)
        out = Path(work) / "bundle"
        if not (out / "rwkv_vocab_v20230424.txt").stat().st_size:
            raise RuntimeError("Empty packaged vocabulary")
        if WINDOWS:
            runtimes = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
        else:
            runtimes = ("lib/libvulkan.so.1",)
        for runtime in runtimes:
            if not (out / runtime).is_file():
                raise RuntimeError(f"Missing runtime library {runtime}")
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
    if platform.system() not in ("Windows", "Linux") or platform.machine().lower() not in (
            "x86_64", "amd64"):
        raise SystemExit("Vulkan releases require Linux or Windows x64")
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
    # Build the GPU regressions on MSVC and Linux even on runners without a device.
    run("cmake", "--build", build, "--parallel", "2", "--target", "bundle_rwkv_lighting_cuda",
        "rwkv_vulkan_fp16_projection_test", "rwkv_vulkan_cmix_decode_test",
        "rwkv_vulkan_memory_policy_test")
    run(build / ("rwkv_vulkan_cmix_decode_test" + SUFFIX), "--policy-only")
    run(build / ("rwkv_vulkan_memory_policy_test" + SUFFIX))
    package(build)


if __name__ == "__main__":
    main()
