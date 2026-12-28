"""Package the inference-only Vulkan server on Linux and Windows x64."""
import os
from pathlib import Path
import platform
import shutil
import tempfile

from build_release import (ROOT, SUFFIX, TRIPLET, VCPKG, WINDOWS, archive_bundle,
                           check_version, package_version, run)


def package(build):
    bundle = build / "bundle"
    system = "windows" if WINDOWS else "linux"
    name = f"rwkv-lightning-{package_version()}-{system}-x64-vulkan"
    archive = archive_bundle(bundle, name)
    env = os.environ.copy()
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "VULKAN_SDK", "VK_LAYER_PATH"):
        env.pop(key, None)
    env["PATH"] = str(Path(env["SystemRoot"]) / "System32") if WINDOWS else "/usr/bin:/bin"
    with tempfile.TemporaryDirectory(prefix="Vulkan smoke ") as work:
        shutil.unpack_archive(archive, work)
        out = Path(work) / "bundle"
        if not (out / "rwkv_vocab_v20230424.txt").stat().st_size:
            raise RuntimeError("Empty packaged vocabulary")
        runtime = out / ("msvcp140.dll" if WINDOWS else "lib/libvulkan.so.1")
        if not runtime.is_file():
            raise RuntimeError(f"Missing runtime library {runtime}")
        version = (ROOT / "VERSION").read_text().strip()
        check_version(out / ("rwkv_lighting_cuda" + SUFFIX), "--version",
                      f"rwkv_lighting_cuda {version}", work, env)
        if WINDOWS:
            run("cmd.exe", "/d", "/c", r"bundle\start.cmd", "--help", cwd=work, env=env)
        else:
            run(out / "start.sh", "--help", cwd=work, env=env)


def main():
    if platform.system() not in ("Windows", "Linux") or platform.machine().lower() not in (
            "x86_64", "amd64"):
        raise SystemExit("Vulkan releases require Linux or Windows x64")
    build = ROOT / "build-vulkan-release"
    if (build / "bundle").exists():
        shutil.rmtree(build / "bundle")
    (ROOT / ".vcpkg-cache").mkdir(exist_ok=True)
    if WINDOWS:
        run("cmd", "/c", VCPKG / "bootstrap-vcpkg.bat", "-disableMetrics")
    else:
        run("bash", VCPKG / "bootstrap-vcpkg.sh", "-disableMetrics")
    run("cmake", "-S", ROOT, "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DRWKV_GPU_BACKEND=VULKAN",
        "-DRWKV7_STATE_TUNING=OFF", "-DRWKV7_FAST_BUILD_TESTS=OFF",
        "-DRWKV_BUILD_PEFT_MERGE=OFF",
        f"-DCMAKE_TOOLCHAIN_FILE={VCPKG / 'scripts/buildsystems/vcpkg.cmake'}",
        f"-DVCPKG_MANIFEST_DIR={ROOT / 'tools/ci'}", f"-DVCPKG_TARGET_TRIPLET={TRIPLET}",
        *(["-DCMAKE_CXX_FLAGS=/Zc:preprocessor /EHsc /utf-8 /bigobj"] if WINDOWS else []))
    run("cmake", "--build", build, "--parallel", "2", "--target", "bundle_rwkv_lighting_cuda")
    package(build)


if __name__ == "__main__":
    main()
