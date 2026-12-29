import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import build_vulkan
from build_release import ROOT


class VulkanSmokeEnvironmentTests(unittest.TestCase):
    def test_rebuild_preserves_models_and_session_databases(self):
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "bundle"
            for name in ("weights.PTH", "model.rwkvq", "rwkv_sessions.db"):
                bundle.mkdir()
                (bundle / name).touch()
                build_vulkan.clean_staging_directory(bundle)
                self.assertFalse(bundle.exists())
                self.assertEqual(len(list(Path(work).glob(f"previous-*/bundle/{name}"))), 1)
            bundle.mkdir()
            build_vulkan.clean_staging_directory(bundle)
            self.assertFalse(bundle.exists())

    @patch.object(build_vulkan, "WINDOWS", True)
    def test_windows_copied_environment_has_uppercase_keys(self):
        root = r"D:\Windows"
        with patch.dict(os.environ, {"SYSTEMROOT": root, "PATH": "sdk", "VULKAN_SDK": "sdk"},
                        clear=True):
            env = build_vulkan.smoke_environment()
            self.assertEqual(env["PATH"], str(Path(root) / "System32"))
            self.assertNotIn("VULKAN_SDK", env)
            self.assertEqual(os.environ["PATH"], "sdk")

    @patch.object(build_vulkan, "WINDOWS", False)
    def test_posix_smoke_environment_strips_macos_loader_and_icd_vars(self):
        with patch.dict(
            os.environ,
            {
                "PATH": "/opt/homebrew/bin",
                "DYLD_LIBRARY_PATH": "/usr/local/lib",
                "DYLD_FALLBACK_LIBRARY_PATH": "/usr/local/lib",
                "VK_DRIVER_FILES": "/tmp/icd.json",
                "VK_ICD_FILENAMES": "/tmp/icd.json",
                "VULKAN_SDK": "/tmp/sdk",
            },
            clear=True,
        ):
            env = build_vulkan.smoke_environment()
            self.assertEqual(env["PATH"], "/usr/bin:/bin")
            for key in (
                "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
                "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VULKAN_SDK",
            ):
                self.assertNotIn(key, env)


@unittest.skipUnless(os.name == "posix", "Linux startup script")
class VulkanStartupTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.bundle = self.root / "test bundle"
        self.bundle.mkdir()
        self.start = shutil.copy2(ROOT / "vulkan/package/start.sh", self.bundle)
        server = self.bundle / "rwkv_lighting_cuda"
        server.write_text('#!/bin/sh\npwd\nprintf "%s\\n" "$@"\n')
        server.chmod(0o755)

    def launch(self, *args):
        return subprocess.run([self.start, *args], cwd=self.root,
                              text=True, capture_output=True, timeout=5)

    def test_auto_select_requires_exactly_one_model(self):
        self.assertNotEqual(self.launch().returncode, 0)
        model = self.bundle / "my model.rwkvq"
        model.touch()
        result = self.launch()
        result.check_returncode()
        self.assertEqual(result.stdout.splitlines(), [
            str(self.bundle), "--model-path", str(model),
            "--vocab-path", "rwkv_vocab_v20230424.txt"])
        (self.bundle / "another.pth").touch()
        self.assertNotEqual(self.launch().returncode, 0)

    def test_relative_model_and_options_from_another_directory(self):
        model = self.root / "external model.pth"
        model.touch()
        result = self.launch(model.name, "--port", "18000")
        result.check_returncode()
        self.assertEqual(result.stdout.splitlines(), [
            str(self.bundle), "--model-path", str(model),
            "--vocab-path", "rwkv_vocab_v20230424.txt", "--port", "18000"])

    def test_start_sets_bundled_kosmickrisp_icd_when_unset(self):
        icd = self.bundle / "share/vulkan/icd.d/libkosmickrisp_icd.json"
        icd.parent.mkdir(parents=True)
        icd.write_text("{}\n", encoding="utf-8")
        server = self.bundle / "rwkv_lighting_cuda"
        server.write_text('#!/bin/sh\nprintf "%s\\n" "${VK_DRIVER_FILES:-}"\n')
        server.chmod(0o755)
        model = self.bundle / "m.rwkvq"
        model.touch()
        env = {"PATH": "/usr/bin:/bin"}
        res = subprocess.run([self.start], cwd=self.root, env=env,
                             text=True, capture_output=True, timeout=5, check=True)
        self.assertEqual(res.stdout.strip(), str(icd.resolve()))
        env["VK_DRIVER_FILES"] = "/custom/icd.json"
        res2 = subprocess.run([self.start], cwd=self.root, env=env,
                              text=True, capture_output=True, timeout=5, check=True)
        self.assertEqual(res2.stdout.strip(), "/custom/icd.json")
