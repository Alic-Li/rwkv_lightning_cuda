import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from build_release import ROOT


@unittest.skipUnless(os.name == "posix", "Linux startup script")
class VulkanStartupTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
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
