import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from build_release import (BINARIES, PEFT_BINARIES, PEFT_BINARY, ROOT,
                           WEIGHT_PATCH_BINARY, WINDOWS, peft_merge_enabled,
                           release_binaries, stage_release_resources)


class ReleaseResourceTests(unittest.TestCase):
    def test_extracted_docs_readmes_images_skill_and_vocab(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            bundle = root / "bundle"
            bundle.mkdir()
            stage_release_resources(bundle)
            skill = Path(".agents/skills/rwkv-lightning-cuda")
            for fmt in ("zip", "gztar"):
                with self.subTest(fmt=fmt):
                    archive = shutil.make_archive(str(root / "release"), fmt,
                                                  root_dir=root, base_dir="bundle")
                    shutil.unpack_archive(archive, root / fmt)
                    out = root / fmt / "bundle"
                    for name in ("README.md", "README_zh.md"):
                        text = (out / name).read_bytes()
                        self.assertEqual(text, (ROOT / name).read_bytes())
                        for image in re.findall(r'[("](assets/[^)"]+)', text.decode("utf-8")):
                            self.assertTrue((out / image).is_file(), image)
                    self.assertTrue((out / skill / "SKILL.md").is_file())
                    for ref in (ROOT / skill / "references").glob("*.md"):
                        self.assertEqual((out / ref.relative_to(ROOT)).read_bytes(), ref.read_bytes())
                    excluded = "RWKV-Infer4CUDA-LICENSE.txt"
                    self.assertFalse(list(out.rglob(excluded)))
                    for doc in (ROOT / "docs").rglob("*"):
                        if doc.is_file() and doc.name != excluded:
                            self.assertEqual((out / doc.relative_to(ROOT)).read_bytes(), doc.read_bytes())
                    self.assertFalse((out / "vulkan/doc").exists())
                    pages = [out / "README.md", out / "README_zh.md",
                             out / "docs/releasing.md", out / "docs/releasing.zh-CN.md",
                             *(out / skill).rglob("*.md")]
                    for page in pages:
                        for link in re.findall(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)", page.read_text(encoding="utf-8")):
                            if "://" not in link:
                                self.assertTrue((page.parent / link).is_file(), f"{page.relative_to(out)}: {link}")
                    for pattern in ("assets/*.png", "assets/*.svg"):
                        for image in ROOT.glob(pattern):
                            packaged = out / image.relative_to(ROOT)
                            self.assertEqual(packaged.read_bytes(), image.read_bytes(), image.name)
                    self.assertTrue((out / "rwkv_vocab_v20230424.txt").is_file())
                    self.assertTrue((out / "src/mtp_train/README.md").is_file())

    def test_mtp_trainer_is_always_packaged(self):
        for include_peft in (False, True):
            with self.subTest(include_peft=include_peft):
                binaries = release_binaries(include_peft)
                self.assertEqual(binaries.count("rwkv_mtp_train"), 1)
                self.assertEqual(binaries.count("rwkv_mtp_train_dp"), 0 if WINDOWS else 1)


class MergeBuildOptionTests(unittest.TestCase):
    def test_default_includes_merger_without_changing_other_binaries(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(peft_merge_enabled())
        self.assertEqual(release_binaries(True), BINARIES + PEFT_BINARIES)
        self.assertIn(PEFT_BINARY, release_binaries(True))
        self.assertIn(WEIGHT_PATCH_BINARY, release_binaries(True))

    def test_explicit_enable_and_disable(self):
        for value in ('true', 'ON', '1', ' on '):
            with self.subTest(value=value), patch.dict(os.environ, RWKV_BUILD_PEFT_MERGE=value):
                self.assertTrue(peft_merge_enabled())
        for value in ('false', 'OFF', '0', ' off '):
            with self.subTest(value=value), patch.dict(os.environ, RWKV_BUILD_PEFT_MERGE=value):
                self.assertFalse(peft_merge_enabled())
        self.assertEqual(release_binaries(False), BINARIES)
        self.assertNotIn(PEFT_BINARY, release_binaries(False))
        self.assertNotIn(WEIGHT_PATCH_BINARY, release_binaries(False))

    def test_invalid_option_fails_instead_of_silently_omitting_tool(self):
        for value in ('', 'yes', 'flase'):
            with self.subTest(value=value), patch.dict(os.environ, RWKV_BUILD_PEFT_MERGE=value):
                with self.assertRaises(ValueError):
                    peft_merge_enabled()


if __name__ == '__main__':
    unittest.main()
