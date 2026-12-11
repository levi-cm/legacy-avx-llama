#!/usr/bin/env python3
"""kit/tests/test_gguf_info.py - unit tests for the kit's GGUF header reader (task 042).

    python3 kit/tests/test_gguf_info.py

Covers the reader (kit/lib/gguf_info.py) on fixtures from kit/tests/gguf_fixture.py: the fields
the serving stage uses (arch / family / nextn / MTP tensor), the v2 layout, skipped arrays, and the
error paths the kit turns into "no speculation" (not a GGUF, truncated header).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(KIT, "lib"))

import gguf_fixture  # noqa: E402
import gguf_info  # noqa: E402


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="kit-gguf-")
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp, name)

    def read(self, **kwargs):
        p = gguf_fixture.write_gguf(self.path("m.gguf"), **kwargs)
        return gguf_info.read_header(p)

    def test_deepseek41_family(self):
        info = self.read(arch="deepseek41", block_count=4)
        self.assertEqual(info["arch"], "deepseek41")
        self.assertEqual(gguf_info.family_of(info["arch"]), "deepseek41")
        self.assertEqual(info["nextn"], 0)
        self.assertEqual(info["mtp_tensor"], 0)

    def test_glm_dsa_mtp_nextn_key(self):
        info = self.read(arch="glm-dsa", nextn=1, block_count=5, mtp=True)
        self.assertEqual(gguf_info.family_of(info["arch"]), "glm-dsa")
        self.assertEqual(info["nextn"], 1)
        self.assertEqual(info["mtp_tensor"], 1)

    def test_mtp_detected_from_tensor_without_nextn_key(self):
        # upstream detects MTP from blk.<N-1>.nextn.eh_proj.weight (common/speculative.cpp)
        info = self.read(arch="glm-dsa", block_count=5, mtp=True)
        self.assertEqual(info["nextn"], 0)
        self.assertEqual(info["mtp_tensor"], 1)

    def test_other_arch(self):
        info = self.read(arch="llama")
        self.assertEqual(gguf_info.family_of(info["arch"]), "other")

    def test_skips_array_metadata(self):
        # a tokenizer vocab array sits between the keys the kit wants: it must be skipped, not read
        info = self.read(arch="deepseek41", nextn=1, block_count=6, vocab=5000)
        self.assertEqual(info["nextn"], 1)
        self.assertEqual(info["block_count"], 6)

    def test_gguf_v2(self):
        info = self.read(arch="deepseek41", version=2)
        self.assertEqual(info["arch"], "deepseek41")

    def test_not_a_gguf(self):
        p = self.path("nope.gguf")
        with open(p, "wb") as f:
            f.write(b"NOPE" + b"\0" * 64)
        with self.assertRaises(ValueError):
            gguf_info.read_header(p)

    def test_truncated_header(self):
        data = gguf_fixture.build_gguf(arch="deepseek41", block_count=4)
        p = self.path("cut.gguf")
        with open(p, "wb") as f:
            f.write(data[: len(data) // 2])
        with self.assertRaises(gguf_info.Truncated):
            gguf_info.read_header(p)

    def test_cli_exit_codes(self):
        p = gguf_fixture.write_gguf(self.path("ok.gguf"), arch="glm-dsa", nextn=1, block_count=5)
        rc = subprocess.run([sys.executable, os.path.join(KIT, "lib", "gguf_info.py"), p],
                            capture_output=True, text=True)
        self.assertEqual(rc.returncode, 0)
        self.assertIn("family=glm-dsa", rc.stdout)
        self.assertIn("nextn=1", rc.stdout)
        missing = subprocess.run([sys.executable, os.path.join(KIT, "lib", "gguf_info.py"),
                                  self.path("missing.gguf")], capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
