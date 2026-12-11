#!/usr/bin/env python3
"""Fixture checks for the field kit's NUMA residency comparison."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))

import numa_maps  # noqa: E402
import report  # noqa: E402


FIXTURE = HERE / "fixtures" / "numa-maps"


class NumaMaps(unittest.TestCase):
    def setUp(self):
        self.log = (FIXTURE / "engine.txt").read_text()
        self.plan = numa_maps.parse_plan(self.log)
        self.maps = (FIXTURE / "maps.txt").read_text()
        self.numa = (FIXTURE / "numa_maps.txt").read_text()

    def summary(self):
        return numa_maps.summarize(self.plan, self.log, self.maps, self.numa, 4096)

    def test_residency_and_mixed_vma(self):
        result = self.summary()
        self.assertEqual(list(result["plan"]), [0, 2])
        self.assertEqual(result["classes"]["kv"]["resident"], {0: 512})
        self.assertEqual(result["classes"]["dense"]["resident"], {2: 3})
        self.assertEqual(result["classes"]["experts"]["off_plan"], {})
        self.assertEqual(result["classes"]["engram-rows"]["resident"], {0: 1})
        self.assertEqual(result["classes"]["lookup/head"]["resident"], {})
        self.assertEqual(result["classes"]["lookup/head"]["unverified"], 2)

    def test_off_plan_node_appears_in_report(self):
        self.numa = self.numa.replace("00500000 bind:2 anon=2 dirty=2 N2=2",
                                      "00500000 bind:2 anon=2 dirty=2 N4=2")
        result = self.summary()
        self.assertEqual(result["classes"]["experts"]["off_plan"], {4: 2})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "numa-maps"
            out.mkdir()
            (out / "summary.json").write_text(json.dumps(result))
            section = "\n".join(report.numa_maps_section(tmp))
        self.assertIn("| experts | 4 | — | 2 | **2** |", section)
        self.assertIn("lookup/head ≤ 2", section)

    def test_missing_vma_counts_are_unknown(self):
        self.numa = "\n".join(line for line in self.numa.splitlines() if not line.startswith("00600000"))
        row = self.summary()["classes"]["engram-rows"]
        self.assertEqual(row["unverified"], 1)
        self.assertEqual(row["resident"], {})


if __name__ == "__main__":
    unittest.main()
