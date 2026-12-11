#!/usr/bin/env python3
"""Fixture tests for kit/lib/probe.py — no hardware, no root, no build required.

The fixtures under kit/tests/fixtures/ are captured-looking outputs for the machines that
matter: the 4x E5-4650 target (clean and badly configured), a 4-socket box with BIOS node
interleaving, a modern single-socket dev box, and a no-AVX box (the Athlon).
Run: python3 kit/tests/test_probe.py
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.abspath(os.path.join(HERE, "..", "lib"))
FIXTURES = os.path.join(HERE, "fixtures")
sys.path.insert(0, LIB)

import probe  # noqa: E402


def load(fixture):
    return probe.build(os.path.join(FIXTURES, fixture))


def ids(p):
    return {w["id"] for w in p["warnings"]}


def by_severity(p, severity):
    return [w for w in p["warnings"] if w["severity"] == severity]


class TargetBox(unittest.TestCase):
    """4x Xeon E5-4650, 32x 32 GB LRDIMM @ 1333, Debian 12, every knob set correctly."""

    @classmethod
    def setUpClass(cls):
        cls.p = load("e5-4650-4s")

    def test_cpu_topology(self):
        cpu = self.p["cpu"]
        self.assertEqual(cpu["sockets"], 4)
        self.assertEqual(cpu["cores_per_socket"], 8)
        self.assertEqual(cpu["threads_per_core"], 2)
        self.assertEqual(cpu["cpus"], 64)
        self.assertIn("E5-4650", cpu["model"])
        self.assertEqual(len(cpu["numa_cpu_lists"]), 4)

    def test_unrestricted_affinity_not_flagged(self):
        ids_ = ids(self.p)
        self.assertEqual(self.p["kernel"]["cpus_allowed"], "0-63")
        self.assertEqual(self.p["kernel"]["max_map_count"], 65530)
        for wid in ("affinity_restricted", "mems_restricted", "max_map_count_low"):
            self.assertNotIn(wid, ids_)

    def test_cpu_list_len(self):
        self.assertEqual(probe.cpu_list_len("0-7,32-39"), 16)
        self.assertEqual(probe.cpu_list_len("3"), 1)
        self.assertIsNone(probe.cpu_list_len(""))
        self.assertIsNone(probe.cpu_list_len("x-y"))

    def test_numa_nodes_and_hops(self):
        numa = self.p["numa"]
        self.assertEqual(numa["source"], "numactl")
        self.assertEqual(numa["nodes"], 4)
        self.assertEqual(len(numa["cpus"]), 4)
        self.assertEqual(numa["distance"][0][0], 10)
        self.assertEqual(numa["distance"][0][3], 30)  # 2-hop diagonal
        self.assertEqual(numa["distance"][3][0], 30)
        self.assertEqual(numa["distance"][0][1], 20)  # 1-hop neighbour

    def test_isa_flags(self):
        isa = self.p["isa"]
        self.assertTrue(isa["avx"])
        self.assertTrue(isa["sse4_2"])
        self.assertTrue(isa["ssse3"])
        self.assertFalse(isa["avx2"])
        self.assertFalse(isa["fma"])
        self.assertFalse(isa["f16c"])
        self.assertFalse(isa["avx512f"])

    def test_dimms(self):
        mem = self.p["memory"]
        self.assertEqual(mem["dimm_count"], 32)
        self.assertEqual(mem["dimms_per_socket"], 8.0)
        self.assertEqual(mem["dimm_configured_mts"], [1333])
        self.assertEqual(mem["dimm_types"], ["DDR3"])
        self.assertEqual(mem["dimm_ranks"], ["4"])
        self.assertEqual(mem["dimm_total_bytes"], 32 * 32 * 1024 ** 3)
        self.assertEqual(mem["total_gib"], 953)

    def test_firmware(self):
        fw = self.p["firmware"]
        self.assertEqual(fw["system_product"], "UCS C420 M3")
        self.assertIn("C420", fw["bios_version"])

    def test_kernel_knobs(self):
        k = self.p["kernel"]
        self.assertEqual(k["numa_balancing"], 0)
        self.assertEqual(k["thp_enabled"], "madvise")
        self.assertEqual(k["thp_defrag"], "madvise")
        self.assertEqual(k["governor"]["values"], ["performance"])
        self.assertEqual(k["cstates"]["enabled_deep"], [])
        self.assertEqual(k["cstates"]["max_cstate"], 1)

    def test_no_blocking_findings(self):
        p = self.p
        self.assertEqual(p["checks"]["blockers"], 0)
        self.assertEqual(p["checks"]["warnings"], 0, p["warnings"])
        # the only informational note on a correct box is the optional 1G hugepages one
        self.assertEqual(ids(p), {"no_1g_hugepages"})

    def test_serials_never_reach_probe_json(self):
        text = json.dumps(self.p)
        self.assertNotIn("FCH1945V0AB", text)      # system serial in the fixture
        self.assertNotIn("WZP1945ABCD", text)      # board serial
        self.assertNotIn("6c3f1a2b", text)         # system UUID

    def test_summary(self):
        s = probe.summarize(self.p)
        self.assertIn("4x Intel Xeon E5-4650", s)
        self.assertIn("4 NUMA nodes", s)
        self.assertIn("32 DIMMs @ 1333 MT/s", s)

    def test_markdown(self):
        md = probe.render_md(self.p)
        self.assertIn("# Machine probe", md)
        self.assertIn("| item | value |", md)
        self.assertIn("## Findings", md)
        self.assertIn("| info | No 1 GB hugepages reserved", md)
        self.assertIn("UCS C420 M3", md)
        self.assertIn("numa_balancing=0", md)


class MisconfiguredBox(unittest.TestCase):
    """Same box with every known-bad setting from target-hardware.md §2.4/§5."""

    @classmethod
    def setUpClass(cls):
        cls.p = load("e5-4650-4s-bad")
        cls.ids = ids(cls.p)

    def test_numa_balancing_flag(self):
        self.assertIn("numa_balancing_on", self.ids)

    def test_governor_flag(self):
        self.assertIn("governor_not_performance", self.ids)

    def test_cstates_flag(self):
        self.assertIn("cstates_deep", self.ids)

    def test_thp_flag(self):
        self.assertIn("thp_disabled", self.ids)
        self.assertEqual(self.p["kernel"]["thp_enabled"], "never")

    def test_dimm_speed_flag(self):
        self.assertIn("dimm_speed_low", self.ids)
        self.assertEqual(self.p["memory"]["dimm_configured_mts"], [1066])
        speed = [w for w in self.p["warnings"] if w["id"] == "dimm_speed_low"][0]
        self.assertIn("1333", speed["fix"])  # the fix names the BIOS knob result

    def test_mirroring_flag(self):
        self.assertIn("mirroring_suspected", self.ids)
        mem = self.p["memory"]
        self.assertLess(mem["total_gib"], 512)
        self.assertGreaterEqual(mem["dimm_total_bytes"], 1.6 * mem["total_kb"] * 1024)

    def test_flat_distance_flag(self):
        self.assertIn("numa_distance_flat", self.ids)

    def test_restricted_affinity_flags(self):
        # task 056: the kit ran under taskset/numactl/a cgroup: engine shrinks to the allowed nodes
        self.assertEqual(self.p["kernel"]["cpus_allowed"], "0-7,32-39")
        self.assertIn("affinity_restricted", self.ids)
        self.assertIn("mems_restricted", self.ids)

    def test_max_map_count_flag(self):
        self.assertEqual(self.p["kernel"]["max_map_count"], 4096)
        self.assertIn("max_map_count_low", self.ids)

    def test_every_warning_is_actionable(self):
        for w in self.p["warnings"]:
            self.assertIn(w["severity"], ("fail", "warn", "info"))
            self.assertTrue(w["what"])
            self.assertTrue(w["fix"])
            self.assertTrue(w["id"])


class NodeInterleave(unittest.TestCase):
    """BIOS node interleaving / numa=off: 4 sockets, 1 NUMA node, 2 DIMMs per socket."""

    @classmethod
    def setUpClass(cls):
        cls.p = load("e5-4650-interleave")
        cls.ids = ids(cls.p)

    def test_single_node_flagged(self):
        self.assertEqual(self.p["numa"]["nodes"], 1)
        self.assertIn("numa_single_node", self.ids)

    def test_cmdline_flagged(self):
        self.assertIn("cmdline_numa_off", self.ids)

    def test_empty_dimm_slots_flagged(self):
        self.assertIn("dimm_slots_empty", self.ids)
        self.assertEqual(self.p["memory"]["dimms_per_socket"], 2.0)


class ModernDevBox(unittest.TestCase):
    """A single-socket AVX2 box (PCAlina-like): must report, not crash, and not pretend."""

    @classmethod
    def setUpClass(cls):
        cls.p = load("single-node-avx2")
        cls.ids = ids(cls.p)

    def test_newer_than_snb_is_info_only(self):
        self.assertTrue(self.p["isa"]["avx2"])
        self.assertIn("isa_not_snb", self.ids)
        self.assertEqual(self.p["checks"]["blockers"], 0)
        self.assertNotIn("isa_no_avx", self.ids)

    def test_missing_dmidecode_is_info(self):
        self.assertEqual(self.p["memory"]["dimm_count"], 0)
        self.assertIn("dimm_info_missing", self.ids)

    def test_single_socket_is_not_numa_interleave(self):
        self.assertNotIn("numa_single_node", self.ids)


class NoAvxBox(unittest.TestCase):
    """The Athlon (no AVX): blocker, plus sysfs NUMA fallback when numactl is absent."""

    @classmethod
    def setUpClass(cls):
        cls.p = load("athlon-no-avx")
        cls.ids = ids(cls.p)

    def test_blocker(self):
        self.assertIn("isa_no_avx", self.ids)
        self.assertEqual(self.p["checks"]["blockers"], 1)
        blockers = by_severity(self.p, "fail")
        self.assertEqual(len(blockers), 1)
        self.assertIn("SIGILL", blockers[0]["what"])

    def test_sysfs_fallback(self):
        self.assertEqual(self.p["numa"]["source"], "sysfs")
        self.assertEqual(self.p["numa"]["nodes"], 1)
        self.assertEqual(self.p["cpu"]["sockets"], 1)

    def test_no_crash_on_missing_files(self):
        # no dmidecode files, no numactl: every section still exists
        for key in ("cpu", "isa", "numa", "memory", "kernel", "firmware", "disk",
                    "warnings", "checks"):
            self.assertIn(key, self.p)

    def test_emulated_run_is_not_a_blocker(self):
        # kit/run.sh --exec-prefix on this box (test mode): no AVX is expected and must not
        # make the kit exit non-zero, but it is still reported.
        p = probe.build(os.path.join(FIXTURES, "athlon-no-avx"), emulated=True)
        self.assertTrue(p["emulated"])
        self.assertEqual(p["checks"]["blockers"], 0)
        isa = [w for w in p["warnings"] if w["id"] == "isa_no_avx"]
        self.assertEqual(len(isa), 1)
        self.assertEqual(isa[0]["severity"], "info")
        self.assertIn("exec prefix", isa[0]["what"])
        self.assertNotIn("SIGILL", isa[0]["what"])
        # and without the flag the same fixture is still a blocker (native run)
        native = probe.build(os.path.join(FIXTURES, "athlon-no-avx"))
        self.assertEqual(native["checks"]["blockers"], 1)
        self.assertFalse(native["emulated"])


class OutputFiles(unittest.TestCase):
    def test_json_md_status_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            j = os.path.join(tmp, "probe.json")
            md = os.path.join(tmp, "probe.md")
            st = os.path.join(tmp, "probe.status")
            raw = os.path.join(FIXTURES, "e5-4650-4s")
            rc = probe.main(["--raw", raw, "--json", j, "--md", md, "--status", st,
                             "--kit-version", "9.9.9"])
            self.assertEqual(rc, 0)
            data = json.load(open(j))
            self.assertEqual(data["schema"], probe.SCHEMA)
            self.assertEqual(data["kit_version"], "9.9.9")
            self.assertEqual(data["host"]["hostname"], "ucs-c420")
            status = dict(line.split("=", 1) for line in open(st).read().splitlines())
            self.assertIn("warnings", status)
            self.assertEqual(status["warnings"], "0")
            self.assertIn("4x Intel Xeon E5-4650", status["summary"])
            self.assertIn("# Machine probe", open(md).read())

    def test_missing_raw_dir_is_usage_error(self):
        self.assertEqual(probe.main(["--raw", "/nonexistent/kit-fixture"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
