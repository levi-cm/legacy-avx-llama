#!/usr/bin/env python3
"""Fixture tests for kit/lib/sysinfo.py (kit/sysinfo.sh's JSON writer) — no hardware, no root.

Builds raw capture directories from the 4x E5-4650 probe fixture plus the extra files that
kit/sysinfo.sh collects (full dmidecode, EDAC, per-node meminfo, IPMI, lshw, kernel log).
Run: python3 kit/tests/test_sysinfo.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.abspath(os.path.join(HERE, "..", "lib"))
FIXTURES = os.path.join(HERE, "fixtures")
sys.path.insert(0, LIB)

import sysinfo  # noqa: E402

EMPTY_SLOT = """
Handle 0x00F0, DMI type 17, 34 bytes
Memory Device
\tArray Handle: 0x0034
\tSize: No Module Installed
\tLocator: DIMM_P3
\tBank Locator: NODE 3 CHANNEL 3 DIMM 2
\tType: Unknown
\tSerial Number: Not Specified
"""

CACHE_BLOCK = """
Handle 0x0070, DMI type 7, 19 bytes
Cache Information
\tSocket Designation: CPU1 L3
\tInstalled Size: 20 MB
\tSupported SRAM Types:
\t\tUnknown
\t\tSynchronous
\tSystem Type: Unified
"""

SYSTEM_BLOCK = """
Handle 0x0001, DMI type 1, 27 bytes
System Information
\tManufacturer: Cisco Systems Inc
\tProduct Name: UCSC-C420-M3
\tSerial Number: FCH1234ABCD
\tUUID: 12345678-1234-5678-9abc-def012345678
"""

EXTRA = {
    "sysinfo-meta.txt": "date_utc=2026-12-12T18:00:00Z\nuser_is_root=1\nsudo=none\n",
    "repo.txt": "32679f3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n32679f3\n",
    "edac.txt": "\n".join([
        "/sys/devices/system/edac/mc/mc0/mc_name:Sandy Bridge SrcID#0_Ha#0",
        "/sys/devices/system/edac/mc/mc0/size_mb:262144",
        "/sys/devices/system/edac/mc/mc0/ce_count:3",
        "/sys/devices/system/edac/mc/mc0/ue_count:0",
        "/sys/devices/system/edac/mc/mc0/dimm0/dimm_label:CPU_SrcID#0_Ha#0_Chan#0_DIMM#0",
        "/sys/devices/system/edac/mc/mc0/dimm0/dimm_ce_count:3",
        "/sys/devices/system/edac/mc/mc0/dimm0/size:32768",
        "/sys/devices/system/edac/mc/mc1/ce_count:0",
        "/sys/devices/system/edac/mc/mc1/ue_count:0",
    ]) + "\n",
    "node-meminfo.txt": "== node0\nNode 0 MemTotal:       263973404 kB\nNode 0 MemFree:        123456 kB\n"
                        "Node 0 HugePages_Total:     0\n"
                        "node0 hugepages-1048576kB HugePages_1048576kB: nr=0 free=0\n"
                        "== node1\nNode 1 MemTotal:       264241152 kB\n",
    "node-distance.txt": "node0 10 20 20 20\nnode1 20 10 20 20\n",
    "lscpu.json": '{"lscpu": [{"field": "Architecture:", "data": "x86_64"}]}\n',
    "sensors.json": "sensors: not available\n",
    "lsblk.json": '{"blockdevices": [{"name": "sda", "type": "disk", "size": 960197124096, "rota": false}]}\n',
    "lshw.json": '{"id": "ucs-c420", "class": "system", "serial": "FCH1234ABCD",\n'
                 ' "children": [{"id": "bank:0", "class": "memory", "serial": "DIMMSER01"}]}\n',
    "ipmi-sdr.txt": "CPU1 Temp        | 30h | ok  |  3.1 | 45 degrees C\nFAN1             | 40h | ok  | 29.1 | 5400 RPM\n",
    "ipmi-sel.txt": "   1 | 12/01/2026 | 10:00:00 | Memory #0x02 | Correctable ECC | Asserted\n",
    "ipmi-fru.txt": "FRU Device Description : Builtin FRU Device (ID 0)\n Board Serial          : FCH9999XYZ\n",
    "dmesg-hw.txt": "[Fri Dec 12 10:00:00 2026] EDAC sbridge: Seeking for: PCI ID 8086:3ca0\n"
                    "[Fri Dec 12 10:00:01 2026] igb 0000:01:00.0: eth0: (PCIe:5.0Gb/s) 00:25:b5:00:00:1f\n"
                    "[Fri Dec 12 10:00:02 2026] ucs-c420 kernel: nfs server 192.168.1.20 OK\n",
    "dmesg-warn.txt": "",
    "cpuinfo-full.txt": "processor\t: 0\nphysical id\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-4650 0 @ 2.70GHz\n"
                        "microcode\t: 0x71a\n\nprocessor\t: 1\nphysical id\t: 1\n"
                        "model name\t: Intel(R) Xeon(R) CPU E5-4650 0 @ 2.70GHz\nmicrocode\t: 0x71a\n",
    "cpu-vulnerabilities.txt": "/sys/devices/system/cpu/vulnerabilities/meltdown:Mitigation: PTI\n",
    "cpu-freq.txt": "cpuinfo_max_freq=3300000\nintel_pstate_no_turbo=\nsmt_active=1\n",
    "toolchain.txt": "gcc: gcc (Debian 12.2.0-14) 12.2.0\ncmake: cmake version 3.25.1\n",
    "virt.txt": "none\n",
    "lspci.txt": "00:00.0 Host bridge [0600]: Intel Corporation Xeon E5/Core i7 DMI2 [8086:3c00]\n",
}


def make_raw(root=True):
    d = tempfile.mkdtemp(prefix="sysinfo-test-")
    src = os.path.join(FIXTURES, "e5-4650-4s")
    for name in os.listdir(src):
        shutil.copy(os.path.join(src, name), os.path.join(d, name))
    for name, text in EXTRA.items():
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
    rc_lines = ["%s 0" % n for n in EXTRA]
    if root:
        parts = []
        for t in (0, 2, 4, 16, 17):
            with open(os.path.join(src, "dmidecode-%d.txt" % t)) as f:
                parts.append(f.read())
        with open(os.path.join(d, "dmidecode-full.txt"), "w") as f:
            f.write(SYSTEM_BLOCK + "\n".join(parts) + EMPTY_SLOT + CACHE_BLOCK)
        rc_lines.append("dmidecode-full.txt 0")
    else:
        with open(os.path.join(d, "dmidecode-full.txt"), "w") as f:
            f.write("skipped: needs root (run: sudo bash kit/sysinfo.sh)\n")
        rc_lines.append("dmidecode-full.txt skipped-root")
    with open(os.path.join(d, "_rc.txt"), "a") as f:
        f.write("\n".join(rc_lines) + "\n")
    return d


class FullCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = make_raw(root=True)
        cls.doc = sysinfo.build(cls.raw, now="2026-12-12T18:00:00Z")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.raw, ignore_errors=True)

    def test_schema_and_meta(self):
        self.assertEqual(self.doc["schema"], "lavx-sysinfo/1")
        self.assertEqual(self.doc["repo_describe"], "32679f3")
        self.assertTrue(self.doc["ran_as_root"])
        self.assertFalse(self.doc["redacted"])
        json.dumps(self.doc)  # serializable

    def test_ram_configuration(self):
        cfg = self.doc["memory"]["config"]
        s = cfg["summary"]
        self.assertEqual(s["slots_total"], 33)
        self.assertEqual(s["slots_populated"], 32)
        self.assertEqual(s["installed_gib"], 1024.0)
        self.assertEqual(list(s["configured_speeds_mts"]), ["1333"])
        self.assertEqual(s["error_correction"], ["Multi-bit ECC"])
        self.assertEqual(s["slots_reported_by_arrays"], 48)
        self.assertEqual(s["empty_locators"], ["DIMM_P3"])
        self.assertIn("36JSF4G72PZ-1G4E1", s["part_numbers"])
        dimm = cfg["slots"][0]
        self.assertEqual(dimm["locator"], "DIMM_A1")
        self.assertEqual(dimm["rank"], 4)
        self.assertEqual(dimm["serial_number"], "00000000")
        self.assertEqual(dimm["fields"]["Configured Voltage"], "1.5 V")
        self.assertEqual(self.doc["summary"]["dimm_slots"], "32 of 33 populated")
        self.assertEqual(self.doc["board"]["dmi_source"], "dmidecode")

    def test_dmi_lists_and_other_types(self):
        dmi = self.doc["board"]["dmi"]
        self.assertIn("BIOS Information", dmi)
        self.assertIsInstance(dmi["BIOS Information"][0]["Characteristics"], list)
        self.assertIn("PCI is supported", dmi["BIOS Information"][0]["Characteristics"])
        cache = dmi["Cache Information"][0]
        self.assertEqual(cache["Supported SRAM Types"], ["Unknown", "Synchronous"])
        self.assertEqual(cache["System Type"], "Unified")
        self.assertEqual(dmi["System Information"][0]["Product Name"], "UCSC-C420-M3")

    def test_per_node_memory_and_edac(self):
        mem = self.doc["memory"]
        self.assertEqual(mem["per_node"]["node0"]["meminfo_kb"]["MemTotal"], 263973404)
        self.assertEqual(mem["per_node"]["node0"]["meminfo_kb"]["HugePages_Total"], 0)
        self.assertEqual(mem["per_node"]["node0"]["hugepages"]["hugepages-1048576kB"], {"nr": 0, "free": 0})
        self.assertEqual(mem["meminfo_kb"]["MemTotal"], 999292928)
        e = mem["edac"]
        self.assertTrue(e["available"])
        self.assertEqual((e["ce_total"], e["ue_total"]), (3, 0))
        self.assertEqual(e["controllers"]["mc0"]["dimm0"]["dimm_ce_count"], 3)
        self.assertEqual(self.doc["summary"]["ecc_errors"], {"corrected": 3, "uncorrected": 0})

    def test_checks(self):
        ids = {c["id"]: c["severity"] for c in self.doc["checks"]}
        self.assertEqual(ids.get("edac-corrected"), "warn")
        self.assertEqual(ids.get("bmc-events"), "warn")
        self.assertNotIn("not-root", ids)
        self.assertNotIn("edac-uncorrected", ids)

    def test_native_json_and_sensors(self):
        self.assertIsInstance(self.doc["cpu"]["lscpu_json"], dict)
        self.assertIsNone(self.doc["sensors"]["lm_sensors"])
        self.assertEqual(self.doc["availability"]["sensors.json"], "tool not available")
        self.assertEqual(self.doc["storage"]["lsblk"]["blockdevices"][0]["name"], "sda")
        sdr = self.doc["sensors"]["ipmi_sdr"]
        self.assertEqual(sdr[0]["name"], "CPU1 Temp")
        self.assertEqual(sdr[1]["reading"], "5400 RPM")
        self.assertEqual(self.doc["cpu"]["cpuinfo"]["logical_cpus"], 2)
        self.assertEqual(list(self.doc["cpu"]["cpuinfo"]["microcode"]), ["0x71a"])
        self.assertEqual(self.doc["cpu"]["vulnerabilities"]["meltdown"], "Mitigation: PTI")

    def test_raw_kept_verbatim(self):
        self.assertIn("lshw.json", self.doc["raw"])
        self.assertIn("FCH1234ABCD", self.doc["raw"]["lshw.json"])
        self.assertEqual(self.doc["capture_rc"]["edac.txt"], 0)


class Redacted(unittest.TestCase):
    def test_no_secrets_left(self):
        raw = make_raw(root=True)
        try:
            doc = sysinfo.build(raw, redact=True, now="2026-12-12T18:00:00Z")
        finally:
            shutil.rmtree(raw, ignore_errors=True)
        text = json.dumps(doc)
        for secret in ("FCH1234ABCD", "DIMMSER01", "FCH9999XYZ", "ucs-c420", "00:25:b5:00:00:1f",
                       "192.168.1.20", "12345678-1234-5678-9abc-def012345678"):
            self.assertNotIn(secret, text, secret)
        self.assertTrue(doc["redacted"])
        self.assertGreater(sum(doc["redaction_counts"].values()), 0)
        # the facts survive
        self.assertEqual(doc["memory"]["config"]["summary"]["slots_populated"], 32)
        self.assertEqual(doc["memory"]["config"]["slots"][0]["serial_number"], "<redacted>")


class NoRoot(unittest.TestCase):
    def test_falls_back_to_probe_dmi_and_flags_it(self):
        raw = make_raw(root=False)
        try:
            doc = sysinfo.build(raw)
        finally:
            shutil.rmtree(raw, ignore_errors=True)
        self.assertEqual(doc["board"]["dmi_source"], "dmidecode -t 0,1,2,4,16,17")
        self.assertEqual(doc["memory"]["config"]["summary"]["slots_populated"], 32)
        self.assertEqual(doc["availability"]["dmidecode-full.txt"], "skipped (needs root)")
        self.assertIn("not-root", {c["id"] for c in doc["checks"]})

    def test_empty_dir_does_not_crash(self):
        d = tempfile.mkdtemp(prefix="sysinfo-empty-")
        try:
            doc = sysinfo.build(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual(doc["memory"]["config"]["summary"]["slots_total"], 0)
        self.assertIsNone(doc["summary"]["dimm_slots"])
        self.assertIn("edac-missing", {c["id"] for c in doc["checks"]})


class Cli(unittest.TestCase):
    def test_writes_valid_json(self):
        raw = make_raw(root=True)
        out_dir = tempfile.mkdtemp(prefix="sysinfo-out-")
        out = os.path.join(out_dir, "sysinfo.json")
        try:
            self.assertEqual(sysinfo.main(["--raw", raw, "--out", out, "--quiet"]), 0)
            with open(out, encoding="utf-8") as f:
                doc = json.load(f)
            self.assertEqual(doc["schema"], "lavx-sysinfo/1")
            self.assertFalse(os.path.exists(out + ".tmp"))
            self.assertEqual(sysinfo.main(["--raw", os.path.join(out_dir, "missing")]), 2)
            lines = sysinfo.summary_lines(doc)
            self.assertIn("32 of 33 populated", "\n".join(lines))
        finally:
            shutil.rmtree(raw, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
