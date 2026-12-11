#!/usr/bin/env python3
"""Tests for kit/lib/report.py: redaction (default) and REPORT.md rendering.

Builds a synthetic report/ tree from the 4-socket fixture (including a dmidecode dump with
serial numbers, a log line with host name/private IP/MAC and a generated API key) and checks
that the archive-ready output contains none of it.
Run: python3 kit/tests/test_report.py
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

import probe  # noqa: E402
import report  # noqa: E402

API_KEY = "0123456789abcdef" * 4
HOST = "ucs-c420"
LAN_IP = "10.20.30.40"
MAC = "00:1b:21:aa:bb:cc"

STATUS = """01\tprobe\tWARN\t4\t4 NUMA nodes, 32 DIMMs @ 1066 MT/s, 6 warnings
02\tdeps\tOK\t38\tapt deps installed
03\tbuild\tOK\t812\t8 binaries in build-kit/bin
04\tscan\tOK\t41\t8 binaries clean
05\ttests\tOK\t322\ttest-quantize-fns + 11 op types vs reference
06\ttune\tNA\t0\tllama-snb-tune not available in this version
07\tbench\tSKIP\t0\tno --model given
08\tserver\tOK\t0\tAPI key generated (kit/server.env, mode 600)
09\treport\tOK\t1\treport/REPORT.md
"""


def make_tree(tmp, fixture="e5-4650-4s-bad"):
    out = os.path.join(tmp, "report")
    os.makedirs(os.path.join(out, "logs"))
    os.makedirs(os.path.join(out, "bench"))
    os.makedirs(os.path.join(out, "probe", "raw"))
    raw = os.path.join(FIXTURES, fixture)
    probe.main(["--raw", raw, "--json", os.path.join(out, "probe.json"),
                "--md", os.path.join(out, "probe.md"),
                "--status", os.path.join(out, "probe.status"),
                "--kit-version", "0.1.0"])
    shutil.copy(os.path.join(raw, "dmidecode-17.txt"),
                os.path.join(out, "probe", "raw", "dmidecode-17.txt"))
    with open(os.path.join(out, "status.tsv"), "w") as f:
        f.write(STATUS)
    with open(os.path.join(out, "kit-run.txt"), "w") as f:
        f.write("kit_version=0.1.0\nstarted_epoch=%d\n" % 1765000000)
    with open(os.path.join(out, "logs", "01-probe.log"), "w") as f:
        f.write("$ lscpu > probe/raw/lscpu.txt\n  [rc=0]\n"
                "Linux %s 6.12.0-1-amd64 #1 SMP x86_64 GNU/Linux\n"
                "hostname: %s\nlan: %s mac %s\nSerial Number: FCH1945V0AB\n"
                % (HOST, HOST, LAN_IP, MAC))
    with open(os.path.join(out, "bench", "default.md"), "w") as f:
        f.write("| model | threads | test | t/s |\n|---|---|---|---|\n"
                "| tiny | 2 | pp64 | 120.00 |\n")
    with open(os.path.join(out, "server.env"), "w") as f:
        f.write("LLAMA_HOST=%s\nLLAMA_API_KEY=%s\n" % (LAN_IP, API_KEY))
    with open(os.path.join(out, "server.md"), "w") as f:
        f.write("- Bind: `%s`:8080\n- Start: `bash kit/serve.sh /models/m.gguf`\n" % LAN_IP)
    return out


def read(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def run_report(out, env_file, redact=True):
    args = ["--out", out, "--status", os.path.join(out, "status.tsv"),
            "--probe", os.path.join(out, "probe.json"), "--commit", "abc1234",
            "--kit-version", "0.1.0", "--env-file", env_file]
    args.append("--redact" if redact else "--no-redact")
    return report.main(args)


class Redaction(unittest.TestCase):
    def test_default_redaction_removes_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            env = os.path.join(out, "server.env")
            self.assertEqual(run_report(out, env), 0)
            text = read(os.path.join(out, "REPORT.md"))
            for secret in (HOST, LAN_IP, MAC, API_KEY, "FCH1945V0AB"):
                self.assertNotIn(secret, text, "leaked %r into REPORT.md" % secret)
            self.assertIn("<host>", text)
            self.assertIn("<ip>", text)
            self.assertIn("# Field kit report: <host>", text)

    def test_redaction_covers_raw_files_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            for rel in ("logs/01-probe.log", "probe/raw/dmidecode-17.txt",
                        "server.env", "server.md", "probe.json"):
                text = read(os.path.join(out, rel))
                for secret in (HOST, LAN_IP, MAC, API_KEY, "FCH1945V0AB"):
                    self.assertNotIn(secret, text, "leaked %r into %s" % (secret, rel))
            raw = read(os.path.join(out, "probe/raw/dmidecode-17.txt"))
            self.assertIn("Serial Number: <redacted>", raw)
            self.assertIn("Asset Tag: <redacted>", raw)

    def test_redaction_counts_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            counts = json.loads(read(os.path.join(out, "redaction.json")))
            self.assertGreaterEqual(counts.get("serial", 0), 32)
            self.assertGreaterEqual(counts.get("hostname", 0), 1)
            self.assertGreaterEqual(counts.get("ipv4", 0), 1)
            self.assertGreaterEqual(counts.get("mac", 0), 1)
            self.assertGreaterEqual(counts.get("api-key", 0), 1)
            self.assertIn("Redaction", read(os.path.join(out, "REPORT.md")))

    def test_no_redact_keeps_values_and_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"), redact=False)
            text = read(os.path.join(out, "REPORT.md"))
            self.assertIn(HOST, text)
            self.assertIn("Redaction was disabled", text)
            self.assertFalse(os.path.exists(os.path.join(out, "redaction.json")))

    def test_public_ip_and_versions_are_kept(self):
        """Only private ranges + the box's own address are scrubbed, not firmware versions."""
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            text = read(os.path.join(out, "REPORT.md"))
            self.assertIn("C420.2.0.1.0.101320241625", text)  # BIOS version intact
            self.assertIn("6.12.0-1-amd64", text)


class Rendering(unittest.TestCase):
    def test_sections_and_stage_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            text = read(os.path.join(out, "REPORT.md"))
            for heading in ("## 1. Machine", "## 2. Findings", "## 3. Stages",
                            "## 6. Benchmarks", "## 7. Server configuration",
                            "## 8. Files", "## 10. Redaction",
                            "## 11. How to run the server"):
                self.assertIn(heading, text)
            self.assertIn("| 03 | build | OK | 13m 32s |", text)
            self.assertIn("overall: **OK with warnings**", text)
            self.assertIn("## 2. Findings", text)
            self.assertIn("Mirroring", text)
            self.assertIn("numa_balancing", text)

    def test_missing_probe_and_status_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "report")
            os.makedirs(out)
            args = ["--out", out, "--probe", os.path.join(out, "nope.json"),
                    "--status", os.path.join(out, "nope.tsv"), "--kit-version", "0.1.0"]
            self.assertEqual(report.main(args), 0)
            text = read(os.path.join(out, "REPORT.md"))
            self.assertIn("the probe stage did not run", text)
            self.assertIn("No stage results were recorded", text)

    def test_unknown_out_dir_is_usage_error(self):
        self.assertEqual(report.main(["--out", "/nonexistent/report-xyz"]), 2)

    def test_numa_checks_collected(self):
        # task 056: NUMA-CHECK lines from any log under report/ end up in one deduplicated table
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            with open(os.path.join(out, "numa-check.log"), "w") as f:
                f.write("load ...\n"
                        "NUMA-CHECK OK threads: --numa replicate, 32 thread(s) on node(s) 0,1,2,3 of 4\n"
                        "NUMA-CHECK FAIL placement: 3 region(s) checked, mbind failed 1; sampled 24 page(s)\n")
            os.makedirs(os.path.join(out, "op-profile"))
            with open(os.path.join(out, "op-profile", "tiny-replicate-hier.log"), "w") as f:
                f.write("NUMA-CHECK FAIL placement: 5 region(s) checked, mbind failed 2; sampled 40 page(s)\n")
            run_report(out, os.path.join(out, "server.env"))
            text = read(os.path.join(out, "REPORT.md"))
            self.assertIn("### NUMA self-checks", text)
            self.assertIn("1 FAIL, 1 OK", text)  # the two FAIL placement lines differ only in numbers
            self.assertIn("op-profile/tiny-replicate-hier.log", text)
            self.assertLess(text.index("| **FAIL** | placement"), text.index("| OK | threads"))

    def test_no_numa_checks_is_stated(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            self.assertIn("No `NUMA-CHECK` lines", read(os.path.join(out, "REPORT.md")))

    def test_tune_absent_is_stated(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            self.assertIn("did not produce a profile",
                          read(os.path.join(out, "REPORT.md")))

    def test_exec_prefix_is_marked_as_test_mode(self):
        """--exec-prefix runs: REPORT.md must say the numbers are emulated, and the
        prefix itself is kept (it contains no host name)."""
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            with open(os.path.join(out, "kit-run.txt"), "w") as f:
                f.write("kit_version=0.1.0\nstarted_epoch=%d\n"
                        "exec_prefix=qemu-x86_64 -cpu SandyBridge\n" % 1765000000)
            self.assertEqual(run_report(out, os.path.join(out, "server.env")), 0)
            text = read(os.path.join(out, "REPORT.md"))
            self.assertIn("TEST MODE", text)
            self.assertIn("qemu-x86_64 -cpu SandyBridge", text)
            self.assertIn("not from this machine's CPU", text)

    def test_no_exec_prefix_has_no_test_mode_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = make_tree(tmp)
            run_report(out, os.path.join(out, "server.env"))
            self.assertNotIn("TEST MODE", read(os.path.join(out, "REPORT.md")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
