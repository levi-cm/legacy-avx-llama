"""Round-trip and field-kit input checks (no model files or third-party modules)."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from calibrate import COSTMODEL, SCHEMA, TARGET_JSON, load_json
from kit_calibration import kit_report


HERE = Path(__file__).resolve().parent
TMP = HERE.parents[1] / "tmp"


class CalibrationTests(unittest.TestCase):
    def test_spec_depth_choices_from_report(self):
        # With independent per-position acceptance .70, the measured yield for
        # depths 1..3 is .70, 1.19 and 1.533. Use the same yield at each context.
        self.write("spec-sweep.json", {
            "schema": "kit-spec-sweep/1", "method": "mtp",
            "depths": [{"depth": depth, "accepted_per_verify_step": accepted}
                       for depth, accepted in enumerate((None, 0.7, 1.19, 1.533))],
        })
        result, target = kit_report(self.report, self.prior, SCHEMA)
        choices = result["spec_depth_choices"]["choices"]
        self.assertEqual([(row["context_tokens"], row["depth"]) for row in choices],
                         [(4096, 2), (32768, 1), (131072, 1)])
        self.assertNotIn("spec_depth_choices", target["calibration"])

    def setUp(self):
        TMP.mkdir(exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.report = self.work / "report"
        (self.report / "op-profile").mkdir(parents=True)
        self.prior = load_json(TARGET_JSON)
        self.known = copy.deepcopy(self.prior)
        self.known["memory"].update(bw_local_per_socket_gbps=27.5, bw_total_gbps=110,
                                    single_core_read_gbps=8.5)
        self.known["remote"].update(bw_8thread_one_hop_gbps=5.5, bw_8thread_two_hop_gbps=2.75)
        self.known["sync"]["barrier_us"] = 1.8

        self.probe = {"cpu": {"model": "Intel(R) Xeon(R) CPU E5-4650 0 @ 2.70GHz",
                              "sockets": 4, "cores_per_socket": 8}, "numa": {"nodes": 4}}
        self.write("probe.json", self.probe)
        (self.report / "kit-run.txt").write_text(
            "commit=fixture\nmodel=/models/sample.gguf\nexec_prefix=\n", encoding="utf-8")

        # Probe the cost model's constants with asymmetric samples, and a ring whose
        # node IDs are not in hop order. Decimals stay in GB/s and ns in the kit.
        self.distances = [[10, 30, 20, 20], [30, 10, 20, 20],
                          [20, 20, 10, 30], [20, 20, 30, 10]]
        offsets = (-1.5, -0.5, 0.5, 1.5)
        ids = (0, 2, 4, 6)
        local = [self.known["memory"]["bw_local_per_socket_gbps"] + d for d in offsets]
        single = self.known["memory"]["single_core_read_gbps"]
        near = self.known["remote"]["bw_8thread_one_hop_gbps"]
        far = self.known["remote"]["bw_8thread_two_hop_gbps"]
        self.tune = {
            "schema": 2, "mode": "quick", "config": {"sysfs_root": "/sys"},
            "host": {"flags_ok": True}, "placement": {"mbind": "ok"},
            "topology": {"nodes": [{"id": node} for node in ids], "packages": 4, "cores": 32,
                         "distance_known": True, "distance": self.distances},
            "bw_gbs": {"local": [{"node": node, "results": [{"threads": 1, "read": single + d},
                                                            {"threads": 8, "read": bw}]}
                                 for node, d, bw in zip(ids, offsets, local)],
                       "matrix_threads": [8] * 4,
                       "matrix": [[{10: local[i], 20: near + offsets[i] / 2,
                                    30: far + offsets[i] / 2}[distance] for distance in row]
                                  for i, row in enumerate(self.distances)]},
            "selftest": {"read_reduce": "ok", "barrier_rounds": "ok"},
            "barrier_ns": {"hier": {"points": [
                {"nodes": 4, "threads": 32, "threads_per_core": 1, "rounds": 2000,
                 "ns_per_round": self.known["sync"]["barrier_us"] * 1000},
                {"nodes": 4, "threads": 64, "threads_per_core": 2, "rounds": 2000, "ns_per_round": 2400},
            ]}},
        }
        self.write("profile.json", self.tune)

    def write(self, name, data):
        (self.report / name).write_text(json.dumps(data), encoding="utf-8")

    def write_run(self, name, rows, *, batch=1, fake=False, recorded=30, generated_utc=None):
        barrier = name.rsplit("-", 1)[-1]
        self.write(f"op-profile/{name}.json", {
            "schema": SCHEMA, "generated_utc": generated_utc,
            "build": {"threads": 32, "barrier": {"mode": barrier, "groups": 4 if barrier == "hier" else 1},
                      "numa": {"nodes": 4, "replicas_fake": fake}},
            "graphs": {"batch": batch, "recorded": recorded}, "by_op": rows,
        })

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(HERE / "calibrate.py"), str(self.report), *map(str, args)],
                              capture_output=True, encoding="utf-8", timeout=60)

    def budget(self, target):
        output = subprocess.check_output([sys.executable, "-B", COSTMODEL, "--target", str(target), "--m1-budget"],
                                         encoding="utf-8", timeout=60)
        return json.loads(output)

    def test_round_trip_from_m1_model(self):
        truth = self.work / "known.json"
        truth.write_text(json.dumps(self.known), encoding="utf-8")
        budget = self.budget(truth)
        tg = budget["dsv41"]["tg"][0]
        by_component = {row["key"]: row for row in tg["components"]}
        rows = []
        for op, key, count in (("MUL_MAT", "attn", 200), ("MUL_MAT_ID", "experts", 120)):
            component = by_component[key]
            self.assertEqual(component["bound"], "DRAM")
            rows.append({"op": op, "nodes_per_token": count,
                         "weight_gb_per_token": component["logical_bytes"] / 1e9,
                         "wall_ms_per_token": component["ms"],
                         "sync_ms_per_token": tg["sync_ms"] * count / tg["barriers"]})
        self.write_run("real-replicate-hier", rows)

        # A second run with a different wall span keeps its own rate and residual.
        flat = [dict(row, wall_ms_per_token=row["wall_ms_per_token"] + 2.0) for row in rows]
        self.write_run("real-distribute-flat", flat)
        output = self.work / "calibrated.json"
        result = self.run_cli("--json", "--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        comparison = json.loads(result.stdout)
        fitted = load_json(output)
        self.assertEqual(len(comparison["constants"]), 6)
        for section in ("memory", "remote", "sync"):
            self.assertEqual(fitted[section], self.known[section])
        self.assertEqual(self.budget(output), budget)
        for row in comparison["runs"]["real-replicate-hier"]["rows"]:
            self.assertAlmostEqual(row["residual_ms"], 0, delta=1e-9)
            self.assertAlmostEqual(row["gap_residual_ms"], 0, delta=1e-9)
            self.assertAlmostEqual(row["effective_gbps"], 110, delta=1e-9)
        for row in comparison["runs"]["real-distribute-flat"]["rows"]:
            self.assertAlmostEqual(row["residual_ms"], 2.0, delta=1e-9)
            self.assertIsNone(row["gap_residual_ms"])
        self.assertEqual(set(fitted["calibration"]["op_rates"]), {"real-replicate-hier", "real-distribute-flat"})
        self.assertEqual(fitted["calibration"]["model"], "sample.gguf")
        before = output.read_bytes()
        self.assertEqual(self.run_cli("--output", output).returncode, 2)
        self.assertEqual(output.read_bytes(), before)

    def test_incomplete_or_unbound_samples_keep_priors(self):
        for problem in ("missing", "unbound", "unknown hops", "insufficient threads"):
            with self.subTest(problem=problem):
                tune = copy.deepcopy(self.tune)
                if problem == "missing":
                    tune.pop("bw_gbs")
                elif problem == "unbound":
                    tune["placement"]["mbind"] = "partial"
                elif problem == "unknown hops":
                    tune["topology"]["distance_known"] = False
                else:
                    tune["bw_gbs"]["matrix_threads"] = [4] * 4
                self.write("profile.json", tune)
                result, target = kit_report(self.report, self.prior, SCHEMA)
                self.assertEqual(target["remote"], self.prior["remote"])
                self.assertIn("remote.bw_8thread_one_hop_gbps", result["retained"])
                self.assertEqual(target["sync"]["barrier_us"], 1.8)

    def test_matrix_diagonal_fallback_and_v1(self):
        self.tune["schema"] = 1
        self.tune["bw_gbs"]["local"].pop()
        self.write("profile.json", self.tune)
        _, target = kit_report(self.report, self.prior, SCHEMA)
        self.assertEqual(target["memory"]["bw_total_gbps"], 110)
        self.assertEqual(target["memory"]["single_core_read_gbps"], self.prior["memory"]["single_core_read_gbps"])

    def test_empty_batched_fake_and_tiny_runs_have_no_exported_rates(self):
        row = {"op": "MUL_MAT", "weight_gb_per_token": 0.0, "nodes_per_token": 1,
               "wall_ms_per_token": 0.0, "sync_ms_per_token": 0.0}
        self.write_run("real-replicate-hier", [row], fake=True)
        self.write_run("real-replicate-flat", [row], recorded=0)
        self.write_run("real-distribute-flat", [row], batch=8)
        self.write_run("real-distribute-hier", [row])
        self.write_run("tiny-replicate-flat", [dict(row, wall_ms_per_token=1)])
        result, target = kit_report(self.report, self.prior, SCHEMA)
        self.assertEqual(sum("skipped" in run for run in result["runs"].values()), 3)
        self.assertEqual(target["calibration"]["op_rates"], {})

    def test_emulated_summary_and_dev_tune_cannot_write_target(self):
        # Heading pattern used by the rendered #65 rehearsal report.
        (self.report / "REPORT.md").write_text(
            "> **TEST MODE**: this run executed the built binaries through `qemu-x86_64 -cpu SandyBridge`.\n"
            "\n### `real-distribute-flat`\n\n### `tiny-replicate-hier`\n", encoding="utf-8")
        result, target = kit_report(self.report, self.prior, SCHEMA)
        self.assertEqual(result["diagnostics"], ["emulated field-kit run"])
        self.assertEqual(result["summary_only_runs"], ["real-distribute-flat", "tiny-replicate-hier"])
        self.assertEqual(target["calibration"]["constants"], {})
        (self.report / "REPORT.md").unlink()
        for mode, root in (("dev", "/sys"), ("quick", "/tmp/sysfs-fixture")):
            with self.subTest(mode=mode, root=root):
                self.tune["mode"] = mode
                self.tune["config"]["sysfs_root"] = root
                self.write("profile.json", self.tune)
                output = self.work / "blocked.json"
                run = self.run_cli("--output", output)
                self.assertEqual(run.returncode, 2)
                self.assertIn("does not establish a native quick tune", run.stderr)
                self.assertFalse(output.exists())

    def test_artifacts_from_old_runs_do_not_calibrate(self):
        with (self.report / "kit-run.txt").open("a", encoding="utf-8") as meta:
            meta.write("started_epoch=1797004800\n")
        self.tune["timestamp"] = "2026-12-10T00:00:00Z"
        self.write("profile.json", self.tune)
        self.write_run("real-replicate-hier", [], generated_utc=self.tune["timestamp"])
        result, target = kit_report(self.report, self.prior, SCHEMA)
        self.assertEqual(result["notes"], ["profile.json predates this kit run"])
        self.assertEqual(result["runs"]["real-replicate-hier"]["skipped"], "op profile predates this kit run")
        self.assertEqual(target["calibration"]["constants"], {})
        self.assertEqual(target["calibration"]["op_rates"], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
