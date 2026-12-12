#!/usr/bin/env python3
"""Compare a field-kit report or a single ggml-cpu profile with the target cost model.

    python tools/costmodel/calibrate.py report --output measured-target.json
    python tools/costmodel.py --target measured-target.json --m1-budget

The profile comes from a real run on the target box:

    GGML_CPU_PROFILE=1 LLAMA_PROFILE_OUT=report/op-profile/real-distribute-hier \\
        llama-cli -m model.gguf -t 32 -n 32 -c 2048 --temp 0 -st --numa distribute

It holds, per token of the decode graph: how many nodes of each (op, weight type, layer role)
ran, the bytes of weights they actually read, and where the time went (node wall, barrier/idle,
straggler). This script turns that into the numbers the cost model is built on:

  * per op: measured bytes/token and ms/token vs the modelled `bytes / (nodes x per-node BW)`
    plus one barrier per node;
  * the effective per-node read bandwidth the run achieved (measured GB/token over the memory
    part of the token), next to the 30 GB/s the model assumes;
  * the measured barrier/idle gap per node next to `sync.barrier_us`;
  * with `--model`, the measured bytes per layer role next to `tools/costmodel.py`'s per-component
    bytes for the same model/profile (that is the cross-check for the model's weight inventory).

The directory workflow uses independent tune probes for hardware constants. It reports per-op
logical read rates and timing residuals for each decode run. Dev and emulated reports are
structure checks (D30).

    python tools/costmodel/calibrate.py report/op-profile/real-distribute-hier.json \\
        --model dsv41 --profile-key d26 --ctx 131072
    python tools/costmodel/calibrate.py --selftest

Stdlib only, like tools/costmodel.py.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from kit_calibration import kit_report

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
COSTMODEL = os.path.join(ROOT, "tools", "costmodel.py")
TARGET_JSON = os.path.join(HERE, "target.json")
SCHEMA = "ggml-cpu-op-profile/1"

# profile layer roles -> cost model component classes ("cls" in costmodel.py --json)
ROLE_TO_CLS = {
    "attn":    ["attn", "compressor"],
    "ffn":     ["dense_ffn"],
    "experts": ["experts"],
    "shared":  ["shared"],
    "router":  ["gate"],
    "indexer": ["indexer", "indexer_w"],
    "engram":  ["engram", "engram_wkv", "engram_table", "engram_rows"],
    "mhc":     ["mhc"],
    "head":    ["head", "embed"],
    "other":   ["misc"],
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def human_bytes(n):
    n = float(n or 0)
    if n >= 1e9:
        return "%.2f GB" % (n / 1e9)
    return "%.1f MB" % (n / 1e6)


def fmt_table(header, rows):
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    out = ["| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(header)) + " |",
           "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + " |")
    return out


def directory_report(args):
    prior = load_json(args.target)
    result, target = kit_report(args.profile, prior, SCHEMA)
    if args.output:
        if result["diagnostics"]:
            raise ValueError("structure only: " + ", ".join(result["diagnostics"]))
        if not (result["constants"] or target["calibration"]["op_rates"]):
            raise ValueError("report contains no usable calibration measurements")
        # A new file keeps the shipped target and all original kit evidence intact.
        data = json.dumps(target, indent=2, allow_nan=False) + "\n"
        with Path(args.output).open("x", encoding="utf-8") as f:
            f.write(data)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if result["diagnostics"]:
        print("Structure only: " + ", ".join(result["diagnostics"]))
    for note in result["notes"]:
        print(note)
    if result.get("spec_depth_choices"):
        spec = result["spec_depth_choices"]
        print(f"\nModeled {spec['method']} depth by context ({spec['model']} {spec['profile']}, "
              "using the short-prompt verification yield):")
        print("\n".join(fmt_table(["Context", "Depth (0 = off)", "Modeled tokens/s", "Vs baseline"], [
            [f"{row['context_tokens'] // 1024}K", row["depth"],
             f"{row['modeled_tokens_per_second']:.2f}", f"{row['speedup_vs_baseline']:.3f}x"]
            for row in spec["choices"]])))
    if result["constants"]:
        print("\n".join(fmt_table(["target constant", "prior", "fitted"], [
            [key, f"{v['prior']:.5g}", f"{v['fitted']:.5g}"]
            for key, v in result["constants"].items()])))
    if result["retained"]:
        print("Prior constants without matching measurements: " + ", ".join(result["retained"]))
    if any(run["rows"] for run in result["runs"].values()):
        print("\nPer decode graph. The read model assumes all logical bytes stream locally. "
              "Barrier/idle gaps overlap node spans.")
    for name in result["summary_only_runs"]:
        print(f"{name} appears in REPORT.md without the raw op profile")
    for name, run in result["runs"].items():
        print(f"\n{name}: {run['graphs']} graphs, {run['threads']} threads, "
              f"{run['nodes']} NUMA nodes, {run['barrier']} barrier")
        if run.get("skipped"):
            print(run["skipped"])
        if run["rows"]:
            def cell(value, spec):
                return "-" if value is None else format(value, spec)

            print("\n".join(fmt_table(
                ["op", "prior read ms", "fitted read ms", "span ms", "span residual ms",
                 "logical GB/s", "span us/node", "gap ms", "model barrier ms", "gap residual ms"],
                [[r["op"], f"{r['prior_ms']:.4f}", f"{r['model_ms']:.4f}",
                  f"{r['measured_ms']:.4f}", f"{r['residual_ms']:+.4f}",
                  cell(r["effective_gbps"], ".3f"), cell(r["us_per_node"], ".3f"),
                  f"{r['measured_gap_ms']:.4f}", cell(r["model_barrier_ms"], ".4f"),
                  cell(r["gap_residual_ms"], "+.4f")]
                 for r in run["rows"]])))
    if args.output:
        print(f"Calibrated target written to {args.output}")


def by_cls(model_json):
    """Cost model components summed per class (attn, experts, shared, ...), bytes."""
    out = {}
    for comp in model_json.get("components") or []:
        cls = comp.get("cls") or comp.get("key")
        out[cls] = out.get(cls, 0.0) + float(comp.get("bytes") or 0.0)
    return out


def evaluate(prof, target, nodes, bw, barrier_us, model_json=None, model_key="", profile_key=""):
    """The whole measurement vs model comparison as one dict (used by main() and --selftest)."""
    build = prof.get("build") or {}
    totals = prof.get("totals") or {}

    wall_ms = float(totals.get("wall_ms_per_token") or 0.0)
    sync_ms = float(totals.get("sync_ms_per_token") or 0.0)
    node_ms = float(totals.get("node_ms_per_token") or 0.0)
    weight_gb = float(totals.get("weight_gb_per_token") or 0.0)
    traffic_gb = float(totals.get("traffic_gb_per_token") or 0.0)
    nodes_pt = float(totals.get("nodes_per_token") or 0.0)
    mem_ms = max(wall_ms - sync_ms, 0.0)

    eff_gbps = (weight_gb / mem_ms * 1000.0 / nodes) if mem_ms > 0 else 0.0
    eff_gbps_total = (weight_gb / wall_ms * 1000.0 / nodes) if wall_ms > 0 else 0.0
    gap_us = (sync_ms * 1000.0 / nodes_pt) if nodes_pt > 0 else 0.0

    ops = []
    for row in prof.get("by_op") or []:
        count = float(row.get("nodes_per_token") or 0.0)
        gb = float(row.get("weight_gb_per_token") or 0.0)
        ms = float(row.get("wall_ms_per_token") or 0.0)
        sync = float(row.get("sync_ms_per_token") or 0.0)
        modelled_ms = gb / (nodes * bw) * 1000.0 + count * barrier_us / 1000.0
        ops.append({
            "op": row.get("op"),
            "nodes_per_token": count,
            "weight_gb_per_token": gb,
            "measured_ms": ms,
            "of_which_sync_ms": sync,
            "modelled_ms": modelled_ms,
            "measured_eff_gbps_per_node":
                (gb / max(ms - sync, 1e-9) * 1000.0 / nodes) if gb > 0 else 0.0,
            "ratio": (ms / modelled_ms) if modelled_ms > 0 else 0.0,
        })
    ops.sort(key=lambda r: -r["measured_ms"])
    modelled_total = sum(r["modelled_ms"] for r in ops)

    role_cmp = []
    model_gb_total = 0.0
    if model_json is not None:
        comp_cls = by_cls(model_json)
        meas = {}
        for row in prof.get("by_role") or []:
            meas[row.get("role", "other")] = {
                "gb": float(row.get("weight_gb_per_token") or 0.0),
                "ms": float(row.get("wall_ms_per_token") or 0.0),
                "nodes": float(row.get("nodes_per_token") or 0.0),
            }
        for role, info in sorted(meas.items(), key=lambda kv: -kv[1]["gb"]):
            keys = ROLE_TO_CLS.get(role, [])
            model_gb = sum(comp_cls.get(k, 0.0) for k in keys) / 1e9
            model_gb_total += model_gb
            delta = ((info["gb"] - model_gb) / model_gb * 100.0) if model_gb > 0 else 0.0
            role_cmp.append({
                "role": role,
                "measured_gb_per_token": info["gb"],
                "modelled_gb_per_token": model_gb,
                "delta_pct": delta,
                "measured_ms_per_token": info["ms"],
            })

    return {
        "schema": prof.get("schema"),
        "build": {
            "threads": build.get("threads"),
            "barrier": build.get("barrier"),
            "numa": build.get("numa"),
            "isa": build.get("isa"),
            "layouts": build.get("layouts"),
            "repack_types": build.get("repack_types"),
        },
        "graphs": prof.get("graphs") or {},
        "measured": {
            "tokens": float(totals.get("tokens") or 0.0),
            "wall_ms_per_token": wall_ms,
            "node_ms_per_token": node_ms,
            "sync_ms_per_token": sync_ms,
            "sync_share": totals.get("sync_share"),
            "weight_gb_per_token": weight_gb,
            "traffic_gb_per_token": traffic_gb,
            "nodes_per_token": nodes_pt,
        },
        "model": {
            "key": model_key,
            "profile": profile_key,
            "nodes": nodes,
            "per_node_gbs": bw,
            "barrier_us": barrier_us,
            "modelled_ms_per_token": modelled_total,
            "measured_over_modelled": (wall_ms / modelled_total) if modelled_total > 0 else 0.0,
            "modelled_weight_gb_per_token": model_gb_total,
        },
        "effective": {
            "per_node_gbps": eff_gbps,
            "per_node_gbps_incl_sync": eff_gbps_total,
            "pct_of_modelled_bw": (eff_gbps / bw * 100.0) if bw > 0 else 0.0,
            "barrier_gap_us_per_node": gap_us,
            "barrier_pct_of_modelled": (gap_us / barrier_us * 100.0) if barrier_us > 0 else 0.0,
        },
        "by_op": ops,
        "by_role_vs_model": role_cmp,
    }


def modelled_components(model_key, profile_key, ctx, extra_args, target_path):
    cmd = [sys.executable, COSTMODEL, "--model", model_key, "--json", "--target", target_path]
    if profile_key:
        cmd += ["--profile", profile_key]
    if ctx:
        cmd += ["--ctx", str(int(ctx))]
    cmd += list(extra_args or [])
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit("calibrate: could not run the cost model (%s): %s" % (" ".join(cmd), exc))
    if res.returncode != 0:
        raise SystemExit("calibrate: cost model failed (exit %d):\n%s"
                         % (res.returncode, (res.stderr or "").strip()[:2000]))
    try:
        return json.loads(res.stdout)
    except ValueError as exc:
        raise SystemExit("calibrate: cost model output is not JSON: %s" % exc)


def report_text(result, args, nodes_from_profile):
    build = result["build"]
    graphs = result["graphs"]
    meas = result["measured"]
    mod = result["model"]
    eff = result["effective"]
    barrier = build.get("barrier") or {}
    numa = build.get("numa") or {}

    lines = ["== ggml-cpu op profile: %s ==" % args.profile]
    lines.append("  decode graphs recorded %s, warm-up skipped %s, batch %s"
                 % (graphs.get("recorded"), graphs.get("skipped_warmup"), graphs.get("batch")))
    lines.append("  build: %s threads, barrier %s/%s groups, NUMA nodes %s, replicas %s%s"
                 % (build.get("threads"), barrier.get("mode"), barrier.get("groups"),
                    numa.get("nodes"), numa.get("replicas"),
                    " (fake)" if numa.get("replicas_fake") else ""))
    layouts = ", ".join("%s %s" % (l.get("name"), human_bytes(l.get("bytes")))
                        for l in (build.get("layouts") or []))
    if layouts:
        lines.append("  weight layouts: %s" % layouts)
    repack = ", ".join("%s %s" % (r.get("type"), human_bytes(r.get("bytes")))
                       for r in (build.get("repack_types") or []))
    if repack:
        lines.append("  repacked types: %s" % repack)
    lines.append("")
    lines.append("  per token: %.3f ms wall = %.3f ms node spans + %.3f ms barrier/idle (%.1f %%), "
                 "%.1f nodes, %.3f GB weights (%.3f GB traffic)"
                 % (meas["wall_ms_per_token"], meas["node_ms_per_token"],
                    meas["sync_ms_per_token"],
                    100.0 * (meas["sync_ms_per_token"] / meas["wall_ms_per_token"]
                             if meas["wall_ms_per_token"] else 0.0),
                    meas["nodes_per_token"], meas["weight_gb_per_token"],
                    meas["traffic_gb_per_token"]))
    lines.append("")

    lines.append("  measured vs modelled per op (model: %d nodes x %.1f GB/s/node, %.2f us per barrier)"
                 % (mod["nodes"], mod["per_node_gbs"], mod["barrier_us"]))
    if nodes_from_profile:
        lines.append("    (node count from the profile%s; override with --nodes / --bw-gbs)"
                     % ("" if mod["nodes"] > 1 else
                        ": this run used a single NUMA node, so the model below is a same-box "
                        "comparison, not the 4-node target"))
    rows = []
    for r in result["by_op"][:15]:
        rows.append([
            r["op"],
            "%.1f" % r["nodes_per_token"],
            "%.4f" % r["weight_gb_per_token"],
            "%.3f" % r["measured_ms"],
            "%.3f" % r["of_which_sync_ms"],
            "%.3f" % r["modelled_ms"],
            "x%.2f" % r["ratio"] if r["ratio"] else "-",
            "%.1f" % r["measured_eff_gbps_per_node"] if r["weight_gb_per_token"] > 0 else "-",
        ])
    rows.append(["**total**", "%.1f" % meas["nodes_per_token"],
                 "%.4f" % meas["weight_gb_per_token"], "%.3f" % meas["wall_ms_per_token"],
                 "%.3f" % meas["sync_ms_per_token"], "%.3f" % mod["modelled_ms_per_token"],
                 "x%.2f" % mod["measured_over_modelled"] if mod["modelled_ms_per_token"] else "-", ""])
    lines += ["  " + line for line in fmt_table(
        ["op", "nodes", "GB/token", "meas ms", "sync ms", "modelled ms", "meas/model",
         "eff GB/s/node"], rows)]
    lines.append("")

    lines.append("  effective per-node read bandwidth: %.2f GB/s over the memory part of the token "
                 "(%.2f GB/s over the whole token)"
                 % (eff["per_node_gbps"], eff["per_node_gbps_incl_sync"]))
    lines.append("    = %.1f %% of the %.1f GB/s the model assumes; the token reads %.3f GB of "
                 "weights on %d node(s)"
                 % (eff["pct_of_modelled_bw"], mod["per_node_gbs"],
                    meas["weight_gb_per_token"], mod["nodes"]))
    lines.append("  measured barrier/idle gap: %.3f us per node (model: %.2f us, %.0f %%)"
                 % (eff["barrier_gap_us_per_node"], mod["barrier_us"],
                    eff["barrier_pct_of_modelled"]))
    lines.append("")

    if result["by_role_vs_model"]:
        lines.append("  measured weight bytes per layer role vs tools/costmodel.py (%s, profile %s, "
                     "ctx %d)" % (args.model, args.profile_key or "default", args.ctx or 8192))
        rows = [[r["role"], "%.4f" % r["measured_gb_per_token"],
                 "%.4f" % r["modelled_gb_per_token"], "%+.1f %%" % r["delta_pct"]]
                for r in result["by_role_vs_model"]]
        lines += ["  " + line for line in fmt_table(
            ["role", "measured GB/token", "modelled GB/token", "delta"], rows)]
        tiny = (meas["weight_gb_per_token"] > 0 and
                meas["weight_gb_per_token"] < 0.1 * max(mod["modelled_weight_gb_per_token"], 1e-9))
        if tiny:
            lines.append("  !! the profile reads %.3f GB/token, the model %.1f GB/token: this profile "
                         "is a tiny/dev model, so the deltas above are a FORMAT CHECK, not a "
                         "calibration (D30)." % (meas["weight_gb_per_token"],
                                                 mod["modelled_weight_gb_per_token"]))
        lines.append("  (the model's attention class includes the KV / indexer scan reads, which are")
        lines.append("   not weight reads, so a measured-vs-modelled delta on `attn`/`indexer` is "
                     "expected)")
        lines.append("")

    lines.append("  Use the full native field-kit report directory to fit target constants from "
                 "its bandwidth and barrier microbenchmarks.")
    return lines


def selftest():
    """Numeric self-check of the measured-vs-modelled math (no profile file needed)."""
    checks = []

    def check(name, got, want, tol=1e-9):
        ok = abs(got - want) <= tol or (want != 0 and abs(got - want) / abs(want) <= tol)
        checks.append((name, got, want, ok))

    prof = {
        "schema": SCHEMA,
        "build": {"threads": 32, "barrier": {"mode": "hier", "groups": 4},
                  "numa": {"nodes": 4, "replicas": 1, "replicas_fake": False},
                  "isa": {"avx": 1}, "layouts": [], "repack_types": []},
        "graphs": {"recorded": 40, "skipped_warmup": 2, "batch": 1},
        "totals": {"tokens": 40, "wall_ms_per_token": 100.0, "node_ms_per_token": 95.0,
                   "sync_ms_per_token": 5.0, "sync_share": 0.05,
                   "weight_gb_per_token": 3.0, "traffic_gb_per_token": 3.1,
                   "nodes_per_token": 3500.0},
        "by_op": [
            {"op": "MUL_MAT", "nodes_per_token": 600.0, "weight_gb_per_token": 3.0,
             "wall_ms_per_token": 90.0, "sync_ms_per_token": 1.0},
            {"op": "MUL", "nodes_per_token": 2000.0, "weight_gb_per_token": 0.0,
             "wall_ms_per_token": 5.0, "sync_ms_per_token": 4.0},
        ],
        "by_role": [{"role": "attn", "weight_gb_per_token": 1.0,
                     "wall_ms_per_token": 30.0, "sync_ms_per_token": 1.0,
                     "nodes_per_token": 100.0},
                    {"role": "experts", "weight_gb_per_token": 2.0,
                     "wall_ms_per_token": 60.0, "sync_ms_per_token": 1.0,
                     "nodes_per_token": 300.0}],
    }
    target = {"machine": {"nodes": 4},
              "memory": {"bw_local_per_socket_gbps": 30.0},
              "sync": {"barrier_us": 1.25}}
    model = {"model": {"key": "dsv41"},
             "components": [{"key": "attn", "cls": "attn", "bytes": 2e9},
                            {"key": "experts", "cls": "experts", "bytes": 1e9}]}

    r = evaluate(prof, target, 4, 30.0, 1.25, model_json=model, model_key="dsv41",
                 profile_key="d26")
    ops = {o["op"]: o for o in r["by_op"]}
    # MUL_MAT: 3 GB on 4 nodes at 30 GB/s = 25 ms + 600 barriers x 1.25 us = 0.75 ms
    check("mul_mat_modelled_ms", ops["MUL_MAT"]["modelled_ms"], 25.75, 1e-6)
    # MUL: no bytes, 2000 x 1.25 us
    check("mul_modelled_ms", ops["MUL"]["modelled_ms"], 2.5, 1e-6)
    check("modelled_total_ms", r["model"]["modelled_ms_per_token"], 28.25, 1e-6)
    check("measured_over_modelled", r["model"]["measured_over_modelled"], 100.0 / 28.25, 1e-9)
    # 3 GB over 95 ms of memory time on 4 nodes
    check("effective_per_node_gbps", r["effective"]["per_node_gbps"], 3.0 / 95.0 * 1000.0 / 4.0)
    check("effective_pct", r["effective"]["pct_of_modelled_bw"],
          3.0 / 95.0 * 1000.0 / 4.0 / 30.0 * 100.0)
    check("barrier_gap_us", r["effective"]["barrier_gap_us_per_node"], 5.0 * 1000.0 / 3500.0)
    # role comparison: attn measured 1.0 GB vs model 2.0 GB, experts 2.0 vs 1.0
    roles = {z["role"]: z for z in r["by_role_vs_model"]}
    check("role_attn_delta_pct", roles["attn"]["delta_pct"], -50.0, 1e-9)
    check("role_experts_delta_pct", roles["experts"]["delta_pct"], 100.0, 1e-9)
    check("role_modelled_total_gb", r["model"]["modelled_weight_gb_per_token"], 3.0, 1e-9)

    # a profile with no sync/no nodes must not divide by zero
    zero = json.loads(json.dumps(prof))
    zero["totals"] = {"tokens": 1, "wall_ms_per_token": 0.0, "sync_ms_per_token": 0.0,
                      "nodes_per_token": 0.0, "weight_gb_per_token": 0.0}
    zero["by_op"] = []
    z = evaluate(zero, target, 4, 30.0, 1.25)
    check("zero_profile_eff_gbps", z["effective"]["per_node_gbps"], 0.0)
    check("zero_profile_gap_us", z["effective"]["barrier_gap_us_per_node"], 0.0)

    fails = [c for c in checks if not c[3]]
    for name, got, want, ok in checks:
        print("%s %-28s got %-14.6g want %.6g" % ("ok  " if ok else "FAIL", name, got, want))
    print("%d checks, %d failed" % (len(checks), len(fails)))
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile", nargs="?", help="unpacked kit report directory or LLAMA_PROFILE_OUT JSON")
    ap.add_argument("--output", metavar="NEW.json", help="write a new target.json from a kit directory")
    ap.add_argument("--target", default=TARGET_JSON,
                    help="target.json (default: next to this script)")
    ap.add_argument("--nodes", type=int, default=0,
                    help="NUMA nodes the run used (default: profile build.numa.nodes, else target)")
    ap.add_argument("--bw-gbs", type=float, default=0.0,
                    help="modelled per-node read bandwidth (default: target "
                         "memory.bw_local_per_socket_gbps)")
    ap.add_argument("--barrier-us", type=float, default=0.0,
                    help="modelled barrier cost (default: target sync.barrier_us)")
    ap.add_argument("--model", default="",
                    help="cost model key (dsv41, glm53, ...) for a bytes/token cross-check")
    ap.add_argument("--profile-key", dest="profile_key", default="",
                    help="cost model quant profile (d26, q4k, ...)")
    ap.add_argument("--ctx", type=int, default=0, help="context for the cost model (default 8192)")
    ap.add_argument("--costmodel-args", default="",
                    help="extra args for tools/costmodel.py, space separated")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--selftest", action="store_true", help="check the arithmetic and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.profile:
        ap.error("a kit report directory or profile JSON is required (or --selftest)")

    if os.path.isdir(args.profile):
        if any((args.nodes, args.bw_gbs, args.barrier_us, args.model, args.profile_key, args.ctx,
                args.costmodel_args)):
            ap.error("model/NUMA overrides apply to single op-profile files")
        try:
            directory_report(args)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            ap.error(str(exc))
        return 0
    if args.output:
        ap.error("--output requires a kit report directory")

    prof = load_json(args.profile)
    if prof.get("schema") != SCHEMA:
        print("calibrate: %s is not a %s file (schema %r)"
              % (args.profile, SCHEMA, prof.get("schema")), file=sys.stderr)
        return 2

    target = load_json(args.target)
    build = prof.get("build") or {}

    nodes = args.nodes
    nodes_from_profile = nodes <= 0
    if nodes_from_profile:
        nodes = int(((build.get("numa") or {}).get("nodes")) or 0)
        if nodes <= 0:
            nodes = int(((target.get("machine") or {}).get("nodes")) or 1)
    bw = args.bw_gbs or float(((target.get("memory") or {}).get("bw_local_per_socket_gbps")) or 30.0)
    barrier_us = args.barrier_us or float(((target.get("sync") or {}).get("barrier_us")) or 1.25)

    model_json = None
    if args.model:
        extra = args.costmodel_args.split() if args.costmodel_args else []
        model_json = modelled_components(args.model, args.profile_key, args.ctx or 8192, extra, args.target)

    result = evaluate(prof, target, nodes, bw, barrier_us, model_json=model_json,
                      model_key=args.model, profile_key=args.profile_key)
    result["profile"] = args.profile

    if args.json:
        print(json.dumps(result, indent=1))
        return 0

    print("\n".join(report_text(result, args, nodes_from_profile)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
