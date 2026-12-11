#!/usr/bin/env python3
"""Tests for llama-snb-tune: sysfs fixtures, profile JSON Schema, dev profile.

  python tools/snb-tune/tests/test_snb_tune.py \
      --tool <path-to-llama-snb-tune> \
      [--launcher "qemu-x86_64 -cpu SandyBridge"] \
      --fixtures tools/snb-tune/tests/fixtures \
      --schema tools/snb-tune/profile.schema.json \
      --workdir tmp/snb-tune-test

Checks:
  1. the committed sysfs fixtures are up to date (gen_fixtures.py --check)
  2. --sysfs-root parses the target shape (4 nodes x 8 cores x 2 threads) and the
     1-node shape correctly, with schema-valid JSON
  3. --deep is a placeholder: exit 0, "not implemented yet"
  4. a --dev --max-threads 2 run produces a schema-valid profile with all
     bandwidth / latency / barrier / TG-tuning sections and a passing selftest
  5. --no-tg leaves the `tuning` section out (schema v2 stays optional there)
  6. the committed profile fixtures (schema v1 and v2) are valid under the schema

The JSON Schema validator here is intentionally small: it implements the subset
of draft-07 used by profile.schema.json (type, enum, properties, required,
additionalProperties, items, minItems, minimum, maximum, $ref to #/definitions).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# tiny JSON Schema validator (subset used by profile.schema.json)
# ---------------------------------------------------------------------------

def is_type(value: object, name: str) -> bool:
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise AssertionError(f"unsupported schema type {name!r}")


def resolve_ref(ref: str, root: dict) -> dict:
    if not ref.startswith("#/"):
        raise AssertionError(f"unsupported $ref {ref!r}")
    node: object = root
    for part in ref[2:].split("/"):
        node = node[part]  # type: ignore[index]
    assert isinstance(node, dict)
    return node


def enum_ok(value: object, enum: list) -> bool:
    for candidate in enum:
        if isinstance(candidate, bool) or isinstance(value, bool):
            if type(candidate) is type(value) and candidate == value:
                return True
            continue
        if isinstance(candidate, (int, float)) and isinstance(value, (int, float)):
            if candidate == value:
                return True
        elif candidate == value:
            return True
    return False


def validate(value: object, schema: dict, root: dict, path: str = "$") -> list[str]:
    errors: list[str] = []
    if "$ref" in schema:
        return validate(value, resolve_ref(schema["$ref"], root), root, path)

    types = schema.get("type")
    if types is not None:
        wanted = types if isinstance(types, list) else [types]
        if not any(is_type(value, t) for t in wanted):
            return [f"{path}: expected {wanted}, got {type(value).__name__}"]

    if "enum" in schema and not enum_ok(value, schema["enum"]):
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")

    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property '{req}'")
        extra = schema.get("additionalProperties", True)
        for key, sub in value.items():
            if key in props:
                errors.extend(validate(sub, props[key], root, f"{path}.{key}"))
            elif extra is False:
                errors.append(f"{path}: unexpected property '{key}'")
            elif isinstance(extra, dict):
                errors.extend(validate(sub, extra, root, f"{path}.{key}"))
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, sub in enumerate(value):
                errors.extend(validate(sub, items, root, f"{path}[{i}]"))
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: {len(value)} items, minimum is {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: {len(value)} items, maximum is {schema['maxItems']}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    return errors


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def run(cmd: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"FAIL: timeout after {timeout}s: {' '.join(cmd)}") from exc


def tail(text: str, lines: int = 10) -> str:
    rows = [r for r in text.strip().splitlines() if r.strip()]
    return "\n".join(rows[-lines:])


def run_profile(tool: list[str], args: list[str], out: Path, timeout: float) -> dict:
    cmd = tool + args + ["--out", str(out)]
    proc = run(cmd, timeout)
    if proc.returncode != 0:
        raise AssertionError(
            f"exit {proc.returncode}: {' '.join(cmd)}\nstdout:\n{tail(proc.stdout)}\nstderr:\n{tail(proc.stderr)}"
        )
    if not out.is_file():
        raise AssertionError(f"no profile written to {out}")
    try:
        return json.loads(out.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{out} is not valid JSON: {exc}") from exc


def check_schema(profile: dict, schema: dict, what: str) -> None:
    errors = validate(profile, schema, schema)
    if errors:
        raise AssertionError(f"{what}: profile does not match the schema:\n  " + "\n  ".join(errors[:20]))


def expect_fixture(profile: dict, expect: dict, what: str) -> None:
    topo = profile["topology"]
    problems: list[str] = []
    for key in ("packages", "cores", "threads_per_core", "l3_bytes_total"):
        if topo[key] != expect[key]:
            problems.append(f"topology.{key} = {topo[key]!r}, expected {expect[key]!r}")
    if topo["source"] != "sysfs":
        problems.append(f"topology.source = {topo['source']!r}, expected 'sysfs'")
    if topo["distance"] != expect["distance"]:
        problems.append(f"topology.distance = {topo['distance']}, expected {expect['distance']}")
    if not topo["distance_known"]:
        problems.append("topology.distance_known is false")
    nodes = topo["nodes"]
    if len(nodes) != len(expect["node_cpus"]):
        problems.append(f"{len(nodes)} nodes, expected {len(expect['node_cpus'])}")
    for node in nodes:
        want_cpus = expect["node_cpus"].get(node["id"])
        if want_cpus is None:
            problems.append(f"unexpected node id {node['id']}")
            continue
        if node["cpus"] != want_cpus:
            problems.append(f"node {node['id']} cpus = {node['cpus']}, expected {want_cpus}")
        if node["mem_bytes"] != expect["mem_bytes"]:
            problems.append(f"node {node['id']} mem_bytes = {node['mem_bytes']}, expected {expect['mem_bytes']}")
    l1d = [c for c in topo["caches"] if c["level"] == 1 and c["type"] == "data"]
    if not l1d or l1d[0]["size_bytes"] != 32 * 1024:
        problems.append("no 32 KiB L1 data cache parsed")
    l2 = [c for c in topo["caches"] if c["level"] == 2]
    if not l2 or l2[0]["size_bytes"] != 256 * 1024:
        problems.append("no 256 KiB L2 cache parsed")
    l3 = [c for c in topo["caches"] if c["level"] == 3]
    if not l3:
        problems.append("no L3 cache parsed")
    if profile["config"]["benchmarks"] is not False:
        problems.append("config.benchmarks should be false for --no-bench")
    if profile["placement"] is not None:
        problems.append("placement should be null for --no-bench")
    if problems:
        raise AssertionError(f"{what}: " + "\n  ".join(problems))


def expect_dev_profile(profile: dict, what: str) -> None:
    problems: list[str] = []
    if profile["mode"] != "dev":
        problems.append(f"mode = {profile['mode']!r}, expected 'dev'")
    if profile["config"]["max_threads"] != 2:
        problems.append(f"config.max_threads = {profile['config']['max_threads']}, expected 2")
    selftest = profile["selftest"]
    for key in ("read_reduce", "barrier_rounds", "tg_kernel"):
        if selftest.get(key) != "ok":
            problems.append(f"selftest.{key} = {selftest.get(key)!r}")

    tuning = profile.get("tuning")
    if not isinstance(tuning, dict):
        problems.append("tuning section missing")
    else:
        if profile["schema"] != 2:
            problems.append(f"schema = {profile['schema']!r}, expected 2 for a profile with tuning")
        if not (tuning["threads_per_node"] >= 1):
            problems.append(f"tuning.threads_per_node = {tuning['threads_per_node']!r}")
        if tuning["ht_tg"] not in (-1, 0, 1) or tuning["ht_pp"] not in (-1, 0, 1):
            problems.append(f"tuning ht flags = {tuning['ht_tg']!r}/{tuning['ht_pp']!r}")
        if not tuning["why"]:
            problems.append("tuning.why is empty")
        tg = tuning["tg"]
        if not tg["kernel_selftest_ok"]:
            problems.append("tuning.tg.kernel_selftest_ok is false")
        if not tg["points"]:
            problems.append("tuning.tg.points is empty")
        for point in tg["points"]:
            if point["threads"] > 2:
                problems.append(f"tuning.tg: {point['threads']} threads with --max-threads 2")
            if not (point["gbs"] > 0.0):
                problems.append(f"tuning.tg: gbs is zero (threads {point['threads']})")
            if point["bytes"] == 0:
                problems.append("tuning.tg: zero bytes streamed")
        if tg.get("all_nodes") and not (tg["all_nodes"]["gbs"] > 0.0):
            problems.append("tuning.tg.all_nodes: gbs is zero")
        pf = tuning["prefetch"]
        if not pf["swept"]:
            problems.append("tuning.prefetch: not swept")
        elif pf["best_bytes"] not in [p["bytes"] for p in pf["points"]]:
            problems.append(f"tuning.prefetch.best_bytes = {pf['best_bytes']!r} is not a swept point")
        if tuning["threads_per_node"] and not isinstance(tuning.get("barrier_at"), dict):
            problems.append("tuning.barrier_at missing although barrier points were measured")

    topo = profile["topology"]
    nn = len(topo["nodes"])
    placement = profile.get("placement")
    if not isinstance(placement, dict):
        problems.append("placement missing")
    elif placement["mbind"] not in ("ok", "partial", "failed", "unavailable"):
        problems.append(f"placement.mbind = {placement['mbind']!r}")

    bw = profile.get("bw_gbs")
    if not isinstance(bw, dict):
        problems.append("bw_gbs missing")
    else:
        if len(bw["local"]) != nn:
            problems.append(f"bw_gbs.local has {len(bw['local'])} nodes, expected {nn}")
        for node_bw in bw["local"]:
            if not node_bw["results"]:
                problems.append(f"bw_gbs.local[node {node_bw['node']}] has no results")
            for r in node_bw["results"]:
                if not (r["read"] > 0.0):
                    problems.append(f"local read bandwidth is zero ({r['threads']} threads)")
                if not (r["nt_store"] > 0.0):
                    problems.append(f"local nt_store bandwidth is zero ({r['threads']} threads)")
                if r["read_bytes"] == 0 or r["store_bytes"] == 0:
                    problems.append("local bandwidth measured zero bytes")
        for key in ("matrix", "matrix_1t", "matrix_nt_store"):
            mat = bw[key]
            if len(mat) != nn or any(len(row) != nn for row in mat):
                problems.append(f"{key} is not a {nn}x{nn} matrix")
            elif any(not (v > 0.0) for row in mat for v in row):
                problems.append(f"{key} contains a zero cell")
        if len(bw["matrix_threads"]) != nn:
            problems.append("matrix_threads length mismatch")

    lat = profile.get("latency_ns")
    meta = profile.get("latency_meta")
    if not isinstance(lat, list) or not isinstance(meta, dict):
        problems.append("latency_ns/latency_meta missing")
    else:
        if len(lat) != nn or any(len(row) != nn for row in lat):
            problems.append(f"latency_ns is not a {nn}x{nn} matrix")
        elif any(not (v > 0.0) for row in lat for v in row):
            problems.append("latency_ns contains a zero cell")
        if not meta["permutation_ok"]:
            problems.append("latency permutation did not form a single cycle")
        if len(meta["thp_granted"]) != nn:
            problems.append("latency_meta.thp_granted shape mismatch")

    bar = profile.get("barrier_ns")
    if not isinstance(bar, dict):
        problems.append("barrier_ns missing")
    else:
        for name in ("flat", "hier", "pernode"):
            group = bar[name]
            if not group["points"]:
                problems.append(f"barrier_ns.{name} has no points")
            for point in group["points"]:
                if not (point["ns_per_round"] > 0.0):
                    problems.append(f"barrier_ns.{name}: ns_per_round is zero")
                if point["threads"] > 2:
                    problems.append(f"barrier_ns.{name}: {point['threads']} threads with --max-threads 2")

    if problems:
        raise AssertionError(f"{what}: " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, help="path to the llama-snb-tune binary")
    ap.add_argument("--launcher", default="", help='optional command prefix, e.g. "qemu-x86_64 -cpu SandyBridge"')
    ap.add_argument("--fixtures", default=str(HERE / "fixtures"))
    ap.add_argument("--schema", default=str(HERE.parent / "profile.schema.json"))
    ap.add_argument("--workdir", default=str(HERE.parent.parent.parent / "tmp" / "snb-tune-test"))
    ap.add_argument("--timeout", type=float, default=600.0, help="per-run timeout in seconds")
    ap.add_argument("--skip-dev", action="store_true", help="only do the fixture/schema checks")
    args = ap.parse_args()

    tool_path = Path(args.tool).resolve()
    if not tool_path.is_file():
        raise SystemExit(f"FAIL: tool not found: {tool_path}")
    launcher = shlex.split(args.launcher, posix=(os.name != "nt")) if args.launcher else []
    tool = launcher + [str(tool_path)]
    fixtures = Path(args.fixtures).resolve()
    schema_path = Path(args.schema).resolve()
    workdir = Path(args.workdir).resolve()

    if not fixtures.is_dir():
        raise SystemExit(f"FAIL: fixtures directory not found: {fixtures}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    workdir.mkdir(parents=True, exist_ok=True)
    for old in workdir.glob("profile-*.json"):
        old.unlink()

    passed = 0
    try:
        # 1. committed fixtures match their generator
        gen = HERE / "gen_fixtures.py"
        proc = run([sys.executable, str(gen), "--check"], 120)
        if proc.returncode != 0:
            raise AssertionError(f"fixtures are stale:\n{proc.stdout}\n{proc.stderr}")
        print("PASS fixtures up to date")
        passed += 1

        # 2. fixture topologies
        target_node_cpus = {
            node: list(range(node * 8, node * 8 + 8)) + list(range(32 + node * 8, 32 + node * 8 + 8))
            for node in range(4)
        }
        single_node_cpus = {0: list(range(8))}
        expectations = {
            "sysfs-target": {
                "packages": 4,
                "cores": 32,
                "threads_per_core": 2,
                "l3_bytes_total": 4 * 20 * 1024 * 1024,
                "distance": [
                    [10, 20, 20, 30],
                    [20, 10, 30, 20],
                    [20, 30, 10, 20],
                    [30, 20, 20, 10],
                ],
                "node_cpus": target_node_cpus,
                "mem_bytes": 256 * 1024 ** 3,
            },
            "sysfs-single": {
                "packages": 1,
                "cores": 4,
                "threads_per_core": 2,
                "l3_bytes_total": 8 * 1024 * 1024,
                "distance": [[10]],
                "node_cpus": single_node_cpus,
                "mem_bytes": 64 * 1024 ** 3,
            },
        }
        for name, expect in expectations.items():
            out = workdir / f"profile-{name}.json"
            profile = run_profile(
                tool, ["--no-bench", "--sysfs-root", str(fixtures / name)], out, args.timeout
            )
            check_schema(profile, schema, name)
            expect_fixture(profile, expect, name)
            print(f"PASS fixture {name}: {len(profile['topology']['nodes'])} node(s), "
                  f"{profile['topology']['cores']} cores, {profile['topology']['threads_per_core']} threads/core")
            passed += 1

        # 3. --deep is a placeholder that exits 0
        proc = run(tool + ["--deep", "--out", str(workdir / "profile-deep.json")], args.timeout)
        if proc.returncode != 0 or "not implemented yet" not in (proc.stdout + proc.stderr):
            raise AssertionError(
                f"--deep: exit {proc.returncode}, output {tail(proc.stdout + proc.stderr)!r}"
            )
        print("PASS --deep placeholder (exit 0, 'not implemented yet')")
        passed += 1

        # 4. --no-tg: no tuning section, still schema-valid
        out = workdir / "profile-no-tg.json"
        profile = run_profile(
            tool, ["--dev", "--max-threads", "2", "--max-seconds", "20", "--no-tg"], out,
            max(args.timeout, 120.0)
        )
        check_schema(profile, schema, "dev-no-tg")
        if "tuning" in profile:
            raise AssertionError("--no-tg still wrote a tuning section")
        if profile["selftest"].get("tg_kernel") is not None:
            raise AssertionError("--no-tg still ran the TG kernel selftest")
        print(f"PASS --no-tg profile (schema {profile['schema']}, no tuning section)")
        passed += 1

        # 4b. a whole-run budget that the earlier phases already used up skips the TG sweep instead
        # of overrunning it (and says so)
        out = workdir / "profile-no-budget.json"
        profile = run_profile(
            tool, ["--dev", "--max-threads", "2", "--max-seconds", "1"], out,
            max(args.timeout, 120.0)
        )
        check_schema(profile, schema, "dev-no-budget")
        if "tuning" in profile:
            raise AssertionError("an exhausted --max-seconds still ran the TG sweep")
        if not any("TG sweep skipped" in w for w in profile["warnings"]):
            raise AssertionError(f"no 'TG sweep skipped' warning: {profile['warnings']}")
        print("PASS exhausted --max-seconds skips the TG sweep (warning, no tuning section)")
        passed += 1

        # 5. committed profile fixtures are valid under the current schema (v1 and v2)
        prof_dir = fixtures / "profiles"
        if prof_dir.is_dir():
            seen = []
            for path in sorted(prof_dir.glob("*.json")):
                prof = json.loads(path.read_text(encoding="utf-8"))
                check_schema(prof, schema, f"fixture {path.name}")
                have_tuning = "tuning" in prof
                if (prof["schema"] == 2) != have_tuning and prof["schema"] == 2:
                    raise AssertionError(f"{path.name}: schema 2 without a tuning section")
                seen.append(f"{path.name} (v{prof['schema']}{', tuning' if have_tuning else ''})")
            print("PASS profile fixtures: " + ", ".join(seen))
            passed += 1

        # 6. full dev profile
        if not args.skip_dev:
            out = workdir / "profile-dev.json"
            profile = run_profile(
                tool,
                ["--dev", "--max-threads", "2", "--max-seconds", "20"],
                out,
                max(args.timeout, 120.0),
            )
            check_schema(profile, schema, "dev")
            expect_dev_profile(profile, "dev")
            warnings = len(profile["warnings"])
            print(f"PASS dev profile ({profile['host']['hostname']}, {profile['host']['os']}, "
                  f"{len(profile['topology']['nodes'])} node(s), {warnings} warnings)")
            passed += 1
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"OK: {passed} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
