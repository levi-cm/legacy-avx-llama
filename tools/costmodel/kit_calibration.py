"""Fit target.json from a field-kit directory. See README.md for units and evidence."""

import copy
import json
import math
import re
from pathlib import Path
from statistics import mean


HARDWARE_FIELDS = ("memory.bw_local_per_socket_gbps", "memory.bw_total_gbps",
                   "memory.single_core_read_gbps", "remote.bw_8thread_one_hop_gbps",
                   "remote.bw_8thread_two_hop_gbps", "sync.barrier_us")


def read_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def positive(value):
    return nonnegative(value) and value > 0


def square(matrix, n):
    return (isinstance(matrix, list) and len(matrix) == n
            and all(isinstance(row, list) and len(row) == n for row in matrix))


def fit_tune(tune, target):
    """Only override a physical constant when the probe measured that quantity."""
    updates = {}
    n = target["machine"]["nodes"]
    cores = target["machine"]["cores_per_socket"]
    topo = tune["topology"]
    bw = tune.get("bw_gbs", {})
    checks = tune.get("selftest", {})
    if checks.get("read_reduce") == "ok" and (tune.get("placement") or {}).get("mbind") == "ok":
        ids = [node["id"] for node in topo["nodes"]]
        local = {(row["node"], p["threads"]): p["read"] for row in bw.get("local", [])
                 for p in row["results"]}
        matrix = bw.get("matrix")
        full_matrix = square(matrix, n) and bw.get("matrix_threads") == [cores] * n
        reads = [local.get((node, cores)) for node in ids]
        if not all(map(positive, reads)) and full_matrix:
            reads = [matrix[i][i] for i in range(n)]
        if all(map(positive, reads)):
            updates["memory.bw_local_per_socket_gbps"] = mean(reads)
            updates["memory.bw_total_gbps"] = sum(reads)
        singles = [local.get((node, 1)) for node in ids]
        if all(map(positive, singles)):
            updates["memory.single_core_read_gbps"] = mean(singles)

        # Firmware node IDs need not follow ring order. Each socket has two near
        # neighbours and one far neighbour; equal remote SLIT entries cannot classify hops.
        dist = topo.get("distance")
        if full_matrix and topo.get("distance_known") and square(dist, n):
            near, far = [], []
            for i, row in enumerate(dist):
                neighbours = [j for j in range(n) if i != j]
                if not all(map(positive, row)):
                    break
                a, b, c = sorted(neighbours, key=row.__getitem__)
                if not (row[i] < row[a] == row[b] < row[c]):
                    break
                near.extend((matrix[i][a], matrix[i][b]))
                far.append(matrix[i][c])
            else:
                for hop, samples in (("one", near), ("two", far)):
                    if all(map(positive, samples)):
                        updates[f"remote.bw_8thread_{hop}_hop_gbps"] = mean(samples)

    if checks.get("barrier_rounds") == "ok":
        hier = tune.get("barrier_ns", {}).get("hier", {})
        samples = [p["ns_per_round"] for p in hier.get("points", [])
                   if p["nodes"] == n and p["threads"] == cores * n
                   and p["threads_per_core"] == 1 and positive(p["rounds"])
                   and positive(p["ns_per_round"])]
        if samples:
            updates["sync.barrier_us"] = mean(samples) / 1000
    return updates


def op_rows(profile, prior_bw, fitted_bw):
    """Compare like times: a by_op wall is a span, not a span plus thread-0 idle."""
    nodes = profile["build"]["numa"]["nodes"]
    rows = []
    for op in profile["by_op"]:
        gb = op["weight_gb_per_token"]
        span = op["wall_ms_per_token"]
        count = op["nodes_per_token"]
        if not all(map(nonnegative, (gb, span, count))):
            raise ValueError(f"{op['op']}: invalid bytes, time or node count")
        predicted = 1000 * gb / (nodes * fitted_bw)
        rows.append(dict(op=op["op"], prior_ms=1000 * gb / (nodes * prior_bw),
                         model_ms=predicted, measured_ms=span, residual_ms=span - predicted,
                         effective_gbps=1000 * gb / span if gb and span else None,
                         us_per_node=1000 * span / count if count and span else None))
    return rows


def kit_report(directory, prior, op_schema):
    directory = Path(directory)
    paths = sorted((directory / "op-profile").glob("*.json"))
    summary = directory / "REPORT.md"
    rendered = summary.read_text(encoding="utf-8") if summary.is_file() else ""
    meta = directory / "kit-run.txt"
    fields = {}
    if meta.is_file():
        fields = dict(line.split("=", 1) for line in meta.read_text(encoding="utf-8").splitlines()
                      if "=" in line)
    probe_file, tune_file = directory / "probe.json", directory / "profile.json"
    if not (rendered or fields or paths or probe_file.is_file() or tune_file.is_file()):
        raise ValueError("directory contains no field-kit report files")
    probe = read_object(probe_file) if probe_file.is_file() else {}
    tune = read_object(tune_file) if tune_file.is_file() else {}
    if tune and tune.get("schema") not in (1, 2):
        raise ValueError(f"profile.json: unsupported tune schema {tune.get('schema')!r}")

    cpu = probe.get("cpu", {})
    topo = tune.get("topology", {})
    n = prior["machine"]["nodes"]
    cores = prior["machine"]["cores_per_socket"]
    reasons = []
    if fields.get("exec_prefix") or probe.get("emulated") or "> **TEST MODE**" in rendered:
        reasons.append("emulated field-kit run")
    if not (re.search(r"\bE5-4650\b(?!\s+v[234])", cpu.get("model") or "", re.I)
            and cpu.get("sockets") == n == 4 and cpu.get("cores_per_socket") == cores == 8
            and probe.get("numa", {}).get("nodes") == n):
        reasons.append("probe.json does not establish the four-socket E5-4650 topology")
    if tune and not (tune.get("mode") == "quick" and not tune.get("config", {}).get("sysfs_root")
            and topo.get("packages") == n and topo.get("cores") == n * cores
            and len({row["id"] for row in topo.get("nodes", [])}) == len(topo.get("nodes", [])) == n
            and tune.get("host", {}).get("flags_ok") is True):
        reasons.append("profile.json does not establish a native quick tune on the target")

    target = copy.deepcopy(prior)
    updates = fit_tune(tune, target) if tune and not reasons else {}
    for key, value in updates.items():
        section, field = key.split(".")
        target[section][field] = value
    prior_bw = prior["memory"]["bw_local_per_socket_gbps"]
    bw = target["memory"]["bw_local_per_socket_gbps"]
    runs, rates = {}, {}
    for path in paths:
        prof = read_object(path)
        if prof.get("schema") != op_schema:
            raise ValueError(f"{path}: unsupported op-profile schema")
        build, graphs = prof["build"], prof["graphs"]
        numa = build["numa"]
        run = dict(threads=build["threads"], nodes=numa["nodes"], graphs=graphs["recorded"],
                   barrier=build["barrier"]["mode"], rows=[])
        runs[path.stem] = run
        if reasons:
            continue
        if not (graphs["batch"] == 1 and positive(graphs["recorded"]) and
                positive(numa["nodes"]) and not numa.get("replicas_fake")
                and not (build.get("env") or {}).get("GGML_NUMA_FAKE_NODES")):
            run["skipped"] = "empty, fake-NUMA or non-decode run"
            continue
        run["rows"] = op_rows(prof, prior_bw, bw)
        if (path.stem.startswith("real-") and fields.get("model")
                and numa["nodes"] == n and run["rows"]):
            rates[path.stem] = dict(threads=run["threads"], barrier=run["barrier"],
                                    ops={r["op"]: {key: r[key] for key in
                                         ("effective_gbps", "us_per_node")}
                                         for r in run["rows"]})
    # Older issues (e.g. #65) only preserve REPORT.md. Its truncated/rounded
    # tables can identify the runs; never reconstruct physical constants from them.
    rendered_runs = re.findall(r"^### `((?:tiny|real)-(?:replicate|distribute)-(?:flat|hier))`$",
                               rendered, re.M)
    result = dict(commit=fields.get("commit"), model=fields.get("model"), diagnostics=reasons,
                  constants={k: {"prior": prior[k.split(".")[0]][k.split(".")[1]], "fitted": v}
                             for k, v in updates.items()},
                  retained=[key for key in HARDWARE_FIELDS if key not in updates],
                  runs=runs, summary_only_runs=sorted(set(rendered_runs) - runs.keys()))
    target["calibration"] = dict(commit=result["commit"], model=result["model"],
                                 constants=result["constants"], op_rates=rates)
    return result, target
