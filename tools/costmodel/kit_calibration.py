"""Fit target.json from a field-kit directory. See README.md for units and evidence."""

import copy
from datetime import datetime
import json
import math
import re
from pathlib import Path
from statistics import mean
import sys


HARDWARE_FIELDS = ("memory.bw_local_per_socket_gbps", "memory.bw_total_gbps",
                   "memory.single_core_read_gbps", "remote.bw_8thread_one_hop_gbps",
                   "remote.bw_8thread_two_hop_gbps", "sync.barrier_us",
                   "remote.bw_all_cores_serving_one_node_gbps",
                   "remote.qpi_raw_per_link_gbps_per_direction",
                   "remote.qpi_payload_per_link_gbps_per_direction")
KIT_RUN = r"(?:tiny|real)-(?:replicate|distribute)-(?:flat|hier)"
SPEC_CONTEXTS = (4096, 32768, 131072)
SPEC_PRESETS = {"dspark": ("dsv41", "d26"), "mtp": ("glm53", "q4k")}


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


def predates_run(timestamp, started_epoch):
    return bool(timestamp and started_epoch and datetime.fromisoformat(timestamp).timestamp() < started_epoch)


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
            for hop, samples in remote_samples(dist, matrix).items():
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


def remote_samples(distances, bandwidth):
    near, far = [], []
    for i, row in enumerate(distances):
        peers = [j for j in range(len(row)) if j != i]
        if not all(positive(row[j]) and row[j] == distances[j][i] for j in peers):
            return {}
        a, b, c = sorted(peers, key=row.__getitem__)
        if not (positive(row[i]) and row[i] < row[a] == row[b] < row[c]):
            return {}
        near.extend((bandwidth[i][a], bandwidth[i][b]))
        far.append(bandwidth[i][c])
    return {"one": near, "two": far}


def op_rows(profile, prior_bw, fitted_bw, prior_barrier, fitted_barrier):
    """Compare like times: a by_op wall is a span, not a span plus thread-0 idle."""
    nodes = profile["build"]["numa"]["nodes"]
    rows = []
    for op in profile["by_op"]:
        gb = op["weight_gb_per_token"]
        span = op["wall_ms_per_token"]
        count = op["nodes_per_token"]
        gap = op["sync_ms_per_token"]
        if not all(map(nonnegative, (gb, span, count, gap))):
            raise ValueError(f"{op['op']}: invalid bytes, time or node count")
        predicted = 1000 * gb / (nodes * fitted_bw)
        model_gap = count * fitted_barrier / 1000 if fitted_barrier is not None else None
        rows.append(dict(op=op["op"], prior_ms=1000 * gb / (nodes * prior_bw),
                         model_ms=predicted, measured_ms=span, residual_ms=span - predicted,
                         prior_barrier_ms=count * prior_barrier / 1000 if prior_barrier is not None else None,
                         model_barrier_ms=model_gap, measured_gap_ms=gap,
                         gap_residual_ms=gap - model_gap if model_gap is not None else None,
                         effective_gbps=1000 * gb / span if gb and span else None,
                         us_per_node=1000 * span / count if count and span else None))
    return rows


def spec_depth_choices(sweep, target):
    """Project the short-prompt verification yield onto the v3 context tiers."""
    method = sweep.get("method")
    if sweep.get("schema") != "kit-spec-sweep/1" or method not in SPEC_PRESETS:
        raise ValueError("spec-sweep.json: unsupported schema or method")

    # costmodel.py lives alongside this script's directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from costmodel import _recommended_setup, expected_tokens_per_step, spec_tg
    finally:
        sys.path.pop(0)

    alphas = {0: 0.0}
    for row in sweep["depths"]:
        depth = row["depth"]
        accepted = row["accepted_per_verify_step"]
        if depth == 0 or accepted is None:
            continue
        if depth not in (1, 2, 3) or not nonnegative(accepted) or accepted > depth:
            raise ValueError("spec-sweep.json: invalid depth or accepted tokens per verify step")
        # A fraction of offered tokens is not the model's independent per-position
        # probability. Fit alpha so 1 + alpha + ... + alpha**depth matches emitted yield.
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if expected_tokens_per_step(depth, mid) < 1 + accepted:
                lo = mid
            else:
                hi = mid
        alphas[depth] = (lo + hi) / 2

    model, preset = SPEC_PRESETS[method]
    choices = []
    for ctx in SPEC_CONTEXTS:
        cost, sync, comp = _recommended_setup(model, preset, ctx, target)
        modeled = (spec_tg(cost, target, sync, comp, method, depth, alpha, 1, "rows", reuse=0.5)
                   for depth, alpha in sorted(alphas.items()))
        best = max(modeled, key=lambda row: row["tps"])
        choices.append(dict(context_tokens=ctx, depth=best["n_draft"],
                            modeled_tokens_per_second=best["tps"], speedup_vs_baseline=best["speedup"]))
    return dict(method=method, model=model, profile=preset, choices=choices)


def kit_report(directory, prior, op_schema):
    directory = Path(directory)
    paths = sorted(path for path in (directory / "op-profile").glob("*.json")
                   if re.fullmatch(KIT_RUN, path.stem))
    summary = directory / "REPORT.md"
    rendered = summary.read_text(encoding="utf-8") if summary.is_file() else ""
    meta = directory / "kit-run.txt"
    fields = {}
    if meta.is_file():
        fields = {key: value.strip() for line in meta.read_text(encoding="utf-8").splitlines()
                  for key, sep, value in [line.partition("=")] if sep}
    probe_file, tune_file = directory / "probe.json", directory / "profile.json"
    sweep_file = directory / "spec-sweep.json"
    if not (rendered or fields or paths or probe_file.is_file() or tune_file.is_file() or sweep_file.is_file()):
        raise ValueError("directory contains no field-kit report files")
    probe = read_object(probe_file) if probe_file.is_file() else {}
    tune = read_object(tune_file) if tune_file.is_file() else {}
    started_epoch = int(fields.get("started_epoch") or 0)
    notes = []
    if predates_run(tune.get("timestamp"), started_epoch):
        notes.append("profile.json predates this kit run")
        tune = {}
    if tune and tune.get("schema") not in (1, 2):
        raise ValueError(f"profile.json: unsupported tune schema {tune.get('schema')!r}")

    cpu = probe.get("cpu", {})
    topo = tune.get("topology", {})
    n = prior["machine"]["nodes"]
    cores = prior["machine"]["cores_per_socket"]
    reasons = []
    if fields.get("exec_prefix") or probe.get("emulated") or "> **TEST MODE**" in rendered:
        reasons.append("emulated field-kit run")
    if not (re.search(r"\bE5-4650\b(?!\s+v\d)", cpu.get("model") or "", re.I)
            and cpu.get("sockets") == n == 4 and cpu.get("cores_per_socket") == cores == 8
            and probe.get("numa", {}).get("nodes") == n):
        reasons.append("probe.json does not establish the four-socket E5-4650 topology")
    if tune and not (tune.get("mode") == "quick" and tune.get("config", {}).get("sysfs_root") == "/sys"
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
    if not positive(prior_bw) or not positive(bw):
        raise ValueError("target local bandwidth must be a positive finite number")
    prior_barrier = prior["sync"]["barrier_us"]
    fitted_barrier = target["sync"]["barrier_us"]
    if not positive(prior_barrier) or not positive(fitted_barrier):
        raise ValueError("target barrier time must be a positive finite number")
    model = fields.get("model", "").rsplit("/", 1)[-1] or None
    runs, rates = {}, {}
    for path in paths:
        prof = read_object(path)
        if prof.get("schema") != op_schema:
            raise ValueError(f"{path}: unsupported op-profile schema")
        build, graphs = prof["build"], prof["graphs"]
        numa = build["numa"]
        tag, mode, _ = path.stem.split("-")
        run = dict(threads=build["threads"], nodes=numa["nodes"], graphs=graphs["recorded"],
                   numa=mode, barrier=build["barrier"]["mode"], rows=[])
        runs[path.stem] = run
        if reasons:
            continue
        if predates_run(prof.get("generated_utc"), started_epoch):
            run["skipped"] = "op profile predates this kit run"
            continue
        if not (graphs["batch"] == 1 and positive(graphs["recorded"]) and
                positive(numa["nodes"]) and positive(run["threads"]) and not numa.get("replicas_fake")
                and not (build.get("env") or {}).get("GGML_NUMA_FAKE_NODES")):
            run["skipped"] = "empty, fake-NUMA or non-decode run"
            continue
        # Only the matching physical-thread hierarchical probe establishes the
        # per-node barrier budget. Flat/SMT profiles still show the observed gap.
        hier = (run["barrier"] == "hier" and build["barrier"].get("groups") == n
                and run["threads"] == n * cores and run["nodes"] == n)
        run["rows"] = op_rows(prof, prior_bw, bw, prior_barrier if hier else None,
                              fitted_barrier if hier else None)
        if tag == "real" and model and run["nodes"] == n:
            ops = {r["op"]: {key: r[key] for key in ("effective_gbps", "us_per_node")}
                   for r in run["rows"] if r["effective_gbps"] is not None or r["us_per_node"] is not None}
            if ops:
                rates[path.stem] = dict(threads=run["threads"], numa=mode, barrier=run["barrier"],
                                        graphs=run["graphs"], ops=ops)
    # Older issues (e.g. #65) only preserve REPORT.md. Its truncated/rounded
    # tables can identify the runs; never reconstruct physical constants from them.
    rendered_runs = re.findall(rf"^### `({KIT_RUN})`$", rendered, re.M)
    result = dict(commit=fields.get("commit"), model=model, diagnostics=reasons, notes=notes,
                  constants={k: {"prior": prior[k.split(".")[0]][k.split(".")[1]], "fitted": v}
                             for k, v in updates.items()},
                  retained=[key for key in HARDWARE_FIELDS if key not in updates],
                  runs=runs, summary_only_runs=sorted(set(rendered_runs) - runs.keys()),
                  bench_files=[p.name for p in sorted((directory / "bench").glob("*.md"))],
                  numa_check=(directory / "numa-check.log").is_file())
    if sweep_file.is_file():
        result["spec_depth_choices"] = spec_depth_choices(read_object(sweep_file), target)
    target["calibration"] = dict(commit=result["commit"], model=result["model"],
                                 constants=result["constants"], op_rates=rates)
    return result, target
