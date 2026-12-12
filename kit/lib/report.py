#!/usr/bin/env python3
"""kit/lib/report.py — field kit stage 9: redact the evidence, then write REPORT.md.

    python3 kit/lib/report.py --out report --status report/status.tsv --commit abc1234 \
        --kit-version 0.1.0 [--redact|--no-redact] [--env-file kit/server.env] [--model M]

Default is `--redact`: host names, private IPv4 addresses, MAC addresses, serial numbers,
UUIDs/asset tags and the generated API key are replaced everywhere under `report/`
(including the raw `dmidecode` dumps and stage logs) *before* REPORT.md is written, so the
tarball the server owner uploads contains none of them. `--no-redact` keeps raw values.

REPORT.md is meant to be pasted into a GitHub issue (D19); everything else is attached.
"""
import argparse
import glob
import json
import os
import re
import socket
import sys
from datetime import datetime, timezone

KIT_VERSION_FALLBACK = "0.0.0"


# ----------------------------------------------------------------------------- helpers ---
def read_text(path, limit=None):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read() if limit is None else f.read(limit)
    except OSError:
        return ""


def load_json(path):
    try:
        with open(path, "r", errors="replace") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def human_size(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%d B" % n


def walk_files(root):
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            yield os.path.join(base, name)


# --------------------------------------------------------------------------- redaction ---
TEXT_SKIP_SUFFIX = (".tar.gz", ".gz", ".zip", ".xz", ".bz2", ".gguf", ".png", ".jpg",
                    ".pdf", ".so", ".bin")
MAX_REDACT_BYTES = 8 * 1024 * 1024


def is_text_file(path):
    try:
        if os.path.getsize(path) > MAX_REDACT_BYTES:
            return False
        with open(path, "rb") as f:
            head = f.read(8192)
    except OSError:
        return False
    return b"\x00" not in head


def key_from_env_file(path):
    for line in read_text(path).splitlines():
        line = line.strip()
        if line.startswith("LLAMA_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    return None


def ip_from_env_file(path):
    for line in read_text(path).splitlines():
        line = line.strip()
        if line.startswith("LLAMA_HOST="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", value or ""):
                return value
    return None


def host_of(probe):
    hostname = (probe or {}).get("host", {}).get("hostname") or socket.gethostname()
    return hostname


def host_candidates(probe):
    """Host names to scrub: the probe's host, this machine, and the uname host field."""
    names = set()
    if probe:
        name = (probe.get("host") or {}).get("hostname")
        if name:
            names.add(name)
        uname = ((probe.get("kernel") or {}).get("uname") or "").split()
        if len(uname) >= 2:
            names.add(uname[1])
    try:
        names.add(socket.gethostname())
    except OSError:
        pass
    out = set()
    for name in names:
        name = (name or "").strip()
        if len(name) >= 3:
            out.add(name)
            out.add(name.split(".")[0])
    return out


def redaction_rules(probe, env_file):
    rules = []  # (label, compiled regex, replacement)
    for name in sorted(host_candidates(probe), key=len, reverse=True):
        rules.append(("hostname", re.compile(re.escape(name), re.IGNORECASE), "<host>"))

    api_key = key_from_env_file(env_file) if env_file else None
    if api_key and len(api_key) >= 16:
        rules.append(("api-key", re.compile(re.escape(api_key)), "<api-key>"))

    # Only private ranges: a plain "any four dotted numbers" rule would also mangle
    # BIOS/firmware version strings ("2.0.1.0") that the report legitimately needs.
    rules.append(("ipv4", re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "<ip>"))
    lan_ip = ip_from_env_file(env_file) if env_file else None
    if lan_ip:
        rules.append(("ipv4", re.compile(re.escape(lan_ip)), "<ip>"))
    rules.append(("mac", re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"), "<mac>"))
    rules.append(("uuid", re.compile(
        r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b"),
        "<uuid>"))
    rules.append(("serial", re.compile(
        r"(?im)^(\s*(?:Serial Number|Asset Tag|SKU Number|Product UUID)\s*:\s*)\S.*$"),
        r"\1<redacted>"))
    rules.append(("serial", re.compile(
        r"(?i)\b(S/N|Serial(?: Number)?|Asset Tag)\s*[:=]\s*\S+"), r"\1: <redacted>"))
    return rules


def redact_report_dir(out, probe, env_file):
    """Rewrite every text file under OUT in place. Returns a per-label replacement count."""
    counts = {}
    for path in walk_files(out):
        name = os.path.basename(path)
        if name.endswith(TEXT_SKIP_SUFFIX) or not is_text_file(path):
            continue
        if os.path.basename(path) in ("redaction.json",):
            continue
        try:
            with open(path, "r", errors="replace") as f:
                original = f.read()
        except OSError:
            continue
        text = original
        for label, pattern, repl in redaction_rules(probe, env_file):
            text, n = pattern.subn(repl, text)
            if n:
                counts[label] = counts.get(label, 0) + n
        if text != original:
            try:
                with open(path, "w") as f:
                    f.write(text)
            except OSError as exc:
                sys.stderr.write("report: could not rewrite %s: %s\n" % (path, exc))
    return counts


# --------------------------------------------------------------------------- rendering ---
def status_rows(path):
    rows = []
    for line in read_text(path).splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            rows.append({
                "n": parts[0], "stage": parts[1], "status": parts[2],
                "seconds": int(parts[3]) if parts[3].isdigit() else 0,
                "detail": parts[4] if len(parts) > 4 else "",
            })
    return rows


def fmt_seconds(s):
    if s >= 3600:
        return "%dh %02dm" % (s // 3600, (s % 3600) // 60)
    if s >= 60:
        return "%dm %02ds" % (s // 60, s % 60)
    return "%ds" % s


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return out


def machine_rows(probe):
    if not probe:
        return [("(no probe.json)", "the probe stage did not run or failed")]
    cpu = probe.get("cpu") or {}
    lima = probe.get("numa") or {}
    mem = probe.get("memory") or {}
    knob = probe.get("kernel") or {}
    fw = probe.get("firmware") or {}
    isa = probe.get("isa") or {}
    osrel = knob.get("os") or {}
    sockets = cpu.get("sockets")
    cores = cpu.get("cores_per_socket")
    rows = [
        ("Host", (probe.get("host") or {}).get("hostname") or "?"),
        ("CPU", "%sx %s" % (sockets or "?", cpu.get("model") or "unknown")),
        ("Cores / threads", "%s cores / %s threads" % (
            (cores * sockets) if (cores and sockets) else "?", cpu.get("cpus") or "?")),
        ("NUMA", "%s node(s); cpus per node: %s" % (
            lima.get("nodes") or "?", ", ".join(lima.get("cpus") or []) or "-")),
    ]
    if lima.get("distance"):
        rows.append(("NUMA distances", " / ".join(
            ",".join(str(x) for x in row) for row in lima["distance"])))
    if mem.get("dimm_count"):
        mem_txt = "%s GiB visible; %s DIMMs %s @ %s MT/s (%s per socket)" % (
            mem.get("total_gib") or "?", mem["dimm_count"],
            ",".join(mem.get("dimm_types") or []) or "?",
            ",".join(str(x) for x in (mem.get("dimm_configured_mts")
                                      or mem.get("dimm_speeds_mts") or [])) or "?",
            mem.get("dimms_per_socket") or "?")
    else:
        mem_txt = "%s GiB visible; DIMM details not captured (dmidecode needs root)" % (
            mem.get("total_gib") or "?")
    if fw.get("bios_version") or fw.get("system_product"):
        fw_txt = "%s %s (%s); %s %s" % (
            fw.get("bios_vendor") or "?", fw.get("bios_version") or "?",
            fw.get("bios_date") or "?", fw.get("system_manufacturer") or "?",
            fw.get("system_product") or "?")
    else:
        fw_txt = "not captured (dmidecode needs root)"
    rows += [
        ("Memory", mem_txt),
        ("Firmware", fw_txt),
        ("Kernel / distro", "%s / %s" % (
            knob.get("release") or "?", osrel.get("pretty_name") or "?")),
        ("ISA", "avx %s / avx2 %s / fma %s / f16c %s / avx512f %s" % tuple(
            "yes" if isa.get(k) else "no" for k in ("avx", "avx2", "fma", "f16c",
                                                   "avx512f"))),
        ("Kernel knobs", "numa_balancing=%s; THP=%s (defrag %s); governor=%s; C-states: %s"
         % (knob.get("numa_balancing") if knob.get("numa_balancing") is not None else "-",
            knob.get("thp_enabled") or "-", knob.get("thp_defrag") or "-",
            ",".join((knob.get("governor") or {}).get("values") or []) or "-",
            ",".join((knob.get("cstates") or {}).get("enabled_deep") or []) or "C1 only")),
    ]
    hp = (knob.get("hugepages") or {}).get("counts") or {}
    if hp:
        rows.append(("Hugepages", ", ".join("%s kB: %s" % (k, v)
                                            for k, v in sorted(hp.items()))))
    disk = probe.get("disk") or []
    if disk:
        rows.append(("Disk", "; ".join("%s %s free of %s (%s)" % (
            d.get("mount"), d.get("avail"), d.get("size"), d.get("use_pct"))
            for d in disk[:3])))
    return rows


def bench_sections(out):
    files = sorted(glob.glob(os.path.join(out, "bench", "*.md")))
    if not files:
        return []
    lines = []
    for path in files:
        mode = os.path.splitext(os.path.basename(path))[0]
        body = read_text(path).strip().splitlines()
        lines += ["### `%s`" % mode, "", "```"]
        lines += body[:40]
        if len(body) > 40:
            lines.append("... (%d lines, see report/bench/%s.md)" % (len(body), mode))
        lines += ["```", ""]
    return lines


def spec_sweep_section(out):
    sweep = load_json(os.path.join(out, "spec-sweep.json"))
    if not sweep or sweep.get("schema") != "kit-spec-sweep/1":
        return []

    def cell(value, spec):
        return "-" if value is None else format(value, spec)

    lines = ["", "### Speculative depth sweep", "",
             "%s, one slot, %d-token context, %d greedy tokens per prompt (%s). "
             "Throughput uses generated tokens and decode time summed over the prompts."
             % (sweep["method"], sweep["context_tokens"], sweep["tokens_per_prompt"],
                ", ".join(sweep["prompts"])), ""]
    lines += md_table(["Depth", "Acceptance rate", "Accepted tokens / verify step",
                       "Tokens/s", "Speedup vs baseline"], [
        ["0 (no spec)" if row["depth"] == 0 else str(row["depth"]),
         cell(row["acceptance_rate"], ".2%"), cell(row["accepted_per_verify_step"], ".3f"),
         "%.2f" % row["tokens_per_second"], "%.3fx" % row["speedup_vs_baseline"]]
        for row in sweep["depths"]])
    return lines + [""]


def profile_section(out):
    path = os.path.join(out, "profile.json")
    if not os.path.isfile(path):
        return ["`llama-snb-tune --quick` did not produce a profile (not available in this "
                "build, or the stage was skipped)."]
    data = load_json(path)
    if not data:
        return ["`report/profile.json` exists but is not valid JSON (see log 06-tune)."]
    lines = []
    topo = data.get("topology") or {}
    nodes = topo.get("nodes") if isinstance(topo, dict) else None
    lines.append("- `schema` %s, tool %s" % (data.get("schema"), data.get("tool_version")))
    if isinstance(nodes, list):
        lines.append("- topology: %d node(s), %s package(s), %s core(s)" % (
            len(nodes), topo.get("packages"), topo.get("cores")))
    bw = data.get("bw_gbs")
    if bw:
        lines += ["", "```json"]
        snippet = json.dumps(bw, indent=1).splitlines()
        lines += snippet[:24]
        if len(snippet) > 24:
            lines.append("...")
        lines += ["```"]
    barrier = data.get("barrier_ns")
    if barrier:
        lines += ["", "barrier: `" + json.dumps(barrier)[:300] + "`"]
    if data.get("warnings"):
        lines.append("- tool warnings: %s" % "; ".join(str(w) for w in data["warnings"]))
    return lines


def kit_value(out, key):
    for line in read_text(os.path.join(out, "kit-run.txt")).splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return ""


NUMA_CHECK_RE = re.compile(r"NUMA-CHECK (OK|WARN|FAIL) ([a-z ]+?):\s*(.*)")


def numa_check_lines(out):
    """task 056: the engine's / llama-snb-tune's 'NUMA-CHECK <level> <topic>: ...' self-check lines from
    every log under report/, deduplicated (number fields folded so repeated runs collapse)."""
    seen = {}
    for path in walk_files(out):
        if not path.endswith((".log", ".md", ".txt")):
            continue
        rel = os.path.relpath(path, out).replace(os.sep, "/")
        for line in (read_text(path) or "").splitlines():
            m = NUMA_CHECK_RE.search(line)
            if not m:
                continue
            level, topic, msg = m.group(1), m.group(2).strip(), m.group(3).strip()
            key = (level, topic, re.sub(r"\d+(\.\d+)?", "#", msg))
            if key not in seen:
                seen[key] = {"level": level, "topic": topic, "msg": msg, "files": []}
            if rel not in seen[key]["files"]:
                seen[key]["files"].append(rel)
    order = {"FAIL": 0, "WARN": 1, "OK": 2}
    return sorted(seen.values(), key=lambda e: (order.get(e["level"], 3), e["topic"]))


def numa_check_section(out):
    entries = numa_check_lines(out)
    if not entries:
        return ["No `NUMA-CHECK` lines in the logs (single-node box, or no NUMA run happened: "
                "see `report/numa-check.log`)."]
    counts = {}
    for e in entries:
        counts[e["level"]] = counts.get(e["level"], 0) + 1
    lines = ["Engine self-checks (pinning, thread->node split, mbind placement verified with "
             "`move_pages`): %s." % ", ".join("%d %s" % (counts[k], k) for k in ("FAIL", "WARN", "OK")
                                             if counts.get(k)), ""]
    rows = []
    for e in entries[:40]:
        files = ", ".join("`%s`" % f for f in e["files"][:3]) + (" ..." if len(e["files"]) > 3 else "")
        rows.append(("**%s**" % e["level"] if e["level"] != "OK" else "OK", e["topic"], e["msg"][:400], files))
    lines += md_table(["level", "check", "message", "seen in"], rows)
    if len(entries) > 40:
        lines.append("")
        lines.append("(%d more, see the logs)" % (len(entries) - 40))
    return lines


def numa_maps_section(out):
    data = load_json(os.path.join(out, "numa-maps", "summary.json"))
    if not data:
        return ["No native NUMA page snapshot is available. The bench stage skips it under `--exec-prefix`."]
    if "error" in data:
        return ["NUMA page snapshot unavailable. %s. See `report/numa-maps/`." % data["error"]]

    classes = data["classes"]
    plan = data["plan"]
    nodes = set(plan)
    for row in classes.values():
        nodes.update(row["resident"])
    rows = []
    for cls, row in classes.items():
        for node in sorted(nodes, key=int):
            planned = plan.get(node, {}).get(cls)
            resident = row["resident"].get(node, 0)
            wrong = row["off_plan"].get(node, 0)
            if planned or resident:
                rows.append((cls, node, f"{planned:,}" if planned is not None else "—", f"{resident:,}",
                             f"**{wrong:,}**" if wrong else "0"))
    lines = [
        "Post-load `numa_maps` residency against `--numa-plan-dry-run`, in %s-byte base pages."
        % f"{data['page_size']:,}",
        "",
    ]
    lines += md_table(["tensor class", "Linux node", "planned bytes", "confirmed resident pages",
                       "confirmed off-plan pages"], rows)
    lines += [
        "",
        "Off-plan pages sit outside their bound node or, for interleaved weights, outside the plan's node set. "
        "Interleaved weights use a conservative per-node budget. KV uses the dry run's F32 reserve. "
        "Resident counts can include padding covered by huge pages.",
    ]
    unclear = ["%s ≤ %s" % (cls, f"{row['unverified']:,}") for cls, row in classes.items() if row["unverified"]]
    if unclear:
        lines += ["", "**Pages with uncertain ownership or residency** (upper bounds per class): " + ", ".join(unclear) + "."]
    if data["missing"]:
        lines += ["", "**No captured ranges** for " + ", ".join(data["missing"]) + "."]
    lines += ["", "Raw evidence and the dry-run plan are in `report/numa-maps/`."]
    return lines




def human_bytes(n):
    n = float(n or 0)
    if n >= 1e9:
        return "%.2f GB" % (n / 1e9)
    return "%.1f MB" % (n / 1e6)


def op_profile_section(out):
    files = sorted(glob.glob(os.path.join(out, "op-profile", "*.json")))
    if not files:
        return []
    lines = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        data = load_json(path)
        if not data:
            lines.append("- `report/op-profile/%s.json` is not valid JSON (see the stage log)." % name)
            continue
        build = data.get("build") or {}
        graphs = data.get("graphs") or {}
        totals = data.get("totals") or {}
        barrier = build.get("barrier") or {}
        numa = build.get("numa") or {}
        layouts = ", ".join("%s %s" % (l.get("name"), human_bytes(l.get("bytes")))
                            for l in (build.get("layouts") or []))
        repack = ", ".join("%s %s" % (r.get("type"), human_bytes(r.get("bytes")))
                           for r in (build.get("repack_types") or []))
        lines += ["### `%s`" % name, ""]
        lines.append("- %s decode graphs (batch %s), %s threads, barrier %s/%s groups, %s NUMA "
                     "node(s), %s replica(s)%s" % (
                         graphs.get("recorded"), graphs.get("batch"), build.get("threads"),
                         barrier.get("mode"), barrier.get("groups"), numa.get("nodes"),
                         numa.get("replicas"), " (fake nodes)" if numa.get("replicas_fake") else ""))
        if layouts:
            lines.append("- weight layouts: %s" % layouts)
        if repack:
            lines.append("- repacked weight types: %s" % repack)
        lines.append("- per token: **%.3f ms** wall = %.3f ms node spans + %.3f ms barrier/idle "
                     "(%.1f %%), %.1f nodes, %s weights read" % (
                         float(totals.get("wall_ms_per_token") or 0),
                         float(totals.get("node_ms_per_token") or 0),
                         float(totals.get("sync_ms_per_token") or 0),
                         100.0 * float(totals.get("sync_share") or 0),
                         float(totals.get("nodes_per_token") or 0),
                         human_bytes(1e9 * float(totals.get("weight_gb_per_token") or 0))))
        rows = (data.get("by_op") or [])[:8]
        if rows:
            lines.append("")
            lines += md_table(
                ["op", "nodes/token", "ms/token", "sync ms", "MB read", "GB/s"],
                [("`%s`" % r.get("op"), "%.1f" % float(r.get("nodes_per_token") or 0),
                  "%.3f" % float(r.get("wall_ms_per_token") or 0),
                  "%.3f" % float(r.get("sync_ms_per_token") or 0),
                  "%.1f" % (1000.0 * float(r.get("weight_gb_per_token") or 0)),
                  "%.1f" % float(r.get("achieved_gbps") or 0)) for r in rows])
        lines.append("")
    if lines:
        lines.append("Full tables: `report/op-profile/<tag>-<numa>-<barrier>.md`; JSON schema in "
                     "`docs/research/op-profile.md`. `sync` is the barrier/idle gap per node.")
        lines.append("")
    return lines


    for line in read_text(os.path.join(out, "kit-run.txt")).splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return ""


def kit_started(out):
    value = kit_value(out, "started_epoch")
    if value.isdigit():
        return int(value)
    return None


def build_report(args):
    out = args.out
    probe = load_json(args.probe) if args.probe else None
    rows = status_rows(args.status) if args.status else []
    if rows and not any(r["stage"] == "report" for r in rows):
        # this stage is still running while REPORT.md is rendered
        rows.append({"n": "09", "stage": "report", "status": "OK", "seconds": 0,
                     "detail": "this file + report.tar.gz"})
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    total_secs = sum(r["seconds"] for r in rows)
    overall = "OK"
    if counts.get("FAIL") or counts.get("ABORT"):
        overall = "FAILED"
    elif counts.get("WARN"):
        overall = "OK with warnings"
    status_word = " ".join("%d %s" % (v, k) for k, v in sorted(counts.items()))

    started = kit_started(out)
    started_txt = (datetime.fromtimestamp(started, tz=timezone.utc)
                   .strftime("%Y-%m-%dT%H:%M:%SZ") if started else "?")
    now_txt = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    L = []
    host_disp = ((probe or {}).get("host") or {}).get("hostname") or "<host>"
    L.append("# Field kit report: %s" % host_disp)
    L.append("")
    L.append("- kit %s · repo commit `%s`" % (args.kit_version, args.commit or "unknown"))
    L.append("- started %s, finished %s (stage time %s)" % (
        started_txt, now_txt, fmt_seconds(total_secs)))
    L.append("- overall: **%s** (%s)" % (overall, status_word or "no stages recorded"))
    L.append("")
    L.append("> Paste this file into a new issue in `levi-cm/legacy-avx-llama` and attach "
             "`report.tar.gz`. The generated API key is **not** in this report and not in "
             "the archive; it stays in `kit/server.env` on the box.")
    L.append("")

    L += ["## 1. Machine", ""]
    L += md_table(["item", "value"], machine_rows(probe))
    L.append("")

    L += ["## 2. Findings and suggested fixes", ""]
    warnings = (probe or {}).get("warnings") or []
    if warnings:
        L += md_table(["severity", "what", "fix"],
                      [(w.get("severity"), w.get("what"), w.get("fix")) for w in warnings])
    else:
        L.append("None: the probe found no known-bad BIOS/kernel setting."
                 if probe else "No probe data.")
    L.append("")

    L += ["## 3. Stages", ""]
    if rows:
        L += md_table(["#", "stage", "status", "time", "detail"],
                      [(r["n"], r["stage"], r["status"], fmt_seconds(r["seconds"]),
                        r["detail"]) for r in rows])
    else:
        L.append("No stage results were recorded.")
    L.append("")

    L += ["## 4. Build, ISA scan and tests", ""]
    for r in rows:
        if r["stage"] in ("build", "scan", "tests"):
            L.append("- **%s**: %s — %s (%s)" % (
                r["stage"], r["status"], r["detail"], fmt_seconds(r["seconds"])))
    if not any(r["stage"] in ("build", "scan", "tests") for r in rows):
        L.append("- Not run.")
    L.append("")
    L.append("Build flags: `-DCMAKE_BUILD_TYPE=Release`, `-march=sandybridge "
             "-mtune=sandybridge`, `GGML_NATIVE=OFF`, `GGML_AVX=ON`, `GGML_SSE42=ON`, "
             "`GGML_AVX2/FMA/F16C/BMI2/AVX512=OFF`.")
    exec_prefix = kit_value(out, "exec_prefix")
    if exec_prefix:
        L.append("")
        L.append("> **TEST MODE**: this run executed the built binaries through `%s`. The "
                 "numbers below come from that emulated run, not from this machine's CPU; do "
                 "not use them as target budgets." % exec_prefix)
    L.append("")

    L += ["## 5. Autotune profile", ""]
    L += profile_section(out)
    L.append("")

    L += ["### NUMA self-checks", ""]
    L += numa_check_section(out)
    L.append("")

    L += ["### NUMA page residency", ""]
    L += numa_maps_section(out)
    L.append("")

    L += ["## 6. Benchmarks", ""]
    if args.model:
        L.append("Model: `%s`. These are real-machine numbers (this box *is* the target), "
                 "thread counts and NUMA modes as shown." % args.model)
        L.append("")
    else:
        L.append("No `--model` was given, so no real-model benchmark ran. Re-run with "
                 "`--model /path/to/model.gguf` to add TG/PP tables.")
        L.append("")
    L += bench_sections(out)
    L += spec_sweep_section(out)
    L += op_profile_section(out)
    L.append("")

    L += ["## 7. Server configuration (D27)", ""]
    server_md = read_text(os.path.join(out, "server.md")).strip()
    if server_md:
        L += server_md.splitlines()
    else:
        L.append("Not generated (stage skipped).")
    L.append("")

    L += ["## 8. Files", ""]
    entries = []
    for path in walk_files(out):
        rel = os.path.relpath(path, out).replace(os.sep, "/")
        if rel == "report.tar.gz":
            continue
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        entries.append((rel, human_size(size)))
    for rel, size in entries:
        L.append("- `%s` (%s)" % (rel, size))
    L.append("")

    L += ["## 9. What this run could not verify", ""]
    skipped = [r for r in rows if r["status"] in ("SKIP", "NA", "ABORT")]
    if skipped:
        for r in skipped:
            L.append("- **%s** (`%s`): %s" % (r["stage"], r["status"], r["detail"]))
    else:
        L.append("- All stages ran.")
    L.append("- KLD/perplexity quality needs a model and the reference build; it is not "
             "part of the field kit v1.")
    L.append("- The static ISA scan is heuristic (mnemonics from `objdump`); the native run "
             "on this CPU is the ISA proof. libc/loader ifunc variants are not scanned.")
    L.append("")

    L += ["## 10. Redaction", ""]
    if args.redact:
        red_path = os.path.join(out, "redaction.json")
        red = load_json(red_path) or {}
        if red:
            L.append("Applied by default to every text file under `report/`: " +
                     ", ".join("%s (%d)" % (k, v) for k, v in sorted(red.items())) + ".")
        else:
            L.append("Redaction ran; nothing matched (no host name, private IP, MAC, "
                     "serial or API key found in the collected text).")
        L.append("Use `bash kit/run.sh --no-redact ...` to keep raw values.")
    else:
        L.append("**Redaction was disabled (`--no-redact`)**: this report may contain host "
                 "names, IP addresses and serial numbers. Do not post it publicly.")
    L.append("")

    L += ["## 11. How to run the server", "",
          "```", "bash kit/serve.sh /path/to/model.gguf", "```", "",
          "The kit never starts it. Clients send `Authorization: Bearer <key from "
          "kit/server.env>`. The slots, the context per slot, the KV cache type (Q8_0) and the "
          "speculation preset for this model's family are in section 7; edit `kit/server.env` "
          "(`LLAMA_SLOTS`, `LLAMA_CTX_PER_SLOT`, `LLAMA_DRAFT`, `LLAMA_EXTRA_ARGS`) and restart "
          "to change them. `serve.sh` prints what it decided before the server starts.", ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------ main -----
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="report directory")
    ap.add_argument("--status", help="report/status.tsv")
    ap.add_argument("--probe", help="report/probe.json")
    ap.add_argument("--commit", default="")
    ap.add_argument("--kit-version", default=KIT_VERSION_FALLBACK)
    ap.add_argument("--env-file", default="", help="kit/server.env (only used to scrub the key)")
    ap.add_argument("--model", default="")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--redact", dest="redact", action="store_true", default=True)
    group.add_argument("--no-redact", dest="redact", action="store_false")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.out):
        sys.stderr.write("report: output dir not found: %s\n" % args.out)
        return 2

    probe = load_json(args.probe) if args.probe else None
    if args.redact:
        counts = redact_report_dir(args.out, probe, args.env_file)
        with open(os.path.join(args.out, "redaction.json"), "w") as f:
            json.dump(counts, f, indent=1, sort_keys=True)
            f.write("\n")

    text = build_report(args)
    with open(os.path.join(args.out, "REPORT.md"), "w") as f:
        f.write(text)
    print("report: wrote %s (%d bytes)" % (os.path.join(args.out, "REPORT.md"), len(text)))
    if args.redact:
        print("report: redacted %s" % (", ".join("%s=%d" % (k, v) for k, v in
                                                 sorted(counts.items())) or "nothing"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
