#!/usr/bin/env python3
"""Capture NUMA residency after a replicate-mode server finishes loading."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import subprocess
import sys
import time


CLASSES = ("dense", "experts", "engram-rows", "lookup/head", "kv")


def parse_plan(log):
    plan = {}
    for line in log.splitlines():
        if match := re.match(r"\s*node (\d+): free=\d+ budget=\d+ planned=\d+ (.*)", line):
            fields = dict(re.findall(r"([\w/-]+)=(\d+)", match[2]))
            plan[int(match[1])] = {cls: int(fields[cls]) for cls in CLASSES}
    if not plan:
        raise ValueError("NUMA load plan missing")
    return plan


def parse_trace(log, page_size):
    regions = []
    reservations = []
    for line in log.splitlines():
        if match := re.search(r"NUMA-MAP-REGION (0x[0-9a-f]+) (0x[0-9a-f]+) (\S+) (-?\d+)$", line):
            lo, hi = int(match[1], 16), int(match[2], 16)
            if hi <= lo or match[3] not in CLASSES:
                raise ValueError("invalid NUMA placement range")
            regions.append((lo // page_size, (hi + page_size - 1) // page_size, (match[3], int(match[4]))))
        elif match := re.search(r"NUMA-MAP-RESERVATION (0x[0-9a-f]+) (0x[0-9a-f]+)$", line):
            reservations.append((int(match[1], 16) // page_size, int(match[2], 16) // page_size))
    if not regions:
        raise ValueError("NUMA placement ranges missing")

    # A replica of one class owns its mmap padding too. Mixed-class replicas retain
    # their tensor ranges, since their padding has no single class to charge.
    regions.sort()
    starts = [lo for lo, _, _ in regions]
    for lo, hi in reservations:
        contained = regions[bisect_left(starts, lo):bisect_left(starts, hi)]
        owners = {key for _, _, key in contained}
        if len(owners) == 1:
            regions.append((lo, hi, owners.pop()))
    return regions


def ownership_spans(regions):
    """Split at every range boundary. Two classes may claim the same base page."""
    events = defaultdict(Counter)
    for lo, hi, key in regions:
        events[lo][key] += 1
        events[hi][key] -= 1
    active = Counter()
    previous = 0
    for pos, event in sorted(events.items()):
        if active and previous < pos:
            yield previous, pos, tuple(active)
        active.update(event)
        active = +active
        previous = pos


def mapping_counts(numa_maps, page_size):
    counts = {}
    for line in numa_maps.splitlines():
        address, *fields = line.split()
        unit = next((int(f.split("=")[1]) * 1024 for f in fields if f.startswith("kernelpagesize_kB=")), page_size)
        counts[int(address, 16) // page_size] = {
            int(match[1]): int(match[2]) * unit // page_size
            for f in fields if (match := re.fullmatch(r"N(\d+)=(\d+)", f))
        }
    return counts


def summarize(plan, log, maps, numa_maps, page_size):
    regions = parse_trace(log, page_size)
    counts = mapping_counts(numa_maps, page_size)
    stats = {cls: {"resident": Counter(), "off_plan": Counter(), "unverified": 0} for cls in CLASSES}
    spans = list(ownership_spans(regions))
    ends = [hi for _, hi, _ in spans]
    unmatched = Counter()
    for lo, hi, owners in spans:
        for key in owners:
            unmatched[key] += hi - lo
    nodes = set(plan)
    discovered = set()
    for line in maps.splitlines():
        first, last = line.split(maxsplit=1)[0].split("-")
        lo, hi = int(first, 16) // page_size, int(last, 16) // page_size
        claimed = Counter()
        exclusive = Counter()
        for i in range(bisect_left(ends, lo + 1), len(spans)):
            start, end, owners = spans[i]
            if start >= hi:
                break
            pages = min(end, hi) - max(start, lo)
            for key in owners:
                claimed[key] += pages
            if len(owners) == 1:
                exclusive[owners[0]] += pages
        resident = counts.get(lo)
        total = sum(resident.values()) if resident is not None else 0
        valid = resident is not None and total <= hi - lo
        for key, pages in claimed.items():
            cls, wanted = key
            discovered.add(cls)
            unmatched[key] -= pages
            row = stats[cls]
            if not valid:
                row["unverified"] += pages
                continue
            # numa_maps counts belong to the whole VMA. For a partial overlap only
            # count pages that cannot fit outside this owner's exclusive range.
            outside = hi - lo - exclusive[key]
            confirmed = 0
            for node, actual in resident.items():
                certain = max(0, actual - outside)
                if certain:
                    row["resident"][node] += certain
                    if node != wanted and (wanted >= 0 or node not in nodes):
                        row["off_plan"][node] += certain
                    confirmed += certain
            row["unverified"] += min(pages, total) - confirmed
    if not counts or not discovered:
        raise ValueError("proc maps and NUMA ranges do not describe the same process")
    for (cls, _), pages in unmatched.items():
        stats[cls]["unverified"] += pages
    missing = [cls for cls in CLASSES if cls not in discovered and any(row[cls] for row in plan.values())]
    return {"page_size": page_size, "plan": plan, "classes": stats, "missing": missing}


def wait_ready(child, log, deadline):
    pending = b""
    with selectors.DefaultSelector() as selector:
        selector.register(child.stdout, selectors.EVENT_READ)
        while selector.select(max(0, deadline - time.monotonic())):
            chunk = os.read(child.stdout.fileno(), 65536)
            if not chunk:
                raise ValueError("server exited before it finished loading")
            log.write(chunk)
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()
            if any(b"listening on http://127.0.0.1:" in line for line in lines):
                return
            if time.monotonic() >= deadline:
                break
    raise TimeoutError("server did not finish loading before the timeout")


def capture(out, timeout, command):
    deadline = time.monotonic() + timeout
    env = dict(os.environ, GGML_NUMA_MAPS="1", LLAMA_API_KEY=secrets.token_hex(32))
    env.pop("LLAMA_ARG_NO_API_KEY", None)
    with (out / "plan.log").open("wb") as target:
        dry = subprocess.run(command + ["--numa-plan-dry-run"], env=env, stdin=subprocess.DEVNULL,
                             stdout=target, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if dry.returncode:
        raise ValueError(f"--numa-plan-dry-run exited {dry.returncode}, see plan.log")
    plan = parse_plan((out / "plan.log").read_text(errors="replace"))
    with (out / "engine.log").open("wb") as log, subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True) as child:
        try:
            wait_ready(child, log, deadline)
            proc = Path("/proc") / str(child.pid)
            maps = (proc / "maps").read_text()
            numa_maps = (proc / "numa_maps").read_text()
            (out / "maps.txt").write_text(maps)
            (out / "numa_maps.txt").write_text(numa_maps)
            if shutil.which("numastat"):
                with (out / "numastat.txt").open("wb") as target:
                    try:
                        subprocess.run(["numastat", "-p", str(child.pid)], stdout=target,
                                       stderr=subprocess.STDOUT, timeout=5, check=False)
                    except subprocess.TimeoutExpired:
                        target.write(b"numastat timed out\n")
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    pass
    engine_log = (out / "engine.log").read_text(errors="replace")
    if plan != parse_plan(engine_log):
        raise ValueError("dry-run and live load plans differ")
    return summarize(plan, engine_log, maps, numa_maps, os.sysconf("SC_PAGE_SIZE"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or args.timeout <= 0:
        parser.error("a server command and positive timeout are required")
    signal.signal(signal.SIGTERM, interrupt)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("plan.log", "engine.log", "maps.txt", "numa_maps.txt", "numastat.txt"):
        (args.out / name).unlink(missing_ok=True)
    result = args.out / "summary.json"
    try:
        data = capture(args.out, args.timeout, args.command)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        data = {"error": str(exc)}
    result.write_text(json.dumps(data, indent=2) + "\n")
    if "error" in data:
        print("NUMA maps: " + data["error"], file=sys.stderr)
        return 2
    wrong = sum(sum(row["off_plan"].values()) for row in data["classes"].values())
    unclear = sum(row["unverified"] for row in data["classes"].values())
    print(f"NUMA maps: {wrong} confirmed off-plan pages, up to {unclear} unverified")
    return int(bool(wrong or unclear or data["missing"]))


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    sys.exit(main())
