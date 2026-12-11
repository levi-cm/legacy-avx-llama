#!/usr/bin/env python3
"""kit/lib/probe.py — field kit stage 1b: turn raw probe files into probe.json + probe.md.

    python3 kit/lib/probe.py --raw RAW_DIR --json OUT.json --md OUT.md --status OUT.status

Reads whatever kit/lib/probe_capture.sh managed to collect (every file is optional) and
flags known-bad settings from docs/research/target-hardware.md §2.4 (BIOS) and §5 (Linux).
It is deliberately a pure function of the raw directory, so the committed fixtures under
kit/tests/fixtures/ test it without any hardware.

No secret ever goes into the output: DIMM/system serial numbers, UUIDs and asset tags are
not copied, and there is no network information in probe.json at all.
"""
import argparse
import json
import os
import platform
import re
import socket
import sys
from datetime import datetime, timezone

SCHEMA = 1


# --------------------------------------------------------------------------- raw input ---
def read(raw, name):
    try:
        with open(os.path.join(raw, name), "r", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def parse_kv(text):
    """`Key: value` lines -> dict (first occurrence wins, keys stripped)."""
    d = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        if k and k not in d:
            d[k] = v.strip()
    return d


def to_int(s):
    if s is None:
        return None
    m = re.search(r"(\d[\d,]*)", str(s))
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def size_to_bytes(s):
    if not s:
        return None
    m = re.search(r"(\d+)\s*(kB|KB|MB|GB|TB)", s, re.I)
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2).upper()
    mult = {"KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}[unit]
    return n * mult


# ------------------------------------------------------------------------------ CPU ------
def parse_lscpu(text):
    d = parse_kv(text)
    sockets = to_int(d.get("Socket(s)"))
    cores_per_socket = to_int(d.get("Core(s) per socket"))
    threads_per_core = to_int(d.get("Thread(s) per core"))
    cpus = to_int(d.get("CPU(s)"))
    nodes = to_int(d.get("NUMA node(s)"))
    out = {
        "model": d.get("Model name"),
        "vendor": d.get("Vendor ID"),
        "cpus": cpus,
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": threads_per_core,
        "numa_nodes": nodes,
        "max_mhz": d.get("CPU max MHz"),
        "min_mhz": d.get("CPU min MHz"),
        "architecture": d.get("Architecture"),
        "virtualization": d.get("Virtualization"),
        "l3_per_socket_kb": None,
        "numa_cpu_lists": [],
    }
    m = re.search(r"L3 cache:\s*([\d.]+)\s*([KMG])iB", text)
    if m:
        mult = {"K": 1, "M": 1024, "G": 1024 ** 2}[m.group(2)]
        out["l3_per_socket_kb"] = int(float(m.group(1)) * mult * 1024)
    for line in text.splitlines():
        m = re.match(r"NUMA node(\d+) CPU\(s\):\s*(.*)", line)
        if m:
            out["numa_cpu_lists"].append({"node": int(m.group(1)), "cpus": m.group(2).strip()})
    out["numa_cpu_lists"].sort(key=lambda x: x["node"])
    return out


def parse_flags(text):
    flags = set(text.replace(",", " ").split())
    return {
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "fma": "fma" in flags,
        "f16c": "f16c" in flags,
        "avx512f": "avx512f" in flags,
        "sse4_2": "sse4_2" in flags,
        "ssse3": "ssse3" in flags,
        "sse4_1": "sse4_1" in flags,
        "aes": "aes" in flags,
        "pclmulqdq": "pclmulqdq" in flags,
        "popcnt": "popcnt" in flags,
        "osxsave": "xsave" in flags and "osxsave" in flags,
        "flag_count": len(flags),
    }


# ------------------------------------------------------------------------------ NUMA -----
def parse_numactl(text):
    """`numactl -H` -> nodes, cpus per node, distance matrix (or None if unusable)."""
    nodes = {}
    avail = None
    for line in text.splitlines():
        m = re.match(r"available:\s+(\d+)\s+nodes", line)
        if m:
            avail = int(m.group(1))
            continue
        m = re.match(r"node\s+(\d+)\s+cpus:\s*(.*)", line)
        if m:
            nodes.setdefault(int(m.group(1)), {})["cpus"] = m.group(2).strip()
            continue
        m = re.match(r"node\s+(\d+)\s+size:\s*(\d+)\s*MB", line)
        if m:
            nodes.setdefault(int(m.group(1)), {})["mem_mb"] = int(m.group(2))
            continue
        m = re.match(r"node\s+(\d+)\s+free:\s*(\d+)\s*MB", line)
        if m:
            nodes.setdefault(int(m.group(1)), {})["free_mb"] = int(m.group(2))
    dist = {}
    in_block = False
    for line in text.splitlines():
        if line.strip().startswith("node distances"):
            in_block = True
            continue
        if not in_block:
            continue
        m = re.match(r"\s*(\d+):\s+([\d\s]+)$", line)
        if m:
            dist[int(m.group(1))] = [int(x) for x in m.group(2).split()]
        elif dist and not line.strip():
            in_block = False
    if avail is None and not nodes:
        return None
    ids = sorted(nodes) if nodes else list(range(avail or 0))
    matrix = None
    if dist:
        matrix = [dist[i] for i in sorted(dist)]
    return {
        "source": "numactl",
        "nodes": len(ids) if ids else avail,
        "cpus": [nodes[i].get("cpus", "") for i in ids],
        "mem_mb": [nodes[i].get("mem_mb") for i in ids],
        "free_mb": [nodes[i].get("free_mb") for i in ids],
        "distance": matrix,
    }


def parse_sysfs_numa(text):
    nodes = []
    for line in text.splitlines():
        m = re.match(r"node(\d+)\s+cpus=(\S*)\s+mem_kb=(\d*)\s*dist=(.*)", line)
        if not m:
            continue
        dist = [int(x) for x in m.group(4).split()] if m.group(4).strip() else []
        nodes.append({
            "id": int(m.group(1)),
            "cpus": m.group(2),
            "mem_kb": int(m.group(3)) if m.group(3) else None,
            "dist": dist,
        })
    if not nodes:
        return None
    nodes.sort(key=lambda n: n["id"])
    matrix = [n["dist"] for n in nodes] if all(n["dist"] for n in nodes) else None
    return {
        "source": "sysfs",
        "nodes": len(nodes),
        "cpus": [n["cpus"] for n in nodes],
        "mem_mb": [round(n["mem_kb"] / 1024) if n["mem_kb"] else None for n in nodes],
        "free_mb": [None] * len(nodes),
        "distance": matrix,
    }


# ----------------------------------------------------------------------------- DIMMs -----
def parse_dmidecode17(text):
    """Memory Device blocks -> installed DIMM list (size/speed/type/rank/locator)."""
    dimms = []
    cur = None
    for line in text.splitlines():
        stripped = line.strip()
        indented = line[:1] in ("\t", " ") and stripped
        if stripped == "Memory Device":
            if cur:
                dimms.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        if indented and ":" in stripped:
            k, _, v = stripped.partition(":")
            if k:
                cur[k.strip()] = v.strip()
    if cur:
        dimms.append(cur)

    out = []
    for d in dimms:
        size = d.get("Size", "")
        if not size or size.startswith("No Module") or re.match(r"^0\s", size):
            continue
        speeds = []
        for key in ("Speed", "Configured Clock Speed"):
            v = to_int(d.get(key))
            if v:
                speeds.append(v)
        cfg = to_int(d.get("Configured Clock Speed"))
        out.append({
            "locator": d.get("Locator"),
            "size_bytes": size_to_bytes(size),
            "size_text": size,
            "type": d.get("Type"),
            "rank": d.get("Rank"),
            "speed_mts": to_int(d.get("Speed")),
            "configured_mts": cfg,
            "form_factor": d.get("Form Factor"),
        })
    return out


def parse_dmidecode_blocks(text):
    """Generic DMI type dump -> list of {header: {k: v}} blocks (first block only used)."""
    blocks = []
    cur = None
    for line in text.splitlines():
        stripped = line.strip()
        indented = line[:1] in ("\t", " ") and stripped
        if stripped.startswith("Handle "):
            if cur is not None:
                blocks.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        if indented and ":" in stripped:
            k, _, v = stripped.partition(":")
            if k:
                cur.setdefault(k.strip(), v.strip())
    if cur is not None:
        blocks.append(cur)
    return blocks


def parse_firmware(raw):
    def first(name):
        blocks = parse_dmidecode_blocks(read(raw, name))
        return blocks[0] if blocks else {}

    bios = first("dmidecode-0.txt")
    system = first("dmidecode-1.txt")
    board = first("dmidecode-2.txt")
    # Deliberately no Serial Number / UUID / Asset Tag: they never enter the report.
    return {
        "bios_vendor": bios.get("Vendor"),
        "bios_version": bios.get("Version"),
        "bios_date": bios.get("Release Date"),
        "system_manufacturer": system.get("Manufacturer"),
        "system_product": system.get("Product Name"),
        "system_family": system.get("Family"),
        "board_manufacturer": board.get("Manufacturer"),
        "board_product": board.get("Product Name"),
        "board_version": board.get("Version"),
    }


def parse_processors(raw):
    blocks = parse_dmidecode_blocks(read(raw, "dmidecode-4.txt"))
    out = []
    for b in blocks:
        if "Version" not in b:
            continue
        out.append({
            "version": b.get("Version"),
            "cores": to_int(b.get("Core Count")),
            "threads": to_int(b.get("Thread Count")),
            "current_mhz": to_int(b.get("Current Speed")),
            "max_mhz": to_int(b.get("Max Speed")),
        })
    return out


# ----------------------------------------------------------------------------- knobs -----
def parse_bracket_choice(text):
    """`[always] madvise never` -> always (the Yocto-style sysfs marker)."""
    m = re.search(r"\[(\w+)\]", text or "")
    if m:
        return m.group(1)
    v = (text or "").strip()
    return v or None


def parse_governors(text):
    per_cpu = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            per_cpu[parts[0]] = parts[1]
    values = sorted(set(per_cpu.values()))
    return {"per_cpu": len(per_cpu), "values": values,
            "current": values[0] if len(values) == 1 else (values or [None])[0]}


def parse_cstates(text):
    max_cstate = None
    states = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("/sys/module/") and "=" in line:
            k, _, v = line.partition("=")
            if k.endswith("max_cstate"):
                max_cstate = to_int(v)
            continue
        m = re.match(r"state\d+\s+name=(\S*)\s+latency=(\S*)\s+disable=(\S*)", line)
        if m:
            states.append({"name": m.group(1), "latency_us": to_int(m.group(2)),
                           "disabled": m.group(3) == "1"})
    enabled_deep = [s["name"] for s in states
                    if not s["disabled"] and s["name"] not in ("POLL", "C1", "C1E")]
    return {"max_cstate": max_cstate, "states": states, "enabled_deep": enabled_deep}


def parse_hugepages(text):
    out = {"counts": {}, "total_kb": None, "size_kb": None}
    for line in text.splitlines():
        m = re.match(r"hugepages-(\d+)kB\s+(\d+)", line.strip())
        if m:
            out["counts"][int(m.group(1))] = int(m.group(2))
        m = re.match(r"HugePages_Total:\s+(\d+)", line.strip())
        if m:
            out["total_pages"] = int(m.group(1))
        m = re.match(r"Hugepagesize:\s+(\d+)", line.strip())
        if m:
            out["size_kb"] = int(m.group(1))
    return out


def parse_meminfo(text):
    d = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line.strip())
        if m:
            d[m.group(1)] = int(m.group(2))
    return d


def parse_free(text):
    """`free -g` -> Mem total/used/free/available and Swap total in GiB."""
    res = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith("Mem:") and len(parts) >= 4:
            res.update(total_gib=to_int(parts[1]), used_gib=to_int(parts[2]),
                       free_gib=to_int(parts[3]), available_gib=to_int(parts[-1]))
        elif parts[0].startswith("Swap:") and len(parts) >= 2:
            res["swap_gib"] = to_int(parts[1])
    return res


def parse_df(text):
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 6 and parts[0].startswith("/"):
            rows.append({"fs": parts[0], "size": parts[1], "used": parts[2],
                         "avail": parts[3], "use_pct": parts[4], "mount": parts[5]})
    return rows


def parse_osrelease(text):
    """os-release uses KEY=value, not KEY: value."""
    d = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        d.setdefault(k.strip(), v.strip())
    def unquote(v):
        if v is None:
            return None
        return v.strip().strip('"').strip("'")
    return {"id": unquote(d.get("ID")), "version_id": unquote(d.get("VERSION_ID")),
            "pretty_name": unquote(d.get("PRETTY_NAME"))}


def cpu_list_len(text):
    """'0-7,32-39' -> 16; None when it does not parse."""
    if not text:
        return None
    n = 0
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            n += (int(b) - int(a) + 1) if b else 1
        except ValueError:
            return None
    return n


def parse_allowed(text):
    """/proc/self/status Cpus_allowed_list / Mems_allowed_list (task 056)."""
    res = {}
    for line in text.splitlines():
        m = re.match(r"(Cpus|Mems)_allowed_list:\s*(\S+)", line.strip())
        if m:
            res["cpus" if m.group(1) == "Cpus" else "mems"] = m.group(2)
    return res


# --------------------------------------------------------------------------- warnings ----
def warning(wid, severity, what, fix):
    return {"id": wid, "severity": severity, "what": what, "fix": fix}


def evaluate(probe, raw, emulated=False):
    """Known-bad settings from docs/research/target-hardware.md §2.4 and §5."""
    w = []
    isa = probe["isa"]
    cpu = probe["cpu"]
    numa = probe["numa"]
    knobs = probe["kernel"]
    mem = probe["memory"]

    if not isa["avx"]:
        if emulated:
            # Rehearsal run: kit/run.sh --exec-prefix executes every built binary through an
            # emulator, so this box does not need AVX itself. Still reported, as info.
            w.append(warning(
                "isa_no_avx", "info",
                "CPU reports no AVX, but this run executes the built binaries through the "
                "kit's exec prefix (test mode), so the box itself does not need AVX.",
                "No action for this rehearsal; a field report must come from a box that runs "
                "the binaries natively."))
        else:
            w.append(warning(
                "isa_no_avx", "fail",
                "CPU reports no AVX: this build uses AVX1 and will die with SIGILL on it.",
                "Run the kit on the 4x Xeon E5-4650 box (Sandy Bridge or newer with AVX)."))
    elif isa["avx2"] or isa["fma"] or isa["f16c"] or isa["avx512f"]:
        w.append(warning(
            "isa_not_snb", "info",
            "CPU is newer than Sandy Bridge (has %s). The build stays AVX1-only, so this "
            "is a valid dev check but NOT a target budget." % ", ".join(
                [n for n in ("avx2", "fma", "f16c", "avx512f") if isa[n]]),
            "No action; don't use this box's numbers to set target expectations."))

    model = (cpu.get("model") or "").lower()
    if model and "e5-46" not in model and "xeon" not in model:
        w.append(warning(
            "cpu_model_unexpected", "info",
            "CPU model is %r, target is Xeon E5-4650 (4 sockets)." % cpu.get("model"),
            "No action if this is a trial run; target reports must come from the 4S box."))

    sockets = cpu.get("sockets")
    nodes = numa.get("nodes")
    if nodes == 1 and ((sockets or 0) > 1 or (cpu.get("cpus") or 0) >= 16):
        w.append(warning(
            "numa_single_node", "warn",
            "Only 1 NUMA node is visible although %s sockets are reported: BIOS node "
            "interleaving is probably on, or the kernel was booted with numa=off." % sockets,
            "BIOS: NUMA = Enabled (node interleave off), Select Memory RAS = "
            "Maximum_Performance; remove numa=off from the kernel command line."))
    elif nodes and sockets and nodes != sockets:
        w.append(warning(
            "numa_nodes_mismatch", "warn",
            "%s NUMA nodes for %s sockets: sub-NUMA clustering or a VM is in play; the "
            "placement planner assumes one node per socket." % (nodes, sockets),
            "BIOS: NUMA = Enabled; on a VM pass through NUMA topology."))
    if nodes and nodes > 1:
        matrix = numa.get("distance") or []
        offdiag = set()
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                if i != j:
                    offdiag.add(v)
        if offdiag and len(offdiag) == 1:
            w.append(warning(
                "numa_distance_flat", "info",
                "All remote NUMA distances are equal (%s): synthetic/interleaved topology; "
                "hop-count based expert placement cannot be tuned." % offdiag.pop(),
                "Nothing to fix here; if this is a VM, pass a real NUMA topology."))

    nb = knobs.get("numa_balancing")
    if nb == 1:
        w.append(warning(
            "numa_balancing_on", "warn",
            "kernel.numa_balancing=1: the balancer unmaps pages for hinting faults and "
            "migrates them, adding jitter and fighting explicit placement.",
            "sysctl -w kernel.numa_balancing=0 and persist it in /etc/sysctl.d/99-llama.conf."))

    gov = knobs.get("governor")
    if gov.get("current") is None:
        w.append(warning(
            "cpufreq_absent", "info",
            "No cpufreq governor interface (VM or BIOS-controlled clock).",
            "No action; control the clock via BIOS (Energy Performance = Performance)."))
    elif set(gov.get("values") or []) - {"performance"}:
        w.append(warning(
            "governor_not_performance", "warn",
            "cpufreq governor is %s, not performance: clocks drop under load and the "
            "un-core/L3 clock follows the core clock." % ", ".join(gov.get("values")),
            "cpupower frequency-set -g performance (root) and BIOS Energy Performance = "
            "Performance, Turbo Boost = Enabled, Frequency Floor Override = Enabled."))

    cs = knobs.get("cstates") or {}
    if cs.get("enabled_deep"):
        w.append(warning(
            "cstates_deep", "warn",
            "Deep C-states are enabled (%s): idle cores slow the shared L3 and snoop "
            "responses during a token." % ", ".join(cs["enabled_deep"]),
            "BIOS: C-states = Disabled (or C1E only); fallback boot arg intel_idle.max_cstate=1."))
    elif cs.get("max_cstate") is not None and cs["max_cstate"] > 1:
        w.append(warning(
            "cstates_deep", "warn",
            "intel_idle.max_cstate=%d allows C-states deeper than C1." % cs["max_cstate"],
            "BIOS: C-states = Disabled, or boot with intel_idle.max_cstate=1."))

    cmdline = read(raw, "cmdline.txt")
    if re.search(r"\bnuma=off\b", cmdline):
        w.append(warning(
            "cmdline_numa_off", "warn",
            "Kernel command line contains numa=off.",
            "Remove numa=off from the boot loader configuration and reboot."))

    thp = knobs.get("thp_enabled")
    if thp == "never":
        w.append(warning(
            "thp_disabled", "warn",
            "Transparent huge pages are disabled: weights would use 4 KiB pages (TLB "
            "misses, cold 4 KiB prefetch restarts).",
            "echo madvise > /sys/kernel/mm/transparent_hugepage/enabled"))
    if knobs.get("thp_defrag") not in (None, "madvise", "always"):
        w.append(warning(
            "thp_defrag_odd", "info",
            "THP defrag is %r; madvise is the useful setting." % knobs.get("thp_defrag"),
            "echo madvise > /sys/kernel/mm/transparent_hugepage/defrag"))

    # task 056: a restricted shell (taskset / numactl / cgroup cpuset) silently shrinks the engine to the
    # allowed nodes and makes the tune stage's per-node pins fail
    n_allowed = cpu_list_len(knobs.get("cpus_allowed"))
    n_cpus = cpu.get("cpus")
    if n_allowed is not None and n_cpus and n_allowed < n_cpus:
        w.append(warning(
            "affinity_restricted", "warn",
            "This shell may use only %d of %d CPUs (Cpus_allowed_list %s): the engine uses only the "
            "allowed nodes and the tune stage's per-node measurements are unreliable."
            % (n_allowed, n_cpus, knobs.get("cpus_allowed")),
            "Run the kit without taskset/numactl, outside a restricted cgroup/container."))
    n_mems = cpu_list_len(knobs.get("mems_allowed"))
    if n_mems is not None and nodes and n_mems < nodes:
        w.append(warning(
            "mems_restricted", "warn",
            "Memory is restricted to node(s) %s of %d (cgroup cpuset or numactl --membind): "
            "per-node weight placement (mbind) to the other nodes fails."
            % (knobs.get("mems_allowed"), nodes),
            "Run the kit outside the restricted cgroup/container and without numactl --membind."))
    mmc = knobs.get("max_map_count")
    if isinstance(mmc, int) and mmc < 16384:
        w.append(warning(
            "max_map_count_low", "warn",
            "vm.max_map_count=%d: node-sharded experts use one mapping per (tensor, node); "
            "a big MoE needs a few thousand plus the model mmap." % mmc,
            "sysctl -w vm.max_map_count=262144"))

    zr = knobs.get("zone_reclaim_mode")
    if isinstance(zr, int) and zr != 0:
        w.append(warning(
            "zone_reclaim_nonzero", "info",
            "vm.zone_reclaim_mode=%d reclaims local zones instead of using remote memory."
            % zr,
            "sysctl -w vm.zone_reclaim_mode=0"))

    dimms = mem.get("dimms") or []
    if not dimms:
        w.append(warning(
            "dimm_info_missing", "info",
            "No DIMM information (dmidecode needs root): DDR3 speed and population are "
            "unknown, so the memory-bandwidth expectation cannot be checked.",
            "Re-run as root or with sudo available so dmidecode -t 17 can be captured."))
    else:
        cfg = [d["configured_mts"] for d in dimms if d.get("configured_mts")]
        speeds = cfg or [d["speed_mts"] for d in dimms if d.get("speed_mts")]
        if speeds:
            top = max(speeds)
            if top <= 1100:
                w.append(warning(
                    "dimm_speed_low", "warn",
                    "DIMMs run at %d MT/s, not 1333: with 4 channels this costs ~23%% of "
                    "theoretical bandwidth (170.7 -> 136 GB/s)." % top,
                    "BIOS: Low Voltage DDR Mode = Performance_Mode (keeps 1.5 V -> 1333), "
                    "DRAM Clock Throttling = Performance."))
            elif top > 1333:
                w.append(warning(
                    "dimm_speed_high", "info",
                    "DIMMs run at %d MT/s: on an E5-4650 v1 with 2 DIMMs/channel the "
                    "expected speed is 1333; 1600 means 1 DIMM/channel (fewer ranks) or a "
                    "v2 CPU." % top,
                    "No action; record it, the bandwidth budget uses the measured value."))
        per_socket = (len(dimms) / sockets) if sockets else len(dimms)
        if sockets and per_socket < 4:
            w.append(warning(
                "dimm_slots_empty", "warn",
                "Only %.1f DIMMs per socket: fewer than 4 memory channels are populated, "
                "so per-socket bandwidth is a fraction of the 42.7 GB/s peak." % per_socket,
                "Populate all 4 channels per socket (8 slots on a C420 M3)."))
        total_dimm = sum(d.get("size_bytes") or 0 for d in dimms)
        total_mem = (mem.get("total_kb") or 0) * 1024
        if total_mem and total_dimm >= 1.6 * total_mem:
            w.append(warning(
                "mirroring_suspected", "warn",
                "Installed DIMM capacity (%d GiB) is more than 1.6x visible RAM (%d GiB): "
                "BIOS memory RAS is probably Mirroring, which halves capacity and read "
                "bandwidth." % (total_dimm // 1024 ** 3, total_mem // 1024 ** 3),
                "BIOS: Select Memory RAS = Maximum_Performance (no mirroring, no lockstep)."))
        ranks = {d.get("rank") for d in dimms if d.get("rank")}
        if any(str(r) not in ("1", "2", "4", "8") for r in ranks):
            w.append(warning(
                "dimm_rank_unknown", "info",
                "DIMM rank strings not numeric: %s (informational only)."
                % ", ".join(sorted(str(r) for r in ranks)),
                "No action."))

    total_gib = mem.get("total_gib")
    if total_gib is not None and total_gib < 512:
        w.append(warning(
            "memory_small", "info",
            "Only %d GiB RAM visible (target is ~1 TB): large MoE models will not fit "
            "without tensor-parallel sharding." % total_gib,
            "No action; note it in the issue when filing the report."))

    hp = knobs.get("hugepages") or {}
    if hp.get("counts") and not hp["counts"].get(1048576):
        w.append(warning(
            "no_1g_hugepages", "info",
            "No 1 GB hugepages reserved (2 MB THP covers weight streaming; 1 GB pages only "
            "help random access into very large tables).",
            "Optional: reserve 1G pages per node in BIOS/kernel for KV-heavy runs."))

    if (mem.get("swap_gib") or 0) >= 4:
        w.append(warning(
            "swap_enabled", "info",
            "%d GiB swap is enabled: swapping during a run destroys token latency."
            % mem["swap_gib"],
            "swapoff -a if the box is dedicated to inference."))

    return w


# ----------------------------------------------------------------------------- main ------
def build(raw, emulated=False):
    lscpu = parse_lscpu(read(raw, "lscpu.txt"))
    flags = parse_flags(read(raw, "cpuinfo-flags.txt"))
    numa = parse_numactl(read(raw, "numactl-H.txt")) or parse_sysfs_numa(read(raw, "sysfs-numa.txt"))
    numa = numa or {"source": "none", "nodes": None, "cpus": [], "mem_mb": [],
                    "free_mb": [], "distance": None}
    dimms = parse_dmidecode17(read(raw, "dmidecode-17.txt"))
    meminfo = parse_meminfo(read(raw, "meminfo.txt"))
    free = parse_free(read(raw, "free-g.txt"))
    osrel = parse_osrelease(read(raw, "os-release.txt"))
    cstates = parse_cstates(read(raw, "cstates.txt"))
    hugepages = parse_hugepages(read(raw, "hugepages.txt"))
    zone = read(raw, "zone-reclaim.txt").strip()
    allowed = parse_allowed(read(raw, "self-allowed.txt"))
    max_map = to_int(read(raw, "max-map-count.txt").strip())
    thp_enabled = parse_bracket_choice(read(raw, "thp-enabled.txt"))
    thp_defrag = parse_bracket_choice(read(raw, "thp-defrag.txt"))
    gov = parse_governors(read(raw, "cpufreq.txt"))
    uname = read(raw, "uname.txt").strip()
    cmdline = read(raw, "cmdline.txt").strip()

    total_kb = meminfo.get("MemTotal")
    if not total_kb and free.get("total_gib"):
        total_kb = free["total_gib"] * 1024 * 1024
    memory = {
        "total_kb": total_kb,
        "total_gib": (total_kb // 1024 // 1024) if total_kb else None,
        "available_gib": (meminfo.get("MemAvailable") // 1024 // 1024)
        if meminfo.get("MemAvailable") else free.get("available_gib"),
        "swap_gib": free.get("swap_gib"),
        "dimm_count": len(dimms),
        "dimm_total_bytes": sum(d.get("size_bytes") or 0 for d in dimms) or None,
        "dimm_sizes": sorted({d["size_text"] for d in dimms}),
        "dimm_types": sorted({d["type"] for d in dimms if d.get("type")}),
        "dimm_ranks": sorted({str(d["rank"]) for d in dimms if d.get("rank")}),
        "dimm_speeds_mts": sorted({d["speed_mts"] for d in dimms if d.get("speed_mts")}),
        "dimm_configured_mts": sorted(
            {d["configured_mts"] for d in dimms if d.get("configured_mts")}),
        "dimms_per_socket": (round(len(dimms) / lscpu["sockets"], 1)
                             if lscpu.get("sockets") and dimms else None),
        "dimms": dimms,
    }

    kernel = {
        "uname": uname,
        "release": read(raw, "kernel.txt").strip() or None,
        "os": osrel,
        "cmdline": cmdline or None,
        "numa_balancing": to_int(read(raw, "numa_balancing.txt")),
        "thp_enabled": thp_enabled,
        "thp_defrag": thp_defrag,
        "hugepages": hugepages,
        "governor": gov,
        "cpufreq_driver": (read(raw, "cpufreq-driver.txt").strip() or None),
        "cstates": cstates,
        "zone_reclaim_mode": to_int(zone),
        "cpus_allowed": allowed.get("cpus"),
        "mems_allowed": allowed.get("mems"),
        "max_map_count": max_map,
        "modules": read(raw, "modules.txt").strip() or None,
    }

    raw_host = (read(raw, "hostname.txt").strip().split() or [None])[0]
    probe = {
        "schema": SCHEMA,
        "host": {"hostname": raw_host or socket.gethostname()},
        "cpu": lscpu,
        "isa": flags,
        "numa": numa,
        "memory": memory,
        "kernel": kernel,
        "firmware": parse_firmware(raw),
        "processors": parse_processors(raw),
        "disk": parse_df(read(raw, "df.txt")),
    }
    probe["warnings"] = evaluate(probe, raw, emulated)
    probe["emulated"] = bool(emulated)
    sev = [x["severity"] for x in probe["warnings"]]
    probe["checks"] = {"blockers": sev.count("fail"), "warnings": sev.count("warn"),
                       "infos": sev.count("info")}
    return probe


def summarize(probe):
    cpu = probe["cpu"]
    lima = probe["numa"]
    mem = probe["memory"]
    isa = probe["isa"]
    parts = []
    if cpu.get("model"):
        model = re.sub(r"\(R\)|\(TM\)|CPU|@.*", "", cpu["model"]).strip()
        model = re.sub(r"\s+", " ", model)
        parts.append(("%sx %s" % (cpu.get("sockets"), model)) if cpu.get("sockets") else model)
    if lima.get("nodes"):
        parts.append("%s NUMA node%s" % (lima["nodes"], "" if lima["nodes"] == 1 else "s"))
    if mem.get("total_gib"):
        parts.append("%d GiB" % mem["total_gib"])
    if mem.get("dimm_count"):
        cfg = mem.get("dimm_configured_mts") or []
        speed = (" @ %d MT/s" % cfg[-1]) if cfg else ""
        parts.append("%d DIMMs%s" % (mem["dimm_count"], speed))
    if isa["avx"]:
        parts.append("AVX yes/AVX2 no" if not isa["avx2"] else "AVX2 present (not SNB)")
    else:
        parts.append("no AVX")
    c = probe["checks"]
    parts.append("%d warning%s, %d blocker%s" % (
        c["warnings"], "" if c["warnings"] == 1 else "s",
        c["blockers"], "" if c["blockers"] == 1 else "s"))
    return ", ".join(parts)


def shorten_lists(lists, max_items=3, max_chars=40):
    """`0-7,16-23 / 8-15,24-31 / ...` -> compact one-liner for the markdown table."""
    parts = []
    for item in lists[:max_items]:
        s = str(item)
        if len(s) > max_chars:
            s = s[:max_chars] + "..."
        parts.append(s)
    out = " / ".join(parts)
    if len(lists) > max_items:
        out += " / ... (%d)" % len(lists)
    return out or "-"


def render_md(probe):
    cpu = probe["cpu"]
    lima = probe["numa"]
    mem = probe["memory"]
    knob = probe["kernel"]
    fw = probe["firmware"]
    isa = probe["isa"]
    osrel = knob.get("os") or {}
    lines = ["# Machine probe", ""]
    rows = [
        ("CPU", "%sx %s" % (cpu.get("sockets") or "?", cpu.get("model") or "unknown")),
        ("Cores / threads", "%s / %s (threads per core %s)" % (
            (cpu.get("cores_per_socket") or 0) * (cpu.get("sockets") or 0) or "?",
            cpu.get("cpus") or "?", cpu.get("threads_per_core") or "?")),
        ("NUMA", "%s node(s), cpus per node: %s" % (
            lima.get("nodes") or "?", shorten_lists(lima.get("cpus") or []))),
        ("Memory", ("%s GiB visible, %s DIMMs %s @ %s MT/s, %s per socket" % (
            mem.get("total_gib") or "?", mem["dimm_count"],
            ",".join(mem.get("dimm_types") or []) or "?",
            ",".join(str(x) for x in (mem.get("dimm_configured_mts")
                                      or mem.get("dimm_speeds_mts") or [])) or "?",
            mem.get("dimms_per_socket") or "?"))
         if mem.get("dimm_count") else
         ("%s GiB visible, DIMM details not captured (needs root)"
          % (mem.get("total_gib") or "?"))),
        ("Firmware", ("%s %s (%s), %s %s" % (
            fw.get("bios_vendor"), fw.get("bios_version"), fw.get("bios_date"),
            fw.get("system_manufacturer"), fw.get("system_product")))
         if fw.get("bios_version") or fw.get("system_product")
         else "not captured (dmidecode needs root)"),
        ("Kernel / distro", "%s / %s" % (knob.get("release") or "?",
                                         osrel.get("pretty_name") or "?")),
        ("ISA", "avx %s, avx2 %s, fma %s, f16c %s, avx512f %s" % tuple(
            "yes" if isa[k] else "no" for k in ("avx", "avx2", "fma", "f16c", "avx512f"))),
        ("Kernel knobs", "numa_balancing=%s · THP=%s (defrag %s) · governor=%s · "
                         "C-states: %s" % (
                             knob.get("numa_balancing") if knob.get("numa_balancing")
                             is not None else "-",
                             knob.get("thp_enabled") or "-", knob.get("thp_defrag") or "-",
                             ",".join(knob.get("governor", {}).get("values") or []) or "-",
                             ",".join(knob.get("cstates", {}).get("enabled_deep") or [])
                             or "C1 only")),
    ]
    if lima.get("distance"):
        rows.insert(3, ("NUMA distances", " / ".join(
            ",".join(str(x) for x in row) for row in lima["distance"])))
    lines += ["| item | value |", "|---|---|"]
    for k, v in rows:
        lines.append("| %s | %s |" % (k, v))
    lines.append("")
    if probe["warnings"]:
        lines += ["## Findings", "", "| severity | what | suggested fix |", "|---|---|---|"]
        for w in probe["warnings"]:
            lines.append("| %s | %s | %s |" % (w["severity"], w["what"], w["fix"]))
        lines.append("")
    else:
        lines += ["## Findings", "", "None: the probe found no known-bad BIOS/kernel "
                  "setting.", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True, help="directory written by probe_capture.sh")
    ap.add_argument("--json", help="write probe.json here")
    ap.add_argument("--md", help="write the human probe summary here")
    ap.add_argument("--status", help="write a one-line stage status file here")
    ap.add_argument("--kit-version", default="0.0.0")
    ap.add_argument("--emulated", action="store_true",
                    help="binaries run through an emulator prefix (kit --exec-prefix): a "
                         "missing AVX on this box is info, not a blocker")
    ap.add_argument("--schema-only", action="store_true",
                    help="print probe.json to stdout and nothing else")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.raw):
        sys.stderr.write("probe: raw dir not found: %s\n" % args.raw)
        return 2
    probe = build(args.raw, emulated=args.emulated)
    probe["kit_version"] = args.kit_version
    probe["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    probe["python"] = platform.python_version()
    probe["probe_rc"] = {}
    rc_path = os.path.join(args.raw, "_rc.txt")
    if os.path.isfile(rc_path):
        with open(rc_path, "r", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[0] != "file":
                    try:
                        probe["probe_rc"][parts[0]] = int(parts[1])
                    except ValueError:
                        pass

    text = json.dumps(probe, indent=2, sort_keys=False) + "\n"
    if args.json:
        with open(args.json, "w") as f:
            f.write(text)
    if args.md:
        with open(args.md, "w") as f:
            f.write(render_md(probe))
    summary = summarize(probe)
    if args.status:
        with open(args.status, "w") as f:
            f.write("summary=%s\nwarnings=%d\nfails=%d\n" % (
                summary, probe["checks"]["warnings"], probe["checks"]["blockers"]))
    if args.schema_only:
        sys.stdout.write(text)
    else:
        print("probe: " + summary)
        for w in probe["warnings"]:
            print("  [%s] %s" % (w["severity"], w["what"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
