#!/usr/bin/env python3
"""kit/lib/sysinfo.py — turn kit/sysinfo.sh's raw capture directory into one JSON file.

    python3 kit/lib/sysinfo.py --raw RAW_DIR --out sysinfo.json [--redact]

The JSON holds the full RAM configuration (every DIMM slot with all its DMI fields, the memory
arrays, per-NUMA-node memory, EDAC/ECC error counters) and the full system information (CPU,
NUMA, board/BIOS, kernel knobs, sensors, BMC event log, kernel log, disks, PCI devices,
toolchain). The field kit's own probe (kit/lib/probe.py) supplies the parsed facts and its
known-bad-setting checks; `raw` keeps every captured file verbatim.

Pure function of the raw directory (stdlib only, Python 3.6+), so the fixtures under
kit/tests/ test it without hardware. `--redact` uses the field kit report's rules (host name,
private IPv4, MAC, UUID, serial numbers, asset tags) on every string, plus serial/UUID keys.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import probe  # noqa: E402
import report  # noqa: E402  (redaction rules shared with the kit report)

SCHEMA = "lavx-sysinfo/1"
RAW_TEXT_LIMIT = 4 * 1024 * 1024
SECRET_KEYS = {"serial", "serial number", "serial_number", "uuid", "product uuid", "asset tag",
               "asset_tag", "sku number", "board serial", "product serial", "chassis serial"}


# --------------------------------------------------------------------------- raw input ---
def load_raw(raw):
    """All capture files -> ({name: text}, {name: rc}). rc is an int, 'skipped-root' or None."""
    texts, rcs = OrderedDict(), {}
    rc_text = probe.read(raw, "_rc.txt")
    for line in rc_text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            rcs[parts[0]] = int(parts[1]) if parts[1].lstrip("-").isdigit() else parts[1]
    try:
        names = sorted(os.listdir(raw))
    except OSError:
        names = []
    for name in names:
        if name == "_rc.txt" or not os.path.isfile(os.path.join(raw, name)):
            continue
        text = probe.read(raw, name)
        if len(text) > RAW_TEXT_LIMIT:
            text = text[:RAW_TEXT_LIMIT] + "\n[truncated by sysinfo.py at %d bytes]\n" % RAW_TEXT_LIMIT
        texts[name] = text
    return texts, rcs


def native_json(text):
    """Output of a tool's JSON mode -> parsed object, or None when it is not JSON."""
    t = (text or "").strip()
    if not t or t[0] not in "[{":
        return None
    try:
        return json.loads(t)
    except ValueError:
        return None


def num(v):
    """'1333 MT/s' -> 1333; '42' -> 42; anything else unchanged."""
    if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
        return int(v.strip())
    return v


# --------------------------------------------------------------------------- dmidecode ---
def parse_dmi(text):
    """Full `dmidecode` output -> [{handle, type, title, fields}]; list-valued keys
    (Characteristics:, Flags:, ...) become lists of their indented lines."""
    blocks = []
    cur = None
    list_key, list_indent = None, 0
    for line in (text or "").splitlines():
        stripped = line.strip()
        m = re.match(r"Handle (0x[0-9A-Fa-f]+), DMI type (\d+)", stripped)
        if m:
            cur = {"handle": m.group(1), "type": int(m.group(2)), "title": None,
                   "fields": OrderedDict()}
            blocks.append(cur)
            list_key = None
            continue
        if cur is None or not stripped:
            if not stripped:
                list_key = None
            continue
        indent = len(line) - len(line.lstrip("\t "))
        if cur["title"] is None:
            cur["title"] = stripped
            continue
        if list_key is not None and indent > list_indent:
            cur["fields"][list_key].append(stripped)
            continue
        list_key = None
        if ":" in stripped:
            k, _, v = stripped.partition(":")
            k, v = k.strip(), v.strip()
            if not k:
                continue
            key = k
            n = 2
            while key in cur["fields"]:
                key = "%s (%d)" % (k, n)
                n += 1
            if v == "":
                cur["fields"][key] = []
                list_key, list_indent = key, indent
            else:
                cur["fields"][key] = v
    return blocks


def dmi_of_type(blocks, t):
    return [b for b in blocks if b["type"] == t]


def dimm_slot(b):
    f = b["fields"]
    size = f.get("Size", "") if isinstance(f.get("Size"), str) else ""
    populated = bool(size) and not re.match(r"(?i)^(no module|not installed|0\s|unknown)", size)
    return OrderedDict([
        ("handle", b["handle"]),
        ("locator", f.get("Locator")),
        ("bank_locator", f.get("Bank Locator")),
        ("populated", populated),
        ("size_bytes", probe.size_to_bytes(size) if populated else 0),
        ("type", f.get("Type")),
        ("type_detail", f.get("Type Detail")),
        ("speed_mts", probe.to_int(f.get("Speed"))),
        ("configured_mts", probe.to_int(f.get("Configured Memory Speed") or f.get("Configured Clock Speed"))),
        ("rank", num(f.get("Rank"))),
        ("manufacturer", f.get("Manufacturer")),
        ("part_number", (f.get("Part Number") or "").strip() or None),
        ("serial_number", f.get("Serial Number")),
        ("total_width", f.get("Total Width")),
        ("data_width", f.get("Data Width")),
        ("form_factor", f.get("Form Factor")),
        ("configured_voltage", f.get("Configured Voltage")),
        ("array_handle", f.get("Array Handle")),
        ("fields", f),
    ])


def count(values):
    c = Counter(v for v in values if v not in (None, "", "Unknown", "Not Specified"))
    return OrderedDict(sorted(((str(k), n) for k, n in c.items()), key=lambda kv: kv[0]))


def memory_config(blocks):
    """DMI types 16/17/19 -> the RAM configuration with a summary."""
    arrays = [OrderedDict([("handle", b["handle"])] + list(b["fields"].items()))
              for b in dmi_of_type(blocks, 16)]
    slots = [dimm_slot(b) for b in dmi_of_type(blocks, 17)]
    mapped = [OrderedDict([("handle", b["handle"])] + list(b["fields"].items()))
              for b in dmi_of_type(blocks, 19)]
    pop = [s for s in slots if s["populated"]]
    total = sum(s["size_bytes"] or 0 for s in pop)
    summary = OrderedDict([
        ("slots_total", len(slots)),
        ("slots_populated", len(pop)),
        ("slots_reported_by_arrays", sum(probe.to_int(a.get("Number Of Devices")) or 0 for a in arrays) or None),
        ("installed_bytes", total or None),
        ("installed_gib", round(total / 1024 ** 3, 1) if total else None),
        ("max_capacity", [a.get("Maximum Capacity") for a in arrays] or None),
        ("error_correction", sorted({a.get("Error Correction Type") for a in arrays if a.get("Error Correction Type")})),
        ("sizes", count(s["fields"].get("Size") for s in pop)),
        ("types", count(s["type"] for s in pop)),
        ("type_details", count(s["type_detail"] for s in pop)),
        ("rated_speeds_mts", count(s["speed_mts"] for s in pop)),
        ("configured_speeds_mts", count(s["configured_mts"] for s in pop)),
        ("ranks", count(s["rank"] for s in pop)),
        ("manufacturers", count(s["manufacturer"] for s in pop)),
        ("part_numbers", count(s["part_number"] for s in pop)),
        ("voltages", count(s["configured_voltage"] for s in pop)),
        ("populated_locators", [s["locator"] for s in pop]),
        ("empty_locators", [s["locator"] for s in slots if not s["populated"]]),
    ])
    return OrderedDict([("summary", summary), ("arrays", arrays), ("slots", slots),
                        ("mapped_ranges", mapped)])


# ------------------------------------------------------------------------------ memory ---
def parse_meminfo_full(text):
    """/proc/meminfo (or a node's meminfo) -> {key: int}; values in kB unless the key is a count."""
    d = OrderedDict()
    for line in (text or "").splitlines():
        m = re.match(r"^(?:Node \d+ )?([^:]+):\s+(\d+)(?:\s*kB)?\s*$", line.strip())
        if m:
            d[m.group(1).strip()] = int(m.group(2))
    return d


def parse_node_meminfo(text):
    """node-meminfo.txt -> {node0: {meminfo..., hugepages: {...}}}."""
    nodes = OrderedDict()
    cur = None
    for line in (text or "").splitlines():
        m = re.match(r"^== (node\d+)\s*$", line.strip())
        if m:
            cur = nodes.setdefault(m.group(1), OrderedDict([("meminfo_kb", OrderedDict()), ("hugepages", OrderedDict())]))
            continue
        if cur is None:
            continue
        h = re.match(r"^node\d+ (hugepages-\S+) \S+: nr=(\d*) free=(\d*)", line.strip())
        if h:
            cur["hugepages"][h.group(1)] = {"nr": num(h.group(2)), "free": num(h.group(3))}
            continue
        cur["meminfo_kb"].update(parse_meminfo_full(line))
    return nodes


def parse_edac(text):
    """`grep -r . /sys/devices/system/edac/mc/` -> {available, ce_total, ue_total, controllers}."""
    text = text or ""
    if "edac: not available" in text or "/edac/mc/" not in text:
        return OrderedDict([("available", False), ("ce_total", None), ("ue_total", None), ("controllers", {})])
    ctrls = OrderedDict()
    for line in text.splitlines():
        m = re.match(r"^/sys/devices/system/edac/mc/([^:]+):(.*)$", line)
        if not m:
            continue
        parts = m.group(1).split("/")
        value = num(m.group(2).strip())
        mc = ctrls.setdefault(parts[0], OrderedDict())
        if len(parts) == 2:
            mc[parts[1]] = value
        elif len(parts) >= 3:
            mc.setdefault(parts[1], OrderedDict())
            if isinstance(mc[parts[1]], dict):
                mc[parts[1]]["/".join(parts[2:])] = value
    ce = sum(mc.get("ce_count") for mc in ctrls.values() if isinstance(mc.get("ce_count"), int))
    ue = sum(mc.get("ue_count") for mc in ctrls.values() if isinstance(mc.get("ue_count"), int))
    return OrderedDict([("available", True), ("ce_total", ce), ("ue_total", ue), ("controllers", ctrls)])


# --------------------------------------------------------------------------- CPU / misc ---
def parse_kv_lines(text, sep="="):
    d = OrderedDict()
    for line in (text or "").splitlines():
        if sep in line:
            k, _, v = line.partition(sep)
            if k.strip():
                d[k.strip()] = num(v.strip())
    return d


def parse_vulnerabilities(text):
    d = OrderedDict()
    for line in (text or "").splitlines():
        m = re.match(r"^.*/vulnerabilities/([^:]+):(.*)$", line)
        if m:
            d[m.group(1)] = m.group(2).strip()
    return d


def cpuinfo_digest(text):
    procs = [p for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    def values(key):
        out = []
        for p in procs:
            m = re.search(r"(?m)^%s\s*:\s*(.*)$" % re.escape(key), p)
            if m:
                out.append(m.group(1).strip())
        return out
    return OrderedDict([
        ("logical_cpus", len(procs)),
        ("model_names", count(values("model name"))),
        ("microcode", count(values("microcode"))),
        ("stepping", count(values("stepping"))),
        ("physical_ids", sorted({num(v) for v in values("physical id")}, key=str)),
    ])


def parse_ipmi_sdr(text):
    """`ipmitool sdr elist` -> [{name, id, status, entity, reading}]."""
    rows = []
    for line in (text or "").splitlines():
        cols = [c.strip() for c in line.split("|")]
        if len(cols) == 5:
            rows.append(OrderedDict(zip(("name", "id", "status", "entity", "reading"), cols)))
    return rows


def lines(text, skip_markers=("not available", "skipped: needs root")):
    t = (text or "").strip()
    if not t or any(t.startswith(m) or t.endswith(m) for m in skip_markers):
        return []
    return t.splitlines()


def availability(name, texts, rcs):
    text = texts.get(name)
    rc = rcs.get(name)
    if text is None:
        return "not captured"
    if rc == "skipped-root":
        return "skipped (needs root)"
    if re.search(r"(?i)not available|not supported|command not found", text[:200]):
        return "tool not available"
    if rc not in (0, None) and not text.strip():
        return "failed (rc=%s)" % rc
    return "ok"


# ------------------------------------------------------------------------------ checks ---
def extra_checks(mem, edac, sel_lines, rcs):
    out = []
    def add(wid, sev, what):
        out.append(OrderedDict([("id", wid), ("severity", sev), ("what", what)]))
    if edac.get("available"):
        if edac.get("ue_total"):
            add("edac-uncorrected", "fail", "EDAC reports %d uncorrected memory errors: a DIMM is failing."
                % edac["ue_total"])
        if edac.get("ce_total"):
            add("edac-corrected", "warn", "EDAC reports %d corrected memory errors since boot; check the per-DIMM "
                "counters in memory.edac." % edac["ce_total"])
    else:
        add("edac-missing", "info", "No EDAC memory-controller driver loaded (e.g. sb_edac), so ECC error "
            "counters are not visible to Linux.")
    s = mem["config"]["summary"]
    if len(s["configured_speeds_mts"]) > 1:
        add("dimm-mixed-speed", "warn", "DIMMs run at different configured speeds: %s."
            % ", ".join(s["configured_speeds_mts"]))
    slow = [x for x in mem["config"]["slots"] if x["populated"] and x["speed_mts"] and x["configured_mts"]
            and x["configured_mts"] < x["speed_mts"]]
    if slow:
        add("dimm-below-rated", "info", "%d DIMMs run below their rated speed (BIOS or DIMMs-per-channel limit)."
            % len(slow))
    if len(s["part_numbers"]) > 1:
        add("dimm-mixed-parts", "info", "Mixed DIMM part numbers: %s." % ", ".join(s["part_numbers"]))
    hw = [l for l in sel_lines if re.search(r"(?i)ecc|memory|thermal|temperature|critical|correctable|"
                                             r"processor|power supply", l)]
    if hw:
        add("bmc-events", "warn", "The BMC event log has %d memory/thermal/power entries; see sensors.ipmi_sel."
            % len(hw))
    if rcs.get("dmidecode-full.txt") == "skipped-root":
        add("not-root", "info", "Ran without root: DIMM slots, lshw, IPMI and the kernel log are missing. "
            "Re-run: sudo bash kit/sysinfo.sh")
    return out


# ----------------------------------------------------------------------------- redaction ---
def redact_obj(obj, rules, counts):
    if isinstance(obj, dict):
        out = OrderedDict()
        for k, v in obj.items():
            nk = redact_str(k, rules, counts) if isinstance(k, str) else k
            if isinstance(k, str) and k.strip().lower() in SECRET_KEYS and isinstance(v, str) and v:
                out[nk] = "<redacted>"
                counts["serial"] = counts.get("serial", 0) + 1
            else:
                out[nk] = redact_obj(v, rules, counts)
        return out
    if isinstance(obj, list):
        return [redact_obj(v, rules, counts) for v in obj]
    if isinstance(obj, str):
        return redact_str(obj, rules, counts)
    return obj


def redact_str(s, rules, counts):
    for label, pattern, repl in rules:
        s, n = pattern.subn(repl, s)
        if n:
            counts[label] = counts.get(label, 0) + n
    return s


def json_key_rules():
    return [("serial", re.compile(r'(?i)("(?:serial|uuid|asset[_ ]?tag)"\s*:\s*)"[^"]*"'),
             r'\1"<redacted>"')]


# ------------------------------------------------------------------------------- build ---
def build(raw, redact=False, now=None):
    texts, rcs = load_raw(raw)
    base = probe.build(raw)
    full_dmi = texts.get("dmidecode-full.txt", "")
    if "DMI type" in full_dmi:
        blocks, dmi_source = parse_dmi(full_dmi), "dmidecode"
    else:
        part = "\n".join(texts.get("dmidecode-%d.txt" % t, "") for t in (0, 1, 2, 4, 16, 17))
        blocks = parse_dmi(part)
        dmi_source = "dmidecode -t 0,1,2,4,16,17" if blocks else None

    def native(name):
        return native_json(texts.get(name))

    edac = parse_edac(texts.get("edac.txt"))
    edac["edac_util"] = lines(texts.get("edac-util.txt"))
    sel = lines(texts.get("ipmi-sel.txt"))
    memory = OrderedDict([
        ("config", memory_config(blocks)),
        ("total_kb", base["memory"].get("total_kb")),
        ("meminfo_kb", parse_meminfo_full(texts.get("meminfo-full.txt") or texts.get("meminfo.txt"))),
        ("per_node", parse_node_meminfo(texts.get("node-meminfo.txt"))),
        ("node_distance", parse_kv_lines(texts.get("node-distance.txt"), sep=" ")),
        ("edac", edac),
        ("lsmem", lines(texts.get("lsmem.txt"))),
        ("numastat", lines(texts.get("numastat-full.txt"))),
        ("probe_memory", base["memory"]),
    ])
    dmi_by_title = OrderedDict()
    for b in blocks:
        if b["type"] in (16, 17, 19):
            continue
        dmi_by_title.setdefault(b["title"] or "type %d" % b["type"], []).append(
            OrderedDict([("handle", b["handle"]), ("type", b["type"])] + list(b["fields"].items())))
    meta_kv = parse_kv_lines(texts.get("sysinfo-meta.txt"))
    repo = [l.strip() for l in (texts.get("repo.txt") or "").splitlines() if l.strip()]
    doc = OrderedDict([
        ("schema", SCHEMA),
        ("generated_utc", now or meta_kv.get("date_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        ("tool", "kit/sysinfo.sh"),
        ("repo_commit", repo[0] if repo and re.fullmatch(r"[0-9a-f]{40}", repo[0]) else None),
        ("repo_describe", repo[1] if len(repo) > 1 else None),
        ("ran_as_root", meta_kv.get("user_is_root") == 1 or meta_kv.get("sudo") not in (None, "none")),
        ("redacted", bool(redact)),
        ("summary", None),
        ("host", base["host"]),
        ("cpu", OrderedDict([
            ("lscpu", base["cpu"]),
            ("lscpu_json", native("lscpu.json")),
            ("isa", base["isa"]),
            ("cpuinfo", cpuinfo_digest(texts.get("cpuinfo-full.txt"))),
            ("frequency", parse_kv_lines(texts.get("cpu-freq.txt"))),
            ("vulnerabilities", parse_vulnerabilities(texts.get("cpu-vulnerabilities.txt"))),
            ("per_cpu", lines(texts.get("lscpu-e.txt"))),
            ("caches", lines(texts.get("lscpu-caches.txt"))),
            ("processors_dmi", base.get("processors")),
        ])),
        ("numa", base["numa"]),
        ("memory", memory),
        ("board", OrderedDict([
            ("firmware", base.get("firmware")),
            ("dmi_source", dmi_source),
            ("dmi", dmi_by_title),
            ("lshw", native("lshw.json")),
        ])),
        ("kernel", OrderedDict([
            ("probe", base["kernel"]),
            ("sysctl", parse_kv_lines(texts.get("vm-sysctl.txt"))),
            ("virtualization", (texts.get("virt.txt") or "").strip() or None),
            ("uptime", lines(texts.get("uptime.txt"))),
        ])),
        ("sensors", OrderedDict([
            ("lm_sensors", native("sensors.json")),
            ("ipmi_sdr", parse_ipmi_sdr(texts.get("ipmi-sdr.txt"))),
            ("ipmi_sel", sel),
            ("ipmi_fru", lines(texts.get("ipmi-fru.txt"))),
        ])),
        ("logs", OrderedDict([
            ("dmesg_hardware", lines(texts.get("dmesg-hw.txt"))),
            ("dmesg_warnings", lines(texts.get("dmesg-warn.txt"))),
        ])),
        ("storage", OrderedDict([("lsblk", native("lsblk.json")), ("df", base.get("disk"))])),
        ("pci", lines(texts.get("lspci.txt"))),
        ("toolchain", parse_kv_lines(texts.get("toolchain.txt"), sep=":")),
        ("checks", None),
        ("availability", OrderedDict((n, availability(n, texts, rcs)) for n in texts)),
        ("capture_rc", OrderedDict(sorted(rcs.items()))),
        ("raw", OrderedDict((n, t) for n, t in texts.items())),
    ])
    checks = list(base.get("warnings") or []) + extra_checks(memory, edac, sel, rcs)
    doc["checks"] = checks
    s = memory["config"]["summary"]
    cpu = base["cpu"]
    sev = Counter(c.get("severity") for c in checks)
    doc["summary"] = OrderedDict([
        ("cpu_model", cpu.get("model")),
        ("sockets", cpu.get("sockets")),
        ("cores_per_socket", cpu.get("cores_per_socket")),
        ("threads_per_core", cpu.get("threads_per_core")),
        ("logical_cpus", cpu.get("cpus") or doc["cpu"]["cpuinfo"]["logical_cpus"] or None),
        ("numa_nodes", base["numa"].get("nodes")),
        ("ram_visible_gib", base["memory"].get("total_gib")),
        ("ram_installed_gib", s["installed_gib"]),
        ("dimm_slots", "%d of %d populated" % (s["slots_populated"], s["slots_total"]) if s["slots_total"] else None),
        ("dimm_types", list(s["types"])),
        ("dimm_configured_mts", list(s["configured_speeds_mts"])),
        ("ecc", s["error_correction"]),
        ("ecc_errors", None if not edac["available"] else {"corrected": edac["ce_total"], "uncorrected": edac["ue_total"]}),
        ("os", (base["kernel"].get("os") or {}).get("pretty_name")),
        ("kernel", base["kernel"].get("release")),
        ("checks", OrderedDict([("fail", sev.get("fail", 0)), ("warn", sev.get("warn", 0)), ("info", sev.get("info", 0))])),
    ])
    if redact:
        rules = report.redaction_rules(base, None) + json_key_rules()
        counts = {}
        doc = redact_obj(doc, rules, counts)
        doc["redaction_counts"] = OrderedDict(sorted(counts.items()))
    return doc


def summary_lines(doc):
    s = doc["summary"]
    out = ["sysinfo: %s" % (s.get("cpu_model") or "unknown CPU")]
    out.append("  %s sockets x %s cores x %s threads = %s logical CPUs, %s NUMA nodes"
               % (s.get("sockets"), s.get("cores_per_socket"), s.get("threads_per_core"),
                  s.get("logical_cpus"), s.get("numa_nodes")))
    ram = "  RAM: %s GiB visible" % s.get("ram_visible_gib")
    if s.get("dimm_slots"):
        ram += ", %s GiB installed in %s DIMM slots, %s @ %s MT/s, ECC: %s" % (
            s.get("ram_installed_gib"), s["dimm_slots"], "/".join(s.get("dimm_types") or []) or "?",
            "/".join(s.get("dimm_configured_mts") or []) or "?", "/".join(s.get("ecc") or []) or "?")
    else:
        ram += "; DIMM details unknown (dmidecode needs root)"
    out.append(ram)
    if s.get("ecc_errors"):
        out.append("  ECC errors since boot: %(corrected)s corrected, %(uncorrected)s uncorrected" % s["ecc_errors"])
    c = s.get("checks") or {}
    out.append("  checks: %s fail, %s warn, %s info" % (c.get("fail"), c.get("warn"), c.get("info")))
    for chk in doc.get("checks") or []:
        if chk.get("severity") in ("fail", "warn"):
            out.append("   - [%s] %s" % (chk["severity"], chk.get("what") or chk.get("id")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, help="capture directory written by kit/sysinfo.sh")
    ap.add_argument("--out", help="JSON file to write (default: stdout)")
    ap.add_argument("--redact", action="store_true", help="replace host name, serials, UUIDs, MACs, private IPs")
    ap.add_argument("--quiet", action="store_true", help="no summary on stderr/stdout")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.raw):
        print("sysinfo: no such directory: %s" % args.raw, file=sys.stderr)
        return 2
    doc = build(args.raw, redact=args.redact)
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, args.out)
        if not args.quiet:
            print("\n".join(summary_lines(doc)))
            print("wrote %s (%d KB)%s" % (args.out, len(text.encode("utf-8")) // 1024,
                                          "" if args.redact else
                                          "; it contains serial numbers and the host name (use --redact to share)"))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
