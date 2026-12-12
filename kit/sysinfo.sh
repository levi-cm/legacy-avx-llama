#!/usr/bin/env bash
# kit/sysinfo.sh — save the full system and RAM configuration of this machine as one JSON file.
#
#   sudo bash kit/sysinfo.sh [--out FILE] [--redact] [--no-sudo] [--keep-raw DIR] [--print-only]
#
# Read-only: it changes nothing on the machine and installs nothing. Run it with sudo (or as
# root) to get the DIMM details (dmidecode, lshw), BMC sensors and event log (ipmitool) and the
# kernel log; without root those parts are recorded as skipped. Network configuration is never
# collected. Takes well under a minute.
#
#   --out FILE      where to write the JSON (default: ./sysinfo-<host>-<UTC time>.json)
#   --redact        replace host name, serial numbers, UUIDs, MAC and private IP addresses, as the
#                   field kit's report does. Default: keep them (the file is for the owner).
#   --no-sudo       never use sudo, even when it works without a password
#   --keep-raw DIR  also keep the raw capture files in DIR (default: a temp dir, deleted)
#   --print-only    print the commands that would run and write nothing
set -uo pipefail

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$KIT_DIR/.." && pwd)

OUT=""
REDACT=0
USE_SUDO=auto
KEEP_RAW=""
PRINT=0
while [ $# -gt 0 ]; do
    case $1 in
        --out) OUT=${2:-}; shift 2 || shift ;;
        --out=*) OUT=${1#*=}; shift ;;
        --redact) REDACT=1; shift ;;
        --no-redact) REDACT=0; shift ;;
        --no-sudo) USE_SUDO=no; shift ;;
        --keep-raw) KEEP_RAW=${2:-}; shift 2 || shift ;;
        --keep-raw=*) KEEP_RAW=${1#*=}; shift ;;
        --print-only|--dry-run) PRINT=1; shift ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "sysinfo: unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

# Root, passwordless sudo, or neither. Never prompt: the caller decides with `sudo bash ...`.
SUDO=""
IS_ROOT=0
[ "$(id -u 2>/dev/null)" = 0 ] && IS_ROOT=1
if [ "$IS_ROOT" = 0 ] && [ "$USE_SUDO" = auto ] && command -v sudo >/dev/null 2>&1 \
        && sudo -n true >/dev/null 2>&1; then
    SUDO="sudo -n"
fi
PRIV=0
{ [ "$IS_ROOT" = 1 ] || [ -n "$SUDO" ]; } && PRIV=1

if [ "$PRINT" = 1 ]; then
    RAW="<tmpdir>"
elif [ -n "$KEEP_RAW" ]; then
    RAW=$KEEP_RAW
    mkdir -p "$RAW" || { echo "sysinfo: cannot create $RAW" >&2; exit 3; }
else
    RAW=$(mktemp -d "${TMPDIR:-/tmp}/lavx-sysinfo.XXXXXX") || { echo "sysinfo: mktemp failed" >&2; exit 3; }
    trap 'rm -rf "$RAW"' EXIT
fi

# 1. The field kit's own read-only probe (CPU, NUMA, kernel knobs, dmidecode types 0/1/2/4/16/17).
capargs=(--raw "$RAW")
if [ "$PRINT" = 1 ]; then capargs+=(--print-only); fi
if [ "$PRIV" = 1 ] && [ "$IS_ROOT" = 0 ]; then capargs+=(--sudo); else capargs+=(--no-sudo); fi
if [ "$PRINT" = 1 ]; then
    bash "$KIT_DIR/lib/probe_capture.sh" "${capargs[@]}"
else
    bash "$KIT_DIR/lib/probe_capture.sh" "${capargs[@]}" >/dev/null 2>&1
fi

# 2. Everything else: full DMI, every DIMM slot, ECC/EDAC, per-node memory, BMC, kernel log.
priv() { if [ -n "$SUDO" ]; then printf '%s ' "$SUDO"; fi; }
# capfile FILE 'shell command' — same format as probe_capture.sh (rc in _rc.txt)
capfile() {
    local file=$1 cmd=$2
    if [ "$PRINT" = 1 ]; then
        printf '[dry-run] ( %s ) > %s\n' "$cmd" "$RAW/$file"
        return 0
    fi
    ${TO[@]+"${TO[@]}"} bash -c "$cmd" >"$RAW/$file" 2>&1
    printf '%s %s\n' "$file" "$?" >>"$RAW/_rc.txt"
}
TO=()
command -v timeout >/dev/null 2>&1 && TO=(timeout -k 5 60)
# rootfile FILE 'cmd' — needs root; otherwise records the skip instead of a half answer
rootfile() {
    if [ "$PRIV" = 1 ] || [ "$PRINT" = 1 ]; then
        capfile "$1" "$2"
    else
        printf 'skipped: needs root (run: sudo bash kit/sysinfo.sh)\n' >"$RAW/$1"
        printf '%s %s\n' "$1" skipped-root >>"$RAW/_rc.txt"
    fi
}

capfile sysinfo-meta.txt "printf 'date_utc=%s\nuser_is_root=%s\nsudo=%s\n' \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" $IS_ROOT '${SUDO:-none}'"
capfile repo.txt "git -C '$ROOT_DIR' rev-parse HEAD 2>/dev/null; git -C '$ROOT_DIR' describe --always --dirty 2>/dev/null"
capfile uptime.txt 'uptime 2>/dev/null; cat /proc/loadavg 2>/dev/null'
capfile virt.txt 'systemd-detect-virt 2>/dev/null || echo unknown'

# CPU
capfile lscpu.json 'LC_ALL=C lscpu -J 2>/dev/null'
capfile lscpu-e.txt 'LC_ALL=C lscpu -e=CPU,NODE,SOCKET,CORE,L1d:L1i:L2:L3,ONLINE,MAXMHZ,MINMHZ 2>/dev/null || LC_ALL=C lscpu -e 2>/dev/null'
capfile lscpu-caches.txt 'LC_ALL=C lscpu -C 2>/dev/null || echo "lscpu -C: not supported"'
capfile cpuinfo-full.txt 'cat /proc/cpuinfo'
capfile cpu-vulnerabilities.txt 'grep -r . /sys/devices/system/cpu/vulnerabilities/ 2>/dev/null'
capfile cpu-freq.txt 'for f in cpuinfo_min_freq cpuinfo_max_freq scaling_min_freq scaling_max_freq scaling_cur_freq scaling_available_governors; do printf "%s=%s\n" "$f" "$(cat /sys/devices/system/cpu/cpu0/cpufreq/$f 2>/dev/null)"; done; printf "intel_pstate_no_turbo=%s\n" "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"; printf "cpufreq_boost=%s\n" "$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"; printf "smt_active=%s\n" "$(cat /sys/devices/system/cpu/smt/active 2>/dev/null)"'

# RAM
rootfile dmidecode-full.txt "$(priv)dmidecode 2>/dev/null"
capfile meminfo-full.txt 'cat /proc/meminfo'
capfile node-meminfo.txt 'for d in /sys/devices/system/node/node*; do [ -d "$d" ] || continue; echo "== $(basename "$d")"; cat "$d/meminfo" 2>/dev/null; for h in "$d"/hugepages/hugepages-*; do [ -d "$h" ] && printf "%s %s HugePages_%s: nr=%s free=%s\n" "$(basename "$d")" "$(basename "$h")" "$(basename "$h" | sed "s/hugepages-//")" "$(cat "$h/nr_hugepages" 2>/dev/null)" "$(cat "$h/free_hugepages" 2>/dev/null)"; done; done'
capfile node-distance.txt 'for d in /sys/devices/system/node/node*; do [ -d "$d" ] && printf "%s %s\n" "$(basename "$d")" "$(cat "$d/distance" 2>/dev/null)"; done'
capfile lsmem.txt 'lsmem -o RANGE,SIZE,STATE,BLOCK,NODE 2>/dev/null || lsmem 2>/dev/null || echo "lsmem: not available"'
capfile edac.txt 'if [ -d /sys/devices/system/edac/mc ]; then grep -r . /sys/devices/system/edac/mc/ 2>/dev/null | grep -v -E "/(power|subsystem|uevent|device)/|/uevent:|reset_counters|inject_" | head -4000; else echo "edac: not available (no EDAC driver loaded, e.g. sb_edac)"; fi'
capfile edac-util.txt 'edac-util -v 2>/dev/null || echo "edac-util: not available"'
capfile vm-sysctl.txt 'sysctl -a 2>/dev/null | grep -E "^(vm\.|kernel\.numa|kernel\.sched_|kernel\.perf_event_paranoid)"'
capfile numastat-full.txt 'numastat 2>/dev/null || echo "numastat: not available"'

# Board, firmware, sensors, hardware event log
rootfile lshw.json "$(priv)lshw -json -quiet 2>/dev/null"
rootfile ipmi-fru.txt "command -v ipmitool >/dev/null && $(priv)ipmitool fru 2>&1 || echo 'ipmitool: not available'"
rootfile ipmi-sdr.txt "command -v ipmitool >/dev/null && $(priv)ipmitool sdr elist 2>&1 || echo 'ipmitool: not available'"
rootfile ipmi-sel.txt "command -v ipmitool >/dev/null && $(priv)ipmitool sel elist 2>&1 | tail -300 || echo 'ipmitool: not available'"
capfile sensors.json 'sensors -j 2>/dev/null || echo "sensors: not available"'
rootfile dmesg-hw.txt "$(priv)dmesg -T 2>/dev/null | grep -i -E 'edac|mce|machine check|hardware error|ecc|thermal|throttl|numa|memory|dimm|microcode' | tail -400"
rootfile dmesg-warn.txt "$(priv)dmesg -T --level=emerg,alert,crit,err,warn 2>/dev/null | tail -300"

# Devices and disks (no serial numbers requested)
capfile lspci.txt 'lspci -nnk 2>/dev/null || echo "lspci: not available"'
capfile lsblk.json 'lsblk -J -b -o NAME,TYPE,SIZE,MODEL,ROTA,TRAN,FSTYPE,MOUNTPOINT 2>/dev/null'

# Toolchain the kit builds with
capfile toolchain.txt 'for c in gcc g++ cmake python3 git numactl; do printf "%s: %s\n" "$c" "$( ($c --version 2>/dev/null || $c -V 2>/dev/null) | head -1)"; done; printf "glibc: %s\n" "$(ldd --version 2>/dev/null | head -1)"'

if [ "$PRINT" = 1 ]; then
    echo "[dry-run] python3 $KIT_DIR/lib/sysinfo.py --raw $RAW --out ${OUT:-sysinfo-<host>-<time>.json}$( [ "$REDACT" = 1 ] && echo ' --redact')"
    exit 0
fi

PY=$(command -v python3 2>/dev/null || true)
if [ -z "$PY" ]; then
    keep=${KEEP_RAW:-$PWD/sysinfo-raw-$(date -u +%Y%m%dT%H%M%SZ)}
    if [ -z "$KEEP_RAW" ]; then cp -r "$RAW" "$keep"; fi
    echo "sysinfo: python3 not found, so no JSON. The raw capture files are in $keep" >&2
    exit 4
fi
if [ -z "$OUT" ]; then
    host=$(hostname -s 2>/dev/null || echo host)
    [ "$REDACT" = 1 ] && host=host
    OUT=$PWD/sysinfo-$host-$(date -u +%Y%m%dT%H%M%SZ).json
fi
pyargs=("$KIT_DIR/lib/sysinfo.py" --raw "$RAW" --out "$OUT")
[ "$REDACT" = 1 ] && pyargs+=(--redact)
"$PY" "${pyargs[@]}"
rc=$?
if [ "$rc" = 0 ] && [ "$PRIV" = 0 ]; then
    echo "note: ran without root, so DIMM slots, lshw, IPMI and the kernel log are missing. For the full picture: sudo bash kit/sysinfo.sh"
fi
exit "$rc"
