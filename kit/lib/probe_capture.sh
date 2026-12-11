#!/usr/bin/env bash
# kit/lib/probe_capture.sh — field kit stage 1a: collect read-only machine facts.
#
#   bash kit/lib/probe_capture.sh --raw DIR [--sudo|--no-sudo] [--print-only]
#
# Every command is read-only; only `dmidecode` needs root (it is skipped without it).
# Output: one small text file per fact under DIR; a file that could not be produced stays
# empty and its rc is recorded, so the parser sees "missing" instead of guessing.
# --print-only prints the planned commands and writes nothing (used by kit/run.sh --dry-run).
set -uo pipefail

RAW=""
SUDO=""
PRINT=0
while [ $# -gt 0 ]; do
    case $1 in
        --raw) RAW=${2:-}; shift 2 || shift ;;
        --raw=*) RAW=${1#*=}; shift ;;
        --sudo) SUDO="sudo -n"; shift ;;
        --no-sudo) SUDO=""; shift ;;
        --print-only) PRINT=1; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "probe_capture: unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [ -z "$RAW" ]; then
    echo "probe_capture: --raw DIR is required" >&2
    exit 2
fi

logl() { printf '%s\n' "$*"; }

show_sudo() { if [ -n "$SUDO" ]; then printf '%s ' "$SUDO"; elif [ "$PRINT" = 1 ]; then printf 'sudo '; fi; }

# capfile FILE 'shell command'
capfile() {
    local file=$1 cmd=$2
    if [ "$PRINT" = 1 ]; then
        printf '[dry-run] ( %s ) > %s\n' "$cmd" "$RAW/$file"
        return 0
    fi
    logl "\$ $cmd > $RAW/$file"
    bash -c "$cmd" >"$RAW/$file" 2>&1
    local rc=$?
    printf '%s %s\n' "$file" "$rc" >>"$RAW/_rc.txt"
    logl "  [rc=$rc]"
    return 0
}

if [ "$PRINT" != 1 ]; then
    mkdir -p "$RAW" || exit 3
    : >"$RAW/_rc.txt"
fi

# --- identity / kernel -------------------------------------------------------------------
capfile uname.txt 'uname -a'
capfile hostname.txt 'hostname 2>/dev/null || cat /etc/hostname 2>/dev/null'
capfile kernel.txt 'uname -r'
capfile os-release.txt 'cat /etc/os-release 2>/dev/null || cat /etc/issue 2>/dev/null'
capfile cmdline.txt 'cat /proc/cmdline'
capfile lscpu.txt 'LC_ALL=C lscpu 2>/dev/null'
capfile cpuinfo-flags.txt "awk -F': ' '/^flags/{print \$2; exit}' /proc/cpuinfo"
capfile cpuinfo-model.txt "awk -F': ' '/^model name/{print \$2; exit}' /proc/cpuinfo"

# --- NUMA --------------------------------------------------------------------------------
capfile numactl-H.txt "numactl -H 2>/dev/null || echo 'numactl: not available'"
capfile numastat.txt 'numastat -m 2>/dev/null || echo "numastat: not available"'
capfile sysfs-numa.txt 'for d in /sys/devices/system/node/node*; do [ -d "$d" ] || continue; printf "%s cpus=%s mem_kb=%s dist=%s\n" "$(basename "$d")" "$(cat "$d/cpulist" 2>/dev/null)" "$(sed -n "s/.*MemTotal: *\([0-9]*\) kB.*/\1/p" "$d/meminfo" 2>/dev/null)" "$(tr "\n" " " < "$d/distance" 2>/dev/null)"; done'
capfile numa-online.txt 'cat /sys/devices/system/node/online 2>/dev/null; cat /sys/devices/system/node/has_cpu 2>/dev/null'

# --- BI/OS knobs the engine cares about (docs/research/target-hardware.md §2.4, §5) -------
capfile numa_balancing.txt 'cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo na'
capfile thp-enabled.txt 'cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo na'
capfile thp-defrag.txt 'cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo na'
capfile hugepages.txt 'for d in /sys/kernel/mm/hugepages/hugepages-*; do [ -d "$d" ] && printf "%s %s\n" "$(basename "$d")" "$(cat "$d/nr_hugepages" 2>/dev/null)"; done 2>/dev/null; grep "^Huge" /proc/meminfo 2>/dev/null'
capfile cpufreq.txt 'for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -e "$f" ] && printf "%s %s\n" "$(basename "$(dirname "$(dirname "$f")")")" "$(cat "$f")"; done'
capfile cpufreq-driver.txt 'cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null || echo na'
capfile cstates.txt 'for f in /sys/module/intel_idle/parameters/max_cstate /sys/module/acpi_idle/parameters/max_cstate; do [ -e "$f" ] && printf "%s=%s\n" "$f" "$(cat "$f")"; done; for d in /sys/devices/system/cpu/cpu0/cpuidle/state*; do [ -d "$d" ] && printf "%s name=%s latency=%s disable=%s\n" "$(basename "$d")" "$(cat "$d/name" 2>/dev/null)" "$(cat "$d/latency" 2>/dev/null)" "$(cat "$d/disable" 2>/dev/null)"; done'
capfile zone-reclaim.txt 'cat /proc/sys/vm/zone_reclaim_mode 2>/dev/null || echo na'
# task 056: what this shell may use (taskset / numactl / cgroup cpuset) and the mapping limit (mbind per node part)
capfile self-allowed.txt "grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status 2>/dev/null || echo na"
capfile max-map-count.txt 'cat /proc/sys/vm/max_map_count 2>/dev/null || echo na'
capfile meminfo.txt 'head -40 /proc/meminfo'
capfile free-g.txt 'free -g 2>/dev/null'
capfile swap.txt 'swapon --show 2>/dev/null || cat /proc/swaps 2>/dev/null'
capfile df.txt 'df -h . / 2>/dev/null'
capfile limits.txt 'ulimit -a 2>/dev/null'
capfile modules.txt 'lsmod 2>/dev/null | grep -E "^intel_idle|^acpi_cpufreq|^intel_pstate" || true'

# --- firmware / DIMMs (root only) ---------------------------------------------------------
if [ -n "$SUDO" ] || [ "$(id -u)" = 0 ] || [ "$PRINT" = 1 ]; then
    for t in 0 1 2 4 16 17; do
        capfile "dmidecode-$t.txt" "$(show_sudo)dmidecode -t $t 2>/dev/null || echo 'dmidecode: not available'"
    done
else
    if [ "$PRINT" != 1 ]; then
        printf 'dmidecode: skipped (needs root; re-run with sudo or as root)\n' >"$RAW/dmidecode-skipped.txt"
    fi
fi

# --- storage (informational: model files live on disk) ------------------------------------
capfile mounts.txt 'findmnt -t ext4,xfs,btrfs 2>/dev/null | head -20 || echo na'

if [ "$PRINT" != 1 ]; then
    printf 'probe_capture: raw data in %s\n' "$RAW"
fi
exit 0
