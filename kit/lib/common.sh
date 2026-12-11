#!/usr/bin/env bash
# kit/lib/common.sh — helpers sourced by kit/run.sh and kit/tests/run-tests.sh.
#
# Only function definitions and constants live here; sourcing has no side effects.
# All logging helpers tolerate an unset/empty STAGE_LOG (that is what --dry-run does:
# nothing is written to disk, every command is printed to the console instead).

KIT_VERSION="0.1.0"
KIT_STAGES="probe deps build scan tests tune bench server report"

# Test-only exec prefix: a command prefix such as
#   KIT_EXEC_PREFIX="qemu-x86_64 -cpu SandyBridge"
# that is put in front of every *built* binary the kit executes. The default (empty array)
# runs the binaries directly, which is exactly what the target box does. kit/run.sh fills the
# array from --exec-prefix / $KIT_EXEC_PREFIX; nothing else may set it.
KIT_EXEC_PREFIX_ARGS=()

is_dry() { [ "${KIT_DRY_RUN:-0}" = "1" ]; }

is_exec_prefixed() { [ ${#KIT_EXEC_PREFIX_ARGS[@]} -gt 0 ]; }

# on_linux — true on the target (Linux). The kit itself must also run on PCAlina for tests.
on_linux() {
    case $(uname -s 2>/dev/null) in
        Linux*) return 0 ;;
    esac
    return 1
}

have() { command -v "$1" >/dev/null 2>&1; }

# Quote an argv as a copy-pastable command line.
q() { printf '%q ' "$@"; }
qline() { local s; s=$(q "$@"); printf '%s' "${s% }"; }

logf() {
    if [ -n "${STAGE_LOG:-}" ]; then
        printf '%s\n' "$*" >>"$STAGE_LOG"
    fi
    return 0
}

# Console + stage log.
say() { printf '%s\n' "$*"; logf "$*"; }

# Write a line to the stage log only (progress noise).
saylog() { logf "$*"; }

# run CMD... — run a command, append stdout+stderr to the stage log, record it in the
# command log. Under --dry-run nothing is executed and nothing is written.
run() {
    local shown
    shown=$(qline "$@")
    if is_dry; then
        printf '[dry-run] %s\n' "$shown"
        return 0
    fi
    logf "\$ $shown"
    if [ -n "${COMMANDS_LOG:-}" ]; then
        printf '%s\t%s\n' "${STAGE_NAME:-kit}" "$shown" >>"$COMMANDS_LOG"
    fi
    "$@" >>"$STAGE_LOG" 2>&1
    local rc=$?
    logf "  [rc=$rc]"
    return $rc
}

# mkd DIR — create a directory (not under --dry-run).
mkd() {
    if is_dry; then
        printf '[dry-run] mkdir -p %s\n' "$1"
        return 0
    fi
    mkdir -p "$1"
}

# cap FILE CMD... — like run, but the command's output goes to FILE (best effort probes)
# and the stage log keeps one line (command + rc).
cap() {
    local file=$1; shift
    local shown
    shown=$(qline "$@")
    if is_dry; then
        printf '[dry-run] %s > %s\n' "$shown" "$file"
        return 0
    fi
    mkdir -p "$(dirname "$file")" 2>/dev/null
    logf "\$ $shown > $file"
    if [ -n "${COMMANDS_LOG:-}" ]; then
        printf '%s\t%s > %s\n' "${STAGE_NAME:-kit}" "$shown" "$file" >>"$COMMANDS_LOG"
    fi
    "$@" >"$file" 2>&1
    local rc=$?
    logf "  [rc=$rc]"
    return $rc
}

# capsh FILE 'shell string' — cap for a pipeline/loop.
capsh() {
    local file=$1 cmd=$2
    if is_dry; then
        printf '[dry-run] %s > %s\n' "$cmd" "$file"
        return 0
    fi
    mkdir -p "$(dirname "$file")" 2>/dev/null
    logf "\$ $cmd > $file"
    if [ -n "${COMMANDS_LOG:-}" ]; then
        printf '%s\t%s > %s\n' "${STAGE_NAME:-kit}" "$cmd" "$file" >>"$COMMANDS_LOG"
    fi
    bash -c "$cmd" >"$file" 2>&1
    local rc=$?
    logf "  [rc=$rc]"
    return $rc
}

# tmo SECS CMD... — run with a hard time limit when `timeout(1)` exists.
tmo() {
    local secs=$1; shift
    if have timeout; then
        run timeout -k 30 "$secs" "$@"
    else
        run "$@"
    fi
}

# tmocap FILE SECS CMD... — cap with a hard time limit.
tmocap() {
    local file=$1 secs=$2; shift 2
    if have timeout; then
        cap "$file" timeout -k 30 "$secs" "$@"
    else
        cap "$file" "$@"
    fi
}

# runx / tmox — run/tmo with ${KIT_EXEC_PREFIX_ARGS[@]} in front of the command. With an empty
# prefix array they are identical to run/tmo.
runx() { run ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$@"; }
tmox() {
    local secs=$1; shift
    tmo "$secs" ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$@"
}

# exec_wrapper DIR NAME REAL — write DIR/NAME, a tiny script that execs the exec prefix plus
# REAL. For tools that run a built binary themselves (scripts/tbo.sh --bin); the wrapper keeps
# the emulator invocation out of those tools. Prints the wrapper path, or nothing on failure.
exec_wrapper() {
    local dir=$1 name=$2 real=$3
    local path=$dir/$name
    mkdir -p "$dir" || return 1
    {
        printf '#!/usr/bin/env bash\n'
        printf '# kit/run.sh --exec-prefix wrapper (test mode); generated, not committed.\n'
        printf 'exec'
        local a
        for a in "${KIT_EXEC_PREFIX_ARGS[@]}"; do printf ' %q' "$a"; done
        printf ' %q "$@"\n' "$real"
    } >"$path" || return 1
    chmod +x "$path" || return 1
    printf '%s' "$path"
}

# st STATUS DETAIL — how a stage reports its outcome (consumed by run_stage).
st() {
    STAGE_STATUS=$1
    STAGE_DETAIL=${2:-}
}

# status_add NUM NAME STATUS SECONDS DETAIL — one row of report/status.tsv.
status_add() {
    local row
    row=$(printf '%s\t%s\t%s\t%s\t%s' "$1" "$2" "$3" "$4" "$5")
    STATUS_ROWS+=("$row")
    case "$3" in
        FAIL) ANY_FAIL=1 ;;
        WARN) ANY_WARN=1 ;;
    esac
    if [ -n "${OUT:-}" ] && [ -f "$OUT/status.tsv" ]; then
        printf '%s\n' "$row" >>"$OUT/status.tsv"
    fi
}

# hms SECONDS — "1h 02m 03s" / "12m 03s" / "41s"
hms() {
    local s=${1:-0}
    if [ "$s" -ge 3600 ]; then
        printf '%dh %02dm %02ds' $((s / 3600)) $(((s % 3600) / 60)) $((s % 60))
    elif [ "$s" -ge 60 ]; then
        printf '%dm %02ds' $((s / 60)) $((s % 60))
    else
        printf '%ds' "$s"
    fi
}

# distro_id — os-release ID, for messages on non-Debian hosts.
distro_id() {
    if [ -r /etc/os-release ]; then
        # shellcheck disable=SC1091
        ( . /etc/os-release 2>/dev/null; printf '%s' "${ID:-unknown}" )
    else
        printf 'unknown'
    fi
}

# find_python — PYTHON3-ish interpreter on PATH, or empty.
find_python() {
    if have python3; then
        printf 'python3'
    elif have python; then
        printf 'python'
    fi
}

# primary_ip — the IPv4 address other LAN hosts reach the box on (D27: bind to the LAN
# interface, not 0.0.0.0). Never printed into the report.
primary_ip() {
    local ip=""
    if have ip; then
        ip=$(ip -4 route get 1.1.1.1 2>/dev/null \
            | awk '{for (i = 1; i < NF; i++) if ($i == "src") { print $(i + 1); exit }}')
    fi
    if [ -z "$ip" ] && have hostname; then
        ip=$(hostname -I 2>/dev/null | awk '{print $1}')
    fi
    if [ -z "$ip" ] && have ip; then
        ip=$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
    fi
    printf '%s' "$ip"
}

# join_detail SEP ARRAYNAME — "; "-joined detail string without trailing separator.
join_detail() {
    local sep=$1; shift
    local out=""
    local item
    for item in "$@"; do
        if [ -n "$out" ]; then out="$out$sep"; fi
        out="$out$item"
    done
    printf '%s' "$out"
}
