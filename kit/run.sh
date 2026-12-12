#!/usr/bin/env bash
# kit/run.sh — legacy-avx-llama field kit v1 (D12, D18, D19, D25, D27).
#
# One script for the owner of the target box (4x Xeon E5-4650, Debian/Ubuntu):
#
#   bash kit/run.sh --yes
#
# Stages: probe -> deps -> build -> ISA scan -> tests -> tune -> bench -> server config
#         -> report.  Everything lands in report/: REPORT.md (paste into a GitHub issue)
#         plus report.tar.gz (attach it). Stage logs are in report/logs/.
#
# Rules this script follows:
#   * a failing stage does not abort the kit; only a failed *build* stops the chain
#     (stages still get recorded, and the report is still written);
#   * stages whose tool does not exist yet say "not available in this version" and move on;
#   * --dry-run prints every command and changes nothing (no file, no directory, no apt);
#   * the API key is written only to kit/server.env (mode 600) and never printed;
#   * host names, private IPs, MACs, serials and the key are redacted from report/ by default.
#
# Exit codes: 0 kit completed (warnings are fine), 1 at least one stage FAILED,
#             2 usage error, 3 build failed (chain stopped).
set -uo pipefail

KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$KIT_DIR/.." && pwd)
# shellcheck source=lib/common.sh
. "$KIT_DIR/lib/common.sh"
# shellcheck source=lib/serving.sh
. "$KIT_DIR/lib/serving.sh"

usage() {
    cat <<'EOF'
usage: bash kit/run.sh [options]

  --yes                 assume yes for apt install (stage 2) and other prompts
  --model PATH          real GGUF to benchmark in stage 7 (TG/PP, thread x NUMA matrix)
  --tiny-model PATH     tiny GGUF for the stage-7 smoke test (default: generate it if
                        scripts/tiny-models/gen_tiny.py is in this tree)
  --exec-prefix CMD     TEST-ONLY: run every built binary through CMD, e.g.
                        "qemu-x86_64 -cpu SandyBridge" (default: empty, run directly)
  --draft PATH          DSpark drafter GGUF for stages 7 and 8 (default: a
                        *dspark*.gguf next to --model, or none)
  --skip-apt            never touch the package manager
  --out DIR             report directory (default: <repo>/report)
  --dry-run             print every command, change nothing
  --no-redact           keep host names/IPs/serials in the report (default: redact)
  --new-key             regenerate kit/server.env even if it already exists
  --only LIST           run only these stages (names or numbers, comma separated)
  --skip LIST           skip these stages
  --jobs N              build parallelism (default: nproc)
  --test-jobs N         test-backend-ops workers on this box (default: 4)
  --build-timeout SEC   hard limit for configure+build (default: 3600)
  --test-timeout SEC    hard limit for the quantize/ops test suites (default: 1800)
  --bench-timeout SEC   hard limit per real-model bench, sweep depth or NUMA snapshot (default: 900)
  --bench-threads LIST  thread counts for llama-bench (default: nproc/8,nproc/4,nproc/2,nproc)
  --bench-preset P      quick (pp512/tg32) or full (pp4096/tg128), default: quick
  --no-spec-sweep       skip the speculative depth sweep (stage 7)
  --profile-tokens N    decode tokens per per-op profile run (default: 32)
  --no-profile          skip the per-op profile runs (stage 7)
  --no-sudo             never use sudo (dmidecode and apt are skipped)
  -h, --help            this text
  --version             print the kit version

Stages: 1 probe, 2 deps, 3 build, 4 scan, 5 tests, 6 tune, 7 bench, 8 server, 9 report.
EOF
}

# ----------------------------------------------------------------------------- options ---
YES=0
MODEL=""
TINY_MODEL=""
EXEC_PREFIX=${KIT_EXEC_PREFIX:-}
DRAFT=""
SKIP_APT=0
OUT=$ROOT/report
DRY=0
REDACT=1
NEW_KEY=0
ONLY=""
SKIP=""
JOBS=""
TEST_JOBS=4
BUILD_TIMEOUT=3600
TEST_TIMEOUT=1800
BENCH_TIMEOUT=900
BENCH_THREADS=""
BENCH_PRESET=quick
SPEC_SWEEP=1
PROFILE_TOKENS=32
PROFILE_RUNS=1
NO_SUDO=0

while [ $# -gt 0 ]; do
    case $1 in
        --yes|-y) YES=1 ;;
        --model) MODEL=${2:-}; shift ;;
        --model=*) MODEL=${1#*=} ;;
        --tiny-model) TINY_MODEL=${2:-}; shift ;;
        --tiny-model=*) TINY_MODEL=${1#*=} ;;
        --exec-prefix) EXEC_PREFIX=${2:-}; shift ;;
        --exec-prefix=*) EXEC_PREFIX=${1#*=} ;;
        --draft) DRAFT=${2:-}; shift ;;
        --draft=*) DRAFT=${1#*=} ;;
        --skip-apt) SKIP_APT=1 ;;
        --out) OUT=${2:-}; shift ;;
        --out=*) OUT=${1#*=} ;;
        --dry-run) DRY=1 ;;
        --no-redact) REDACT=0 ;;
        --new-key) NEW_KEY=1 ;;
        --only) ONLY=${2:-}; shift ;;
        --only=*) ONLY=${1#*=} ;;
        --skip) SKIP=${2:-}; shift ;;
        --skip=*) SKIP=${1#*=} ;;
        --jobs) JOBS=${2:-}; shift ;;
        --jobs=*) JOBS=${1#*=} ;;
        --test-jobs) TEST_JOBS=${2:-}; shift ;;
        --test-jobs=*) TEST_JOBS=${1#*=} ;;
        --build-timeout) BUILD_TIMEOUT=${2:-}; shift ;;
        --build-timeout=*) BUILD_TIMEOUT=${1#*=} ;;
        --test-timeout) TEST_TIMEOUT=${2:-}; shift ;;
        --test-timeout=*) TEST_TIMEOUT=${1#*=} ;;
        --bench-timeout) BENCH_TIMEOUT=${2:-}; shift ;;
        --bench-timeout=*) BENCH_TIMEOUT=${1#*=} ;;
        --bench-threads) BENCH_THREADS=${2:-}; shift ;;
        --bench-threads=*) BENCH_THREADS=${1#*=} ;;
        --bench-preset) BENCH_PRESET=${2:-}; shift ;;
        --bench-preset=*) BENCH_PRESET=${1#*=} ;;
        --no-spec-sweep) SPEC_SWEEP=0 ;;
        --profile-tokens) PROFILE_TOKENS=${2:-}; shift ;;
        --profile-tokens=*) PROFILE_TOKENS=${1#*=} ;;
        --no-profile) PROFILE_RUNS=0 ;;
        --no-sudo) NO_SUDO=1 ;;
        --version) printf 'field kit %s\n' "$KIT_VERSION"; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'kit: unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [ ! -f "$ROOT/CMakeLists.txt" ]; then
    printf 'kit: %s does not look like the repo root (no CMakeLists.txt)\n' "$ROOT" >&2
    exit 2
fi
if [ -n "$MODEL" ]; then
    if [ ! -r "$MODEL" ]; then
        printf 'kit: --model file not readable: %s\n' "$MODEL" >&2
        exit 2
    fi
    MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
fi
if [ -n "$TINY_MODEL" ]; then
    if [ ! -r "$TINY_MODEL" ]; then
        printf 'kit: --tiny-model file not readable: %s\n' "$TINY_MODEL" >&2
        exit 2
    fi
    TINY_MODEL=$(cd "$(dirname "$TINY_MODEL")" && pwd)/$(basename "$TINY_MODEL")
fi

# --exec-prefix / $KIT_EXEC_PREFIX is a test-only switch: the target box runs the binaries
# natively, so the default is empty and nothing changes there.
KIT_EXEC_PREFIX_ARGS=()
EXEC_PREFIX_TRIMMED=$(printf '%s' "$EXEC_PREFIX" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
if [ -n "$EXEC_PREFIX_TRIMMED" ]; then
    read -r -a KIT_EXEC_PREFIX_ARGS <<<"$EXEC_PREFIX_TRIMMED"
    EXEC_PREFIX=$EXEC_PREFIX_TRIMMED
    if [ ${#KIT_EXEC_PREFIX_ARGS[@]} -gt 0 ] && ! have "${KIT_EXEC_PREFIX_ARGS[0]}"; then
        printf 'kit: warning: exec prefix binary not found on PATH: %s\n' \
            "${KIT_EXEC_PREFIX_ARGS[0]}" >&2
    fi
fi
if [ -n "$DRAFT" ]; then
    if [ ! -r "$DRAFT" ]; then
        printf 'kit: --draft file not readable: %s\n' "$DRAFT" >&2
        exit 2
    fi
    DRAFT=$(cd "$(dirname "$DRAFT")" && pwd)/$(basename "$DRAFT")
fi

# task 042: the server stage serves KIT_SLOTS streams x KIT_CTX_PER_SLOT tokens (D1/D2)
KIT_SLOTS=${KIT_SLOTS:-$SERVING_SLOTS_DEFAULT}
KIT_CTX_PER_SLOT=${KIT_CTX_PER_SLOT:-$SERVING_CTX_PER_SLOT_DEFAULT}
case $KIT_SLOTS in
    ''|*[!0-9]*|0)
        printf 'kit: KIT_SLOTS must be a positive integer (got %s)\n' "$KIT_SLOTS" >&2
        exit 2 ;;
esac
case $KIT_CTX_PER_SLOT in
    ''|*[!0-9]*|0)
        printf 'kit: KIT_CTX_PER_SLOT must be a positive integer (got %s)\n' "$KIT_CTX_PER_SLOT" >&2
        exit 2 ;;
esac

case $OUT in
    /*) ;;
    *) OUT=$PWD/$OUT ;;
esac
OUT=${OUT%/}

# Normalise stage selection lists to ",name," form for the case match below.
norm_list() { printf ',%s,' "$(printf '%s' "$1" | tr ' ' ',' | tr -s ',')"; }
ONLY_N=$(norm_list "$ONLY")
SKIP_N=$(norm_list "$SKIP")

KIT_DRY_RUN=$DRY
STATE_DIR=$OUT
BUILD_DIR=$ROOT/build-kit
BIN=$BUILD_DIR/bin
PY=$(find_python)
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || printf 'unknown')
if [ -z "$JOBS" ]; then
    if have nproc; then JOBS=$(nproc); else JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4); fi
fi
case $BENCH_PRESET in
    quick|full) ;;
    *) printf 'kit: --bench-preset must be quick or full\n' >&2; exit 2 ;;
esac

STAGE_LOG=""
COMMANDS_LOG=""
STAGE_NAME=""
STAGE_N=0
STATUS_ROWS=()
ANY_FAIL=0
ANY_WARN=0
SKIP_AFTER_BUILD=0
BUILD_FAILED=0
STAGE_STATUS=""
STAGE_DETAIL=""
AS_ROOT=""

if ! is_dry; then
    mkdir -p "$OUT/logs" || { printf 'kit: cannot create %s\n' "$OUT" >&2; exit 2; }
    : >"$OUT/status.tsv"
    : >"$OUT/commands.log"
    COMMANDS_LOG=$OUT/commands.log
    {
        printf 'kit_version=%s\n' "$KIT_VERSION"
        printf 'commit=%s\n' "$COMMIT"
        printf 'started_epoch=%s\n' "$(date +%s)"
        printf 'argv=%s\n' "$(qline "$0" "$@")"
        printf 'model=%s\n' "${MODEL:-}"
        printf 'tiny_model=%s\n' "${TINY_MODEL:-}"
        printf 'exec_prefix=%s\n' "${EXEC_PREFIX:-}"
        printf 'out=%s\n' "$OUT"
        printf 'kernel=%s\n' "$(uname -sr 2>/dev/null)"
        printf 'distro=%s\n' "$(distro_id)"
        printf 'arch=%s\n' "$(uname -m 2>/dev/null)"
    } >"$OUT/kit-run.txt"
fi

# ---------------------------------------------------------------------------- plumbing ---
stage_selected() {
    local num=$1 name=$2
    if [ -n "$ONLY" ]; then
        case $ONLY_N in *",$name,"*|*",$num,"*) ;; *) return 1 ;; esac
    fi
    if [ -n "$SKIP" ]; then
        case $SKIP_N in *",$name,"*|*",$num,"*) return 1 ;; esac
    fi
    return 0
}

run_stage() {
    local name=$1
    STAGE_N=$((STAGE_N + 1))
    local num
    num=$(printf '%02d' "$STAGE_N")
    STAGE_NAME=$name
    STAGE_STATUS=""
    STAGE_DETAIL=""

    if ! stage_selected "$num" "$name"; then
        status_add "$num" "$name" SKIP 0 "not selected on the command line"
        printf '[%d/9] %-6s SKIP  (not selected)\n' "$STAGE_N" "$name"
        return 0
    fi
    if [ "$SKIP_AFTER_BUILD" = 1 ] && [ "$name" != report ]; then
        status_add "$num" "$name" SKIP 0 "skipped: the build failed"
        printf '[%d/9] %-6s SKIP  (build failed)\n' "$STAGE_N" "$name"
        return 0
    fi

    printf '\n== [%d/9] %s ==\n' "$STAGE_N" "$name"
    if is_dry; then
        STAGE_LOG=""
    else
        STAGE_LOG=$OUT/logs/$num-$name.log
        : >"$STAGE_LOG"
    fi
    logf "kit $KIT_VERSION commit $COMMIT stage $num-$name"
    logf "host $(uname -a 2>/dev/null)"
    logf "argv $(qline "$0")"

    local t0 t1 secs
    t0=$(date +%s)
    "stage_$name"
    local rc=$?
    t1=$(date +%s)
    secs=$((t1 - t0))
    STAGE_LOG=""
    if [ -z "$STAGE_STATUS" ]; then
        if [ "$rc" -eq 0 ]; then st OK "done"; else st FAIL "stage function exited $rc"; fi
    fi
    status_add "$num" "$name" "$STAGE_STATUS" "$secs" "$STAGE_DETAIL"
    if is_dry; then
        printf '[%d/9] %-6s DRY   %s\n' "$STAGE_N" "$name" "$STAGE_DETAIL"
    else
        printf '[%d/9] %-6s %-5s %s  %s\n' "$STAGE_N" "$name" "$STAGE_STATUS" \
            "$(hms "$secs")" "$STAGE_DETAIL"
    fi
    if [ "$STAGE_STATUS" = FAIL ]; then
        printf -- '--- last 25 lines of report/logs/%s-%s.log ---\n' "$num" "$name"
        tail -25 "$OUT/logs/$num-$name.log" 2>/dev/null || true
    fi
    if [ "$name" = build ] && [ "$STAGE_STATUS" = FAIL ]; then
        SKIP_AFTER_BUILD=1
        BUILD_FAILED=1
    fi
    return 0
}

setup_sudo() {
    AS_ROOT=""
    if is_dry; then
        # --dry-run prints `sudo` where a privileged command would need it
        AS_ROOT=""
        return 0
    fi
    if [ "$(id -u)" = 0 ]; then
        return 0
    fi
    if [ "$NO_SUDO" = 1 ] || ! have sudo; then
        return 0
    fi
    if sudo -n true 2>/dev/null; then
        AS_ROOT="sudo -n"
        return 0
    fi
    if [ -t 0 ] && [ -t 1 ]; then
        say "sudo is needed once for dmidecode (DIMM speed/BIOS) and apt; asking for the password."
        if sudo -v; then
            AS_ROOT="sudo -n"
            return 0
        fi
    fi
    say "sudo not available: probe runs without DIMM/BIOS data, apt stage is skipped."
    return 0
}

# ============================================================================== stages ==
stage_probe() {
    local raw=$OUT/probe/raw
    mkd "$OUT/probe"
    mkd "$raw"
    local -a capargs=("$KIT_DIR/lib/probe_capture.sh" --raw "$raw")
    if [ -n "$AS_ROOT" ]; then capargs+=(--sudo); else capargs+=(--no-sudo); fi
    local -a pyargs=("$PY" "$KIT_DIR/lib/probe.py" --raw "$raw" --json "$OUT/probe.json"
                     --md "$OUT/probe.md" --status "$OUT/probe.status"
                     --kit-version "$KIT_VERSION")
    if is_exec_prefixed; then pyargs+=(--emulated); fi
    [ -z "$PY" ] && pyargs=(python3 "${pyargs[@]:1}")

    if is_dry; then
        capargs+=(--print-only)
        bash "${capargs[@]}"
        run "${pyargs[@]}"
        st DRYRUN "dry run: probe commands printed, nothing captured"
        return 0
    fi

    if ! run bash "${capargs[@]}"; then
        logf "some probe commands failed (rc != 0); this is expected without sudo/numactl"
    fi
    if [ -z "$PY" ]; then
        st FAIL "python3 not found: raw probe data is in report/probe/raw but no probe.json"
        return 0
    fi
    if ! run "${pyargs[@]}"; then
        st FAIL "probe parser failed (see report/logs/01-probe.log)"
        return 0
    fi
    local summary="" wcount=0 fcount=0
    if [ -f "$OUT/probe.status" ]; then
        summary=$(sed -n 's/^summary=//p' "$OUT/probe.status")
        wcount=$(sed -n 's/^warnings=//p' "$OUT/probe.status")
        fcount=$(sed -n 's/^fails=//p' "$OUT/probe.status")
    fi
    if [ "${fcount:-0}" -gt 0 ]; then
        st FAIL "$summary"
    elif [ "${wcount:-0}" -gt 0 ]; then
        st WARN "$summary"
    else
        st OK "$summary"
    fi
}

stage_deps() {
    # python3-numpy: scripts/tiny-models/gen_tiny.py (task 003) needs it for the tiny smoke test
    local -a pkgs=(build-essential cmake git python3 python3-numpy numactl)
    if [ "$SKIP_APT" = 1 ]; then st SKIP "--skip-apt"; return 0; fi
    if [ "$NO_SUDO" = 1 ] && [ "$(id -u)" != 0 ]; then
        st SKIP "--no-sudo: cannot install packages"
        return 0
    fi
    if ! have apt-get; then
        if is_dry; then
            run sudo apt-get update
            run sudo apt-get install -y "${pkgs[@]}"
        fi
        st SKIP "no apt-get (distro $(distro_id)): install build-essential cmake git python3 python3-numpy numactl yourself"
        return 0
    fi
    local -a apt=()
    if [ "$(id -u)" != 0 ]; then
        if [ -z "$AS_ROOT" ]; then
            st SKIP "no sudo: install build-essential cmake git python3 python3-numpy numactl yourself"
            return 0
        fi
        # shellcheck disable=SC2206
        apt=($AS_ROOT)
    fi
    if is_dry; then
        if [ "$(id -u)" = 0 ]; then apt=(); else apt=(sudo); fi
        run "${apt[@]}" apt-get update
        run "${apt[@]}" apt-get install -y "${pkgs[@]}"
        st DRYRUN "dry run: apt commands printed"
        return 0
    fi
    if [ "$YES" != 1 ]; then
        if [ -t 0 ]; then
            printf 'Install build dependencies with apt-get? [y/N] '
            local answer=""
            read -r answer
            case $answer in
                y|Y|yes|YES) ;;
                *) st SKIP "declined by the operator"; return 0 ;;
            esac
        else
            st SKIP "not interactive and no --yes"
            return 0
        fi
    fi
    if ! run "${apt[@]}" apt-get update; then
        st WARN "apt-get update failed (offline?): continuing with what is installed"
        return 0
    fi
    if ! run "${apt[@]}" apt-get install -y "${pkgs[@]}"; then
        st WARN "apt-get install failed: install missing tools yourself and re-run"
        return 0
    fi
    st OK "build-essential cmake git python3 python3-numpy numactl installed"
}

build_targets() {
    local t="llama-cli llama-server llama-bench llama-quantize test-quantize-fns test-backend-ops"
    if [ -d "$ROOT/tools/snb-tune" ] || grep -qs 'llama-snb-tune' "$ROOT/tools/CMakeLists.txt"; then
        t="$t llama-snb-tune"
    fi
    printf '%s' "$t"
}

stage_build() {
    local isa="-O3 -march=sandybridge -mtune=sandybridge"
    local -a targets
    # shellcheck disable=SC2206
    targets=($(build_targets))
    local -a cfg=(cmake -S "$ROOT" -B "$BUILD_DIR"
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_SSE42=ON
        -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX512=OFF -DGGML_OPENMP=OFF
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON
        -DCMAKE_C_FLAGS="$isa" -DCMAKE_CXX_FLAGS="$isa")
    local -a bld=(cmake --build "$BUILD_DIR" -j "$JOBS" --target "${targets[@]}")

    if is_dry; then
        run "${cfg[@]}"
        run "${bld[@]}"
        st DRYRUN "dry run: cmake configure+build printed"
        return 0
    fi
    if ! have cmake; then st FAIL "cmake not found (run the deps stage)"; return 0; fi
    if ! have cc && ! have gcc && ! have clang; then
        st FAIL "no C compiler found (install build-essential)"
        return 0
    fi
    mkd "$BUILD_DIR"
    run "${cfg[@]}"
    local crc=$?
    if [ "$crc" -ne 0 ]; then
        st FAIL "cmake configure failed (see report/logs/03-build.log)"
        return 0
    fi
    tmo "$BUILD_TIMEOUT" "${bld[@]}"
    local brc=$?
    if [ "$brc" -ne 0 ]; then
        st FAIL "build failed or hit the ${BUILD_TIMEOUT}s limit (see log; grep 'error:' there)"
        return 0
    fi
    local n=0
    [ -d "$BIN" ] && n=$(find "$BIN" -maxdepth 1 -type f | wc -l | tr -d ' ')
    local missing=""
    local b
    for b in llama-cli llama-server llama-bench test-quantize-fns test-backend-ops; do
        [ -x "$BIN/$b" ] || missing="$missing $b"
    done
    local tune_note=""
    if [ "${targets[*]}" != "${targets[*]%llama-snb-tune*}" ]; then
        tune_note=" (llama-snb-tune built)"
    fi
    if [ -n "$missing" ]; then
        st FAIL "build produced no$missing in build-kit/bin$tune_note"
        return 0
    fi
    st OK "$n binaries in build-kit/bin$tune_note"
}

stage_scan() {
    local scanner=$ROOT/docs/toolchain/snb_scan.py
    if [ ! -f "$scanner" ]; then
        st SKIP "docs/toolchain/snb_scan.py missing from this tree"
        return 0
    fi
    local -a files=()
    local f
    if [ -d "$BIN" ]; then
        while IFS= read -r f; do files+=("$f"); done < <(
            find "$BIN" -maxdepth 1 -type f \( -name '*.so*' -o -perm -u+x \) | sort
        )
    fi
    if is_dry; then
        if [ ${#files[@]} -eq 0 ]; then
            local -a expected=()
            # shellcheck disable=SC2206
            for f in $(build_targets); do expected+=("$BIN/$f"); done
            run "${PY:-python3}" "$scanner" "${expected[@]}"
            st DRYRUN "dry run: ISA scan of the expected binaries printed"
        else
            run "$PY" "$scanner" "${files[@]}"
            st DRYRUN "dry run: ISA scan of ${#files[@]} binaries printed"
        fi
        return 0
    fi
    if [ -z "$PY" ]; then st FAIL "python3 not found"; return 0; fi
    if [ ! -d "$BIN" ]; then st FAIL "no build-kit/bin (build stage failed?)"; return 0; fi
    if [ ${#files[@]} -eq 0 ]; then st FAIL "no binaries found in build-kit/bin"; return 0; fi
    # --limit: print every hit, so the reviewed-exception check below sees all of them
    tmo 900 "$PY" "$scanner" --limit 1000000 "${files[@]}"
    local rc=$?
    local hits noscan scanned other
    hits=$(grep -c 'potentially unsupported instruction' "$STAGE_LOG" 2>/dev/null || true)
    noscan=$(grep -c 'cannot disassemble' "$STAGE_LOG" 2>/dev/null || true)
    scanned=$(grep -cE 'no known Sandy-Bridge-unsupported instruction found|potentially unsupported instruction' "$STAGE_LOG" 2>/dev/null || true)
    # The one reviewed exception (docs/research/build-baseline.md §7): libmtmd's vendored dr_flac uses `rep bsr`
    # (F3 0F BD, disassembled as `lzcnt`) behind a CPUID check; on Sandy Bridge it runs as BSR and is never taken.
    # Hits that are only that => WARN; any other hit (other binary or other mnemonic) => FAIL as before.
    other=$(awk '/potentially unsupported instruction/ { lib = ($0 ~ /libmtmd/); next }
                 /^    / { if (!lib || $0 !~ /lzcnt/) n++ }
                 END { print n + 0 }' "$STAGE_LOG" 2>/dev/null || echo 1)
    if [ "${hits:-0}" -gt 0 ] && [ "${other:-1}" -eq 0 ]; then
        st WARN "only the reviewed dr_flac lzcnt (rep bsr, CPUID-guarded) in libmtmd; ${scanned:-?} binaries otherwise clean"
    elif [ "${hits:-0}" -gt 0 ]; then
        st FAIL "${hits} of ${scanned:-?} binaries contain forbidden instructions (see log)"
    elif [ "${noscan:-0}" -gt 0 ] && [ "${scanned:-0}" -eq 0 ]; then
        st WARN "no disassembler (objdump/llvm-objdump): ${noscan} binaries not scanned"
    elif [ "${noscan:-0}" -gt 0 ]; then
        st WARN "${scanned} scanned clean, ${noscan} could not be disassembled"
    elif [ "$rc" -ne 0 ]; then
        st FAIL "scan failed (python/snb_scan error, see log)"
    else
        st OK "${scanned:-0} binaries clean"
    fi
}

# Threads for the per-op profile runs (task 038): the tuned figure from the autotune profile when
# there is one (the thread count of the node-0 bandwidth point, times the number of nodes, capped
# by its own max_threads), else empty so the caller falls back to the largest --bench-threads entry.
profile_threads() {
    local f=$OUT/profile.json
    [ -n "$PY" ] && [ -f "$f" ] || return 0
    "$PY" - "$f" <<'EOF' 2>/dev/null
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
topo = d.get("topology") or {}
nodes = topo.get("nodes") or []
local = ((d.get("bw_gbs") or {}).get("local") or [])
per = 0
if local:
    per = max([int(r.get("threads") or 0) for r in (local[0].get("results") or [])] or [0])
total = per * max(len(nodes), 1)
cap = int(((d.get("config") or {}).get("max_threads")) or 0)
if cap and total > cap:
    total = cap
if total > 0:
    print(total)
EOF
}

test_ops_filter() {
    # Op types that matter for M1; test-backend-ops -o takes exact op names.
    printf 'MUL_MAT,MUL_MAT_ID,GET_ROWS,RMS_NORM,MUL,ADD,SOFT_MAX,ROPE,FLASH_ATTN_EXT,CPY,GLU'
}

stage_tests() {
    local tq=$BIN/test-quantize-fns
    local tbo=$BIN/test-backend-ops
    local ops
    ops=$(test_ops_filter)
    local -a ops_cmd=("$tbo" test -b CPU -j "$TEST_JOBS" -o "$ops")
    local -a gate_cmd=(bash "$ROOT/scripts/gate.sh" --build-dir "$BUILD_DIR" --skip-build --quick)
    # The kit's own stage 4 is the strict, authoritative scan; gate.sh here is a cross-check of
    # the test steps. Without --no-strict-scan a pre-existing scan hit would make this stage
    # say "tests FAILED" even when every test passed (seen on the first Linux/QEMU run: the
    # only gate failure was the libmtmd scan hit that stage 4 already reports).
    gate_cmd+=(--no-strict-scan)
    local have_gate=0 have_tbo_sh=0 have_tq=0 have_tboc=0
    # Repo scripts are invoked through `bash` and are committed mode 644 (Windows checkouts do
    # not record the exec bit), so `-x` is wrong here: a fresh Linux clone would silently
    # skip both suites. Built binaries below still use -x.
    [ -f "$ROOT/scripts/gate.sh" ] && have_gate=1
    [ -f "$ROOT/scripts/tbo.sh" ] && have_tbo_sh=1
    [ -x "$tq" ] && have_tq=1
    [ -x "$tbo" ] && have_tboc=1

    # tbo.sh level: the ISA-true subset is what the target box runs (minutes); --native-full is
    # the dev superset. With an exec prefix the subset runs through the emulator (wrapper below).
    local tbo_level=--native-full
    if is_exec_prefixed || on_linux; then tbo_level=--native-subset; fi
    # gate.sh insists on an ISA oracle (qemu on Linux). The target box executes natively and
    # normally has no qemu-user, so skip gate's oracle there instead of failing the stage.
    # With a kit exec prefix the numerics already run under the emulator (tbo.sh), so the gate
    # is a scan-only cross-check.
    if is_exec_prefixed || { on_linux && ! have qemu-x86_64; }; then
        gate_cmd+=(--no-oracle)
    fi

    if is_dry; then
        runx "$tq"
        if [ "$have_tbo_sh" = 1 ]; then
            local tbo_dry=$tbo
            if is_exec_prefixed; then
                tbo_dry=$OUT/exec/test-backend-ops
                say "[dry-run] (wrapper) $tbo_dry would exec the prefix + $tbo"
            fi
            run bash "$ROOT/scripts/tbo.sh" "$tbo_level" --bin "$tbo_dry" --log-dir "$OUT/tbo"
        else
            runx "${ops_cmd[@]}"
        fi
        if [ "$have_gate" = 1 ]; then
            run "${gate_cmd[@]}"
        else
            say "[dry-run] (scripts/gate.sh not in this tree: no cross-check would run)"
        fi
        st DRYRUN "dry run: test commands printed (reuse: gate.sh=$have_gate tbo.sh=$have_tbo_sh)"
        return 0
    fi
    if [ ! -d "$BIN" ]; then st FAIL "no build-kit/bin (build stage failed?)"; return 0; fi

    local notes=() ok=1
    if [ "$have_tq" = 1 ]; then
        # test-quantize-fns is quick natively but takes tens of minutes under an emulator, so
        # the same --test-timeout budget applies (600 s cut it off in the first QEMU run).
        if tmox "$TEST_TIMEOUT" "$tq"; then notes+=("test-quantize-fns ok"); else
            ok=0; notes+=("test-quantize-fns FAILED")
        fi
    else
        ok=0; notes+=("test-quantize-fns missing")
    fi

    if [ "$have_tbo_sh" = 1 ]; then
        local tbo_bin=$tbo
        if is_exec_prefixed; then
            tbo_bin=$(exec_wrapper "$OUT/exec" test-backend-ops "$tbo")
            if [ -z "$tbo_bin" ]; then
                ok=0
                notes+=("exec-prefix wrapper could not be written")
                tbo_bin=$tbo
            fi
        fi
        if tmo "$TEST_TIMEOUT" bash "$ROOT/scripts/tbo.sh" "$tbo_level" \
                --bin "$tbo_bin" --log-dir "$OUT/tbo"; then
            notes+=("CPU-vs-reference suite via scripts/tbo.sh $tbo_level ok")
        else
            ok=0; notes+=("scripts/tbo.sh $tbo_level FAILED")
        fi
    elif [ "$have_tboc" = 1 ]; then
        if tmox "$TEST_TIMEOUT" "${ops_cmd[@]}"; then
            notes+=("test-backend-ops -b CPU ($ops) ok")
        else
            ok=0; notes+=("test-backend-ops -b CPU FAILED (see log)")
        fi
    else
        ok=0; notes+=("test-backend-ops missing")
    fi

    if [ "$have_gate" = 1 ]; then
        if tmo 900 "${gate_cmd[@]}"; then
            notes+=("gate.sh --quick cross-check ok")
        else
            notes+=("gate.sh --quick cross-check failed (see log)")
            ok=0
        fi
    else
        notes+=("scripts/gate.sh not in this tree")
    fi

    if [ "$ok" = 1 ]; then st OK "$(join_detail '; ' "${notes[@]}")"
    else st FAIL "$(join_detail '; ' "${notes[@]}")"
    fi
}

stage_tune() {
    local tool=$BIN/llama-snb-tune
    # --quick is the target-box budget (D6). Under an exec prefix (emulator) the measured
    # wall times are meaningless, so use --dev: tiny buffers, 2 workers, seconds not minutes.
    local -a cmd=("$tool" --quick --out "$OUT/profile.json")
    if is_exec_prefixed; then
        cmd=("$tool" --dev --max-threads 2 --out "$OUT/profile.json")
    fi
    if is_dry; then
        runx "${cmd[@]}"
        if [ ! -x "$tool" ]; then
            say "[dry-run] ($tool is not built: a real run would report 'not available' here)"
        fi
        st DRYRUN "dry run: tune command printed"
        return 0
    fi
    if [ ! -x "$tool" ]; then
        st NA "llama-snb-tune not available in this version (tool not built)"
        return 0
    fi
    if ! tmox 900 "${cmd[@]}"; then
        st WARN "llama-snb-tune failed or timed out (see log)"
        return 0
    fi
    if [ -z "$PY" ] || ! "$PY" -c 'import json,sys; json.load(open(sys.argv[1]))' \
        "$OUT/profile.json" 2>/dev/null; then
        st WARN "profile.json is missing or not valid JSON (see log)"
        return 0
    fi
    local schema=""
    schema=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("schema"))' \
        "$OUT/profile.json" 2>/dev/null)
    # task 033: also write it where the engine and kit/serve.sh pick it up automatically
    # (--tune-profile / LLAMA_TUNE_PROFILE; ignored by git)
    if cp "$OUT/profile.json" "$KIT_DIR/profile.json" 2>/dev/null; then
        logf "copied the profile to $KIT_DIR/profile.json (engine default location)"
    else
        logf "warning: cannot write $KIT_DIR/profile.json; pass --tune-profile yourself"
    fi
    local tuning=""
    tuning=$("$PY" -c 'import json,sys
p = json.load(open(sys.argv[1])).get("tuning") or {}
print("tuning:", ", ".join(f"{k}={p[k]}" for k in ("threads_per_node","ht_tg","ht_pp","numa_mode","barrier","prefetch_bytes") if k in p))' \
        "$OUT/profile.json" 2>/dev/null)
    [ -n "$tuning" ] && logf "$tuning"
    st OK "report/profile.json written (schema ${schema:-?}${tuning:+; ${tuning#tuning: }})"
}

bench_spec_sweep() {
    # Discard earlier sweep data when re-running the bench stage, including when skipped.
    if ! is_dry; then
        rm -f "$OUT/spec-sweep.json" || return 1
    fi
    if [ "$SPEC_SWEEP" = 0 ]; then
        say "speculative depth sweep skipped (--no-spec-sweep)"
        return 0
    fi
    serving_model_info "$MODEL" || return 0
    serving_plan "$MODEL" 1 "$DRAFT"
    local p_min
    case $SERVING_SPEC_KIND in
        dspark) p_min=$SERVING_DSPARK_P_MIN ;;
        mtp) p_min=$SERVING_MTP_P_MIN ;;
        *) say "speculative depth sweep skipped (no drafter)"; return 0 ;;
    esac

    local tuned threads batch
    tuned=$(serving_profile_threads)
    if [ -n "$BENCH_THREADS" ]; then
        threads=${BENCH_THREADS##*,}
        batch=$threads
    else
        threads=${tuned%% *}
        batch=${tuned##* }
    fi
    threads=${threads:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}
    serving_batch_args "$SERVING_FAMILY"
    local -a args=("$PY" "$KIT_DIR/lib/spec_sweep.py" --out "$OUT" --timeout "$BENCH_TIMEOUT"
                   --method "$SERVING_SPEC_KIND" --p-min "$p_min"
                   --max-depth "$(serving_n_max_for 1 3)")
    [ -n "$SERVING_DRAFT" ] && args+=(--draft "$SERVING_DRAFT")
    if is_dry; then args+=(--dry-run); fi
    args+=(-- ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-server"
           -m "$MODEL" -t "$threads" --threads-batch "${batch:-$threads}"
           "${SERVING_BATCH[@]+"${SERVING_BATCH[@]}"}")
    if [ -f "$KIT_DIR/profile.json" ]; then
        args+=(--tune-profile "$KIT_DIR/profile.json")
    fi
    if is_dry; then
        "${args[@]}"
    else
        run "${args[@]}"
    fi
}

stage_bench() {
    local notes=() warn=0
    local gen=$ROOT/scripts/tiny-models/gen_tiny.py
    local tiny=${TINY_MODEL:-}
    local -a tiny_cmd=("$PY" "$gen" --out "$OUT/tiny")
    local bench_threads=$BENCH_THREADS
    local pp=512 tg=32
    [ "$BENCH_PRESET" = full ] && { pp=4096; tg=128; }
    if [ -z "$bench_threads" ]; then
        local n
        n=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
        local a=$((n / 8)) b=$((n / 4)) c=$((n / 2))
        [ "$a" -lt 1 ] && a=1
        [ "$b" -le "$a" ] && b=$a
        [ "$c" -le "$b" ] && c=$b
        bench_threads="$a,$b,$c,$n"
    fi
    local -a real_cmd=("$BIN/llama-bench" -m "$MODEL" -t "$bench_threads" -p "$pp" -n "$tg"
                       -r 2 -o md)
    # --tiny-model wins; otherwise use the generator when this tree has one (task 003).
    # gen_tiny.py needs numpy; the deps stage installs python3-numpy, but say so instead of
    # just failing when it is missing (e.g. --skip-apt on a dev box).
    local run_gen=0 gen_note=""
    if [ -z "$tiny" ] && [ -f "$gen" ] && [ -n "$PY" ]; then
        if "$PY" -c 'import numpy' >/dev/null 2>&1; then
            run_gen=1
        else
            gen_note="tiny generator needs python3-numpy (the deps stage installs it); pass --tiny-model"
        fi
    fi

    if is_dry; then
        if [ -n "$tiny" ]; then
            tmox 900 "$BIN/llama-cli" -m "$tiny" -t 2 -n 16 -st -p "hello"
            tmox 900 "$BIN/llama-bench" -m "$tiny" -t 2 -p 64 -n 16 -r 2 -o md
        elif [ "$run_gen" = 1 ]; then
            mkd "$OUT/tiny"
            run "${tiny_cmd[@]}"
            tmox 900 "$BIN/llama-cli" -m "$OUT/tiny/<generated>.gguf" -t 2 -n 16 -st -p "hello"
        elif [ -n "$gen_note" ]; then
            say "[dry-run] ($gen_note)"
        else
            say "[dry-run] (no tiny model: pass --tiny-model or add scripts/tiny-models/gen_tiny.py)"
        fi
        if [ "$PROFILE_RUNS" = 1 ]; then
            for _numa in distribute replicate; do
                for _barrier in flat hier; do
                    _thr=$(profile_threads)
                    [ -z "$_thr" ] && _thr=${bench_threads##*,}
                    run env GGML_CPU_PROFILE=1 "LLAMA_PROFILE_OUT=$OUT/op-profile/tiny-$_numa-$_barrier" \
                        "GGML_BARRIER=$_barrier" \
                        ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-cli" \
                        -m "${tiny:-$OUT/tiny/<generated>.gguf}" -t "$_thr" \
                        -n "$PROFILE_TOKENS" -c 512 --temp 0 --no-warmup -st --numa "$_numa" \
                        -p "The quick brown fox jumps over the lazy dog."
                done
            done
            if [ -n "$MODEL" ]; then
                _thr=$(profile_threads)
                [ -z "$_thr" ] && _thr=${bench_threads##*,}
                run env GGML_CPU_PROFILE=1 "LLAMA_PROFILE_OUT=$OUT/op-profile/real-distribute-flat" \
                    GGML_BARRIER=flat \
                    ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-cli" \
                    -m "$MODEL" -t "$_thr" -n "$PROFILE_TOKENS" -c 2048 --temp 0 --no-warmup \
                    -st --numa distribute -p "The quick brown fox jumps over the lazy dog."
            fi
        fi
        # task 056: NUMA self-check (pinning, thread->node split, mbind placement via move_pages)
        _thr=$(profile_threads)
        [ -z "$_thr" ] && _thr=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
        tmocap "$OUT/numa-check.log" 300 \
            ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-cli" \
            -m "${tiny:-$OUT/tiny/<generated>.gguf}" -t "$_thr" -n 4 -c 512 --temp 0 \
            --no-warmup -st --numa replicate -p "hello"
    elif [ -n "$tiny" ]; then
        notes+=("tiny model: $(basename "$tiny")")
    elif [ "$run_gen" = 1 ]; then
        mkd "$OUT/tiny"
        if run "${tiny_cmd[@]}"; then
            tiny=$(find "$OUT/tiny" -maxdepth 1 -name '*.gguf' -print 2>/dev/null | sort | head -1)
            if [ -z "$tiny" ]; then
                notes+=("tiny generator produced no .gguf")
            fi
        else
            warn=1
            notes+=("tiny model generator failed (see log)")
        fi
    elif [ -n "$gen_note" ]; then
        notes+=("$gen_note")
    else
        notes+=("no tiny model: no scripts/tiny-models/gen_tiny.py in this tree and no --tiny-model")
    fi

    if ! is_dry && [ -n "$tiny" ]; then
        # -st = single turn: this tree's llama-cli has no -no-cnv (that flag is
        # llama-completion's); without -st a prompt in CLI mode waits for input.
        if tmox 900 "$BIN/llama-cli" -m "$tiny" -t 2 -n 16 -st -p "The quick brown fox jumps over the lazy dog."; then
            notes+=("tiny llama-cli smoke ok")
        else
            warn=1
            notes+=("tiny llama-cli smoke FAILED")
        fi
        if tmox 900 "$BIN/llama-bench" -m "$tiny" -t 2 -p 64 -n 16 -r 2 -o md; then
            notes+=("tiny llama-bench ok")
        else
            warn=1
            notes+=("tiny llama-bench FAILED")
        fi
        # task 056: NUMA self-check at the tuned thread count (pinning, thread->node split, mbind placement
        # verified with move_pages); report.py collects the NUMA-CHECK lines from this and every other log
        local nc_thr nc_fail nc_warn
        nc_thr=$(profile_threads)
        [ -z "$nc_thr" ] && nc_thr=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
        if tmocap "$OUT/numa-check.log" 300 \
                ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-cli" \
                -m "$tiny" -t "$nc_thr" -n 4 -c 512 --temp 0 --no-warmup -st --numa replicate \
                -p "The quick brown fox jumps over the lazy dog."; then
            nc_fail=$(grep -c 'NUMA-CHECK FAIL' "$OUT/numa-check.log" 2>/dev/null)
            nc_warn=$(grep -c 'NUMA-CHECK WARN' "$OUT/numa-check.log" 2>/dev/null)
            if [ "${nc_fail:-0}" -gt 0 ]; then
                warn=1
                notes+=("NUMA self-check: ${nc_fail} FAIL line(s) (see report/numa-check.log)")
            elif [ "${nc_warn:-0}" -gt 0 ]; then
                warn=1
                notes+=("NUMA self-check: ${nc_warn} WARN line(s) (see report/numa-check.log)")
            else
                notes+=("NUMA self-check ok ($nc_thr threads, --numa replicate)")
            fi
        else
            warn=1
            notes+=("NUMA self-check run FAILED (see report/numa-check.log)")
        fi
    fi

    if [ -n "$MODEL" ]; then
        mkd "$OUT/bench"
        local mode
        for mode in default interleave node0; do
            # numactl must wrap the process (and with an exec prefix, qemu is that process),
            # so the order is: [timeout] [numactl ...] [exec prefix ...] llama-bench.
            local -a wrap=()
            case $mode in
                interleave) wrap=(numactl --interleave=all) ;;
                node0) wrap=(numactl --cpunodebind=0 --membind=0) ;;
            esac
            if [ ${#wrap[@]} -gt 0 ] && ! have numactl && ! is_dry; then
                notes+=("bench $mode skipped (no numactl)")
                continue
            fi
            if tmocap "$OUT/bench/$mode.md" "$BENCH_TIMEOUT" \
                    ${wrap[@]+"${wrap[@]}"} \
                    ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} \
                    "${real_cmd[@]}"; then
                notes+=("bench $mode ok")
            else
                warn=1
                notes+=("bench $mode failed/timeout (see report/bench/$mode.md)")
            fi
        done
    else
        notes+=("no --model: real-model bench skipped")
    fi

    if ! bench_spec_sweep; then
        warn=1
        notes+=("speculative depth sweep failed (see report/spec-sweep/ and the bench log)")
    elif [ -f "$OUT/spec-sweep.json" ]; then
        notes+=("speculative depth sweep captured")
    fi

    # Read a native server's NUMA residency after loading the real model (or the tiny fallback).
    # qemu-user's host VMAs do not describe the guest NUMA policy.
    local maps_model=${MODEL:-$tiny} maps_threads
    local -a maps_context=(-c 512)
    if [ -n "$MODEL" ]; then
        maps_context=(-c "$((KIT_SLOTS * KIT_CTX_PER_SLOT))" -np "$KIT_SLOTS")
    fi
    if [ -n "$maps_model" ] || is_dry; then
        if [ ${#KIT_EXEC_PREFIX_ARGS[@]} -gt 0 ]; then
            notes+=("NUMA page snapshot skipped under --exec-prefix")
            saylog "NUMA page snapshot skipped under --exec-prefix (use a full-system Linux guest)"
        elif [ -n "$PY" ]; then
            maps_threads=$(profile_threads)
            [ -z "$maps_threads" ] && maps_threads=${bench_threads##*,}
            local -a maps_cmd=("$BIN/llama-server" -m "${maps_model:-$OUT/tiny/<generated>.gguf}"
                               "${maps_context[@]}" -t "$maps_threads" --threads-batch "$maps_threads"
                               --numa replicate --fit off --no-warmup -ctk q8_0 -ctv q8_0
                               --host 127.0.0.1 --port 0 --threads-http 1 --no-ui)
            if run "$PY" "$KIT_DIR/lib/numa_maps.py" --out "$OUT/numa-maps" --timeout "$BENCH_TIMEOUT" -- "${maps_cmd[@]}"; then
                notes+=("NUMA page snapshot captured (see report/numa-maps/)")
            else
                warn=1
                notes+=("NUMA page snapshot has findings or could not complete (see report/numa-maps/)")
            fi
        fi
    fi

    if is_dry; then
        st DRYRUN "dry run: bench commands printed"
        return 0
    fi

    # per-op profile: one short decode run per NUMA x barrier mode (task 038)
    if [ "$PROFILE_RUNS" = 1 ]; then
        local prof_out prof_ok prof_bad
        prof_out=$(bench_op_profile "$tiny" "$bench_threads")
        prof_ok=${prof_out%% *}
        prof_bad=${prof_out##* }
        if [ "${prof_bad:-0}" -gt 0 ]; then
            warn=1
            notes+=("op profile: ${prof_ok:-0} ok, ${prof_bad} failed (see report/op-profile/)")
        elif [ "${prof_ok:-0}" -gt 0 ]; then
            notes+=("op profile: ${prof_ok} runs in report/op-profile/")
        fi
    else
        notes+=("op profile skipped (--no-profile)")
    fi

    if [ "$warn" = 1 ]; then st WARN "$(join_detail '; ' "${notes[@]}")"
    else st OK "$(join_detail '; ' "${notes[@]}")"
    fi
}

# task 038: per-op profile for every NUMA x barrier mode, at the tuned thread count. Runs on the
# tiny model always and on the real model when --model was given; each run writes
# report/op-profile/<tag>-<numa>-<barrier>.json (+ .md), which kit/lib/report.py summarises.
bench_op_profile() {
    local tag mp numa barrier pname thr tmo_s ok=0 bad=0
    local -a tags=()
    local tiny=$1
    local bench_list=${2:-}
    [ -n "$tiny" ] && tags+=(tiny)
    [ -n "$MODEL" ] && tags+=(real)
    [ ${#tags[@]} -eq 0 ] && return 0

    thr=$(profile_threads)
    if [ -z "$thr" ]; then
        thr=${bench_list##*,}   # the largest --bench-threads entry
    fi
    [ -z "$thr" ] && thr=1

    mkd "$OUT/op-profile"
    for tag in "${tags[@]}"; do
        if [ "$tag" = tiny ]; then mp=$tiny; tmo_s=300; else mp=$MODEL; tmo_s=$BENCH_TIMEOUT; fi
        for numa in distribute replicate; do
            for barrier in flat hier; do
                pname=$tag-$numa-$barrier
                # the exec prefix goes in front of the binary, after the env assignments
                if tmocap "$OUT/op-profile/$pname.log" "$tmo_s" \
                        env GGML_CPU_PROFILE=1 "LLAMA_PROFILE_OUT=$OUT/op-profile/$pname" \
                        "GGML_BARRIER=$barrier" \
                        ${KIT_EXEC_PREFIX_ARGS[@]+"${KIT_EXEC_PREFIX_ARGS[@]}"} "$BIN/llama-cli" \
                        -m "$mp" -t "$thr" -n "$PROFILE_TOKENS" \
                        -c "$([ "$tag" = tiny ] && echo 512 || echo 2048)" \
                        --temp 0 --no-warmup -st --numa "$numa" \
                        -p "The quick brown fox jumps over the lazy dog."; then
                    if [ -s "$OUT/op-profile/$pname.json" ]; then ok=$((ok + 1)); else bad=$((bad + 1)); fi
                else
                    bad=$((bad + 1))
                fi
            done
        done
    done
    printf '%s %s\n' "$ok" "$bad"
}

serving_profile_threads() {
    # The serving thread counts are threads per node times nodes for TG and PP.
    if [ -f "$KIT_DIR/profile.json" ] && [ -n "$PY" ]; then
        "$PY" - "$KIT_DIR/profile.json" <<'PYEOF' 2>/dev/null
import json, sys
p = json.load(open(sys.argv[1]))
t = p.get("tuning") or {}
n = len(p.get("topology", {}).get("nodes", [])) or 1
tpn = t.get("threads_per_node") or 0
if not tpn:
    print("")
else:
    per = t.get("pp_threads_per_node") or (2 * tpn if t.get("ht_pp") == 1 else tpn)
    print("%d %d" % (tpn * n, per * n))
PYEOF
    fi
}

stage_server() {
    local env_file=$ROOT/kit/server.env
    local host ip_fallback=0
    local slots=$KIT_SLOTS per_slot=$KIT_CTX_PER_SLOT ctx draft=$DRAFT
    local family=other arch="?" nextn=0 drafter_found_rc=0
    local prof_threads="" prof_batch="" pt=""
    pt=$(serving_profile_threads)
    if [ -n "$pt" ]; then
        prof_threads=${pt%% *}
        prof_batch=${pt##* }
        logf "server env: threads from the machine profile (TG $prof_threads, PP $prof_batch)"
    fi

    # task 042: which model the server will serve decides the speculation and prefill presets; the
    # family comes from the GGUF header only (no tensor load), a DSpark drafter is looked up next
    # to the model.
    ctx=$((slots * per_slot))
    if [ -n "$MODEL" ]; then
        if serving_model_info "$MODEL"; then
            family=$SERVING_FAMILY
            arch=$SERVING_ARCH
            nextn=$SERVING_NEXTN
        else
            say "server: cannot read the GGUF header of $MODEL (python3 missing?): speculation stays off"
        fi
    fi
    if [ -z "$draft" ] && [ "$family" = deepseek41 ] && [ -n "$MODEL" ]; then
        draft=$(serving_find_draft "$MODEL") || drafter_found_rc=$?
        [ "$drafter_found_rc" -eq 0 ] || draft=""
    fi
    serving_plan "${MODEL:-}" "$slots" "$draft"
    serving_batch_args "$family"
    local kv_note spec_note batch_note
    kv_note=$(serving_kv_note "$family" "$slots" "$per_slot")
    spec_note=$(serving_spec_note)
    batch_note=$(serving_batch_note)

    host=$(primary_ip)
    if [ -z "$host" ]; then host="127.0.0.1"; ip_fallback=1; fi

    local -a envlines=(
        "# kit/server.env - generated by kit/run.sh (D27, task 042). Keep this file private (mode 600)."
        "# Used by kit/serve.sh; nothing in report/ contains the key."
        "$(printf 'LLAMA_BIN=%q' "$BIN/llama-server")"
        "$(printf 'LLAMA_MODEL=%q' "$MODEL")"
        "LLAMA_HOST=$host"
        "LLAMA_PORT=8080"
        "LLAMA_SLOTS=$slots"                 # D1: 1-3 streams; -np
        "LLAMA_CTX_PER_SLOT=$per_slot"       # D2: 128K per stream
        "LLAMA_CTX=$ctx"                     # = LLAMA_SLOTS x LLAMA_CTX_PER_SLOT
        "LLAMA_THREADS=${prof_threads:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}"
        "LLAMA_THREADS_BATCH=${prof_batch}"
        "LLAMA_DRAFT=${SERVING_DRAFT:-}"     # DSpark drafter; empty = none (MTP lives inside the model)
        "LLAMA_UBATCH=${SERVING_UBATCH}"     # task 039: 2048 for glm-dsa, empty = DSV4.1/server default
        "LLAMA_BATCH=${SERVING_BATCH_SIZE}"
        'LLAMA_EXTRA_ARGS="-ctk q8_0 -ctv q8_0"'
        # Task 042: one decode step batches one token of every active slot into one ubatch -
        # 1.65x (DSV4.1 d26) / 1.38x (GLM-5.3 q4k) aggregate TG per the cost model, and an idle slot
        # costs nothing (docs/research/multi-stream-serving.md). kit/serve.sh adds -np, the context,
        # the speculation + prefill presets and the slots x (1 + n_max) <= 16 clamp at start, from
        # the model's GGUF header. Do not add --no-cont-batching: the gain only exists because
        # slots batch.
    )

    if is_dry; then
        say "[dry-run] would generate an API key (openssl rand -hex 32) and write:"
        say "  $env_file  (mode 600, LLAMA_HOST=$host LLAMA_PORT=8080 LLAMA_SLOTS=$slots LLAMA_CTX=$ctx LLAMA_API_KEY=<hidden>)"
        say "  $OUT/server.md (no key): model family $family (arch $arch, MTP blocks $nextn), speculation $spec_note"
        say "  prefill: $batch_note"
        say "  KV $kv_note"
        st DRYRUN "dry run: server config printed"
        return 0
    fi

    local key=""
    if [ -f "$env_file" ] && [ "$NEW_KEY" != 1 ]; then
        key=$(sed -n 's/^LLAMA_API_KEY=//p' "$env_file" | head -1)
    fi
    if [ -z "$key" ]; then
        if have openssl; then
            key=$(openssl rand -hex 32 2>/dev/null)
        fi
        if [ -z "$key" ] && [ -n "$PY" ]; then
            key=$("$PY" -c 'import secrets; print(secrets.token_hex(32))' 2>/dev/null)
        fi
    fi
    if [ -z "$key" ]; then
        st FAIL "no openssl and no python3: cannot generate an API key"
        return 0
    fi

    local old_umask
    old_umask=$(umask)
    umask 077
    if ! {
        for line in "${envlines[@]}"; do printf '%s\n' "$line"; done
        printf 'LLAMA_API_KEY=%s\n' "$key"
    } >"$env_file"; then
        umask "$old_umask"
        st FAIL "cannot write $env_file (is kit/ writable?)"
        return 0
    fi
    chmod 600 "$env_file"
    umask "$old_umask"

    {
        printf -- '- API key: generated, stored only in `kit/server.env` (mode 600); not in this report or archive.\n'
        printf -- '- Bind address: %s:%s (auto-detected LAN IPv4; not printed into this report)\n' \
            "$([ "$ip_fallback" = 1 ] && printf '127.0.0.1' || printf '<lan-ip>')" "8080"
        printf -- '- Slots: `-np %d`; context `-c %d` = %d x %d tokens per slot (D1: 1-3 streams, D2: 128K per stream); KV cache `-ctk q8_0 -ctv q8_0`.\n' \
            "$slots" "$ctx" "$slots" "$per_slot"
        printf -- '- KV RAM: %s (docs/research/multi-stream-serving.md section 7).\n' "$kv_note"
        printf -- '- Speculative decoding: %s.\n' "$spec_note"
        printf -- '- Prompt-processing batch: %s.\n' "$batch_note"
        printf -- '- Model family: `%s` (arch `%s`, MTP blocks %s); drafter `%s`.\n' \
            "$family" "$arch" "$nextn" "${SERVING_DRAFT:-none}"
        local note
        for note in "${SERVING_NOTES[@]+"${SERVING_NOTES[@]}"}"; do
            printf -- '  - %s\n' "$note"
        done
        printf -- '- Threads: `LLAMA_THREADS` (batch: `LLAMA_THREADS_BATCH`).\n'
        printf -- '- Start the configured server: `bash kit/serve.sh /path/to/model.gguf`\n'
        printf -- '- Clients: `curl -H "Authorization: Bearer <key from kit/server.env>" http://%s:8080/v1/models`\n' \
            "$([ "$ip_fallback" = 1 ] && printf '127.0.0.1' || printf '<lan-ip>')"
        if [ "$ip_fallback" = 1 ]; then
            printf -- '- WARNING: no LAN IPv4 was detected; the server will only listen on loopback. Edit `LLAMA_HOST` in kit/server.env.\n'
        fi
        if is_exec_prefixed; then
            printf -- '- TEST MODE: this run executed built binaries through `%s`; `kit/serve.sh` starts the real binary and does not use that prefix.\n' \
                "$EXEC_PREFIX"
        fi
    } >"$OUT/server.md"

    if [ "$ip_fallback" = 1 ]; then
        st WARN "API key generated, but no LAN IPv4 found: kit/server.env binds to 127.0.0.1; -np $slots x $per_slot tokens, speculation ${SERVING_SPEC_KIND}, prefill ubatch ${SERVING_UBATCH:-512}"
    else
        st OK "API key generated (kit/server.env, mode 600); bind <lan-ip>:8080; -np $slots x $per_slot tokens, speculation ${SERVING_SPEC_KIND}, prefill ubatch ${SERVING_UBATCH:-512}"
    fi
}

report_fallback() {
    local f=$OUT/REPORT.md
    {
        printf '# Field kit report (minimal: python3 not available)\n\n'
        printf -- '- kit %s, commit `%s`\n- generated %s\n\n' \
            "$KIT_VERSION" "$COMMIT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf '## Stages\n\n| # | stage | status | time | detail |\n|---|---|---|---|---|\n'
        local row n s stt secs detail
        for row in "${STATUS_ROWS[@]+"${STATUS_ROWS[@]}"}"; do
            IFS=$'\t' read -r n s stt secs detail <<<"$row"
            printf '| %s | %s | %s | %ss | %s |\n' "$n" "$s" "$stt" "$secs" "$detail"
        done
        printf '\n## Files\n\n'
        ( cd "$OUT" && find . -type f ! -name 'report.tar.gz' | sort \
            | sed 's/^/- `/; s/$/`/' )
        printf '\nRaw probe data is in report/probe/raw; install python3 and re-run for the full report.\n'
    } >"$f"
}

stage_report() {
    local -a args=("$PY" "$KIT_DIR/lib/report.py" --out "$OUT" --status "$OUT/status.tsv"
                   --probe "$OUT/probe.json" --commit "$COMMIT"
                   --kit-version "$KIT_VERSION" --env-file "$ROOT/kit/server.env"
                   --model "${MODEL:-}")
    if [ "$REDACT" = 1 ]; then args+=(--redact); else args+=(--no-redact); fi
    # Write the archive outside the directory being archived: GNU tar reports
    # "file changed as we read it" when the new archive appears inside it.
    local tarball=$OUT/report.tar.gz
    local tmp_tar=$OUT.$$.tar.gz
    local -a tar_cmd=(tar -czf "$tmp_tar" -C "$OUT"
                      --exclude=./report.tar.gz --exclude=./server.env --exclude=./tiny .)

    if is_dry; then
        run "${args[@]}"
        run "${tar_cmd[@]}"
        run mv -f "$tmp_tar" "$tarball"
        st DRYRUN "dry run: report+archive commands printed"
        return 0
    fi
    # server.md exists only if the server stage produced it; make sure the report can
    # still tell the operator how to start the server.
    if [ ! -f "$OUT/server.md" ]; then
        printf -- '- Not generated: the server-config stage did not run or failed.\n' \
            >"$OUT/server.md"
    fi
    if [ -z "$PY" ]; then
        # No python3 means no redaction pass, so deliberately no archive: raw probe data
        # (serial numbers in dmidecode output) must not be packed up unredacted.
        report_fallback
        st WARN "python3 missing: minimal REPORT.md written; no report.tar.gz because redaction needs python3"
        return 0
    fi
    if ! run "${args[@]}"; then
        st FAIL "report generation failed (see report/logs/09-report.log)"
        return 0
    fi
    if have tar; then
        if ! run "${tar_cmd[@]}"; then
            rm -f "$tmp_tar"
            st WARN "REPORT.md written but the archive failed (tar, see log)"
            return 0
        fi
        run mv -f "$tmp_tar" "$tarball" || {
            st WARN "REPORT.md written but the archive could not be moved into place"
            return 0
        }
    else
        st WARN "REPORT.md written but tar is missing: no report.tar.gz"
        return 0
    fi
    local rsize=""
    if [ -f "$tarball" ]; then
        rsize=$(du -h "$tarball" 2>/dev/null | cut -f1)
    fi
    st OK "report/REPORT.md + report.tar.gz${rsize:+ (${rsize})}"
}

# ================================================================================ main ==
printf 'legacy-avx-llama field kit %s (commit %s)\n' "$KIT_VERSION" "$COMMIT"
printf 'repo: %s\nrepo out: %s\n' "$ROOT" "$OUT"
if is_exec_prefixed; then
    printf 'test mode: built binaries run through: %s\n' "$EXEC_PREFIX"
fi
if is_dry; then
    printf 'mode: DRY RUN - every command is printed, nothing is executed or written\n'
fi
if [ -n "$ONLY" ]; then printf 'only stages: %s\n' "$ONLY"; fi
if [ -n "$SKIP" ]; then printf 'skipping: %s\n' "$SKIP"; fi

setup_sudo

STAGE_START=$(date +%s)
run_stage probe
run_stage deps
run_stage build
run_stage scan
run_stage tests
run_stage tune
run_stage bench
run_stage server
run_stage report
STAGE_TOTAL=$(( $(date +%s) - STAGE_START ))

printf '\n=== kit summary (%s) ===\n' "$(hms "$STAGE_TOTAL")"
printf '%-3s %-7s %-5s %8s  %s\n' '#' 'stage' 'state' 'time' 'detail'
for row in "${STATUS_ROWS[@]+"${STATUS_ROWS[@]}"}"; do
    IFS=$'\t' read -r n s stt secs detail <<<"$row"
    [ ${#detail} -gt 110 ] && detail="${detail:0:107}..."
    printf '%-3s %-7s %-5s %8s  %s\n' "$n" "$s" "$stt" "$(hms "$secs")" "$detail"
done

if is_dry; then
    printf '\nDry run finished: nothing was executed, no file was written.\n'
    exit 0
fi

printf '\n'
if [ -f "$OUT/REPORT.md" ]; then
    printf 'Report:  %s\n' "$OUT/REPORT.md"
    if [ -f "$OUT/report.tar.gz" ]; then
        printf 'Upload:  %s  ->  paste REPORT.md into a new GitHub issue\n' \
            "$OUT/report.tar.gz"
    else
        printf 'Upload:  only REPORT.md (no archive: see the report stage status)\n'
    fi
    printf 'Server:  bash kit/serve.sh /path/to/model.gguf   (key in kit/server.env)\n'
fi

if [ "$BUILD_FAILED" = 1 ]; then
    printf '\nkit: BUILD FAILED - see %s/logs/03-build.log; the chain was stopped.\n' "$OUT"
    exit 3
elif [ "$ANY_FAIL" = 1 ]; then
    printf '\nkit: finished with failed stages - see the table above and %s/logs/.\n' "$OUT"
    exit 1
fi
printf '\nkit: done (warnings are listed in REPORT.md; they are BIOS/kernel hints).\n'
exit 0
