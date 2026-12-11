#!/usr/bin/env bash
# ISA merge gate: SNB-flag build -> forbidden-instruction scan -> tests under the ISA oracle.
#
#   scripts/gate.sh [--build-dir DIR] [--skip-build] [--quick] [--strict-scan]
#                   [--scan-objects|--no-scan-objects] [--no-oracle] [--jobs N] [--athlon]
#
# Windows (Git Bash on PCAlina): build through scripts/snb-build.sh (MSVC, /arch:AVX, build
# slot lock), scan with docs/toolchain/snb_scan.py (dumpbin backend). Every project object
# (*.obj under the build dir: ggml, ggml-base, ggml-cpu, llama, common, tools, tests) must be
# clean -- a hit there is our own code and FAILS, unless the reviewed allow-list
# docs/toolchain/scan-allow.txt covers it. Hits that only show up in the linked DLLs/EXEs come
# from the CRT/STL (msvcprt.lib vector algorithms, __isa_available-guarded AVX2) and are WARN.
# Tests run under Intel SDE -snb (C:\...\.dev\sde-external-10.13.1-2026-07-28-win\sde.exe,
# override SNB_SDE).
# Linux (target box, Athlon, WSL): cmake -march=sandybridge, scan the final ELF
# binaries with objdump, and run tests under `qemu-x86_64 -cpu SandyBridge`.
# --athlon builds and scans all targets, then runs a bounded QEMU subset.
#
# Results: summary table on stdout + tmp/gate/<timestamp>/summary.md with one log per step.
# Exit codes: 0 = build + scan + all tests passed, 1 = a step failed, 2 = usage/setup error.
set -uo pipefail

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

BUILD_DIR=""
SKIP_BUILD=0
QUICK=0
ATHLON=0
STRICT_SCAN=""
SCAN_OBJS=""
NO_ORACLE=0
JOBS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir)    BUILD_DIR="${2:-}"; shift 2 ;;
        --build-dir=*)  BUILD_DIR="${1#*=}"; shift ;;
        --skip-build)   SKIP_BUILD=1; shift ;;
        --quick)        QUICK=1; shift ;;
        --athlon)       ATHLON=1; shift ;;
        --strict-scan)  STRICT_SCAN=1; shift ;;
        --no-strict-scan) STRICT_SCAN=0; shift ;;
        --scan-objects) SCAN_OBJS=1; shift ;;
        --no-scan-objects) SCAN_OBJS=0; shift ;;
        --no-oracle)    NO_ORACLE=1; shift ;;
        --jobs)         JOBS="${2:-}"; shift 2 ;;
        --jobs=*)       JOBS="${1#*=}"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "gate: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
if [ -z "$ROOT" ]; then
    ROOT=$(pwd)   # plain source copy (no .git): still usable, e.g. for cross-host runs
fi
cd "$ROOT" || exit 2
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "${GATE_SOURCE_COMMIT:-no-git}")
BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "-")

case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) PLATFORM=windows ;;
    Linux*)               PLATFORM=linux ;;
    *)                    PLATFORM=other ;;
esac

if [ "$ATHLON" = 1 ] && { [ "$PLATFORM" != linux ] || [ "$QUICK" = 1 ] || [ "$NO_ORACLE" = 1 ]; }; then
    echo "gate: --athlon requires Linux, the full target list and the QEMU oracle" >&2
    exit 2
fi
if [ "$ATHLON" = 1 ] && ! command -v qemu-x86_64 >/dev/null 2>&1; then
    echo "gate: --athlon requires qemu-x86_64" >&2
    exit 2
fi

if [ -z "$BUILD_DIR" ]; then
    if [ "$PLATFORM" = windows ]; then BUILD_DIR=.dev/build-snb; else BUILD_DIR=.dev/build-linux-snb; fi
fi
if [ -z "$JOBS" ]; then
    if [ "$PLATFORM" = windows ]; then JOBS=4; else JOBS=2; fi
fi
if [ -z "$STRICT_SCAN" ]; then
    if [ "$PLATFORM" = windows ]; then STRICT_SCAN=0; else STRICT_SCAN=1; fi
fi
# Project-object scan: what actually enforces merge-gate item 2 on MSVC. Objects are the only
# form in which our own code can be told apart from the linked CRT/STL, so it is on for
# Windows builds; Linux scans the final ELF binaries (already clean with -march=sandybridge).
if [ -z "$SCAN_OBJS" ]; then
    if [ "$PLATFORM" = windows ]; then SCAN_OBJS=1; else SCAN_OBJS=0; fi
fi

STAMP=$(date +%Y%m%d-%H%M%S)
OUT="tmp/gate/$STAMP"
mkdir -p "$OUT" || exit 2
STATUS="$OUT/status.tsv"   # step<TAB>result<TAB>seconds<TAB>note
: > "$STATUS"

STEP_TIMEOUT=${GATE_STEP_TIMEOUT:-900}
BUILD_TIMEOUT=${GATE_BUILD_TIMEOUT:-3600}
# qemu TCG on the weak Athlon is ~10-20x slower than native: give Linux tests room.
if [ -n "${GATE_TEST_TIMEOUT:-}" ]; then
    TEST_TIMEOUT=$GATE_TEST_TIMEOUT
elif [ "$PLATFORM" = windows ]; then
    TEST_TIMEOUT=300
else
    TEST_TIMEOUT=1200
fi

if [ -t 1 ]; then
    C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
    C_RED=""; C_GRN=""; C_YEL=""; C_DIM=""; C_OFF=""
fi

say()  { printf '%s\n' "$*"; }
info() { printf '%s%s%s\n' "$C_DIM" "$*" "$C_OFF"; }

FAILED=0
record() {  # record <step> <result> <ms> <note>
    printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$STATUS"
    case "$2" in FAIL*) FAILED=$((FAILED + 1)) ;; esac
}

# run_logged <logfile> <timeout-s> <cmd...>   -> exit code in $RC, wall ms in $MS
run_logged() {
    local log="$1" tmo="$2"; shift 2
    local t0 t1
    t0=$(date +%s%N)
    if command -v timeout >/dev/null 2>&1; then
        timeout -k 15 "$tmo" "$@" > "$log" 2>&1
        RC=$?
    else
        "$@" > "$log" 2>&1
        RC=$?
    fi
    t1=$(date +%s%N)
    MS=$(( (t1 - t0) / 1000000 ))
}

ms_human() {  # ms -> "12.3s"
    local ms=$1
    if [ "$ms" -lt 1000 ]; then printf '%dms' "$ms"; else
        printf '%d.%ds' $(( ms / 1000 )) $(( (ms % 1000) / 100 ))
    fi
}

# ---------------------------------------------------------------- build targets
TOOLS=(llama-cli llama-bench llama-server llama-perplexity llama-quantize llama-snb-tune llama-eval-callback)
TESTS=(test-quantize-fns test-tiled-mulmat test-backend-ops test-moe-cache-ops
       test-backend-tensor test-sleep test-gguf
       test-fp16-snb test-bf16-snb test-mxfp8 test-mxfp4-repack test-mxfp4-moe-glu test-q4k-repack test-iq4-q4_0-repack
       test-snb-tiny-ops test-numa-plan test-numa-repl test-barrier-hier test-src1-pack-reuse test-numa-shard test-numa-repack test-numa-kv test-q8-0-tg-snb
       test-fa-q8_0-hc test-fa-prefill-snb test-tune-profile test-mla-kshift test-q6_K-repack test-threadpool-stress)
SMOKE=(llama-cli llama-bench llama-server)   # tools that accept --version

# model-backed tests (need a tiny same-arch GGUF, D29): speculative verification batch == n = 1 decode (task 031)
MODEL_TESTS=(test-spec-batch-invariance test-engram-mxfp8)
TINY_DIR=${LAVX_TINY_DIR:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/models/tiny}
SPEC_MODEL="$TINY_DIR/tiny-deepseek41-f32-mxfp4-moe.gguf"
NUMA_SPEC_SOURCE="$TINY_DIR/tiny-deepseek41-f32.gguf"

TARGETS=("${TOOLS[@]}" "${TESTS[@]}" "${MODEL_TESTS[@]}")
if [ "$QUICK" = 1 ]; then
    TARGETS=(test-quantize-fns)
    TESTS=(test-quantize-fns)
fi
if [ "$ATHLON" = 1 ]; then
    # Build and scan every gate target. Bound only the QEMU execution on the shared Athlon.
    QEMU_TESTS=(test-backend-ops test-fp16-snb test-bf16-snb test-mxfp8 test-mxfp4-moe-glu
                test-snb-tiny-ops test-numa-plan test-numa-repl test-tune-profile)
    for t in "${TESTS[@]}"; do
        [[ " ${QEMU_TESTS[*]} " == *" $t "* ]] || record "test:$t" SKIP 0 "Athlon time-boxed subset"
    done
    TESTS=("${QEMU_TESTS[@]}")
fi

say "gate: $COMMIT on $BRANCH  [$PLATFORM, build dir $BUILD_DIR]"
say "gate: logs -> $OUT"

# ---------------------------------------------------------------- 1. build
if [ "$SKIP_BUILD" = 1 ]; then
    record build SKIP 0 "--skip-build"
    info "build: skipped (--skip-build)"
else
    if [ "$PLATFORM" = windows ]; then
        run_logged "$OUT/01-build.log" "$BUILD_TIMEOUT" \
            bash scripts/snb-build.sh "$BUILD_DIR" "${TARGETS[@]}"
        BUILD_RC=$RC
    else
        NICE=()
        if command -v nice >/dev/null 2>&1; then NICE=(nice -n 19); fi
        GEN=()
        if command -v ninja >/dev/null 2>&1; then GEN=(-G Ninja); fi
        run_logged "$OUT/01-configure.log" "$STEP_TIMEOUT" "${NICE[@]}" \
            cmake -S . -B "$BUILD_DIR" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release \
                -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_SSE42=ON -DGGML_AVX2=OFF \
                -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX512=OFF -DGGML_OPENMP=OFF \
                -DGGML_CCACHE=OFF \
                -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON \
                -DCMAKE_C_FLAGS=-march=sandybridge -DCMAKE_CXX_FLAGS=-march=sandybridge
        if [ "$RC" -ne 0 ]; then
            record configure FAIL "$MS" "exit $RC, see 01-configure.log"
            say "configure: FAIL (exit $RC, $(ms_human "$MS")) — see $OUT/01-configure.log"
            tail -20 "$OUT/01-configure.log"
            exit 1
        fi
        record configure PASS "$MS" "--"
        say "configure: PASS ($(ms_human "$MS"))"
        run_logged "$OUT/01-build.log" "$BUILD_TIMEOUT" "${NICE[@]}" \
            cmake --build "$BUILD_DIR" -j "$JOBS" --target "${TARGETS[@]}"
    fi
    if [ "$RC" -eq 0 ]; then
        record build PASS "$MS" "--"
        say "build: PASS ($(ms_human "$MS"))"
    else
        record build FAIL "$MS" "exit $RC, see 01-build.log"
        say "build: ${C_RED}FAIL${C_OFF} (exit $RC, $(ms_human "$MS")) — see $OUT/01-build.log"
        tail -20 "$OUT/01-build.log"
        [ "$PLATFORM" != linux ] || exit 1
    fi
fi

BIN="$BUILD_DIR/bin"
if [ ! -d "$BIN" ]; then
    say "gate: ${C_RED}no bin directory at $BIN${C_OFF}"
    record binaries FAIL 0 "missing $BIN"
    FAILED=$((FAILED + 1))
fi

# ---------------------------------------------------------------- 2. static scan
# Object scan first: on MSVC only our own .obj files can be told apart from the linked CRT/STL,
# so a clean object scan is what makes a WARN on the linked binaries defensible (win #14 F1).
SCAN_ALLOW_FILE=${SNB_SCAN_ALLOW_FILE:-docs/toolchain/scan-allow.txt}
SCAN_ALLOW=()
if [ -f "$SCAN_ALLOW_FILE" ]; then
    SCAN_ALLOW=(--allow-file "$SCAN_ALLOW_FILE")
fi
PY=${PYTHON:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3

OBJ_SCAN_OK=0
OBJ_SCAN_RAN=0
if [ "$SCAN_OBJS" = 1 ]; then
    if [ ! -d "$BUILD_DIR" ]; then
        record scan-objects FAIL 0 "no build dir $BUILD_DIR"
        say "scan-objects: ${C_RED}FAIL${C_OFF} (no build dir $BUILD_DIR)"
    else
        OBJ_SCAN_RAN=1
        run_logged "$OUT/02a-scan-objects.log" "$STEP_TIMEOUT" \
            "$PY" docs/toolchain/snb_scan.py --objs "$BUILD_DIR" --jobs "$JOBS" --limit=20 "${SCAN_ALLOW[@]}"
        OBJ_RC=$RC
        objs=$(grep -E '^snb_scan: [0-9]+ file' "$OUT/02a-scan-objects.log" 2>/dev/null | tail -1)
        objs_total=$(printf '%s' "$objs" | sed -E 's/^snb_scan: ([0-9]+) file.*/\1/')
        objs_hit=$(printf '%s' "$objs" | sed -E 's/.*, ([0-9]+) with hits.*/\1/')
        objs_allowed=$(printf '%s' "$objs" | sed -E 's/.*, ([0-9]+) allow-listed.*/\1/')
        : "${objs_total:=0}" "${objs_hit:=0}" "${objs_allowed:=0}"
        ALLOW_NOTE=""
        [ "$objs_allowed" != 0 ] && ALLOW_NOTE=", $objs_allowed allow-listed hit(s) ($SCAN_ALLOW_FILE)"
        case "$OBJ_RC" in
            0) OBJ_SCAN_OK=1
               record scan-objects PASS "$MS" "$objs_total project objects clean$ALLOW_NOTE"
               say "scan-objects: ${C_GRN}PASS${C_OFF} ($(ms_human "$MS"), $objs_total project objects$ALLOW_NOTE)" ;;
            1) record scan-objects FAIL "$MS" "$objs_hit of $objs_total project object(s) with hits$ALLOW_NOTE, see 02a-scan-objects.log"
               say "scan-objects: ${C_RED}FAIL${C_OFF} ($objs_hit of $objs_total project objects with hits) — see $OUT/02a-scan-objects.log"
               grep "potentially unsupported" "$OUT/02a-scan-objects.log" | sed 's/^/      /' | head -20 ;;
            *) record scan-objects FAIL "$MS" "scanner error, see 02a-scan-objects.log"
               say "scan-objects: ${C_RED}FAIL${C_OFF} (scanner error) — see $OUT/02a-scan-objects.log"
               tail -10 "$OUT/02a-scan-objects.log" ;;
        esac
    fi
else
    record scan-objects SKIP 0 "--no-scan-objects"
    say "scan-objects: ${C_DIM}SKIP${C_OFF} (--no-scan-objects)"
fi

if [ ! -d "$BIN" ]; then
    record scan FAIL 0 "no binaries"
else
    BINS=()
    if [ "$PLATFORM" = windows ]; then
        while IFS= read -r f; do BINS+=("$f"); done < <(ls -1 "$BIN"/*.exe "$BIN"/*.dll 2>/dev/null)
    else
        # Versioned .so aliases refer to the same image. Shared libraries need no execute bit.
        for f in "$BIN"/*; do
            [ -f "$f" ] && [ ! -L "$f" ] && { [ -x "$f" ] || [[ $f == *.so* ]]; } && BINS+=("$f")
        done
    fi
    if [ "${#BINS[@]}" -eq 0 ]; then
        record scan FAIL 0 "no .exe/.dll/.so found in $BIN"
        say "scan: ${C_RED}FAIL${C_OFF} (no binaries)"
    else
        scan_jobs=()
        [ "$PLATFORM" != linux ] || scan_jobs=(--jobs "$JOBS")
        run_logged "$OUT/02-scan.log" "$STEP_TIMEOUT" \
            "$PY" docs/toolchain/snb_scan.py --limit=20 "${scan_jobs[@]}" "${SCAN_ALLOW[@]}" "${BINS[@]}"
        SCAN_RC=$RC
        hits=$(grep -c "potentially unsupported" "$OUT/02-scan.log" 2>/dev/null || true)
        BINWORD=binaries; [ "${hits:-0}" = 1 ] && BINWORD=binary
        if [ "$OBJ_SCAN_OK" = 1 ]; then
            ORIGIN="CRT/STL only: all project objects clean"
        elif [ "$OBJ_SCAN_RAN" = 1 ]; then
            ORIGIN="project-object hits are reported above"
        else
            ORIGIN="project objects not scanned"
        fi
        case "$SCAN_RC" in
            0) record scan PASS "$MS" "${#BINS[@]} binaries clean"
               say "scan: PASS ($(ms_human "$MS"), ${#BINS[@]} binaries)" ;;
            1) if [ "$STRICT_SCAN" = 1 ]; then
                   record scan FAIL "$MS" "$hits $BINWORD with hits, see 02-scan.log"
                   say "scan: ${C_RED}FAIL${C_OFF} ($hits binaries with hits) — see $OUT/02-scan.log"
               else
                   record scan WARN "$MS" "$hits $BINWORD with hits ($ORIGIN), see 02-scan.log"
                   say "scan: ${C_YEL}WARN${C_OFF} ($hits binaries with hits; $ORIGIN — SDE decides)"
               fi
               grep "potentially unsupported" "$OUT/02-scan.log" | sed 's/^/      /' | head -20 ;;
            *) record scan FAIL "$MS" "scanner error, see 02-scan.log"
               say "scan: ${C_RED}FAIL${C_OFF} (scanner error) — see $OUT/02-scan.log"
               tail -10 "$OUT/02-scan.log" ;;
        esac
    fi
fi

# ---------------------------------------------------------------- 3. oracle
ORACLE=()
ORACLE_NAME=""
if [ "$NO_ORACLE" = 1 ]; then
    ORACLE_NAME="none"
elif [ "$PLATFORM" = windows ]; then
    SDE=${SNB_SDE:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe}
    if [ -x "$SDE" ] || [ -f "$SDE" ]; then
        ORACLE=("$SDE" -snb --)
        ORACLE_NAME="SDE -snb"
    fi
elif [ "$PLATFORM" = linux ]; then
    if command -v qemu-x86_64 >/dev/null 2>&1; then
        ORACLE=(qemu-x86_64 -cpu SandyBridge)
        ORACLE_NAME="qemu-x86_64 -cpu SandyBridge"
    fi
fi
if [ -z "$ORACLE_NAME" ] || { [ "$ORACLE_NAME" != none ] && [ "${#ORACLE[@]}" -eq 0 ]; }; then
    say "gate: ${C_RED}ISA oracle not found${C_OFF} (windows: set SNB_SDE; linux: install qemu-user)"
    record oracle FAIL 0 "no ISA oracle"
    ORACLE_NAME="none"
fi

run_test() {  # run_test <binary-name> [args...]
    local name="$1"; shift
    local exe="$BIN/$name"
    [ -f "$exe" ] || exe="$BIN/$name.exe"
    if [ ! -f "$exe" ]; then
        if [ "$ATHLON" = 1 ]; then
            record "test:$name" FAIL 0 "required Athlon test missing"
            say "test:$name FAIL (not built)"
            return
        fi
        record "test:$name" SKIP 0 "not built"
        say "test:$name ${C_DIM}SKIP (not built)${C_OFF}"
        return
    fi
    if [ "${#ORACLE[@]}" -eq 0 ]; then
        record "test:$name" SKIP 0 "no oracle"
        say "test:$name ${C_DIM}SKIP (no oracle)${C_OFF}"
        return
    fi
    local log="$OUT/test-$name.log"
    # per-test arguments the test cannot know itself (fixture directories)
    local -a test_args=()
    case "$name" in
        test-tune-profile) test_args=(tools/snb-tune/tests/fixtures/profiles) ;;
        test-backend-ops)
            if [ "$PLATFORM" = linux ]; then
                test_args=(-b CPU -j 1)
                if [ "$ATHLON" = 1 ]; then
                    test_args+=(-o MUL_MAT -p '^type_a=q4_K,type_b=f32,m=16,n=(1|4),k=256,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],')
                fi
            fi ;;
        test-threadpool-stress) test_args=(--short) ;;
    esac
    # test-backend-ops: only `-b CPU` compares the CPU kernels against the CPU reference path (use_ref);
    # scripts/tbo.sh runs the ISA-true filtered subset under SDE (it adds SDE itself), see task 007.
    if [ "$name" = test-backend-ops ] && [ "$PLATFORM" = windows ] && [ -f "$ROOT/scripts/tbo.sh" ]; then
        run_logged "$log" "$(( TEST_TIMEOUT > 2400 ? TEST_TIMEOUT : 2400 ))" bash "$ROOT/scripts/tbo.sh" --sde-subset --budget 1800 --bin "$exe" --sde "${ORACLE[0]}"             --log-dir "$OUT/tbo"
        local rc=$RC ms=$MS
        if [ "$rc" -eq 0 ]; then
            record "test:$name" PASS "$ms" "tbo.sh --sde-subset exit 0"
            say "test:$name ${C_GRN}PASS${C_OFF} (tbo.sh --sde-subset, $(ms_human "$ms"))"
        else
            record "test:$name" FAIL "$ms" "tbo.sh --sde-subset exit $rc"
            say "test:$name ${C_RED}FAIL${C_OFF} (tbo.sh --sde-subset exit $rc) — see $log"
            tail -8 "$log" | sed 's/^/      /'
        fi
        return
    fi
    local target="$exe"
    if [ "$PLATFORM" = windows ] && command -v cygpath >/dev/null 2>&1; then
        target=$(cygpath -w "$exe")   # SDE is a Windows binary: needs a Windows path
    fi
    if [ "$name" = test-backend-ops ] && [ "$PLATFORM" = linux ]; then
        TEST_ARG_HARDWARE_CONCURRENCY=1 run_logged "$log" "$TEST_TIMEOUT" "${ORACLE[@]}" "$target" "${test_args[@]}" "$@"
    else
        run_logged "$log" "$TEST_TIMEOUT" "${ORACLE[@]}" "$target" "${test_args[@]}" "$@"
    fi
    local rc=$RC ms=$MS
    # test-backend-ops compares backends against the CPU backend; with only the CPU
    # backend it skips all work, so exit 0 there does not test anything.
    if [ "$name" = test-backend-ops ]; then
        if [ "$ATHLON" = 1 ] && [ "$rc" -eq 0 ]; then
            for n in 1 4; do
                if ! grep -Eq "MUL_MAT\(type_a=q4_K,type_b=f32,m=16,n=$n,k=256,.*\): .*OK" "$log"; then
                    record "test:$name" FAIL "$ms" "no passing CPU reference MUL_MAT case for n=$n"
                    say "test:$name FAIL (no passing CPU reference case for n=$n) — see $log"
                    return
                fi
            done
        fi
        if grep -qi "Skipping CPU backend" "$log"; then
            record "test:$name" SKIP "$ms" "no reference backend (skips CPU), exit $rc"
            say "test:$name ${C_YEL}SKIP${C_OFF} (skips CPU backend, tests nothing)"
            return
        fi
    fi
    if [ "$rc" -eq 0 ]; then
        record "test:$name" PASS "$ms" "exit 0"
        say "test:$name ${C_GRN}PASS${C_OFF} ($(ms_human "$ms"))"
    elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        record "test:$name" FAIL "$ms" "timeout after ${TEST_TIMEOUT}s"
        say "test:$name ${C_RED}FAIL${C_OFF} (timeout) — see $log"
    else
        record "test:$name" FAIL "$ms" "exit $rc"
        say "test:$name ${C_RED}FAIL${C_OFF} (exit $rc) — see $log"
        tail -5 "$log" | sed 's/^/      /'
    fi
}

for t in "${TESTS[@]}"; do
    run_test "$t"
done

if [ "$ATHLON" = 1 ]; then
    for t in "${MODEL_TESTS[@]}" graph-ref-check numa-spec-invariance server-lan-check test:serving-determinism; do
        record "$t" SKIP 0 "model-backed suite omitted on Athlon"
    done
    for t in "${SMOKE[@]}"; do run_test "$t" --version; done
elif [ "$QUICK" = 0 ]; then
    if [ -f "$SPEC_MODEL" ]; then
        run_test test-spec-batch-invariance -m "$SPEC_MODEL" -t 1 --n-max 5 --steps 16
    else
        record "test:test-spec-batch-invariance" SKIP 0 "no tiny model ($SPEC_MODEL)"
        say "test:test-spec-batch-invariance ${C_DIM}SKIP (no tiny model, set LAVX_TINY_DIR)${C_OFF}"
    fi
    ENGRAM_BASE="$TINY_DIR/tiny-deepseek41-f32.gguf"
    if [ -f "$ENGRAM_BASE" ]; then
        run_logged "$OUT/engram-fixtures.log" "$STEP_TIMEOUT" "${PYTHON:-python}" scripts/tiny-models/gen_engram_tiny.py --base "$ENGRAM_BASE" --out "$OUT/engram"
        if [ "$RC" -eq 0 ]; then
            GGML_NUMA_FAKE_NODES=2 GGML_NUMA_TRACE=1 run_test test-engram-mxfp8 "$ENGRAM_BASE" "$OUT/engram"
        else
            record "test:test-engram-mxfp8" FAIL "$MS" "fixture generation exit $RC"
        fi
    else
        record "test:test-engram-mxfp8" SKIP 0 "no tiny model ($ENGRAM_BASE)"
        say "test:test-engram-mxfp8 SKIP (no tiny model, set LAVX_TINY_DIR)"
    fi
    # graph nodes vs the published reference formulas, tiny DSV4.1 / GLM-5.3 (task 077), under the ISA oracle
    if [ -f "$TINY_DIR/tiny-deepseek41-f32.gguf" ] && [ -f "$TINY_DIR/tiny-glm-dsa-f32.gguf" ]; then
        run_logged "$OUT/graph-ref-check.log" "$(( STEP_TIMEOUT > 1800 ? STEP_TIMEOUT : 1800 ))"             bash scripts/graph-ref-check.sh --bin "$BIN" --tiny "$TINY_DIR" --out "$OUT/graph-ref" --oracle "${ORACLE[*]}" --gate-controls
        if [ "$RC" -eq 0 ]; then
            record "test:graph-ref-check" PASS "$MS" "$(grep -c ' PASS (' "$OUT/graph-ref-check.log") variants, $(grep -c ' caught (' "$OUT/graph-ref-check.log") planted faults caught"
            say "test:graph-ref-check ${C_GRN}PASS${C_OFF} ($(ms_human "$MS"))"
        else
            record "test:graph-ref-check" FAIL "$MS" "exit $RC"
            say "test:graph-ref-check ${C_RED}FAIL${C_OFF} (exit $RC) — see $OUT/graph-ref-check.log"
            grep -E 'FAIL|NOT CAUGHT' "$OUT/graph-ref-check.log" | head -8 | sed 's/^/      /'
        fi
    else
        record "test:graph-ref-check" SKIP 0 "no tiny deepseek41/glm-dsa model in $TINY_DIR"
        say "test:graph-ref-check ${C_DIM}SKIP (no tiny models, set LAVX_TINY_DIR)${C_OFF}"
    fi
    # Task 071 reuses the model-test binary with one mixed R4 fixture generated
    # in the gate output directory. Each fake topology has a fresh process.
    if [ "${#ORACLE[@]}" -eq 0 ]; then
        record "test:numa-spec-invariance" SKIP 0 "no oracle"
        say "test:numa-spec-invariance SKIP (no oracle)"
    elif [ ! -f "$NUMA_SPEC_SOURCE" ]; then
        record "test:numa-spec-invariance" SKIP 0 "no tiny model ($NUMA_SPEC_SOURCE)"
        say "test:numa-spec-invariance SKIP (no tiny F32 model, set LAVX_TINY_DIR)"
    else
        MODE=--qemu
        [ "$PLATFORM" != windows ] || MODE=--sde
        run_logged "$OUT/test-numa-spec-invariance.log" "$TEST_TIMEOUT" \
            bash scripts/numa-spec-invariance.sh "$BIN" "$TINY_DIR" "$OUT/numa-spec" "$MODE"
        if [ "$RC" -eq 0 ]; then
            record "test:numa-spec-invariance" PASS "$MS" "n=1..16, 2/4 fake nodes, R4 matrix"
            say "test:numa-spec-invariance PASS ($(ms_human "$MS"))"
        else
            record "test:numa-spec-invariance" FAIL "$MS" "exit $RC, see test-numa-spec-invariance.log"
            say "test:numa-spec-invariance FAIL (exit $RC) — see $OUT/test-numa-spec-invariance.log"
            tail -10 "$OUT/test-numa-spec-invariance.log"
        fi
    fi
    for t in "${SMOKE[@]}"; do
        run_test "$t" --version
    done
    # task 078 (D27): llama-server on loopback under the ISA oracle, key from the environment like
    # kit/serve.sh: every route needs the key (except /health), no key in logs/props, request
    # bounds, no non-loopback bind without a key
    LAN_MODEL="$TINY_DIR/tiny-llama-f32-q8_0.gguf"
    LAN_BIN="$BIN/llama-server"; [ -f "$LAN_BIN" ] || LAN_BIN="$BIN/llama-server.exe"
    if [ ! -f "$LAN_BIN" ]; then
        record "server-lan-check" SKIP 0 "llama-server not built"
    elif [ ! -f "$LAN_MODEL" ]; then
        record "server-lan-check" SKIP 0 "no tiny model ($LAN_MODEL)"
        say "server-lan-check ${C_DIM}SKIP (no tiny model, set LAVX_TINY_DIR)${C_OFF}"
    elif [ "${#ORACLE[@]}" -eq 0 ]; then
        record "server-lan-check" SKIP 0 "no oracle"
    else
        run_logged "$OUT/server-lan-check.log" "$STEP_TIMEOUT" "${PYTHON:-python}" scripts/server-lan-check.py \
            --bin "$LAN_BIN" --model "$LAN_MODEL" --oracle "${ORACLE[*]}" --log-dir "$OUT/server-lan-check"
        if [ "$RC" -eq 0 ]; then
            record "server-lan-check" PASS "$MS" "$(grep -c '^ok' "$OUT/server-lan-check.log") checks"
            say "server-lan-check ${C_GRN}PASS${C_OFF} ($(ms_human "$MS"))"
        else
            record "server-lan-check" FAIL "$MS" "exit $RC"
            say "server-lan-check ${C_RED}FAIL${C_OFF} (exit $RC) — see $OUT/server-lan-check.log"
            grep '^FAIL' "$OUT/server-lan-check.log" | head -8 | sed 's/^/      /'
        fi
    fi

    # Task 093: exercise all serving features together in three slots. On
    # Windows the 60 s execution budget starts after the run slot is acquired.
    # The DSpark fixture generator (scripts/tiny-models/gen_spec_tiny.py) needs numpy. PCAlina's default python has
    # none, so the project-local venv C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/pyenv (Python 3.12 + numpy,
    # AGENTS.md) is used when present; LAVX_NUMPY_PY overrides. The first train-C gate failed here on ModuleNotFoundError.
    SERVING_PY=${LAVX_NUMPY_PY:-}
    if [ -z "$SERVING_PY" ]; then
        for cand in "$PY" C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/pyenv/Scripts/python.exe; do
            if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import numpy, yaml' >/dev/null 2>&1; then
                SERVING_PY=$cand
                break
            fi
        done
    fi
    if [ ! -f "$LAN_BIN" ] || [ "${#ORACLE[@]}" -eq 0 ]; then
        record "test:serving-determinism" SKIP 0 "no server binary or ISA oracle"
    elif [ ! -f "$SPEC_MODEL" ] || [ ! -f "$NUMA_SPEC_SOURCE" ]; then
        record "test:serving-determinism" SKIP 0 "no tiny DSV4.1 fixtures (set LAVX_TINY_DIR)"
    elif [ -z "$SERVING_PY" ]; then
        record "test:serving-determinism" FAIL 0 "no python with numpy (create .dev/pyenv, see AGENTS.md, or set LAVX_NUMPY_PY)"
        say "test:serving-determinism ${C_RED}FAIL${C_OFF} (no python with numpy for the DSpark fixture)"
    else
        SERVING_RUN=()
        if [ "$PLATFORM" = windows ]; then
            # Per-process limit after the run slot is acquired. 60 s was tight once fixture generation and the SDE
            # server start share it on a loaded host (same lesson as numa-spec-invariance, 52f5948).
            SERVING_RUN=(bash scripts/oracle-run.sh --timeout "${SERVING_DET_TIMEOUT:-300}" --)
        fi
        run_logged "$OUT/test-serving-determinism.log" "$STEP_TIMEOUT" "${SERVING_RUN[@]}" \
            "$SERVING_PY" -B scripts/serving-determinism.py --smoke --bin "$LAN_BIN" \
            --tiny-dir "$TINY_DIR" --oracle "${ORACLE[*]}" --log-dir "$OUT/serving-determinism"
        if [ "$RC" -eq 0 ]; then
            record "test:serving-determinism" PASS "$MS" "3 slots, DSpark, checkpoint reuse, 2 fake NUMA nodes"
            say "test:serving-determinism PASS ($(ms_human "$MS"))"
        else
            record "test:serving-determinism" FAIL "$MS" "exit $RC, see test-serving-determinism.log"
            say "test:serving-determinism FAIL (exit $RC) — see $OUT/test-serving-determinism.log"
            tail -10 "$OUT/test-serving-determinism.log"
        fi
    fi
fi

# Linux-only code paths (mbind / MPOL / move_pages / affinity) never compile in the MSVC build: syntax-check them for
# x86_64-linux-gnu with zig on Windows hosts (issue #68: #62 + #63 broke the Linux build unnoticed). Linux hosts build them.
if [ "$PLATFORM" = windows ]; then
    run_logged "$OUT/linux-syntax-check.log" "$STEP_TIMEOUT" bash scripts/linux-syntax-check.sh
    case $RC in
        0) record "linux-syntax-check" PASS "$MS" "$(tail -1 "$OUT/linux-syntax-check.log")"
           say "linux-syntax-check ${C_GRN}PASS${C_OFF} ($(ms_human "$MS"))" ;;
        2) record "linux-syntax-check" SKIP 0 "no zig"
           say "linux-syntax-check ${C_DIM}SKIP (no zig; set LAVX_ZIG)${C_OFF}" ;;
        *) record "linux-syntax-check" FAIL "$MS" "exit $RC"
           say "linux-syntax-check ${C_RED}FAIL${C_OFF} — see $OUT/linux-syntax-check.log"
           grep -A3 '^FAIL' "$OUT/linux-syntax-check.log" | head -12 | sed 's/^/      /' ;;
    esac
fi

# ---------------------------------------------------------------- 4. summary
SUMMARY="$OUT/summary.md"
{
    echo "# ISA gate $STAMP"
    echo
    echo "- host: $(uname -srm) / $(hostname 2>/dev/null)"
    echo "- commit: $COMMIT on $BRANCH"
    echo "- build dir: $BUILD_DIR"
    echo "- oracle: $ORACLE_NAME"
    echo "- scan objects: $([ "$SCAN_OBJS" = 1 ] && echo "yes ($BUILD_DIR/*.obj, allow-list $SCAN_ALLOW_FILE)" || echo no)"
    echo "- scan policy: $([ "$STRICT_SCAN" = 1 ] && echo strict || echo 'object hits FAIL, image-only hits WARN (MSVC CRT/STL)') "
    echo
    echo "| step | result | seconds | note |"
    echo "|---|---|---|---|"
    while IFS=$'\t' read -r s r ms n; do
        printf '| %s | %s | %s | %s |\n' "$s" "$r" "$(awk -v m="$ms" 'BEGIN{printf "%.1f", m/1000}')" "$n"
    done < "$STATUS"
    echo
    echo "Logs: $(ls "$OUT" | tr '\n' ' ')"
} > "$SUMMARY"

echo
printf '%-24s %-6s %8s  %s\n' STEP RESULT SECONDS NOTE
printf '%-24s %-6s %8s  %s\n' "------------------------" "------" "--------" "----"
while IFS=$'\t' read -r s r ms n; do
    case "$r" in
        PASS) c="$C_GRN" ;; FAIL*) c="$C_RED" ;; SKIP) c="$C_DIM" ;; *) c="$C_YEL" ;;
    esac
    printf '%-24s %s%-6s%s %8s  %s\n' "$s" "$c" "$r" "$C_OFF" \
        "$(awk -v m="$ms" 'BEGIN{printf "%.1f", m/1000}')" "$n"
done < "$STATUS"
echo
info "summary: $SUMMARY"

if [ "$FAILED" -gt 0 ]; then
    say "gate: ${C_RED}FAILED${C_OFF} ($FAILED failing step(s))"
    exit 1
fi
say "gate: ${C_GRN}PASS${C_OFF}"
exit 0
