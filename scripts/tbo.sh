#!/usr/bin/env bash
# tbo.sh -- `test-backend-ops` as a CPU kernel oracle for the merge gate (item 3, D22).
#
# WHY: `test-backend-ops` without `-b` prints "Skipping CPU backend" (the only backend is CPU) and
# tests nothing. `-b CPU` compares the CPU backend against a second CPU backend running the
# reference path (`ggml_backend_cpu_set_use_ref(true)`: no fusion, no repack/tiling, generic
# vec_dot), so it *is* a CPU-vs-reference numerics check.
#
# Levels:
#   --sde-subset     ISA-true subset under Intel SDE `-snb` (single worker, wall-time budget).
#                    Covers the ops/types that matter for M1 (see SUBSET below).
#   --sde-full-repack  all MUL_MAT / MUL_MAT_ID repack shapes under SDE (kernel-lane opt-in);
#                    use for repack layout, dispatch or kernel changes, alongside the gate.
#   --native-subset  the same subset natively (fast smoke test of the filters themselves).
#   --native-full    every op, every type, natively (`-b CPU -j 2`): numerics superset.
#                    It runs on the dev CPU natively, so it proves numerics, not ISA; the
#                    forbidden-instruction scan + --sde-subset cover ISA.
#   --list           print the subset definition and exit (runs nothing).
#
# Reports per-op OK/FAIL/not-supported/skipped counts, selected cases and wall time per group, the
# exact strings of failing cases, and the unsupported cases. Exit non-zero on any FAIL, on a group
# that selects no case, on a timeout, or when the SDE budget is exceeded. The last two lines are
# machine readable (`TBO RESULT: ...`, `TBO LOGS: ...`).
#
# Usage:
#   scripts/tbo.sh --sde-subset [--bin PATH] [--sde PATH] [--log-dir DIR] [--budget SEC]
#   scripts/tbo.sh --sde-full-repack [--bin PATH] [--sde PATH] [--log-dir DIR] [--budget SEC]
#   scripts/tbo.sh --native-subset [--bin PATH] [--log-dir DIR]
#   scripts/tbo.sh --native-full   [--bin PATH] [--log-dir DIR] [--jobs 2] [--timeout SEC]
#   scripts/tbo.sh --list
#
# Env: TBO_BIN, TBO_SDE, TBO_LOG_DIR, TBO_MAIN_CHECKOUT, TBO_JOBS (default 2),
#      TBO_TIMEOUT (per group: 1200 s, native-full 5400 s),
#      TBO_SDE_BUDGET (whole SDE run, default 600 s for subset, 3600 s for full repack),
#      TBO_THREADS (default 2: the device thread count handed to test-backend-ops through
#      TEST_ARG_HARDWARE_CONCURRENCY, PCAlina rule D29).
#
# Load: tbo.sh takes no machine-wide run slot of its own. To keep other lanes safe on PCAlina,
# wrap the whole run in scripts/oracle-run.sh (do not pass its --sde: tbo.sh adds SDE itself):
#   bash scripts/oracle-run.sh --timeout 900 -- bash scripts/tbo.sh --sde-subset
# Nested slot locks would deadlock, which is why this is left to the caller.
#
# Exit codes: 0 all selected cases passed (or were only "not supported"), 1 test FAILs,
#             2 usage error / binary or SDE missing / a group selected no case / unexpected
#             group exit, 3 timeout (124) or killed run, 4 SDE wall-time budget exceeded.
set -u

usage() {
    sed -n '2,43p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "tbo: $*" >&2
    exit 2
}

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || die "not inside a git work tree"
cd "$ROOT" || die "cannot cd to $ROOT"

MODE=""
BIN=${TBO_BIN:-}
SDE=${TBO_SDE:-}
LOG_DIR=${TBO_LOG_DIR:-}
JOBS=${TBO_JOBS:-2}
TIMEOUT_S=${TBO_TIMEOUT:-}
SDE_BUDGET=${TBO_SDE_BUDGET:-}
THREADS=${TBO_THREADS:-2}

while [ $# -gt 0 ]; do
    case $1 in
        --sde-subset)    MODE=sde-subset ;;
        --sde-full-repack) MODE=sde-full-repack ;;
        --native-subset) MODE=native-subset ;;
        --native-full)   MODE=native-full ;;
        --list)          MODE=list ;;
        -h|--help)       usage; exit 0 ;;
        --bin)           [ $# -ge 2 ] || die "--bin needs a path"; BIN=$2; shift ;;
        --sde)           [ $# -ge 2 ] || die "--sde needs a path"; SDE=$2; shift ;;
        --log-dir)       [ $# -ge 2 ] || die "--log-dir needs a path"; LOG_DIR=$2; shift ;;
        --jobs)          [ $# -ge 2 ] || die "--jobs needs a number"; JOBS=$2; shift ;;
        --timeout)       [ $# -ge 2 ] || die "--timeout needs seconds"; TIMEOUT_S=$2; shift ;;
        --budget)        [ $# -ge 2 ] || die "--budget needs seconds"; SDE_BUDGET=$2; shift ;;
        *)               echo "tbo: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[ -n "$MODE" ] || { usage >&2; exit 2; }

if [ -z "$SDE_BUDGET" ]; then
    case $MODE in
        sde-full-repack) SDE_BUDGET=3600 ;;
        *)               SDE_BUDGET=600 ;;
    esac
fi

# per-group timeout: subsets are small, the full suite is not
if [ -z "$TIMEOUT_S" ]; then
    case $MODE in
        native-full) TIMEOUT_S=5400 ;;
        *)           TIMEOUT_S=1200 ;;
    esac
fi

# ---------------------------------------------------------------------------------------------
# The SDE subset: ops x types that matter for M1 (DeepSeek V4.1 Flash / GLM-5.3 on SNB).
#
# Entry format: <label>;<test-backend-ops -o filter>;<optional -p params regex>[;<extra args>]
# extra args (space-separated), e.g. `--repack`: weights go into the CPU repack buffer types (#24),
# so the SNB repacked kernels are compared against the reference path.
#
# -o takes exact op names (as printed by ggml_op_desc()), full test-case strings, or regexes.
# -p is a single std::regex_search() against the case's vars() string (e.g. "type=f32,ne=[...]")
# that is applied to every case of that run, so one SUBSET entry ~ one process.
#
# Type set (the formats M1 runs): f32 bf16 f16 q8_0 q4_0 mxfp4 iq4_nl q4_K q6_K f8_e4m3.
# MUL_MAT / MUL_MAT_ID cover those types at n=1 (TG, matrix-vector) and n>1 (PP, matrix-matrix)
# wherever the suite generates both; FLASH_ATTN_EXT covers the f16/bf16/q8_0 KV combinations.
# Repacked kernels use the compact snb_gate=1 cases in test-backend-ops.cpp (task 061).
# They cover the actual GEMV/GEMM dispatch widths, chunk/tail cases, batch and MoE row mapping
# rather than repeating each branch at every large upstream model shape. Per-format kernel
# tests (including MXFP4 fused gate/up+GLU) still run separately in gate.sh.
# The remaining groups keep a canonical small shape per type so the under-SDE cost stays bounded.
#
# NOTE: the suite does not test every type for every op (MUL/ADD are f32/bf16/f16 only, SOFT_MAX/
# ARGSORT/TOP_K are f32 only, ROPE is f32/f16, and MUL_MAT_ID has no n=1 case for q8_0/q6_K/
# iq4_nl). The subset covers what exists; `--sde-subset` prints the selected case count per group
# and fails a group that selects nothing (broken filter).
# ---------------------------------------------------------------------------------------------
TYPES='f32|bf16|f16|q8_0|q4_0|mxfp4|iq4_nl|q4_K|q6_K|f8_e4m3'

# Each entry defines both the full repack group (all shapes) and its gate counterpart.
# Q8_0 repack is dense-only; Q8_0 MUL_MAT_ID uses the ordinary CPU path.
REPACK_FULL=(
    "mul_mat_repack;MUL_MAT;^type_a=mxfp4,;--repack"
    "mul_mat_id_repack;MUL_MAT_ID;^type_a=mxfp4,;--repack"
    "mul_mat_repack_q8_0;MUL_MAT;^type_a=q8_0,;--repack"
    "mul_mat_repack_iq4;MUL_MAT;^type_a=(q4_0|iq4_nl|iq4_xs),;--repack"
    "mul_mat_id_repack_iq4;MUL_MAT_ID;^type_a=(q4_0|iq4_nl|iq4_xs),;--repack"
    "mul_mat_repack_q4k;MUL_MAT;^type_a=q4_K,;--repack"
    "mul_mat_id_repack_q4k;MUL_MAT_ID;^type_a=q4_K,;--repack"
    "mul_mat_repack_q6_K;MUL_MAT;^type_a=q6_K,;--repack"
    "mul_mat_id_repack_q6_K;MUL_MAT_ID;^type_a=q6_K,;--repack"
)
REPACK_SUBSET=()
for entry in "${REPACK_FULL[@]}"; do
    IFS=';' read -r label ops params extra <<< "$entry"
    REPACK_SUBSET+=("$label;$ops;${params}.*,snb_gate=1\$;$extra")
done

SUBSET=(
    "dsv4_hc_mix;DSV4_HC_MIX;.*"
    # MUL_MAT: canonical 16x{1,4}x256 block from the all-types loop => 10 types x {n=1,n=4}
    "mul_mat;MUL_MAT;^type_a=($TYPES),type_b=f32,m=16,n=(1|4),k=256,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0,o=1,src_overlap=0,m_v=0,pad=0,offset_a=0,scale_gran=0,scale_view=0\$"
    # MUL_MAT_ID (MoE): canonical 8-expert block (q4_K n=1/n=32, mxfp4 n=32, f8_e4m3 n=4, bf16
    # n=1/n=4, f16 n=32), the per-type PP blocks, and the n=1 single-row cases
    "mul_mat_id_moe;MUL_MAT_ID;^type_a=($TYPES),type_b=bf16,n_mats=8,n_used=2,.*,k=1024,"
    "mul_mat_id_pp;MUL_MAT_ID;^type_a=(q8_0|iq4_nl|q6_K|f8_e4m3),type_b=(f32|bf16),n_mats=(4|16|37),n_used=(2|4),.*,n=(3|13|17|24),"
    "mul_mat_id_tg;MUL_MAT_ID;^type_a=(q4_0|q4_K|f16|iq4_nl),type_b=f32,n_mats=(4|8|512|1024),n_used=(4|10),.*,n=1,"
    "${REPACK_SUBSET[@]}"

    # FLASH_ATTN_EXT: decode (nb=1) and prompt (nb=32/64) with f16 / q8_0 KV, plus bf16 KV
    "flash_attn_kv;FLASH_ATTN_EXT;^hsk=256,hsv=256,nh=2,nr23=\[16,1\],kv=(113|1024|1025),nb=(1|64),mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=(f16|q8_0),type_V=(f16|q8_0),"
    "flash_attn_prefill;FLASH_ATTN_EXT;^hsk=64,hsv=64,nh=8,nr23=\[4,1\],kv=1024,nb=32,mask=1,sinks=0,max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=(f16|q8_0),type_V=(f16|q8_0),"
    "flash_attn_bf16;FLASH_ATTN_EXT;^hsk=64,hsv=64,nh=4,nr23=\[1,1\],kv=113,nb=(1|3),mask=1,sinks=(0|1),max_bias=0.000000,logit_softcap=0.000000,prec=f32,type_K=bf16,type_V=bf16,"
    # Sparse and indexed Q8_0 flash attention and the indexer's 16/17-query boundary.
    "sparse_attention;FLASH_ATTN_EXT,LIGHTNING_INDEXER;,snb_gate=1\$"
    # regex_search: avoid a leading .* (quadratic retries on nonmatching FA cases under SDE).
    "flash_attn_edges;FLASH_ATTN_EXT;fa_edge=(cheap_(empty_hc|hint_under|pf_boundary16|pf_offset)|disabled_sink_(row|hc|pf)),"
    # GGML_OP_GET_ROWS: embedding lookup, one canonical row lookup per type
    "get_rows;GET_ROWS;^type=($TYPES),n=256,m=5,r=4,be1=1,be2=1,v=0,vs0=0,offset_cols=0\$"
    # norm / rope (per token, TG-critical)
    "rms_norm;RMS_NORM;^type=($TYPES),ne=\[[0-9]{1,4},[0-9]{1,2},[0-9]{1,2},[0-9]{1,2}\],v=0,eps=0.000001,inplace=0\$"
    "rope;ROPE;^type=(f32|bf16|f16),ne_a=\[128,32,2,1\],n_dims=128,mode=0,n_ctx=512,fs=1.000000,ef=0.000000,af=1.000000,ff=0,v=0,"
    # elementwise: the suite only generates f32/bf16/f16 for these; canonical 10x5x4x1 block
    "mul_add;MUL,ADD;^type=($TYPES),ne=\[10,5,4,1\],nr=\[1,1,1,1\],nf=1,perm1=0,src_overlap=0\$"
    # softmax on attention scores (f32 scores only in the suite)
    "soft_max;SOFT_MAX;^type=f32,ne=\[(1|3|4|8),37,2,3\],mask=(0|1),sinks=(0|1),"
    # KV cache traffic: row copies (quantize/dequantize, one canonical shape per type pair) and
    # the set_rows writes that put K/V into the cache
    "cpy;CPY;^type_src=($TYPES),type_dst=($TYPES),(ne_src=\[(32|96),2,3,4\],permute_src=\[0,0,0,0\],permute_dst=\[0,0,0,0\],_src_transpose=0\$|ne_src=\[96,1,1,1\],)"
    "set_rows;SET_ROWS;^type_src=(f32|bf16|f16|q8_0|f8_e4m3),type_dst=(q8_0|f32|f16|bf16|f8_e4m3),type_idx=(i32|i64),ne=\[(1|256),5,1,3\],nr23=\[1,1\],r=(1|128)"
    # GLU/SWIGLU (FFN)
    "glu;SWIGLU,GEGLU;^type=($TYPES),ne_a=\[128,2,2,2\],v=0,swapped=0\$"
    # routing + output: ARGSORT/TOP_K (f32 only), SCALE, CONT
    "argsort_top_k;ARGSORT,TOP_K;^type=f32,ne=\[(16|60|64|256),"
    "scale;SCALE;^type=($TYPES),ne=\[10,10,10,10\],"
    "cont;CONT;^type=($TYPES),ne=\[(2,3,5,7|2,1,3,5)\],use_view_slice=0,permute=\[0,0,0,0\]\$"
)

print_subset() {
    local entry label ops params extra
    printf '%-20s %-14s %-10s %s\n' "group" "-o (op filter)" "extra args" "-p (params regex)"
    for entry in "${SUBSET[@]}"; do
        IFS=';' read -r label ops params extra <<< "$entry"
        printf '%-20s %-14s %-10s %s\n' "$label" "$ops" "${extra:-}" "${params:-<none>}"
    done
}

if [ "$MODE" = list ]; then
    print_subset
    exit 0
fi

# ---------------------------------------------------------------------------------------------
# Resolve the binary
# ---------------------------------------------------------------------------------------------
pick_bin() {
    local c
    if [ -n "$BIN" ]; then
        [ -f "$BIN" ] || { echo "tbo: no such binary: $BIN" >&2; return 1; }
        return 0
    fi
    for c in .dev/build-snb/bin/test-backend-ops.exe .dev/build-snb/bin/test-backend-ops \
             .dev/build-snb-msvc/bin/test-backend-ops.exe .dev/build-snb-msvc/bin/test-backend-ops; do
        [ -f "$c" ] && { BIN=$c; return 0; }
    done
    echo "tbo: test-backend-ops not found (build: bash scripts/snb-build.sh .dev/build-snb test-backend-ops, or pass --bin)" >&2
    return 1
}
pick_bin || exit 2
case $BIN in /*|[A-Za-z]:*) ;; *) BIN="./$BIN" ;; esac

# ---------------------------------------------------------------------------------------------
# Resolve Intel SDE (both SDE modes). The SDE tree is gitignored (.dev/) and usually lives in
# the main checkout, not in a lane worktree, so check both.
# ---------------------------------------------------------------------------------------------
MAIN_CHECKOUT=${TBO_MAIN_CHECKOUT:-C:/Users/alina/levi-cm-projects/legacy-avx-llama}
pick_sde() {
    local c
    if [ -n "$SDE" ]; then
        [ -f "$SDE" ] || { echo "tbo: no such SDE binary: $SDE" >&2; return 1; }
        return 0
    fi
    for c in "$ROOT"/.dev/sde-external-*/sde.exe "$MAIN_CHECKOUT"/.dev/sde-external-*/sde.exe; do
        [ -f "$c" ] && { SDE=$c; return 0; }
    done
    echo "tbo: Intel SDE not found (pass --sde PATH or set TBO_SDE)" >&2
    return 1
}

# ---------------------------------------------------------------------------------------------
# Logs + summary helper
# ---------------------------------------------------------------------------------------------
STAMP=$(date +%Y%m%d-%H%M%S)
[ -n "$LOG_DIR" ] || LOG_DIR="$ROOT/tmp/tbo/$MODE-$STAMP"
mkdir -p "$LOG_DIR" || die "cannot create log dir $LOG_DIR"
GROUPS_TSV="$LOG_DIR/groups.tsv"
: > "$GROUPS_TSV"

SUMMARY_AWK="$LOG_DIR/summary.awk"
cat > "$SUMMARY_AWK" <<'AWK'
# Per-op summary of test-backend-ops console output.
# Tolerates ANSI colours and failure-detail text printed on the same line before the
# "  OP(params): STATUS" part (the compare callback prints detail without a newline).
{
    line = $0
    gsub(/\033\[[0-9;]*m/, "", line)
    if (!match(line, /  [A-Za-z0-9_]+\(/)) { next }
    rest = substr(line, RSTART + 2)
    op = rest
    sub(/\(.*/, "", op)
    i = index(rest, "): ")
    if (i == 0) { next }
    params = substr(rest, length(op) + 2, i - length(op) - 2)
    tail = substr(rest, i + 3)
    sub(/[ \t\r]+$/, "", tail)
    cname = op "(" params ")"
    if (tail == "OK") { ok[op]++ }
    else if (tail == "FAIL") { fail[op]++; nfail++; failed[nfail] = cname }
    else if (tail ~ /not supported/) { unsup[op]++; nunsup++; unsupported[nunsup] = cname }
    else if (tail ~ /skipping large/) { skip[op]++; nskip++ }
    else if (tail ~ /FAIL$/) { fail[op]++; nfail++; failed[nfail] = cname }
    else if (tail ~ /OK$/) { ok[op]++ }
    else { other[op]++; nother++; otherlist[nother] = line }
}
END {
    printf "%-24s %6s %6s %6s %6s\n", "op", "OK", "FAIL", "unsup", "skip"
    for (op in ok) seen[op] = 1
    for (op in fail) seen[op] = 1
    for (op in unsup) seen[op] = 1
    for (op in skip) seen[op] = 1
    for (op in other) seen[op] = 1
    n = 0
    for (op in seen) names[++n] = op
    for (a = 2; a <= n; a++) {                      # insertion sort: alphabetical op list
        v = names[a]; b = a - 1
        while (b >= 1 && names[b] > v) { names[b+1] = names[b]; b-- }
        names[b+1] = v
    }
    for (a = 1; a <= n; a++) {
        op = names[a]
        printf "%-24s %6d %6d %6d %6d\n", op, ok[op] + 0, fail[op] + 0, unsup[op] + 0, skip[op] + 0
        TOK += ok[op]; TFAIL += fail[op]; TUNSUP += unsup[op]; TSKIP += skip[op]; TOTHER += other[op]
    }
    printf "%-24s %6d %6d %6d %6d\n", "TOTAL", TOK, TFAIL, TUNSUP, TSKIP
    if (nfail) {
        print ""
        print "FAILED cases (CPU kernel disagrees with the reference path):"
        for (a = 1; a <= nfail; a++) print "  " failed[a]
    }
    if (nunsup) {
        print ""
        print "not supported (not a failure; the CPU backend rejects these cases):"
        for (a = 1; a <= nunsup; a++) print "  " unsupported[a]
    }
    if (nother) {
        print ""
        print "WARNING: unclassified output lines:"
        for (a = 1; a <= nother; a++) print "  " otherlist[a]
    }
    printf "\nCOUNTS ok=%d fail=%d unsup=%d skip=%d other=%d\n", TOK, TFAIL, TUNSUP, TSKIP, TOTHER
}
AWK

# "  <op>(<params>): " lines in one log (used to count selected cases per group).
# In verbose repack mode the preceding decision can be printed without a newline.
count_cases() {
    sed -e 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null \
        | grep -cE '  [A-Za-z0-9_]+\(.*\): ' 2>/dev/null || true
}

# "  N/M tests passed" lines -> "N M" for the cross-check
tests_passed() {
    sed -e 's/\x1b\[[0-9;]*m//g' "$@" 2>/dev/null \
        | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\/\([0-9][0-9]*\) tests passed.*/\1 \2/p'
}

# ---------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------
USE_SDE=0
run_group() {           # run_group <label> <logfile> <test-backend-ops args...>
    local label=$1 log=$2
    shift 2
    local -a prefix=()
    [ "$USE_SDE" = 1 ] && prefix=("$SDE" -snb --)
    local t0 t1 rc cases
    t0=$(date +%s)
    echo "== $label"
    echo "   ${prefix[*]} $BIN -b CPU $*"
    TEST_ARG_HARDWARE_CONCURRENCY=$THREADS timeout "$TIMEOUT_S" "${prefix[@]}" "$BIN" -b CPU "$@" 2>&1 \
        | tee "$log"
    rc=${PIPESTATUS[0]}
    t1=$(date +%s)
    cases=$(count_cases "$log")
    printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$((t1 - t0))" "$rc" "$cases" "$log" >> "$GROUPS_TSV"
    echo "== $label: exit=$rc wall=$((t1 - t0))s cases=$cases log=${log#"$ROOT"/}"
}

# ---------------------------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------------------------
budget_hit=0
case $MODE in
    sde-subset|sde-full-repack)
        USE_SDE=1
        pick_sde || exit 2
        SDE_GROUPS=("${SUBSET[@]}")
        if [ "$MODE" = sde-full-repack ]; then
            SDE_GROUPS=("${REPACK_FULL[@]}")
        fi
        echo "tbo: binary  $BIN"
        echo "tbo: sde     $SDE -snb"
        echo "tbo: log dir $LOG_DIR (budget ${SDE_BUDGET}s, 1 worker, device threads $THREADS)"
        start=$(date +%s)
        n=0
        for entry in "${SDE_GROUPS[@]}"; do
            IFS=';' read -r label ops params extra <<< "$entry"
            read -r -a xargs_ <<< "${extra:-}"
            n=$((n + 1))
            if [ $(( $(date +%s) - start )) -ge "$SDE_BUDGET" ]; then
                echo "tbo: SDE budget ${SDE_BUDGET}s exhausted, not running group '$label'" >&2
                printf '%s\t0\t-\t0\t(not run: budget)\n' "$label" >> "$GROUPS_TSV"
                budget_hit=1
                continue
            fi
            run_group "$label" "$LOG_DIR/$(printf '%02d' "$n")_$label.log" -o "$ops" -p "$params" -j 1 "${xargs_[@]}"
        done
        ;;
    native-subset)
        echo "tbo: binary  $BIN"
        echo "tbo: log dir $LOG_DIR (1 worker, device threads $THREADS)"
        n=0
        for entry in "${SUBSET[@]}"; do
            IFS=';' read -r label ops params extra <<< "$entry"
            read -r -a xargs_ <<< "${extra:-}"
            n=$((n + 1))
            run_group "$label" "$LOG_DIR/$(printf '%02d' "$n")_$label.log" -o "$ops" -p "$params" -j 1 "${xargs_[@]}"
        done
        ;;
    native-full)
        [ "$JOBS" -le 2 ] || echo "tbo: WARNING: -j $JOBS exceeds the PCAlina limit of 2 (D29)"
        echo "tbo: binary  $BIN"
        echo "tbo: log dir $LOG_DIR (full suite, -b CPU -j $JOBS, device threads $THREADS)"
        run_group full "$LOG_DIR/00_full.log" -j "$JOBS"
        ;;
esac

# ---------------------------------------------------------------------------------------------
# Wall time / selected cases per group
# ---------------------------------------------------------------------------------------------
echo
echo "==================== groups ===================="
printf '%-20s %8s %6s %7s  %s\n' "group" "wall_s" "exit" "cases" "log"
while IFS=$'\t' read -r label wall rc cases log; do
    printf '%-20s %8s %6s %7s  %s\n' "$label" "$wall" "$rc" "$cases" "${log#"$ROOT"/}"
done < "$GROUPS_TSV"

# ---------------------------------------------------------------------------------------------
# Per-op summary
# ---------------------------------------------------------------------------------------------
echo
echo "==================== per-op result ===================="
cat "$LOG_DIR"/*.log | awk -f "$SUMMARY_AWK" > "$LOG_DIR/summary.txt"
cat "$LOG_DIR/summary.txt"

# cross-check against the binary's own counters (catches lines lost to interleaved output)
set -- $(tests_passed "$LOG_DIR"/*.log)
self_n=0
self_m=0
while [ $# -ge 2 ]; do
    self_n=$((self_n + $1))
    self_m=$((self_m + $2))
    shift 2
done

counts=$(grep '^COUNTS ' "$LOG_DIR/summary.txt" | tail -1)
val() { printf '%s\n' "$counts" | sed -n "s/.*$1=\([0-9]*\).*/\1/p"; }
ok=$(val ok); fail=$(val fail); unsup=$(val unsup); skip=$(val skip); other=$(val other)
parsed=$(( ${ok:-0} + ${fail:-0} + ${unsup:-0} + ${skip:-0} + ${other:-0} ))

echo
echo "==================== verdict ===================="
printf 'parsed cases: ok=%s fail=%s unsupported=%s skipped=%s unclassified=%s\n' \
    "${ok:-0}" "${fail:-0}" "${unsup:-0}" "${skip:-0}" "${other:-0}"
printf 'binary counters (sum of "N/M tests passed"): %s/%s\n' "$self_n" "$self_m"

verdict=PASS
rc=0
notes=""

if [ "$self_m" -gt 0 ] && [ "$self_m" -ne "$(( ${ok:-0} + ${skip:-0} + ${fail:-0} + ${other:-0} ))" ]; then
    # the binary counts only executed cases; "not supported" cases are not run
    notes="$notes\nWARNING: parsed $parsed case lines ($(( ${ok:-0} + ${skip:-0} + ${fail:-0} + ${other:-0} )) executed) but the binary reported $self_m test results"
fi

empty=""
while IFS=$'\t' read -r label wall g_rc cases log; do
    if [ "${cases:-0}" = 0 ] && [ "$g_rc" != - ]; then
        empty="$empty $label"
    fi
done < "$GROUPS_TSV"
if [ -n "$empty" ]; then
    notes="$notes\nERROR: group(s) selected no test case (broken filter):$empty"
    verdict=EMPTY-FILTER; rc=2
fi

bad_exit=""
while IFS=$'\t' read -r label wall g_rc cases log; do
    case $g_rc in
        0) ;;
        -) bad_exit="$bad_exit $label(not run: SDE budget)"; [ "$verdict" = PASS ] && { verdict=BUDGET; rc=4; } ;;
        124|137|143) bad_exit="$bad_exit $label(timeout)"; [ "$verdict" = PASS ] && { verdict=TIMEOUT; rc=3; } ;;
        *) bad_exit="$bad_exit $label(exit=$g_rc)"; [ "$verdict" = PASS ] && { verdict=ERROR; rc=2; } ;;
    esac
done < "$GROUPS_TSV"
[ -n "$bad_exit" ] && notes="$notes\nERROR: group(s) did not pass cleanly:$bad_exit"

if [ "${fail:-0}" != 0 ] || [ "${other:-0}" != 0 ]; then
    verdict=FAIL; rc=1
fi
if [ "$budget_hit" = 1 ]; then
    verdict=BUDGET; rc=4
fi

[ -n "$notes" ] && printf '%b\n' "$notes"
echo
echo "TBO RESULT: mode=$MODE ok=${ok:-0} fail=${fail:-0} unsupported=${unsup:-0} skipped=${skip:-0} unclassified=${other:-0} verdict=$verdict"
echo "TBO LOGS:   ${LOG_DIR#"$ROOT"/}"
exit "$rc"
