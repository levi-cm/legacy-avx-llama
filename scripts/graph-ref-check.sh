#!/usr/bin/env bash
# Graph-vs-reference check for DSV4.1 and GLM-5.3 on tiny same-arch models (task 077).
#
#   scripts/graph-ref-check.sh [--bin DIR] [--tiny DIR] [--out DIR] [--oracle "CMD ..."] [--no-controls|--gate-controls]
#
# For each variant: patch a tiny GGUF (metadata like the real configs, plus tensor scalings that reach the
# regimes where a formula detail matters), run llama-eval-callback once with LLAMA_DEBUG_DUMP_DIR (1 thread,
# D29; optionally under the ISA oracle, e.g. --oracle "C:/.../sde.exe -snb --"), then recompute the graph
# nodes from the published reference formulas with scripts/tiny-models/graph-ref-check.py (stdlib Python).
# Planted faults (--mutate) must FAIL, so a checker that silently passes is caught too.
# Standalone on PCAlina: bash scripts/oracle-run.sh --timeout 1800 -- bash scripts/graph-ref-check.sh --oracle "$SDE -snb --"
# Exit 0 = all checks pass and every planted fault is caught.
set -u
ROOT=$(git rev-parse --show-toplevel) || exit 2
cd "$ROOT" || exit 2
BIN=.dev/build-snb/bin
TINY=${LAVX_TINY_DIR:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/models/tiny}
OUT=tmp/graph-ref
ORACLE=""
CONTROLS=1
PY=${PYTHON:-python}
while [ $# -gt 0 ]; do
    case "$1" in
        --bin) BIN=$2; shift 2 ;;
        --tiny) TINY=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --oracle) ORACLE=$2; shift 2 ;;
        --no-controls) CONTROLS=0; shift ;;
        --gate-controls) CONTROLS=gate; shift ;;
        *) echo "graph-ref-check: unknown argument $1"; exit 2 ;;
    esac
done
EXE="$BIN/llama-eval-callback"
[ -f "$EXE" ] || EXE="$BIN/llama-eval-callback.exe"
[ -f "$EXE" ] || { echo "graph-ref-check: $BIN/llama-eval-callback not built"; exit 2; }
if [ -n "$ORACLE" ] && command -v cygpath >/dev/null 2>&1; then
    EXE=$(cygpath -w "$EXE")   # SDE is a Windows binary
fi
CHK=scripts/tiny-models/graph-ref-check.py
mkdir -p "$OUT"
PROMPT="The quick brown fox jumps over the lazy dog while the small cat sleeps on the warm windowsill and dreams about fish, birds and long summer days."
FAILS=0

DS=(deepseek41.expert_used_count=3 deepseek41.expert_weights_scale=1.5 deepseek41.hyper_connection.sinkhorn_iterations=20)
GLM=(glm-dsa.expert_used_count=3 glm-dsa.expert_weights_scale=2.5)
STRESS=(deepseek41.attention.compress_rope_freq_base=160000)
for i in 0 1 2 3; do
    STRESS+=("tensor:blk.$i.hc_attn_base.weight*=12" "tensor:blk.$i.hc_ffn_base.weight*=12"
             "tensor:blk.$i.ffn_gate_exps.weight*=6" "tensor:blk.$i.ffn_up_exps.weight*=6"
             "tensor:blk.$i.ffn_gate_shexp.weight*=6" "tensor:blk.$i.ffn_up_shexp.weight*=6")
done
LNVAR=("tensor:blk.0.indexer.attn_k.weight*=1e-4" "tensor:blk.2.indexer.attn_k.weight*=1e-4")

# run_variant <name> <base gguf> <kv-cache args> <check tolerances> <patch...>
run_variant() {
    local name=$1 base=$2 kvargs=$3 tols=$4; shift 4
    local model="$OUT/$name.gguf" dump="$OUT/dump-$name"
    if [ ! -f "$TINY/$base" ]; then
        echo "graph-ref-check: $name SKIP (no $TINY/$base)"; return
    fi
    "$PY" "$CHK" patch "$TINY/$base" "$model" "$@" > "$OUT/$name.patch.log" || { echo "$name: patch failed"; FAILS=$((FAILS+1)); return; }
    rm -rf "$dump"; mkdir -p "$dump"
    # shellcheck disable=SC2086
    LLAMA_DEBUG_DUMP_DIR="$dump" timeout -k 15 900 $ORACLE "$EXE" -m "$model" -p "$PROMPT" -c 256 -t 1 -tb 1 $kvargs \
        > "$OUT/$name.run.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "graph-ref-check: $name FAIL (llama-eval-callback exit $rc, see $OUT/$name.run.log)"; FAILS=$((FAILS+1)); return
    fi
    # shellcheck disable=SC2086
    "$PY" "$CHK" check "$model" "$dump" $tols > "$OUT/$name.check.log" 2>&1
    rc=$?
    echo "graph-ref-check: $name $([ $rc -eq 0 ] && echo PASS || echo FAIL) ($(tail -1 "$OUT/$name.check.log"))"
    [ $rc -eq 0 ] || { grep FAIL "$OUT/$name.check.log" | head -10; FAILS=$((FAILS+1)); }
}

# planted faults: each must make the check fail (no new model run)
control() {
    local name=$1 tols=$2 mut=$3
    [ -d "$OUT/dump-$name" ] || return
    # shellcheck disable=SC2086
    if "$PY" "$CHK" check "$OUT/$name.gguf" "$OUT/dump-$name" $tols --mutate="$mut" > "$OUT/$name.mut-$mut.log" 2>&1; then
        echo "graph-ref-check: control $name/$mut NOT CAUGHT"; FAILS=$((FAILS+1))
    else
        echo "graph-ref-check: control $name/$mut caught ($(tail -1 "$OUT/$name.mut-$mut.log"))"
    fi
}

F32KV="-ctk f32 -ctv f32"
QTOL="--tol=3e-2 --attn-tol=3e-2"
run_variant ds41        tiny-deepseek41-f32.gguf           "$F32KV" "" "${DS[@]}"
run_variant ds41-stress tiny-deepseek41-f32.gguf           "$F32KV" "" "${DS[@]}" "${STRESS[@]}"
run_variant ds41-d26    tiny-deepseek41-f32-mxfp4-moe.gguf ""       "$QTOL" "${DS[@]}"
run_variant glm         tiny-glm-dsa-f32.gguf              "$F32KV" "" "${GLM[@]}"
run_variant glm-lnvar   tiny-glm-dsa-f32.gguf              "$F32KV" "" "${GLM[@]}" "${LNVAR[@]}"
run_variant glm-q8      tiny-glm-dsa-f32-q8_0.gguf         ""       "$QTOL" "${GLM[@]}"

if [ "$CONTROLS" != 0 ]; then
    # (sinkhorn_rows_first is no control: after 20 iterations row-first and column-first Sinkhorn agree closely
    # even with the sharpened base, at the edge of what this check resolves; sinkhorn_once is caught)
    DS_CONTROLS="no_hc_lag sinkhorn_once no_route_scale no_bias_select engram_hash_off_by_one attn_no_sink attn_neox_rope attn_no_topk comp_rope_base comp_no_softmax no_clamp idx_no_relu idx_neox_rope idx_no_weight_scale"
    GLM_CONTROLS="idx_ln_eps0 no_route_scale attn_neox_rope attn_no_topk idx_no_relu idx_neox_rope idx_no_weight_scale"
    D26_CONTROLS="no_hc_lag attn_neox_rope engram_hash_off_by_one"
    if [ "$CONTROLS" = gate ]; then   # one per block family, keeps the gate step short
        DS_CONTROLS="no_hc_lag sinkhorn_once no_bias_select engram_hash_off_by_one attn_no_topk comp_rope_base no_clamp idx_neox_rope"
        GLM_CONTROLS="idx_ln_eps0 attn_neox_rope idx_neox_rope"
        D26_CONTROLS=""
    fi
    for m in $DS_CONTROLS; do control ds41-stress "" "$m"; done
    for m in $D26_CONTROLS; do control ds41-d26 "$QTOL" "$m"; done
    for m in $GLM_CONTROLS; do control glm-lnvar "" "$m"; done
fi

echo "graph-ref-check: $([ $FAILS -eq 0 ] && echo PASS || echo "FAIL ($FAILS)")"
if [ $FAILS -eq 0 ] && [ -z "${GRAPH_REF_KEEP:-}" ]; then
    rm -rf "$OUT"/*.gguf "$OUT"/dump-*   # ~40 MB per patched copy; kept on failure (or GRAPH_REF_KEEP=1)
fi
[ $FAILS -eq 0 ]
