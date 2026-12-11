#!/usr/bin/env bash
# Graph-vs-reference check for DSV4.1 and GLM-5.3 on tiny same-arch models (task 077).
#
#   scripts/graph-ref-check.sh [--bin DIR] [--tiny DIR] [--mtp-model FILE] [--out DIR]
#                              [--oracle "CMD ..."] [--no-controls|--gate-controls]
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
MTP_MODEL=""
OUT=tmp/graph-ref
ORACLE=""
CONTROLS=1
PY=${PYTHON:-python}
while [ $# -gt 0 ]; do
    case "$1" in
        --bin) BIN=$2; shift 2 ;;
        --tiny) TINY=$2; shift 2 ;;
        --mtp-model) MTP_MODEL=$2; shift 2 ;;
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
# GLM-5.3 config.json: rms_norm_eps 1e-5 (the tiny GGUFs carry 1e-6); the MLA latent norms keep the publisher's 1e-6
GLM=(glm-dsa.expert_used_count=3 glm-dsa.expert_weights_scale=2.5 glm-dsa.attention.layer_norm_rms_epsilon=1e-5)
STRESS=(deepseek41.attention.compress_rope_freq_base=160000)
for i in 0 1 2 3; do
    STRESS+=("tensor:blk.$i.hc_attn_base.weight*=12" "tensor:blk.$i.hc_ffn_base.weight*=12"
             "tensor:blk.$i.ffn_gate_exps.weight*=6" "tensor:blk.$i.ffn_up_exps.weight*=6"
             "tensor:blk.$i.ffn_gate_shexp.weight*=6" "tensor:blk.$i.ffn_up_shexp.weight*=6")
done
LNVAR=("tensor:blk.0.indexer.attn_k.weight*=1e-4" "tensor:blk.2.indexer.attn_k.weight*=1e-4")
# MLA q/kv latents with mean x^2 ~1e-6, where latent-norm eps 1e-6 (publisher) vs 1e-5 (vLLM, rms_norm_eps) differ by ~2x
LATVAR=()
for i in 0 1 2 3; do
    LATVAR+=("tensor:blk.$i.attn_q_a.weight*=1e-3" "tensor:blk.$i.attn_kv_a_mqa.weight*=1e-3")
done

# run_variant <name> <base gguf> <kv-cache args> <check tolerances> <patch...>
run_variant() {
    local name=$1 base=$2 kvargs=$3 tols=$4; shift 4
    local model="$OUT/$name.gguf" dump="$OUT/dump-$name"
    if [ ! -f "$base" ]; then
        echo "graph-ref-check: $name SKIP (no $base)"; return
    fi
    "$PY" "$CHK" patch "$base" "$model" "$@" > "$OUT/$name.patch.log" || { echo "$name: patch failed"; FAILS=$((FAILS+1)); return; }
    rm -rf "$dump"; mkdir -p "$dump"
    # shellcheck disable=SC2086
    LLAMA_DEBUG_DUMP_DIR="$dump" timeout -k 15 900 $ORACLE "$EXE" -m "$model" -p "${VPROMPT:-$PROMPT}" -c 256 -t 1 -tb 1 $kvargs \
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

# decode-sized ubatches of the same prompt vs a single-ubatch run of the same model and KV type (final hidden
# + logits). With an F32 KV cache this ties the decode paths (DSV4.1 sparse gather path for <= 32 queries,
# compressor state restore, Engram history from the cache, per-column / GEMV and repack kernels) to the
# single-ubatch graph checked above. (A q8_0 KV cache is not compared here: its decode kernel also rounds Q
# to q8_0, so decode and prefill are each ~2-3e-2 from the F32-KV result on the tiny random models.)
# same_ub <name> <ubatch> <kv-cache args> <tol> [base]   base = reuse dump-<name> (same KV args)
same_ub() {
    local name=$1 ub=$2 kvargs=$3 tol=$4 reuse=${5:-}
    local dump="$OUT/dump-$name-ub$ub" base="$OUT/dump-$name"
    [ -f "$OUT/$name.gguf" ] || return
    if [ -z "$reuse" ]; then
        base="$OUT/dump-$name-ub512"
        rm -rf "$base"; mkdir -p "$base"
        # shellcheck disable=SC2086
        LLAMA_DEBUG_DUMP_DIR="$base" timeout -k 15 900 $ORACLE "$EXE" -m "$OUT/$name.gguf" -p "$PROMPT" -c 256 -t 1 -tb 1             $kvargs > "$OUT/$name-ub512.run.log" 2>&1 || { echo "graph-ref-check: $name base FAIL (run)"; FAILS=$((FAILS+1)); return; }
    fi
    rm -rf "$dump"; mkdir -p "$dump"
    # shellcheck disable=SC2086
    LLAMA_DEBUG_DUMP_DIR="$dump" timeout -k 15 900 $ORACLE "$EXE" -m "$OUT/$name.gguf" -p "$PROMPT" -c 256 -t 1 -tb 1         -b 64 -ub "$ub" $kvargs > "$OUT/$name-ub$ub.run.log" 2>&1 || { echo "graph-ref-check: $name -ub $ub FAIL (run)"; FAILS=$((FAILS+1)); return; }
    if "$PY" "$CHK" same "$base" "$dump" --tol="$tol" > "$OUT/$name-ub$ub.same.log" 2>&1; then
        echo "graph-ref-check: $name -ub $ub PASS ($(grep -m1 result_output "$OUT/$name-ub$ub.same.log" | sed 's/  */ /g'))"
    else
        echo "graph-ref-check: $name -ub $ub FAIL"; grep FAIL "$OUT/$name-ub$ub.same.log"; FAILS=$((FAILS+1))
    fi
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
run_variant ds41        "$TINY/tiny-deepseek41-f32.gguf"           "$F32KV" "" "${DS[@]}"
run_variant ds41-stress "$TINY/tiny-deepseek41-f32.gguf"           "$F32KV" "" "${DS[@]}" "${STRESS[@]}"
run_variant ds41-d26    "$TINY/tiny-deepseek41-f32-mxfp4-moe.gguf" ""       "$QTOL" "${DS[@]}"
run_variant glm         "$TINY/tiny-glm-dsa-f32.gguf"              "$F32KV" "" "${GLM[@]}"
run_variant glm-lnvar   "$TINY/tiny-glm-dsa-f32.gguf"              "$F32KV" "" "${GLM[@]}" "${LNVAR[@]}"
run_variant glm-latvar  "$TINY/tiny-glm-dsa-f32.gguf"              "$F32KV" "" "${GLM[@]}" "${LATVAR[@]}"
run_variant glm-q8      "$TINY/tiny-glm-dsa-f32-q8_0.gguf"         ""       "$QTOL" "${GLM[@]}"
if [ -n "$MTP_MODEL" ] && [ ! -f "$MTP_MODEL" ]; then
    echo "graph-ref-check: missing MTP model $MTP_MODEL" >&2
    exit 2
fi
# Pass a fixture from gen_spec_tiny.py or use the shared one if present.
# Top-4 exercises both underfilled and saturated selections within a short prompt.
LLAMA_DEBUG_MTP=1 run_variant glm-mtp "${MTP_MODEL:-$TINY/tiny-glm-dsa-mtp-f32.gguf}" "$F32KV" "" \
    "${GLM[@]}" glm-dsa.attention.indexer.top_k=4

same_ub ds41-stress 8 "$F32KV" 1e-3 base   # DSV4.1 sparse gather path (<= 32 queries), state restore, Engram history
same_ub glm         8 "$F32KV" 1e-3 base
same_ub ds41-d26    4 "$F32KV" 1e-3        # MXFP4 / Q8_0 decode kernels (GEMV, repack) vs the prefill GEMM path
# Quantized weights switch kernels at GGML_CPU_BATCH_INVARIANT_N = 16 (#27): ubatches <= 16 use the per-column
# kernels, > 16 the prefill GEMMs. Check the <= 16 side against the reference directly (13-token prompt, one
# ubatch) instead of path vs path: GLM Q8_0 -ub 4 vs -ub 512 differ by ~1e-2 at the logits on the tiny random
# model (first difference 3e-4 in layer 1's attention, amplified by q8 activations / routing), while each
# side matches the reference within quantization noise.
SHORT="The quick brown fox jumps over"
VPROMPT=$SHORT run_variant ds41-d26-n13 "$TINY/tiny-deepseek41-f32-mxfp4-moe.gguf" "$F32KV" "$QTOL" "${DS[@]}"
VPROMPT=$SHORT run_variant glm-q8-n13   "$TINY/tiny-glm-dsa-f32-q8_0.gguf"         "$F32KV" "$QTOL" "${GLM[@]}"

if [ "$CONTROLS" != 0 ]; then
    # (sinkhorn_rows_first is no control: after 20 iterations row-first and column-first Sinkhorn agree closely
    # even with the sharpened base, at the edge of what this check resolves; sinkhorn_once is caught)
    DS_CONTROLS="no_hc_lag sinkhorn_once no_route_scale no_bias_select engram_hash_off_by_one attn_no_sink attn_neox_rope attn_no_topk comp_rope_base comp_no_softmax no_clamp idx_no_relu idx_neox_rope idx_no_weight_scale"
    GLM_CONTROLS="idx_ln_eps0 no_route_scale attn_neox_rope attn_no_topk idx_no_relu idx_neox_rope idx_no_weight_scale"
    D26_CONTROLS="no_hc_lag attn_neox_rope engram_hash_off_by_one"
    GLM_LAT_CONTROLS="latent_eps_1e5"   # kept in the gate set too: the only check of the latent-norm eps
    if [ "$CONTROLS" = gate ]; then   # one per block family, keeps the gate step short
        DS_CONTROLS="no_hc_lag sinkhorn_once no_bias_select engram_hash_off_by_one attn_no_topk comp_rope_base no_clamp idx_neox_rope"
        GLM_CONTROLS="idx_ln_eps0 attn_neox_rope idx_neox_rope"
        D26_CONTROLS=""
    fi
    for m in $DS_CONTROLS; do control ds41-stress "" "$m"; done
    for m in $D26_CONTROLS; do control ds41-d26 "$QTOL" "$m"; done
    for m in $GLM_CONTROLS; do control glm-lnvar "" "$m"; done
    for m in $GLM_LAT_CONTROLS; do control glm-latvar "" "$m"; done
    control glm-mtp "" mtp_dense
fi

echo "graph-ref-check: $([ $FAILS -eq 0 ] && echo PASS || echo "FAIL ($FAILS)")"
if [ $FAILS -eq 0 ] && [ -z "${GRAPH_REF_KEEP:-}" ]; then
    rm -rf "$OUT"/*.gguf "$OUT"/dump-*   # ~40 MB per patched copy; kept on failure (or GRAPH_REF_KEEP=1)
fi
[ $FAILS -eq 0 ]
