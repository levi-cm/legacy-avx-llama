#!/usr/bin/env bash
# Task 071: one mixed-format tiny DSV4.1 fixture exercises the seven R4 formats in
# the same graph, avoiding seven separate model loads per node count under SDE.
# Usage: bash scripts/numa-spec-invariance.sh BIN TINY_DIR OUT {--sde|--qemu|--native}
set -euo pipefail

BIN=${1:?missing binary directory}
TINY=${2:?missing tiny model directory}
OUT=${3:?missing output directory}
MODE=${4:?missing oracle mode}
mkdir -p "$OUT"
SOURCE="$TINY/tiny-deepseek41-f32.gguf"
MODEL="$OUT/mixed-r4.gguf"
UNPINNED="$OUT/mixed-r4-unpinned.gguf"

case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) windows=1 ;;
    *) windows=0 ;;
esac
case "$MODE" in
    --sde|--qemu|--native) ;;
    *) echo "unknown oracle mode $MODE" >&2; exit 2 ;;
esac
exe() {
    local p="$BIN/$1"
    [ -f "$p" ] || p="$p.exe"
    [ -f "$p" ] || { echo "missing binary $p" >&2; return 2; }
    printf '%s\n' "$p"
}
quant=$(exe llama-quantize)
test_exe=$(exe test-spec-batch-invariance)
if [ ! -f "$SOURCE" ]; then
    echo "missing tiny model: $SOURCE" >&2
    exit 2
fi

# Use the native quantizer on PCAlina (one thread, locked); on the Athlon
# every AVX binary must run under qemu. The model is never written to TINY.
run() {
    local mode=$1; shift
    if [ "$windows" = 1 ]; then
        local args=()
        local seconds=${NUMA_SPEC_NATIVE_TIMEOUT:-120}
        # Two SDE invocations. Run-slot queue time and native fixture generation are not SDE time.
        # The per-process limit was 30 s: on a loaded PCAlina the 4-node SDE run exceeded it and the gate
        # failed with exit 1 although every comparison it finished was identical (#78's first gate, the
        # post-merge main gate at de357cf). A real mismatch fails on the comparison, not on time.
        if [ "$mode" = --sde ]; then
            args+=(--sde)
            seconds=${NUMA_SPEC_SDE_TIMEOUT:-300}
        fi
        bash scripts/oracle-run.sh "${args[@]}" --timeout "$seconds" -- "$@"
    elif [ "$mode" = --qemu ]; then
        timeout 1200 nice -n 19 qemu-x86_64 -cpu SandyBridge "$@"
    else
        timeout 1200 "$@"
    fi
}

# Q8_0 is the base (also covers the dense repack/GET_ROWS path). Explicit
# overrides keep each dense format present even if quantizer heuristics change.
# MXFP4 gate/up/down on layer 0 exercise fused GLU and sharded MUL_MAT_ID.
# Layers 1..3 additionally hit the sharded Q4_K, Q4_0, IQ4_NL, IQ4_XS and Q6_K paths.
quant_mode=--native
[ "$MODE" != --qemu ] || quant_mode=--qemu
run "$quant_mode" "$quant" --token-embedding-type q8_0 \
    --tensor-type 'blk\.0\.ffn_(gate|up|down)_exps\.weight=mxfp4' \
    --tensor-type 'blk\.1\.ffn_(gate|up)_exps\.weight=q4_K' \
    --tensor-type 'blk\.1\.ffn_down_exps\.weight=q4_0' \
    --tensor-type 'blk\.2\.ffn_(gate|up)_exps\.weight=iq4_nl' \
    --tensor-type 'blk\.2\.ffn_down_exps\.weight=iq4_xs' \
    --tensor-type 'blk\.3\.ffn_(gate|up|down)_exps\.weight=q6_K' \
    --tensor-type 'blk\.0\.ffn_gate_shexp\.weight=mxfp4' \
    --tensor-type 'blk\.0\.ffn_up_shexp\.weight=q4_K' \
    --tensor-type 'blk\.0\.ffn_down_shexp\.weight=q4_0' \
    --tensor-type 'blk\.1\.ffn_gate_shexp\.weight=iq4_nl' \
    --tensor-type 'blk\.1\.ffn_up_shexp\.weight=iq4_xs' \
    --tensor-type 'blk\.1\.ffn_down_shexp\.weight=q6_K' \
    "$SOURCE" "$UNPINNED" q8_0 1 > "$OUT/quantize.log" 2>&1 || {
        rc=$?; tail -10 "$OUT/quantize.log"; exit "$rc"
    }
if ! grep -Eq 'blk\.1\.ffn_down_shexp\.weight.*converting to +q6_K ' "$OUT/quantize.log"; then
    echo "Q6_K fixture override did not take effect; see $OUT/quantize.log" >&2
    exit 1
fi
# All tokens must hit a single expert, not just a random selection of the
# eight tiny experts. In particular n=5..16 exercises the per-expert GEMM
# dispatch boundary without exceeding the invariant token limit (task 075).
run "$quant_mode" "$test_exe" --pin-expert-zero "$UNPINNED" "$MODEL" > "$OUT/pin-router.log" 2>&1 || {
    rc=$?; tail -10 "$OUT/pin-router.log"; exit "$rc"
}
cat "$OUT/pin-router.log"

# Trace lines at process exit describe *executed kernels*, not merely model
# tensor types or allocation. Require all NUMA-aware routes to avoid a false
# PASS on a fixture that silently fell back to the plain layout.
require_kernel() {
    local log=$1 buft=$2 layout=$3 op=$4
    if ! grep -Eq "^numa-trace: +$buft +$layout +$op +[1-9][0-9]*" "$log"; then
        echo "missing executed kernel: $buft $layout $op ($log)" >&2
        return 1
    fi
}

failed=0
for nodes in 2 4; do
    log="$OUT/nodes-$nodes.log"
    echo "NUMA spec invariance: $nodes fake nodes, n=1..16, $MODE"
    if GGML_NUMA_FAKE_NODES=$nodes GGML_NUMA_TRACE=1 GGML_NUMA_REPACK=1 \
         GGML_NUMA_SHARD_EXPERTS=1 GGML_NUMA_REPL_EXPERTS=0 GGML_NUMA_REPL_MAX_MIB=4096 \
         GGML_BARRIER_FAKE_NODES=$nodes GGML_BARRIER=hier \
         run "$MODE" "$test_exe" -m "$MODEL" -t 2 --numa replicate --layer-inp 1,2,3 --n-max 16 --steps 16 --prompt 2 --one-batch \
         > "$log" 2>&1; then
        :
    else
        echo "oracle exit $? for $nodes fake nodes; see $log" >&2
        failed=1
    fi
    grep -E '^(NUMA replicate:|n=|PASS|FAIL|numa-trace: +CPU_.* +[0-9]+$)' "$log" || true
    for n in $(seq 1 16); do
        if ! grep -q "^n=$n: IDENTICAL " "$log"; then
            echo "missing identical logits for $nodes nodes, n=$n" >&2
            failed=1
        fi
    done
    for layout in mxfp4_r4_snb q8_0_r4_snb q4_K_r4_snb q4_0_r4_snb iq4_nl_r4_snb iq4_xs_r4_snb q6_K_r4_snb; do
        require_kernel "$log" CPU_NUMA_REPL_PACKED "$layout" MUL_MAT || failed=1
    done
    for layout in mxfp4_r4_snb q4_K_r4_snb q4_0_r4_snb iq4_nl_r4_snb iq4_xs_r4_snb q6_K_r4_snb; do
        require_kernel "$log" CPU_NUMA_SHARD "$layout" MUL_MAT_ID || failed=1
    done
    require_kernel "$log" CPU_NUMA_REPL_PACKED q8_0_r4_snb GET_ROWS || failed=1
    require_kernel "$log" CPU_NUMA_SHARD mxfp4_r4_snb SWIGLU_CLAMP || failed=1
done
exit "$failed"
