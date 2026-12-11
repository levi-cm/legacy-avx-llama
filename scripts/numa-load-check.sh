#!/usr/bin/env bash
# Task 067: the metadata-only plan must match the allocations selected at real load.
# Task 076: + Engram/PLE table row-split by node (CPU_NUMA_ROWS), KV caches replicated per node
# (CPU_NUMA_KV) within the planned per-node KV reserve, logits byte-identical to NUMA off.
# Only accepts the small, generated model directory. Every execution uses the run-slot lock.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BIN=${1:-.dev/build-snb/bin/llama-perplexity.exe}
MODELS=${2:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/models/tiny}
OUT=tmp/numa-load-check
FIX=tools/snb-tune/tests/fixtures/profiles
mkdir -p "$OUT"

# 4/1 node profiles exercise the same metadata and compatibility probes as the live loader.
# 2/4 fake-node comparisons: explicit legacy cap restores #42's env-policy selection.
for arch in deepseek41 glm-dsa; do
    model="$MODELS/tiny-$arch-f32-mxfp4-moe.gguf"
    # NUMA off reference (task 076): same args without --numa replicate
    unset GGML_NUMA_FAKE_NODES GGML_NUMA_TRACE
    bash scripts/oracle-run.sh --timeout 300 -- "$BIN" -m "$model" -t 2 --threads-batch 2 --ctx-size 128 \
        --fit off --no-warmup --log-verbosity 4 --no-log-prefix --batch-size 128 --ubatch-size 128 \
        --no-tune-profile -f scripts/tiny-models/kld-text.txt --chunks 1 \
        --save-all-logits "$OUT/$arch-off.bin" > "$OUT/$arch-off.log" 2>&1
    for n in 1 2 4; do
        export GGML_NUMA_FAKE_NODES=$n GGML_NUMA_TRACE=1
        unset GGML_NUMA_REPL_MAX_MIB GGML_NUMA_REPL_EXPERTS GGML_NUMA_SHARD_EXPERTS GGML_NUMA_REPACK
        unset GGML_NUMA_ROWS GGML_NUMA_REPL_KV
        profile=(--no-tune-profile)
        case $n in
            1) profile=(--tune-profile "$FIX/single-1node-v1.json");;
            4) profile=(--tune-profile "$FIX/target-4node-v1.json");;
        esac
        stem="$OUT/$arch-n$n"
        args=(-m "$model" --numa replicate -t 2 --threads-batch 2 --ctx-size 128
              --fit off --no-warmup --log-verbosity 4 --no-log-prefix
              --batch-size 128 --ubatch-size 128 "${profile[@]}")
        bash scripts/oracle-run.sh --sde --timeout 300 -- "$BIN" "${args[@]}" --numa-plan-dry-run > "$stem.dry.log" 2>&1
        bash scripts/oracle-run.sh --timeout 300 -- "$BIN" "${args[@]}" -f scripts/tiny-models/kld-text.txt \
            --chunks 1 --save-all-logits "$stem.new.bin" > "$stem.new.log" 2>&1
        if grep -q "model buffer size =" "$stem.dry.log"; then
            echo "$stem: dry-run allocated a model buffer" >&2
            exit 1
        fi
        # The common logger is asynchronous; its prefix may precede a direct plan line.
        grep -oE 'numa-plan tensor: [^ ]+ [^ ]+( [0-9]+)+' "$stem.dry.log" | sort > "$stem.dry.plan"
        grep -oE 'numa-plan tensor: [^ ]+ [^ ]+( [0-9]+)+' "$stem.new.log" | sort > "$stem.new.plan"
        cmp "$stem.dry.plan" "$stem.new.plan"
        # Existing trace records actual placement for every initialized NUMA weight (KV replicas are not weights).
        awk '/^numa-plan tensor: CPU_NUMA_/ {print $3, $4}' "$stem.new.plan" | sort > "$stem.expected"
        awk '/numa-trace: CPU_NUMA_/ {for(i=1;i<=NF;i++) if($i=="numa-trace:"){if($(i+1)!="CPU_NUMA_KV") print $(i+1),$(i+2);break}}' "$stem.new.log" | sort > "$stem.actual"
        cmp "$stem.expected" "$stem.actual"
        # Task 076: the Engram/PLE table (DSV4.1) is row-split by node, never replicated or x1.
        if grep -q 'numa-plan tensor: [^ ]* per_layer_token_embd.weight' "$stem.new.plan"; then
            grep -q 'numa-plan tensor: CPU_NUMA_ROWS per_layer_token_embd.weight' "$stem.new.plan"
            grep -q 'numa-plan tensor: CPU_NUMA_ROWS per_layer_token_embd.weight' "$stem.dry.plan"
        elif [ "$arch" = deepseek41 ]; then
            echo "$stem: no Engram table in the plan" >&2
            exit 1
        fi
        # Task 076: KV caches replicated per node; the context re-checks the plan with its exact KV bytes.
        grep -q 'numa-trace: CPU_NUMA_KV' "$stem.new.log"
        grep -q "KV actual=[0-9]* bytes per node (CPU_NUMA_KV, x$n).*: fits" "$stem.new.log"
        cmp "$stem.new.bin" "$OUT/$arch-off.bin"
        if [ "$n" != 1 ]; then
            GGML_NUMA_REPL_MAX_MIB=4096 bash scripts/oracle-run.sh --timeout 300 -- "$BIN" "${args[@]}" \
                -f scripts/tiny-models/kld-text.txt --chunks 1 --save-all-logits "$stem.old.bin" > "$stem.old.log" 2>&1
            cmp "$stem.new.bin" "$stem.old.bin"
        fi
        echo "$arch fake $n: dry/live placement, NUMA trace, Engram rows, KV replicas, logits exact vs NUMA off (2/4: vs legacy cap)"
    done
done

# Task 076: a fixture where the weights + the load-time KV estimate fit, but weights + the exact KV copy
# per node do not, must be refused by the context before the KV caches are allocated.
log="$OUT/deepseek41-n4.new.log"
planned=$(grep -oE 'node [0-9]+: free=[0-9]+ budget=[0-9]+ planned=[0-9]+' "$log" | sed 's/.*planned=//' | sort -n | tail -1)
kv_line=$(grep -oE 'KV actual=[0-9]+ bytes per node .*load-time estimate=[0-9]+' "$log" | head -1)
kv_act=$(echo "$kv_line" | sed -E 's/KV actual=([0-9]+).*/\1/')
kv_est=$(echo "$kv_line" | sed -E 's/.*load-time estimate=([0-9]+)/\1/')
if [ -n "$planned" ] && [ -n "$kv_act" ] && [ -n "$kv_est" ] && [ "$kv_act" -gt "$kv_est" ]; then
    python - "$FIX/target-4node-v1.json" "$OUT/kv-tight.json" "$planned" "$kv_est" "$kv_act" <<'PY'
import json, sys
src, dst, planned, est, act = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
with open(src, encoding="utf-8") as f:
    p = json.load(f)
avail = planned + (est + act) // 2          # weights + estimate fit, weights + exact KV do not
mem = avail * 20 // 19 + 20                 # invert the 5 % margin (rounded up)
for n in p["topology"]["nodes"]:
    n["mem_bytes"] = mem
with open(dst, "w", encoding="utf-8") as f:
    json.dump(p, f)
PY
    export GGML_NUMA_FAKE_NODES=4 GGML_NUMA_TRACE=1
    if bash scripts/oracle-run.sh --timeout 120 -- "$BIN" -m "$MODELS/tiny-deepseek41-f32-mxfp4-moe.gguf" \
        --numa replicate --tune-profile "$OUT/kv-tight.json" -t 2 --threads-batch 2 --ctx-size 128 \
        --batch-size 128 --ubatch-size 128 --fit off --no-warmup --log-verbosity 4 --no-log-prefix \
        -f scripts/tiny-models/kld-text.txt --chunks 1 > "$OUT/kv-refusal.log" 2>&1; then
        echo "expected the context to refuse the KV caches" >&2
        exit 1
    fi
    grep -q "NUMA plan: the KV caches do not fit" "$OUT/kv-refusal.log"
    if grep -q "numa-trace: CPU_NUMA_KV" "$OUT/kv-refusal.log"; then
        echo "KV refusal happened after the caches were allocated" >&2
        exit 1
    fi
    echo "KV-tight fixture: load plan fits (estimate $kv_est), context refused exact KV $kv_act before allocating it"
else
    echo "KV-tight fixture skipped: exact KV ($kv_act) <= load-time estimate ($kv_est)"
fi

# A deliberately constrained fixture must refuse before any data mapping/allocation.
python - "$FIX/target-4node-v1.json" "$OUT/too-small.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    p = json.load(f)
for n in p["topology"]["nodes"]:
    n["mem_bytes"] = 1024
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(p, f)
PY
export GGML_NUMA_FAKE_NODES=4
if bash scripts/oracle-run.sh --timeout 60 -- "$BIN" -m "$MODELS/tiny-deepseek41-f32-mxfp4-moe.gguf" \
    --numa replicate --tune-profile "$OUT/too-small.json" -t 1 --threads-batch 1 \
    --ctx-size 128 --fit off --log-verbosity 4 > "$OUT/refusal.log" 2>&1; then
    echo "expected over-budget refusal" >&2
    exit 1
fi
grep -q "NUMA plan exceeds per-node free RAM budget" "$OUT/refusal.log"
if grep -q "model buffer size =" "$OUT/refusal.log"; then
    echo "over-budget load allocated a model buffer" >&2
    exit 1
fi
echo "over-budget fixture: rejected before weight allocation"
