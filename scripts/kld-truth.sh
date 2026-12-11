#!/usr/bin/env bash
# kld-truth.sh - distance-to-truth check of two builds on a quantized model (task 050).
#
#   scripts/kld-truth.sh --ref-bin DIR --test-bin DIR --model FILE
#                        [--quantize-bin DIR] [--embd-type q8_0] [--text FILE]
#                        [--ctx 128] [--chunks 16] [--threads 1|2] [--tol 0.25]
#
# Why: on the random-weight tiny models a sub-ulp difference between two builds is amplified by every
# quantization step (q8_0 activations, q8_0 K/V cache) and by every discrete choice (MoE top-k routing,
# DSA/CSA indexer top-k) into a different "noise draw" of the same size as the quantization error itself.
# `kld.sh` SNB-vs-ref then measures the distance between two draws, which says nothing about which build
# is worse. This script measures each build's distance to the *truth* instead:
#
#   truth model : MODEL with every quantized weight dequantized to F32 (llama-quantize --allow-requantize
#                 ... F32); the token-embedding tables stay --embd-type (they are row gathers, exact
#                 either way, and the DSV4.1 Engram table must stay quantized). --embd-type must equal
#                 MODEL's token_embd type (q8_0 for the tiny q8_0 / mxfp4-moe models) or the truth
#                 model gets different embeddings.
#   truth run   : ref build, truth model, F32 K/V cache, no repack (-ctk f32 -ctv f32 -nr).
#   ref / test  : each build on MODEL with its default settings (q8_0 K/V cache, repack on, whatever env
#                 the caller sets, e.g. GGML_FA_PREFILL_SNB=0), KLD against the truth logits.
#
# Verdict: PASS when KLD(test, truth) <= KLD(ref, truth) * (1 + tol) + 1e-4, i.e. the test build is not
# farther from the exact model than the reference build. At ctx 128 x 16 chunks the two builds land within
# about +-10 % of each other on all tiny DSV4/DeepSeek2 models (docs in scripts/tiny-models/README.md).
# Wrap it in the run lock: bash scripts/oracle-run.sh -- bash scripts/kld-truth.sh ...
# Output: one summary block, tmp/kld-truth/<timestamp>/ (truth model + truth.bin, logs, result.json; tmp/ is
# gitignored, delete old runs yourself). Exit 0 pass, 1 fail, 2 usage.
set -u

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "kld-truth.sh: not in a git worktree"; exit 2; }
cd "$ROOT" || exit 2

REF_BIN=""; TEST_BIN=""; MODEL=""; QBIN=""; EMBD=q8_0
TEXT="scripts/tiny-models/kld-text.txt"; CTX=128; CHUNKS=16; THREADS=2; TOL=0.25

while [ $# -gt 0 ]; do
  case "$1" in
    --ref-bin)      REF_BIN=$2; shift 2 ;;
    --test-bin)     TEST_BIN=$2; shift 2 ;;
    --model)        MODEL=$2; shift 2 ;;
    --quantize-bin) QBIN=$2; shift 2 ;;
    --embd-type)    EMBD=$2; shift 2 ;;
    --text)         TEXT=$2; shift 2 ;;
    --ctx)          CTX=$2; shift 2 ;;
    --chunks)       CHUNKS=$2; shift 2 ;;
    --threads)      THREADS=$2; shift 2 ;;
    --tol)          TOL=$2; shift 2 ;;
    -h|--help)      sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "kld-truth.sh: unknown option '$1' (try --help)"; exit 2 ;;
  esac
done
[ -n "$REF_BIN" ] && [ -n "$TEST_BIN" ] && [ -n "$MODEL" ] || { echo "kld-truth.sh: --ref-bin, --test-bin, --model are required"; exit 2; }
[ -f "$MODEL" ] || { echo "kld-truth.sh: model not found: $MODEL"; exit 2; }
QBIN=${QBIN:-$TEST_BIN}

exe() { local n; for n in "$2" "$2.exe"; do [ -f "$1/$n" ] && { echo "$1/$n"; return 0; }; done; return 1; }
REF_EXE=$(exe "$REF_BIN" llama-perplexity)   || { echo "kld-truth.sh: no llama-perplexity in $REF_BIN"; exit 2; }
TEST_EXE=$(exe "$TEST_BIN" llama-perplexity) || { echo "kld-truth.sh: no llama-perplexity in $TEST_BIN"; exit 2; }
Q_EXE=$(exe "$QBIN" llama-quantize)          || { echo "kld-truth.sh: no llama-quantize in $QBIN (--quantize-bin)"; exit 2; }
PY=${PYTHON:-}; for c in python3 python; do [ -z "$PY" ] && command -v $c >/dev/null 2>&1 && PY=$c; done

TB=$(( THREADS > 2 ? 2 : THREADS ))
RUN_DIR="tmp/kld-truth/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$RUN_DIR"
TRUTH_MODEL="$RUN_DIR/$(basename "$MODEL" .gguf)-deq-f32.gguf"
BASE="$RUN_DIR/truth.bin"
COMMON=(-f "$TEXT" -c "$CTX" --chunks "$CHUNKS" -t "$THREADS" --threads-batch "$TB")

timeout 600 "$Q_EXE" --allow-requantize --token-embedding-type "$EMBD" "$MODEL" "$TRUTH_MODEL" F32 1 \
    > "$RUN_DIR/quantize.log" 2>&1 || { echo "kld-truth.sh: dequantizing to F32 failed, log: $RUN_DIR/quantize.log"; exit 1; }

timeout 1800 "$REF_EXE" -m "$TRUTH_MODEL" "${COMMON[@]}" -ctk f32 -ctv f32 -nr --save-all-logits "$BASE" \
    > "$RUN_DIR/truth.log" 2>&1 || { echo "kld-truth.sh: truth run failed, log: $RUN_DIR/truth.log"; tail -5 "$RUN_DIR/truth.log"; exit 1; }

for side in ref test; do
  if [ $side = ref ]; then e=$REF_EXE; else e=$TEST_EXE; fi
  timeout 1800 "$e" -m "$MODEL" "${COMMON[@]}" --kl-divergence --save-all-logits "$BASE" > "$RUN_DIR/$side.log" 2>&1 \
    || { echo "kld-truth.sh: $side run failed, log: $RUN_DIR/$side.log"; tail -5 "$RUN_DIR/$side.log"; exit 1; }
done

KT_DIR="$RUN_DIR" KT_TOL="$TOL" KT_MODEL="$MODEL" "$PY" - <<'PY'
import json, os, re
d = os.environ["KT_DIR"]; tol = float(os.environ["KT_TOL"])
def stats(side):
    s = open(os.path.join(d, side + ".log"), encoding="utf-8", errors="replace").read()
    g = lambda p: float(re.search(p, s).group(1))
    return {"mean_kld": g(r"Mean\s+KLD:\s*([-\d.eE+]+)"), "max_kld": g(r"Maximum KLD:\s*([-\d.eE+]+)"),
            "top1_pct": g(r"Same top p:\s*([-\d.eE+]+)")}
r = {"model": os.environ["KT_MODEL"], "ref": stats("ref"), "test": stats("test"), "tol": tol}
lim = r["ref"]["mean_kld"] * (1 + tol) + 1e-4
r["verdict"] = "pass" if r["test"]["mean_kld"] <= lim else "fail"
json.dump(r, open(os.path.join(d, "result.json"), "w"), indent=2)
print("-" * 64)
print("model         : %s" % r["model"])
for side in ("ref", "test"):
    x = r[side]
    print("%-4s -> truth : mean KLD %-9.6g max %-9.4g top-1 %.3f %%" % (side, x["mean_kld"], x["max_kld"], x["top1_pct"]))
print("ratio test/ref: %.3f (limit %.2f)" % (r["test"]["mean_kld"] / max(r["ref"]["mean_kld"], 1e-12), 1 + tol))
print("verdict       : %s" % r["verdict"].upper())
print("result        : %s" % os.path.join(d, "result.json"))
raise SystemExit(0 if r["verdict"] == "pass" else 1)
PY
