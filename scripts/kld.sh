#!/usr/bin/env bash
# kld.sh - KL-divergence / top-1 agreement check of a test build against a reference build.
#
#   scripts/kld.sh --ref-bin DIR --test-bin DIR --model FILE
#                  [--text FILE] [--ctx 128] [--chunks 4]
#                  [--oracle none|sde] [--mode numerics|bitexact|custom]
#                  [--max-mean-kld X] [--min-top1 Y] [--threads 1|2] [--keep] [--quiet]
#
# How it works
#   ref  run: llama-perplexity ... --save-all-logits <base>   (writes the reference log-probs)
#   test run: llama-perplexity ... --kl-divergence --save-all-logits <base>
#             (re-evaluates the same tokens on the same weights and compares against <base>)
#   The test run is the one --oracle wraps in Intel SDE -snb. Both runs use -t <threads> and
#   --threads-batch <= 2 (D29). Perplexity only reports statistics for >= 100 predicted tokens,
#   i.e. chunks*(ctx-1-ctx/2) >= 100: 4 chunks at ctx 128 is the smallest useful run.
#
# Thresholds (defaults, both overridable)
#   --mode bitexact : changes that must not alter numerics at all -> identical PPL, top-1 == 100 %, KLD within
#                     llama-perplexity's 16-bit log-prob storage floor (|mean| <= 2e-6, max <= 1e-4)
#   --mode numerics : the default gate: same ISA/vector path, changed kernel -> mean KLD <= 1e-4,
#                     top-1 >= 99 %. This is the budget for "PR build vs baseline SNB build".
#   --mode cross-isa: A/B of two *different* ISA paths, e.g. SNB build vs the scalar reference
#                     build on a quantized model -> mean KLD <= 0.01, top-1 >= 90 %
#                     (measured floor: F32/F16 weights are bit-identical, <= 1e-5 KLD, 100 % top-1;
#                      quantized weights differ per-ISA in activation quantization and integer
#                      reduction order, 1e-3..2e-1 on random-weight tiny models, 3e-3 on a real
#                      Q8_0 model - see scripts/tiny-models/README.md for the measured table)
#   --mode custom   : only --max-mean-kld/--min-top1 apply
#
# KV cache: both runs use llama-perplexity's defaults, i.e. a q8_0 K/V cache since #5 (set
# LLAMA_ARG_CACHE_TYPE_K/V=f16 to reproduce the pre-#5 numbers). On quantized random-weight models an
# SNB-vs-scalar KLD measures the distance between two noise draws, not which build is worse: use
# scripts/kld-truth.sh (each build's KLD against an F32 truth run) for that question (task 050).
#
# Reference build
#   scalar/SSE2 reference of the same tree:
#       SNB_BUILD_PROFILE=ref bash scripts/snb-build.sh .dev/build-ref llama-perplexity
#   instead of your own build (A/B of a PR), point --ref-bin at a build of main:
#       git worktree add /tmp/main-wt origin/main && cd /tmp/main-wt
#       bash scripts/snb-build.sh .dev/build-snb llama-perplexity
#       cd - && scripts/kld.sh --ref-bin /tmp/main-wt/.dev/build-snb/bin --test-bin .dev/build-snb/bin ...
#   (any DIR holding llama-perplexity works, including .dev/build-snb-msvc/bin of the main checkout).
#
# Output
#   one summary block on stdout, tmp/kld/<timestamp>/result.json (+ base.bin and both run logs).
#   Exit 0 = pass, 1 = threshold exceeded or a run failed, 2 = usage error.
set -u

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "kld.sh: not in a git worktree"; exit 2; }
cd "$ROOT" || exit 2

REF_BIN=""; TEST_BIN=""; MODEL=""
TEXT="scripts/tiny-models/kld-text.txt"
CTX=128; CHUNKS=4
ORACLE="none"; MODE="numerics"
MAX_KLD=""; MIN_TOP1=""
THREADS=1; KEEP=0; QUIET=0
SDE_DEFAULT="C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe"

usage() { sed -n '2,46p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --ref-bin)      REF_BIN=$2; shift 2 ;;
    --test-bin)     TEST_BIN=$2; shift 2 ;;
    --model)        MODEL=$2; shift 2 ;;
    --text)         TEXT=$2; shift 2 ;;
    --ctx)          CTX=$2; shift 2 ;;
    --chunks)       CHUNKS=$2; shift 2 ;;
    --oracle)       ORACLE=$2; shift 2 ;;
    --mode)         MODE=$2; shift 2 ;;
    --max-mean-kld) MAX_KLD=$2; shift 2 ;;
    --min-top1)     MIN_TOP1=$2; shift 2 ;;
    --threads)      THREADS=$2; shift 2 ;;
    --keep)         KEEP=1; shift ;;
    --quiet)        QUIET=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *) echo "kld.sh: unknown option '$1' (try --help)"; exit 2 ;;
  esac
done

[ -n "$REF_BIN" ]  || { echo "kld.sh: --ref-bin is required"; exit 2; }
[ -n "$TEST_BIN" ] || { echo "kld.sh: --test-bin is required"; exit 2; }
[ -n "$MODEL" ]    || { echo "kld.sh: --model is required"; exit 2; }
[ -f "$TEXT" ]     || { echo "kld.sh: text file not found: $TEXT"; exit 2; }
[ -f "$MODEL" ]    || { echo "kld.sh: model file not found: $MODEL"; exit 2; }

PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys,json,re' >/dev/null 2>&1; then PY=$cand; break; fi
  done
fi
[ -n "$PY" ] || { echo "kld.sh: no python3/python with json available (set \$PYTHON)"; exit 2; }

exe_of() {
  local dir=$1 name
  for name in llama-perplexity llama-perplexity.exe; do
    if [ -f "$dir/$name" ]; then echo "$dir/$name"; return 0; fi
  done
  return 1
}
REF_EXE=$(exe_of "$REF_BIN")   || { echo "kld.sh: no llama-perplexity in --ref-bin=$REF_BIN"; exit 2; }
TEST_EXE=$(exe_of "$TEST_BIN") || { echo "kld.sh: no llama-perplexity in --test-bin=$TEST_BIN"; exit 2; }

case "$ORACLE" in none|sde) ;; *) echo "kld.sh: --oracle must be none|sde"; exit 2 ;; esac
SDE=${SDE:-$SDE_DEFAULT}
if [ "$ORACLE" = "sde" ] && [ ! -f "$SDE" ]; then
  echo "kld.sh: SDE not found: $SDE (set \$SDE)"; exit 2
fi

case "$MODE" in
  bitexact) : "${MAX_KLD:=2e-6}"; : "${MIN_TOP1:=100}" ;;
  numerics) : "${MAX_KLD:=1e-4}"; : "${MIN_TOP1:=99}"  ;;
  cross-isa) : "${MAX_KLD:=1e-2}"; : "${MIN_TOP1:=90}"  ;;
  custom)   : "${MAX_KLD:=1e-4}"; : "${MIN_TOP1:=99}"  ;;
  *) echo "kld.sh: --mode must be numerics|bitexact|cross-isa|custom"; exit 2 ;;
esac

TS=$(date +%Y%m%d-%H%M%S)
RUN_DIR="tmp/kld/$TS"
mkdir -p "$RUN_DIR"
BASE="$RUN_DIR/base.bin"
REF_LOG="$RUN_DIR/ref.log"
TEST_LOG="$RUN_DIR/test.log"
RAW="$RUN_DIR/raw.json"
TB=$(( THREADS > 2 ? 2 : THREADS ))

abs() { case "$1" in /*|[A-Za-z]:[\\/]*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
# SDE is a Windows program: it needs Windows paths for the program and its arguments
winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }
MODEL_ABS=$(abs "$MODEL"); TEXT_ABS=$(abs "$TEXT")

[ "$QUIET" = 1 ] || {
  echo "kld.sh: model  = $MODEL"
  echo "kld.sh: ref    = $REF_EXE"
  echo "kld.sh: test   = $TEST_EXE"
  echo "kld.sh: oracle=$ORACLE ctx=$CTX chunks=$CHUNKS threads=$THREADS threads-batch=$TB mode=$MODE"
}

t0=$(date +%s)
timeout 1800 "$REF_EXE" -m "$MODEL_ABS" -f "$TEXT_ABS" -c "$CTX" --chunks "$CHUNKS" \
    -t "$THREADS" --threads-batch "$TB" --save-all-logits "$BASE" > "$REF_LOG" 2>&1
REF_RC=$?
t1=$(date +%s); REF_SEC=$(( t1 - t0 ))
if [ $REF_RC -ne 0 ] || [ ! -s "$BASE" ]; then
  echo "kld.sh: reference run FAILED (rc=$REF_RC), log: $REF_LOG"
  tail -20 "$REF_LOG"
  printf '{"verdict":"fail","stage":"ref","rc":%s}\n' "$REF_RC" > "$RUN_DIR/result.json"
  exit 1
fi

t1=$(date +%s)
if [ "$ORACLE" = "sde" ]; then
  timeout 3600 "$SDE" -snb -- "$(winpath "$TEST_EXE")" -m "$(winpath "$MODEL_ABS")" \
      -f "$(winpath "$TEXT_ABS")" -c "$CTX" --chunks "$CHUNKS" -t "$THREADS" --threads-batch "$TB" \
      --kl-divergence --save-all-logits "$(winpath "$(abs "$BASE")")" > "$TEST_LOG" 2>&1
else
  timeout 1800 "$TEST_EXE" -m "$MODEL_ABS" -f "$TEXT_ABS" -c "$CTX" --chunks "$CHUNKS" \
      -t "$THREADS" --threads-batch "$TB" --kl-divergence --save-all-logits "$BASE" > "$TEST_LOG" 2>&1
fi
TEST_RC=$?
t2=$(date +%s); TEST_SEC=$(( t2 - t1 ))
if [ $TEST_RC -ne 0 ]; then
  echo "kld.sh: test run FAILED (rc=$TEST_RC, oracle=$ORACLE), log: $TEST_LOG"
  tail -20 "$TEST_LOG"
  printf '{"verdict":"fail","stage":"test","rc":%s,"oracle":"%s"}\n' "$TEST_RC" "$ORACLE" > "$RUN_DIR/result.json"
  exit 1
fi

KLD_RAW_REF="$REF_LOG" KLD_RAW_TEST="$TEST_LOG" KLD_RAW_OUT="$RAW" \
KLD_MODE="$MODE" KLD_MAXKLD="$MAX_KLD" KLD_MINTOP="$MIN_TOP1" \
"$PY" - <<'PY' || { echo "kld.sh: could not parse KLD statistics (too few tokens?)"; tail -20 "$TEST_LOG"; exit 1; }
import json, os, re
test = open(os.environ["KLD_RAW_TEST"], encoding="utf-8", errors="replace").read()
ref = open(os.environ["KLD_RAW_REF"], encoding="utf-8", errors="replace").read()
def grab(pat, s):
    m = re.search(pat, s)
    return float(m.group(1)) if m else None
mean = grab(r"Mean\s+KLD:\s*([-\d.eE+]+)", test)
top1 = grab(r"Same top p:\s*([-\d.eE+]+)", test)
if mean is None or top1 is None:
    raise SystemExit(1)
res = {
    "kld": {
        "mean": mean,
        "max": grab(r"Maximum KLD:\s*([-\d.eE+]+)", test),
        "p999": grab(r"99\.9%\s+KLD:\s*([-\d.eE+]+)", test),
        "median": grab(r"Median\s+KLD:\s*([-\d.eE+]+)", test),
        "top1_pct": top1,
    },
    "ppl": {
        "ref": grab(r"Final estimate: PPL = ([-\d.eE+]+)", ref),
        "test": grab(r"Mean PPL\(Q\)\s*:\s*([-\d.eE+]+)", test),
        "base": grab(r"Mean PPL\(base\)\s*:\s*([-\d.eE+]+)", test),
    },
    "mode": os.environ["KLD_MODE"],
    "thresholds": {
        "max_mean_kld": float(os.environ["KLD_MAXKLD"]),
        "min_top1_pct": float(os.environ["KLD_MINTOP"]),
    },
}
budget = res["thresholds"]
ok = (mean <= budget["max_mean_kld"] + 1e-12) and (top1 >= budget["min_top1_pct"] - 1e-9)
if res["mode"] == "bitexact":
    # llama-perplexity stores the reference log-probs in a compressed 16-bit form, so even identical runs
    # report |mean KLD| ~1e-6 and max ~4e-5 (measured: ref vs ref on the same binary -> -1e-06 / 3.5e-05).
    # Bit-exact therefore = identical PPL (the full-precision value the test run recomputes) + 100 % top-1
    # + KLD inside that storage floor.
    pr, pt = res["ppl"]["ref"], res["ppl"]["test"]
    ppl_same = pr is not None and pt is not None and abs(pr - pt) <= 1e-9 * max(abs(pr), 1.0)
    kmax = res["kld"]["max"] if res["kld"]["max"] is not None else 0.0
    ok = ppl_same and top1 >= 100.0 - 1e-9 and abs(mean) <= 2e-6 and kmax <= 1e-4
res["verdict"] = "pass" if ok else "fail"
json.dump(res, open(os.environ["KLD_RAW_OUT"], "w", encoding="utf-8"), indent=2)
PY

KLD_TS="$TS" KLD_RUN_DIR="$RUN_DIR" KLD_RAW="$RAW" KLD_MODEL="$MODEL_ABS" KLD_MODEL_SHA="$MODEL" \
KLD_TEXT="$TEXT_ABS" KLD_REF_BIN="$REF_BIN" KLD_TEST_BIN="$TEST_BIN" KLD_REF_EXE="$REF_EXE" \
KLD_TEST_EXE="$TEST_EXE" KLD_ORACLE="$ORACLE" KLD_CTX="$CTX" KLD_CHUNKS="$CHUNKS" \
KLD_THREADS="$THREADS" KLD_REF_SEC="$REF_SEC" KLD_TEST_SEC="$TEST_SEC" \
KLD_REF_LOG="$REF_LOG" KLD_TEST_LOG="$TEST_LOG" \
"$PY" - <<'PY'
import hashlib, json, os
e = os.environ
r = json.load(open(e["KLD_RAW"], encoding="utf-8"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
r.update({
    "timestamp": e["KLD_TS"],
    "model": e["KLD_MODEL"],
    "model_sha256": sha(e["KLD_MODEL"]),
    "text": e["KLD_TEXT"],
    "text_sha256": sha(e["KLD_TEXT"]),
    "ref_bin": e["KLD_REF_BIN"], "test_bin": e["KLD_TEST_BIN"],
    "ref_exe": e["KLD_REF_EXE"], "test_exe": e["KLD_TEST_EXE"],
    "oracle": e["KLD_ORACLE"],
    "ctx": int(e["KLD_CTX"]), "chunks": int(e["KLD_CHUNKS"]), "threads": int(e["KLD_THREADS"]),
    "ref_seconds": int(e["KLD_REF_SEC"]), "test_seconds": int(e["KLD_TEST_SEC"]),
    "ref_log": e["KLD_REF_LOG"], "test_log": e["KLD_TEST_LOG"],
})
out = os.path.join(e["KLD_RUN_DIR"], "result.json")
json.dump(r, open(out, "w", encoding="utf-8"), indent=2)
k, p, t = r["kld"], r["ppl"], r["thresholds"]
print("-" * 64)
print("model      : %s" % r["model"])
print("mode/oracle: %s / %s  ctx=%d chunks=%d  %ss ref, %ss test" % (
    r["mode"], r["oracle"], r["ctx"], r["chunks"], r["ref_seconds"], r["test_seconds"]))
print("PPL        : ref %s  test %s  (test base %s)" % (p["ref"], p["test"], p["base"]))
print("KLD        : mean %-10.6g max %-10.6g 99.9%% %-10.6g" % (k["mean"], k["max"], k["p999"]))
print("top-1 same : %.3f %%  (min %.1f %%)" % (k["top1_pct"], t["min_top1_pct"]))
print("KLD budget : mean <= %g" % t["max_mean_kld"])
print("verdict    : %s" % r["verdict"].upper())
print("result     : %s" % out.replace(os.sep, "/"))
PY
RC=$?
[ $RC -ne 0 ] && { echo "kld.sh: failed to write result.json"; exit 1; }

[ "$KEEP" = 1 ] || rm -f "$BASE"
VERDICT=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["verdict"])' "$RUN_DIR/result.json")
[ "$VERDICT" = "pass" ] && exit 0 || exit 1
