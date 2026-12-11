#!/usr/bin/env bash
# Lossless check for speculative decoding (task 031): greedy llama-server output with speculation must be
# token-identical to the same server without it.
#
#   scripts/spec-lossless.sh [--sde] [--bin DIR] [--n N] [--prompt TEXT] [--out DIR] [--tag TAG]
#                            --model GGUF [--base "ARGS"] --case "NAME|ARGS" [--case ...]
#
# One server per run (baseline first, then every --case): `llama-server -m GGUF <base> <case args>`,
# 127.0.0.1, 1 slot, `-t 2 -tb 2` (D29), one /completion request with temperature 0, n_predict N,
# return_tokens, then the server is killed. --base is passed to every run (same KV/FA flags on both
# sides), --case only to its own run. --sde starts the server under Intel SDE -snb (ISA oracle).
# Exit 0 = every case token-identical to the baseline, 1 = a mismatch or a failed run, 2 = usage.
# Results: <out>/<tag>-<name>.json per run and a summary on stdout.
#
# Run it through the run lock: bash scripts/oracle-run.sh --timeout 3600 -- bash scripts/spec-lossless.sh ...
set -u
SDE='C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe'
ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
BIN="$ROOT/.dev/build-snb/bin"
N=256
OUT="$ROOT/tmp/spec-lossless"
TAG=run
USE_SDE=0
MODEL=""
BASE=""
PROMPT='Once upon a time there was a little robot. The little robot liked to count: one, two, three, four, five, one, two, three, four, five, one, two, three'
CASES=()
while [ $# -gt 0 ]; do
  case $1 in
    --sde) USE_SDE=1; shift ;;
    --bin) BIN=$2; shift 2 ;;
    --n) N=$2; shift 2 ;;
    --prompt) PROMPT=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --base) BASE=$2; shift 2 ;;
    --case) CASES+=("$2"); shift 2 ;;
    *) echo "spec-lossless: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] && [ ${#CASES[@]} -gt 0 ] || { sed -n '2,15p' "$0"; exit 2; }
mkdir -p "$OUT"
PY=$(command -v python || command -v python3)

SERVER="$BIN/llama-server.exe"
[ -x "$SERVER" ] || SERVER="$BIN/llama-server"
PORT=$(( 18000 + ($$ % 2000) ))
WAIT=$([ "$USE_SDE" = 1 ] && echo 900 || echo 120)

SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ]; then
    local wp
    wp=$(cat "/proc/$SRV_PID/winpid" 2>/dev/null || true)
    [ -n "$wp" ] && taskkill //F //T //PID "$wp" >/dev/null 2>&1
    kill "$SRV_PID" 2>/dev/null
    wait "$SRV_PID" 2>/dev/null
    SRV_PID=""
  fi
}
trap cleanup EXIT INT TERM

# run_one NAME ARGS -> writes $OUT/$TAG-NAME.json, returns 0 on a completed request
run_one() {
  local name=$1 args=$2 log="$OUT/$TAG-$1.log" json="$OUT/$TAG-$1.json"
  local prog="$SERVER"
  # shellcheck disable=SC2086
  if [ "$USE_SDE" = 1 ]; then
    "$SDE" -snb -- "$(cygpath -w "$(realpath "$SERVER")")" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
      -np 1 -t 2 -tb 2 --no-webui $BASE $args > "$log" 2>&1 &
  else
    "$prog" -m "$MODEL" --host 127.0.0.1 --port "$PORT" -np 1 -t 2 -tb 2 --no-webui $BASE $args > "$log" 2>&1 &
  fi
  SRV_PID=$!
  local t=0
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "  $name: server exited during startup (log $log)"; tail -5 "$log" | sed 's/^/    /'; SRV_PID=""; return 1
    fi
    t=$((t + 1)); [ $t -ge "$WAIT" ] && { echo "  $name: server not ready after ${WAIT}s"; cleanup; return 1; }
    sleep 1
  done
  local body
  body=$("$PY" -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": int(sys.argv[2]),
    "temperature": 0.0, "top_k": 1, "seed": 1, "return_tokens": True, "cache_prompt": False, "ignore_eos": True}))' \
    "$PROMPT" "$N")
  curl -sf -m 3000 -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$PORT/completion" > "$json"
  local rc=$?
  cleanup
  [ $rc -eq 0 ] || { echo "  $name: request failed (curl $rc, log $log)"; tail -5 "$log" | sed 's/^/    /'; return 1; }
  return 0
}

FAIL=0
echo "spec-lossless: model $(basename "$MODEL"), n=$N, sde=$USE_SDE, base args: $BASE"
run_one base "" || exit 1
for c in "${CASES[@]}"; do
  name=${c%%|*}; args=${c#*|}
  if ! run_one "$name" "$args"; then FAIL=1; continue; fi
  "$PY" - "$OUT/$TAG-base.json" "$OUT/$TAG-$name.json" "$name" "$args" <<'EOF' || FAIL=1
import json, sys
base, spec = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
name, args = sys.argv[3], sys.argv[4]
tb, ts = base.get("tokens", []), spec.get("tokens", [])
t = spec.get("timings", {})
dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
acc = f"{da}/{dn} = {100.0 * da / dn:.1f} %" if dn else "no drafts"
if tb == ts and len(tb) > 0:
    print(f"  {name:<24} IDENTICAL  {len(ts)} tokens, drafts accepted {acc}   [{args}]")
    sys.exit(0)
first = next((i for i, (a, b) in enumerate(zip(tb, ts)) if a != b), min(len(tb), len(ts)))
print(f"  {name:<24} MISMATCH   base {len(tb)} vs spec {len(ts)} tokens, first diff at {first}, drafts {acc}   [{args}]")
sys.exit(1)
EOF
done
[ $FAIL = 0 ] && echo "spec-lossless: PASS" || echo "spec-lossless: FAIL"
exit $FAIL
