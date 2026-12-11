#!/usr/bin/env bash
# One multi-stream probe run (task 036): start a loopback llama-server, send the same 3 greedy
# prompts, stop the server again.
#
#   bash scripts/multistream-probe.sh <model.gguf> <seq1|seq3|par3> <n_predict> <port> <tag> [--sde]
#
#   seq1 = -np 1, requests one after another      (single-stream reference)
#   seq3 = -np 3, requests one after another      (3-slot layout, single-stream steps)
#   par3 = -np 3, all three requests at once      (2-3 sequences per decode step)
#
# Outputs: tmp/<tag>.server.log (server log), tmp/<tag>.json (the 3 completions + timings).
# Env:
#   EXTRA_ARGS="..."     extra llama-server arguments (appended, so they win over the defaults)
#   PROBE_NO_CTX=1       do not pass -c, let the server size the KV pool (e.g. --kv-unified-per-slot)
#   PROBE_NPROBS=N       ask for N alternatives per token (logprob comparison, see the research note)
#   PROBE_PROMPTS="a|b|c"  prompts to send instead of the default three
#
# Runs under scripts/oracle-run.sh (machine-wide run lock). The server binds 127.0.0.1 on <port>,
# is wrapped in `timeout`, and is killed here; `--sde` runs it under Intel SDE -snb (the ISA oracle).
# Rationale, results and the analysis of the traces: docs/research/multi-stream-serving.md.
set -u

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root" || exit 1

if [ $# -lt 5 ]; then
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi

model=$1
mode=$2
npred=$3
port=$4
tag=$5
shift 5
USE_SDE=0
[ "${1:-}" = "--sde" ] && USE_SDE=1

case "$mode" in
    seq1) slots=1; cmode=seq ;;
    seq3) slots=3; cmode=seq ;;
    par3) slots=3; cmode=par ;;
    *) echo "multistream-probe: mode must be seq1, seq3 or par3" >&2; exit 2 ;;
esac

bin="$root/.dev/build-snb/bin/llama-server.exe"
SDE='C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe'
log="$root/tmp/$tag.server.log"
mkdir -p "$root/tmp"

sargs=(-m "$model" --host 127.0.0.1 --port "$port" -np "$slots"
       -t 2 --threads-batch 2 -s 1 --temp 0 --top-k 1 -n "$npred" -b 512 -ub 512)
[ "${PROBE_NO_CTX:-0}" = 1 ] || sargs+=(-c $((slots * 512)))
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && sargs+=($EXTRA_ARGS)

prompts=()
if [ -n "${PROBE_PROMPTS:-}" ]; then
    IFS='|' read -r -a prompts <<<"$PROBE_PROMPTS"
fi

if [ "$USE_SDE" = 1 ]; then
    timeout 1500 "$SDE" -snb -- "$(cygpath -w "$bin")" "${sargs[@]}" >"$log" 2>&1 &
else
    timeout 1500 "$bin" "${sargs[@]}" >"$log" 2>&1 &
fi
srv=$!
trap 'kill $srv 2>/dev/null; wait $srv 2>/dev/null' EXIT INT TERM

rc=0
python "$root/scripts/multistream-probe.py" "$port" "$cmode" "$npred" "$root/tmp/$tag.json" \
    "${prompts[@]}" || rc=$?

kill $srv 2>/dev/null
wait $srv 2>/dev/null
trap - EXIT INT TERM
exit $rc
