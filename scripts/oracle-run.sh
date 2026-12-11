#!/usr/bin/env bash
# Run one test / oracle / model command on PCAlina under a machine-wide run-slot lock.
#
#   scripts/oracle-run.sh [--sde] [--timeout SEC] -- <prog> [args...]
#
# --sde wraps the command in Intel SDE -snb (the ISA oracle). Default timeout 1800 s.
# At most SNB_RUN_SLOTS (default 2, D35: 1 compile x 4 + 2 runs x 1-2 threads <= ~8 of 12 cores) commands
# run at once across all lanes; others wait. Older copies of this script default to 4 slots: the
# orchestrator keeps plain FILES named slot3 and slot4 in the slot root, which they can neither take nor
# expire. Do not point SNB_RUN_SLOT_ROOT at a private directory to get around the shared limit.
# Slots older than SNB_RUN_STALE_MIN (default 120) minutes are treated as stale.
# Exit code = the command's exit code (124 = timeout), 4 = no slot within SNB_RUN_WAIT_MIN (default 120).
set -u
SDE='C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe'
SLOT_ROOT=${SNB_RUN_SLOT_ROOT:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/run-slots}
N=${SNB_RUN_SLOTS:-2}
STALE_MIN=${SNB_RUN_STALE_MIN:-120}
WAIT_MIN=${SNB_RUN_WAIT_MIN:-120}
USE_SDE=0
TMO=1800
while [ $# -gt 0 ]; do
  case $1 in
    --sde) USE_SDE=1; shift ;;
    --timeout) TMO=$2; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { echo "usage: $0 [--sde] [--timeout SEC] -- <prog> [args...]"; exit 2; }

mkdir -p "$SLOT_ROOT"
SLOT=""
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while [ -z "$SLOT" ]; do
  for s in $(seq 1 "$N"); do
    d="$SLOT_ROOT/slot$s"
    if [ -d "$d" ] && [ -n "$(find "$d" -maxdepth 0 -mmin +"$STALE_MIN" 2>/dev/null)" ]; then
      rm -rf "$d"
    fi
    if mkdir "$d" 2>/dev/null; then
      SLOT=$d
      echo "$(pwd) $1 $(date -Iseconds)" > "$d/owner"
      break
    fi
  done
  if [ -z "$SLOT" ]; then
    [ "$(date +%s)" -ge "$deadline" ] && { echo "oracle-run: no free run slot after ${WAIT_MIN} min" >&2; exit 4; }
    sleep 15
  fi
done
trap 'rm -rf "$SLOT"' EXIT INT TERM

if [ "$USE_SDE" = 1 ]; then
  # SDE's launcher needs a Windows path for the program
  prog=$1; shift
  [ -e "$prog" ] && prog=$(cygpath -w "$(realpath "$prog")")
  timeout "$TMO" "$SDE" -snb -- "$prog" "$@"
else
  timeout "$TMO" "$@"
fi
