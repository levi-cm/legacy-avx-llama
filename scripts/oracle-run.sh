#!/usr/bin/env bash
# Run one test / oracle / model command on PCAlina under a machine-wide run-slot lock.
#
#   scripts/oracle-run.sh [--sde] [--timeout SEC] -- <prog> [args...]
#
# --sde wraps the command in Intel SDE -snb (the ISA oracle). Default timeout 1800 s.
# At most SNB_RUN_SLOTS (default 4) commands run at once across all lanes; others wait.
# Slots older than SNB_RUN_STALE_MIN (default 120) minutes are treated as stale.
# Exit code = the command's exit code (124 = timeout), 4 = no slot within SNB_RUN_WAIT_MIN (default 120),
# or 130 if SNB_RUN_CANCEL_FILE appears while waiting for a slot.
set -u
SDE='C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe'
SLOT_ROOT=${SNB_RUN_SLOT_ROOT:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/run-slots}
N=${SNB_RUN_SLOTS:-4}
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
trap '[ -z "$SLOT" ] || rm -rf "$SLOT"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cancelled() {
  [ -n "${SNB_RUN_CANCEL_FILE:-}" ] && [ -e "$SNB_RUN_CANCEL_FILE" ]
}
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while [ -z "$SLOT" ]; do
  cancelled && exit 130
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
cancelled && exit 130

if [ "$USE_SDE" = 1 ]; then
  # SDE's launcher needs a Windows path for the program
  prog=$1; shift
  [ -e "$prog" ] && prog=$(cygpath -w "$(realpath "$prog")")
  timeout -k 15 "$TMO" "$SDE" -snb -- "$prog" "$@"
else
  timeout -k 15 "$TMO" "$@"
fi
