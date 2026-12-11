#!/usr/bin/env bash
# SNB-flag MSVC build on PCAlina (Windows, Git Bash), with a machine-wide build slot lock.
#
#   scripts/snb-build.sh [BUILD_DIR] [TARGET...]
#
# BUILD_DIR defaults to .dev/build-snb-msvc (relative to the repo/worktree root).
# Targets default to: test-backend-ops test-quantize-fns llama-cli llama-bench llama-server
#
# PCAlina rule (D35, 2026-12-11): at most ONE compile at a time, -j4. This script takes one of
# SNB_BUILD_SLOTS (default 1) slots (atomic mkdir under $SNB_SLOT_ROOT) and waits until one is free.
# Slots older than SNB_SLOT_STALE_MIN minutes (default 60) are treated as stale and removed.
# Older copies of this script (lane worktrees) loop over slot1..slot2: the orchestrator keeps a plain
# FILE named slot2 in the slot root, which they can neither take (mkdir fails) nor expire (not a dir).
# SNB_BUILD_PROFILE=ref builds the scalar/SSE2 reference (GGML_AVX=OFF, GGML_SSE42=OFF) for KLD baselines.
# Extra cmake args: SNB_CMAKE_ARGS="-DFOO=ON ...".
# Exit codes: 0 ok, 2 configure failed, 3 build failed, 4 no slot within SNB_SLOT_WAIT_MIN,
#             5 not enough free disk (C: below SNB_MIN_FREE_GB, default 30; PCAlina once ran to 0 bytes free).
set -u

ROOT=$(git rev-parse --show-toplevel) || exit 1
cd "$ROOT" || exit 1

# Disk guard (planning thread, 2026-12-11): refuse to start a build when the drive is nearly full.
MIN_FREE_GB=${SNB_MIN_FREE_GB:-30}
# Available is the 3rd field from the end (the filesystem name can contain spaces, e.g. "C:/Program Files/Git")
free_gb=$(df -Pk "$ROOT" 2>/dev/null | awk 'NR == 2 { printf "%d", $(NF-2) / 1048576 }')
if [ -n "$free_gb" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "snb-build: only ${free_gb} GB free on the build drive (need ${MIN_FREE_GB} GB; SNB_MIN_FREE_GB overrides)."
  echo "snb-build: free space first: delete .dev/build-* and tmp/ of finished lane worktrees (scripts/lane-cleanup.sh)."
  exit 5
fi
BUILD_DIR=${1:-.dev/build-snb-msvc}
shift || true
TARGETS=${*:-test-backend-ops test-quantize-fns llama-cli llama-bench llama-server}
JOBS=${SNB_JOBS:-4}
SLOT_ROOT=${SNB_SLOT_ROOT:-C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/build-slots}
NSLOTS=${SNB_BUILD_SLOTS:-1}
STALE_MIN=${SNB_SLOT_STALE_MIN:-60}
WAIT_MIN=${SNB_SLOT_WAIT_MIN:-90}
PROFILE=${SNB_BUILD_PROFILE:-snb}
case $PROFILE in
  snb) ISA_FLAGS="-DGGML_AVX=ON -DGGML_SSE42=ON" ;;
  ref) ISA_FLAGS="-DGGML_AVX=OFF -DGGML_SSE42=OFF" ;;
  *) echo "snb-build: unknown SNB_BUILD_PROFILE=$PROFILE (snb|ref)"; exit 1 ;;
esac
EXTRA=${SNB_CMAKE_ARGS:-}
VCVARS='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'

mkdir -p "$SLOT_ROOT" "$BUILD_DIR"
SLOT=""
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
while [ -z "$SLOT" ]; do
  for s in $(seq 1 "$NSLOTS"); do
    d="$SLOT_ROOT/slot$s"
    if [ -d "$d" ] && [ -n "$(find "$d" -maxdepth 0 -mmin +"$STALE_MIN" 2>/dev/null)" ]; then
      echo "snb-build: removing stale slot $d ($(cat "$d/owner" 2>/dev/null))"
      rm -rf "$d"
    fi
    if mkdir "$d" 2>/dev/null; then
      SLOT=$d
      echo "$ROOT $BUILD_DIR $(date -Iseconds)" > "$d/owner"
      break
    fi
  done
  if [ -z "$SLOT" ]; then
    [ "$(date +%s)" -ge "$deadline" ] && { echo "snb-build: no free build slot after ${WAIT_MIN} min"; exit 4; }
    echo "snb-build: all $NSLOTS build slot(s) busy, waiting 30 s ($(cat "$SLOT_ROOT"/slot*/owner 2>/dev/null | tr '\n' ';'))"
    sleep 30
  fi
done
trap 'rm -rf "$SLOT"' EXIT INT TERM
echo "snb-build: got $SLOT (profile $PROFILE)"

WIN_ROOT=$(cygpath -w "$ROOT")
CMD_FILE="$BUILD_DIR/snb-build.cmd"
cat > "$CMD_FILE" <<EOF
@echo off
call "$VCVARS" >nul || exit /b 1
cd /d "$WIN_ROOT"
cmake -S . -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF $ISA_FLAGS -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX512=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON $EXTRA > "$BUILD_DIR\\configure.log" 2>&1 || exit /b 2
cmake --build "$BUILD_DIR" -j $JOBS --target $TARGETS > "$BUILD_DIR\\build.log" 2>&1 || exit /b 3
exit /b 0
EOF
cmd //c "$(cygpath -w "$CMD_FILE")"
rc=$?
case $rc in
  0) echo "snb-build: OK -> $BUILD_DIR/bin" ;;
  2) echo "snb-build: CONFIGURE FAILED"; tail -40 "$BUILD_DIR/configure.log" ;;
  *) echo "snb-build: BUILD FAILED (rc=$rc)"; grep -n -E "error|FAILED" "$BUILD_DIR/build.log" | head -40 ;;
esac
exit $rc
