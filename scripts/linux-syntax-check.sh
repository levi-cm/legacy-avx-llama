#!/usr/bin/env bash
# linux-syntax-check.sh - compile-check the Linux-only code paths from a Windows dev host (orchestrator, after #68).
#
# The Windows gate builds with MSVC, so code under `#ifdef __linux__` (mbind, MPOL_*, move_pages, sched_setaffinity, the
# NUMA planner's sysfs reads) is never compiled there. #62 + #63 broke the Linux build that way (issue #68) and only the
# field-kit rehearsal on the Athlon noticed. This runs `zig c++ -target x86_64-linux-gnu -march=sandybridge -fsyntax-only`
# over the ggml-cpu backend and every file that contains Linux-specific code. Syntax/semantic errors only, no codegen.
#
#   scripts/linux-syntax-check.sh [--zig PATH]      exit 0 = clean, 1 = errors, 2 = no zig (skip)

set -u
ZIG=${LAVX_ZIG:-C:/rust/zig/zig.exe}
[ "${1:-}" = "--zig" ] && ZIG=$2
command -v "$ZIG" >/dev/null 2>&1 || [ -x "$ZIG" ] || { echo "linux-syntax-check: no zig at $ZIG (skip)"; exit 2; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
CACHE="$ROOT/tmp/zig-linux-check-cache"
mkdir -p "$CACHE"
if command -v cygpath >/dev/null 2>&1; then CACHE=$(cygpath -w "$CACHE"); fi
export ZIG_LOCAL_CACHE_DIR="$CACHE" ZIG_GLOBAL_CACHE_DIR="$CACHE"

INC="-Iinclude -Isrc -Icommon -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -Ivendor -Itools/snb-tune"
FLAGS="-target x86_64-linux-gnu -march=sandybridge -mno-fma -mno-f16c -fsyntax-only -D_GNU_SOURCE -DGGML_USE_CPU_REPACK"

files=$(ls ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp ggml/src/ggml-cpu/arch/x86/*.c ggml/src/ggml-cpu/arch/x86/*.cpp 2>/dev/null
        grep -l -E "__linux__|MPOL_|mbind|sched_setaffinity|move_pages" src/*.cpp common/*.cpp tools/snb-tune/*.cpp 2>/dev/null)
fail=0; n=0
for f in $(echo "$files" | sort -u); do
    n=$((n + 1))
    case $f in *.c) std=-std=c11; drv=cc ;; *) std=-std=c++17; drv=c++ ;; esac
    # zig prints "failed to rename ..." after a successful -fsyntax-only (no object to move): not an error of the source
    out=$(timeout 600 "$ZIG" $drv $FLAGS $std $INC "$f" 2>&1 | grep -E "error:" | grep -v "failed to rename")
    if [ -n "$out" ]; then
        fail=$((fail + 1))
        echo "FAIL $f"; echo "$out" | head -5 | sed 's/^/    /'
    fi
done
rm -rf "$ROOT/tmp/zig-linux-check-cache"
echo "linux-syntax-check: $n files, $fail with errors"
[ "$fail" -eq 0 ]
