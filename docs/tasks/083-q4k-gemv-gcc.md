# 083 — Q4_K R4 GEMV: remove GCC's spills in the 4-column loop (same arithmetic)

M2 · kernel · branch `task/083-q4k-gemv-gcc` · Astra lane (user request 2026-12-11)

## Why
#45: on the target compiler (GCC 14 `-march=sandybridge`) the Q4_K R4 n = 4 GEMV spills — 459 cycles, load ports 430, p4 260 vs clang
384 — so the 4-column path (spec-decoding verify batches and multi-stream, #27/#30; GLM-5.3 MTP) runs ~16 % slower than it should.

## Work
Restructure the loop (live ranges, column grouping, explicit register blocking, scale unpack placement) so GCC does not spill, **without
changing the per-column arithmetic order** (bit-identical to today and to n = 1: batch invariance). Check MSVC too. uiCA + llvm-mca
before/after on GCC (Athlon `~/lavx-scratch/083/`, `nice -n 19`, delete when done) and MSVC.

## Oracle / proof
`test-q4k-repack` under SDE, bit-identical outputs vs main for n = 1..16, `test-spec-batch-invariance` + gate `numa-spec-invariance`.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
