# 096 — MXFP4 R4 GEMV/GEMM: check and remove GCC spills on the target compiler (same arithmetic)

M2 · kernel · branch `task/096-mxfp4-gemv-gcc` · Sol lane (user request 2026-12-11)

## Why
DSV4.1's routed experts (≈ 1/3 of its token bytes) run the MXFP4 R4 kernels (#8 GEMV, #21 GEMM, #17 fused gate/up). #45 measured them
with GCC 14 `-march=sandybridge` (the target compiler): n = 1 margin 2.94, n = 4 0.95 (compute-limited → spec-decoding verify batches).
Task 083 found GCC spilling heavily in the analogous Q4_K loop. Nobody checked the MXFP4 loops' spills / load-port pressure.

## Work
Extract the GCC hot loops (n = 1, 2, 4 GEMV; the 8-column GEMM; the fused gate/up path) on the Athlon (`~/lavx-scratch/096/`,
`nice -n 19`, delete when done), count stack stores/loads, uiCA + llvm-mca. If GCC spills, restructure (live ranges, register blocking,
scale/LUT placement) **without changing per-column arithmetic order** (bit-identical; batch invariance). MSVC check too.

## Oracle / proof
`test-mxfp4-repack`, `test-mxfp4-moe-glu` under SDE; bit-identical outputs vs main n = 1..16 and PP; `test-spec-batch-invariance`, gate
`numa-spec-invariance`; uiCA/llvm-mca before/after (GCC + MSVC).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head.
