# 097 — Kernel compute-margin audit, round 2: everything merged since #45, both compilers

analysis · kernels · branch `task/097-margin-audit-2` · Sol lane (user request 2026-12-11)

## Why
#45 (`docs/research/kernel-margins.md`) scored the kernels at its base. Since then: Q6_K R4 (#31, unscored), Q4_K PP GEMM (#58), Q8_0 PP
GEMM (#69) + 3-D (#73), indexer decode tiling (#55) + prefill tile (#50), FA decode KV split (#66). The IQ4_XS full super-block and the
MSVC half were left open. The table the next kernel tasks rank on should be current.

## Work
Same method as #45 (its §4 has the exact commands): GCC 14 `-march=sandybridge` loops on the Athlon (`~/lavx-scratch/097/`, `nice -n 19`,
delete when done) and MSVC from a current gate build (dumpbin on the project objects); uiCA `-arch SNB` + llvm-mca. Add rows for every
new kernel, finish the IQ4_XS super-block and the MSVC columns, and mark which kernels are still below 1.5× (TG) / below the plain path
(PP, protocol 6b). Update `docs/research/kernel-margins.md` (dated round-2 section) and list follow-ups per shortfall.

## Oracle / proof
Every number reproducible from the commands in the doc; no engine change (if a tiny fix is obvious, list it as a follow-up instead).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head.
