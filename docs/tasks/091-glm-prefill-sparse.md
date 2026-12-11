# 091 — GLM-DSA prefill: walk only the selected columns in the FA prefill path (like #35 does for decode)

M3 · kernel · branch `task/091-glm-prefill-sparse` · Astra lane (user request 2026-12-11)

## Why
#35 made **decode** FA walk only the sparse mask's finite columns (2048 per query at 128K instead of all cells). Prefill (n_q ≥ 17) runs
#34/#51's SNB prefill path or the per-row path; with GLM-DSA every query row has its own top-2048 set, so a kernel that scans the full
mask row per query wastes the same 32× at 128K. #56 puts GLM prefill FA at 16.6 ms of 73.5 ms per prompt token at 128K.

## Work
1. Measure (op dump / counters, tiny `glm-dsa` at long context) what the prefill FA paths do with the sparse mask today.
2. Use the `n_kv_max` hint (as #35) to build per-row column lists in the prefill path(s) too; keep ascending order → bit-identical.
3. Model the gain for GLM-5.3 @128K (`tools/costmodel.py --prefill`).

## Oracle / proof
`test-backend-ops -o FLASH_ATTN_EXT` prefill cases with sparse masks (add them), `test-fa-prefill-snb`, bit-identical logits vs main on
tiny `glm-dsa` with ubatch ≥ 17 at long context.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
