# 094 — Spec-decoding drafters under the NUMA load plan: DSpark (second model) and GLM MTP placement + RAM

M2 · NUMA · branch `task/094-drafter-numa` · Astra lane (user request 2026-12-11)

## Why
#53/#62 plan placement and RAM per node for **one** model. DSV4.1's DSpark drafter is a second GGUF (≈ 8 GB, MXFP4 experts + Q8_0)
loaded next to the 501 GB model; GLM's MTP layer lives inside the model. Nobody checked how the drafter is placed (replicated? which
buffers?), whether the per-node RAM check counts it, and whether invariance holds with it under `--numa replicate`.

## Work
1. Trace placement of the drafter / MTP weights and KV under `--numa replicate` (`GGML_NUMA_TRACE=1`, fake nodes) for the tiny DSpark and
   MTP models (`scripts/tiny-models/gen_spec_tiny.py`).
2. Make the load plan include the drafter (second load sees the first model's allocations; refuse before allocating if it doesn't fit;
   sensible placement: drafter dense replicated if it fits, else interleaved) and show it in `--numa-plan-dry-run`.
3. Spec decoding token-identical to non-spec with the drafter on fake NUMA nodes (extend the gate's `numa-spec-invariance` if cheap).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
