# 098 — Field kit: verify real page placement on the box against the NUMA load plan (numa_maps)

M2 · kit · branch `task/098-kit-numa-maps` · Sol lane (user request 2026-12-11)

## Why
#53/#62 plan where every weight, KV replica and Engram row range lives; #63 samples a few pages per region with `move_pages`. On the real
box the owner's report should show, per tensor class and node, how many pages actually sit where the plan put them (first-touch
surprises, THP, a refused `mbind`, memory-only nodes). Today the kit does not collect `/proc/<pid>/numa_maps` at all.

## Work
1. In the kit's serve/bench stage: after model load, read `/proc/<pid>/numa_maps` (and `numastat -p` if present), map address ranges to the
   engine's buffers (use `GGML_NUMA_TRACE` / a small debug endpoint or log line that prints each NUMA buffer's address range + planned
   node — add it, env-gated), and summarize pages per node per class vs the `--numa-plan-dry-run` plan. Put the table into the report.
2. Test on the Athlon with a 4-node QEMU guest (`qemu-system-x86_64 -cpu SandyBridge -numa ...`, see #53/#62's PR notes for the
   recipe) running a tiny model with `--numa replicate`; mismatch injection (e.g. bind one buffer elsewhere) must show up.
3. Kit tests (`kit/tests/run-tests.sh`) extended with a parser fixture.

## Oracle / proof
Guest run table matches the plan; injected mismatch reported; kit tests OK.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head.
