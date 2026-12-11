# 089 — Cut the merge gate's wall time without losing coverage

infra · gate · branch `task/089-gate-wall-time` · Astra lane (user request 2026-12-11)

## Why
`bash scripts/gate.sh` now takes 30–40 min on the loaded PCAlina (build ~4–10 min, tbo SDE subset ~5 min, graph-ref-check 3–6 min,
numa-spec-invariance, server-lan-check, linux-syntax-check ~1–2 min, 30+ test binaries mostly serial under SDE). Every merge waits on it.

## Work
1. Measure the step times from recent gate logs (`tmp/gate/*/status.tsv` in finished worktrees if present, or one fresh run).
2. Run independent oracle steps concurrently **within the machine-wide run lock** (the gate may hold up to 2 of the 4 run slots),
   e.g. tests in parallel with linux-syntax-check / graph-ref-check; keep logs per step; keep the summary format; make concurrency a
   flag with a safe default.
3. Remove redundant work (e.g. duplicate scans, rebuilding unchanged targets) without dropping any check.

## Oracle / proof
Same steps, same PASS/FAIL semantics (planted failures in two steps still FAIL the gate), before/after wall time on the same tree.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
