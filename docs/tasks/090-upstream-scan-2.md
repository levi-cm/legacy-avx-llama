# 090 — Upstream cherry-pick scan #2 (after #41)

infra · upstream · branch `task/090-upstream-scan-2` · Astra lane (user request 2026-12-11)

## Why
#41 (task 058) scanned upstream llama.cpp up to `d317870`. Upstream keeps fixing things our target paths share (server, loader, GGUF,
CPU backend, DeepSeek/GLM graphs, MXFP4, spec decoding).

## Work
Same method as 058 (`docs/tasks/058-*.md`, `UPSTREAM.md`): fetch upstream into a scratch clone in your worktree's `tmp/` (never add it as
a push remote), list commits after `d317870`, classify by area and relevance to this fork, cherry-pick the relevant fixes (each commit
message `upstream: <sha>`), resolve conflicts against our changes, skip GPU/other-arch work. Record everything in `UPSTREAM.md`.

## Oracle / proof
Per pick: the upstream test (if any) or a reproduction of the bug before/after; gate PASS.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
