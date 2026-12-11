# 085 — Threadpool, hierarchical barrier and work-chunk counters: correctness review + stress tests

M2 · correctness · branch `task/085-threadpool-stress` · Astra lane (user request 2026-12-11)

## Why
Every op on the 4-socket box runs through our threadpool: #19's hierarchical barrier (groups = ith % nodes), chunk counters
(`ggml_threadpool_chunk_add`), #63's pinning/affinity, #66's KV-split barrier + reduce, fused ops that skip barriers (#17, #47).
A missing fence or a stale counter shows only at 32–64 threads across sockets. No stress test covers this.

## Work
1. Read the threadpool / barrier / chunk code paths and list the memory-ordering assumptions (x86 TSO, compiler barriers, atomics),
   barrier reuse across graphs, abort paths, thread-count changes between graphs.
2. Add a stress test (`tests/test-threadpool-stress.cpp`): many small graphs with varying thread counts (up to what PCAlina allows
   briefly: run with 2 threads by default, an opt-in env for more), fake NUMA groups 1/2/4, random op mixes incl. fused paths;
   results must be bit-identical to a 1-thread run. Also run it under SDE (short).
3. Fix real issues if small and clearly correct; otherwise report with a failing test.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
