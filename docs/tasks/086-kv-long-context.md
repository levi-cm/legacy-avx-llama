# 086 — Long-context KV cache paths (DSV4 compressed / SWA / indexer caches, DSA cache, q8_0 KV): edge-case tests

M2 · correctness · branch `task/086-kv-long-context` · Astra lane (user request 2026-12-11)

## Why
The target serves 128K–256K contexts. Our tests mostly run ≤ 4K. Boundaries that only appear late (SWA ring wrap, compressed-row
groups at `j·ratio`, compressor state across ubatch splits, checkpoint/restore, `seq_rm`/`seq_cp` with multiple sequences, #62's KV
replicas, #66's 512-row chunk grid, #35's 65 536-entry column list cap) are untested.

## Work
1. List the long-context invariants per cache class (DSV4.1: window, compressed, indexer, compressor state; GLM-DSA: MLA + indexer;
   plain q8_0 KV) with file:line.
2. Tests on tiny models at long contexts (16K–64K positions, 1–2 threads, tiny models are fast): ubatch-split vs single-batch
   equality, checkpoint/restore equality, multi-sequence isolation, NUMA KV replicas equality (fake nodes), positions across every
   boundary above. Compare against a reference run with different ubatch / no NUMA / f32 KV where bit-identity is expected, or with
   `kld-truth.sh`-style tolerance where it is not.
3. Fix small clear bugs; report others with failing tests.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
