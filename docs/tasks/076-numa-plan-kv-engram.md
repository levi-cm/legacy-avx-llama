# 076 — Land #57 (KV replicas + Engram row-split) on top of #53 (load-time NUMA plan): one consistent placement policy

M2 · branch `task/076-numa-plan-kv-engram` · Opus lane · **starts after #53 (task 067) is on main** · takes over PR #57 (task 055,
branch `task/055-kv-placement`, head bcad2a4) and makes it consistent with #53.

## Why
Two lanes changed the same decision in parallel, both under `--numa replicate` only:
- **#53 (067, merged first):** the loader runs the placement planner, checks each node's free RAM before any allocation, keeps all weights
  resident (lazy loading forced off, warning), allocates **single-copy tensors (Engram/PLE table, embeddings, head lookups) interleaved**
  (`MPOL_INTERLEAVE` scopes) and the KV cache interleaved, while reserving a full KV copy per node in its budget.
- **#57 (055):** **KV caches replicated per node** (every cache class incl. GLM DSA indexer, DSV4 SWA / compressed / indexer caches and
  compressor state; writes fan out; `GGML_NUMA_REPL_KV=0` off) and the **203 GB Engram table row-split across nodes, bound per node,
  rows fetched by a thread on the owning node** (`GGML_NUMA_ROWS=0` off); lazy mode `auto` → resident under `--numa replicate`.
  Cost model: +11 % GLM-5.3 TG at 128K (sparse), large gains on the dense fallback; Engram split is *required* (one node would need
  284.6 GB > 243 GB budget).
They conflict textually in `ggml/src/ggml-cpu/numa-repl.cpp` and semantically (interleave vs replicate/row-split; lazy policy).

## Decisions (orchestrator)
- #57's placements win where they differ: KV **replicated** per node (default ON inside `--numa replicate`, env off-switch stays),
  Engram/PLE **row-split + node-local fetch**. Other single-copy tensors keep #53's interleave unless #57 placed them explicitly.
- Under `--numa replicate` weights are resident; `--lazy-mode on` → warning + resident (one rule, from #53).
- The planner (#53) must account for exactly what the executor does: KV = one full copy per node (already reserved), Engram = its
  row range per node, everything else as #53. Dry-run output (`--numa-plan-dry-run`) shows the new classes.

## Work
1. Rebase #57 onto main (with #53), resolve `numa-repl.cpp` and loader conflicts, apply the decisions above, keep both PRs' tests
   (`test-numa-kv`, `test-numa-plan`, `scripts/numa-load-check.sh`, `test-engram-mxfp8` NUMA phase: table must be node-split now, not
   interleaved/`CPU_Mapped` — update its expectation and keep the "not replicated" check).
2. Fix #57's memory report follow-up if small (`common_memory_breakdown_print` counts replicated buffers once).
3. Update `docs/research/numa-plan.md` / the 055 doc with the final policy and the dry-run numbers for DSV4.1 d26 / GLM-5.3 q4k at 128K.

## Oracle / proof
- Logits byte-identical NUMA off vs `GGML_NUMA_FAKE_NODES=2|4 --numa replicate` on the tiny `deepseek41` / `glm-dsa` / `qwen3moe` /
  `llama` models (q8_0 KV, FA on), `GGML_NUMA_TRACE=1` showing KV replicas + Engram split; `test-numa-kv`, `test-numa-plan`,
  `test-engram-mxfp8`, `numa-load-check.sh` PASS, under SDE where they run in the gate.
- One native Linux run on the Athlon (`numa_maps`: KV copies and Engram ranges bound per node) via `.dev/ssh/athlon.sh`
  (`nice -n 19`, `~/lavx-scratch/076/`, delete when done).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
One merged placement policy (plan = execution) with KV replicas and Engram row-split under `--numa replicate`; PR #57 closed in favour of
this PR (or updated in place); gate green.
