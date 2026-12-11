# 032 — Routed experts row-sharded by NUMA node, node-aware MUL_MAT_ID dispatch (M2 core)

M2 · branch `task/032-expert-row-shard` · PLAN §2.1 (M2 decision 2026-12-11), builds on #18 (design B), #17 (fused gate/up),
#8 (MXFP4 R4 repack) · difficulty: very high (Opus lane).

## Decision (orchestrator, PLAN §2.1)
Execution design B (one CPU backend, `--numa replicate`, #18). Routed experts: **node i holds rows R_i of every expert**
(R_0..R_{N-1} = contiguous, R4/repack-aligned row ranges), and the threads pinned to node i compute exactly those rows for
every active expert. gate and up use the same row ranges (so #17's fused SwiGLU is node-local); `down` is split by its
output rows (n_embd), reading the full SwiGLU activation (≈ 2304 × 6 × 4 B ≈ 55 KB per DSV4.1 layer) across nodes after the
barrier that already separates the two MUL_MAT_IDs. Perfect balance by construction, ×1 RAM, no new barriers.

## Work
1. **Placement**: when `--numa replicate` (or a new `--numa shard-experts` sub-mode; justify) is active, allocate routed
   expert tensors (`*_exps.weight`, incl. #8's repacked MXFP4 R4 buffers) so row range R_i of every expert lives on node i
   (Linux: `mbind` each range, ranges padded/aligned to pages; `GGML_NUMA_FAKE_NODES` path: separate buffers per node or
   just a recorded mapping, no binding). Must coexist with the repack extra buffer type (the replica buffer of #18 is
   registered after repack; experts are currently single-copy there).
2. **Dispatch**: in `ggml_compute_forward_mul_mat_id` (and the repack/fused paths `compute_forward_mmid_glu` #17 and the SNB
   MXFP4 kernel #8), replace the dynamic per-expert chunk stealing by a static node-aligned split when sharding is on:
   threads of node i iterate over all active experts and compute rows R_i (split further among node i's threads). Keep
   chunk stealing **within** a node if useful. Same for Q8_0/Q4_K repacked experts once those land (design the hook generic).
3. **Correctness**: output must be bit-identical to the non-sharded path (each output element is computed by exactly one
   thread with the same kernel and the same summation order — prove it, or explain any difference).
4. Engram table and dense weights: unchanged (#18 replicas / single copy).
5. Cost model: add the `expert-rows` placement (×1 RAM, per-node bytes = experts/N, cross-node = SwiGLU activations) to
   `tools/costmodel.py` and show DSV4.1 d26 / GLM q4k TG t/s vs #18 alone and vs ×2 least-loaded.

## Oracle / proof
- Unit test (extend `tests/test-numa-repl.cpp` or new): with `GGML_NUMA_FAKE_NODES=2` (PCAlina, 2 threads) and 4 (QEMU on
  the Athlon, 4 fake nodes × 1–4 threads): sharded vs unsharded MUL_MAT_ID / fused gate-up / down byte-identical; a
  "poison replica" check proving node i's threads only read R_i (like #18's zeroed-replica test).
- Logits byte-identical sharding on/off on tiny `deepseek41`, `qwen3moe`, `glm-dsa` (`.dev/models/tiny/`), ubatch 1 and 128,
  under SDE and QEMU 4×4.
- Linux native build on the Athlon: `numa_maps` shows the per-range binding (single real node → `bind:0`).
- `bash scripts/gate.sh` PASS; builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), ≤ 2 threads on PCAlina.

## Done when
Row-sharded experts + node-aware dispatch behind the flag, bit-identical, cost-model table, follow-ups (planner integration,
KV placement, hot-expert caching) listed.
