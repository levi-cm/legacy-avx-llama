# 018 — Reuse the packed activation across matmuls that share src1 (bit-exact)

Wave B · branch `task/018-src1-pack-reuse` · from `docs/research/op-inventory.md` §5 ("same activation
packed N times") and §7.

## Why
Every `MUL_MAT`/`MUL_MAT_ID` whose src1 type ≠ `vec_dot_type` re-quantizes src1 into `params->wdata`
(`ggml/src/ggml-cpu/ggml-cpu.c` ~:1419-1473, MUL_MAT_ID ~:1758-1820) and then hits a `ggml_barrier`.
Per token ≈ 588 packs on DSV4.1 (≈ 14.7/layer) and ≈ 1 062 on GLM-5.3, many of them of the **same**
tensor: Q/K/V (or q_a / wkv), up/gate, shared-expert up/gate, router + experts. Each pack is a pass over
the activation plus one cross-socket barrier on the target (§7: ≈ 1.25–10 µs each).

## Work
1. Map which consecutive (or near) matmul nodes share the same src1 tensor *and* the same
   `vec_dot_type` (and the same row layout) for `deepseek41` and `glm-dsa`; use `LLAMA_OP_DUMP`
   (merged in #3) on the tiny models in `.dev/models/tiny/`.
2. Implement reuse in the CPU backend, smallest safe design, e.g.: the graph-compute loop remembers
   `(src1 pointer, src1 data version/node index, vec_dot_type, ne, nb)` of the last pack and where it lives;
   a later matmul with an identical key skips the pack **and its barrier**. The packed data must survive
   until the reusing node (wdata is shared scratch: either reserve a dedicated region in the cplan work
   size, or only reuse when no node in between wrote wdata). Invalidate on any doubt (different src1, src1
   written by an intermediate node, different type/shape, `use_ref`).
3. Work-size planning (`ggml_graph_plan`) must account for any extra buffer. No change when `use_ref` is set.
4. Bit-exact by construction (identical packed bytes); prove it.

## Oracle / proof
- `test-backend-ops -b CPU -o MUL_MAT` and `-o MUL_MAT_ID` filtered subsets under SDE via
  `bash scripts/oracle-run.sh --sde -- ...` (single worker); add a test-backend-ops case (or a small
  unit test) with two matmuls sharing src1 in one graph, including a node in between that overwrites wdata.
- Bit-identical logits / greedy output on tiny `deepseek41`, `glm-dsa`, `qwen3moe`, `llama` models vs
  main's build (`llama-perplexity` output files byte-equal, `-t 2` so barriers/threads are exercised).
- Count packs and pack-barriers per token before/after (debug counter behind env, off by default) and
  translate the saved barriers into token time on the target with `docs/research/op-inventory.md` §7.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.

## Done when
Reuse implemented, bit-exact proven, packs/barriers per token before/after in the PR.
