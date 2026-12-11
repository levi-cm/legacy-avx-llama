# 063 — CPU fusion of the MoE router chain (probs → bias → top-k → gather → normalize → scale) into one node

M2 · branch `task/063-router-topk-fusion` · builds on #17 (`ggml_cpu_try_fuse_ops`, fused MoE gate/up+GLU), #13/#20 (exact AVX1
tiny ops: sigmoid/softplus/argsort), #3 (op inventory).

## Why
`docs/research/op-inventory.md` §8.1 #2: the router is the worst latency chain of the graph: 7–8 dependent tiny nodes on
`[n_expert, n_tokens]` tensors per MoE layer, each followed by a full barrier (≈ 1.25 µs hierarchical on 4 sockets + load imbalance),
**−320 barriers/token on DSV4.1, −525 on GLM-5.3**. #40 also showed the router gap is the only idle-DRAM window before the experts.
`build_moe_ffn` (`src/llama-graph.cpp` ≈ 2430–2590): `MUL_MAT(gate_inp)` → `SIGMOID` (GLM) or `SQRT(SOFTPLUS)` (DSV4.1) → `ADD`
(`exp_probs_b`) → `ARGSORT`+view (`ggml_argsort_top_k`) → `GET_ROWS` (weights) → `SUM_ROWS` → `SCALE_BIAS` (+ `CLAMP`) → `DIV` →
`SCALE` (routed scaling). Group-limited routing (`n_expert_groups`) adds nodes for models that use it.

## Work
1. Add a CPU fusion in `ggml_cpu_try_fuse_ops` (`ggml/src/ggml-cpu/ggml-cpu.c`, same mechanism as the MoE gate/up+GLU fusion: match
   the node chain with `ggml_can_fuse_subgraph`, run one fused kernel, return the number of nodes skipped so their barriers go away).
   No new graph op unless pattern matching can't be made robust; if you add one, explain why.
2. Cover the variants DSV4.1 and GLM-5.3 build (check `src/models/deepseek41.cpp`, `glm-dsa.cpp` and the hparams: sigmoid vs
   sqrt(softplus), bias, norm with eps vs clamp, routed scaling, n_tokens 1 and PP); anything else falls back to the unfused nodes.
   Hash-routed layers (DSV4.1 first layers) are a separate path: leave them.
3. **Bit-exact** vs the unfused nodes: same per-element formulas (IEEE-exact sigmoid/softplus paths from #13/#20), same `SUM_ROWS`
   order, same tie-breaking as `ARGSORT` (stable order of equal scores!). Parallelize over tokens; at n_tokens = 1 one thread does it.
4. Switch: `GGML_CPU_DISABLE_FUSION=1` (all) and a dedicated `GGML_CPU_DISABLE_ROUTER_FUSION=1`; `use_ref` never fuses.

## Oracle / proof
- New `tests/test-router-fusion.cpp` (or test-backend-ops cases with the exact node chain): fused vs unfused bit-identical for both
  variants, n_tokens 1/2/7/64, ties in the scores, under SDE via `bash scripts/oracle-run.sh --sde -- ...`, single thread and 2 threads.
- `bash scripts/kld.sh --mode bitexact` fused vs `GGML_CPU_DISABLE_ROUTER_FUSION=1` on tiny `deepseek41`, `glm-dsa`, `qwen3moe` (q8_0
  and mxfp4-moe models from `.dev/models/tiny/`), same build.
- Nodes/barriers per token before/after (`LLAMA_OP_DUMP`), costmodel delta (`tools/costmodel.py --sync-counts`), D30: no PCAlina timing
  as a target claim.
- `bash scripts/gate.sh` PASS (add the test to the gate's TESTS list). Builds via `scripts/snb-build.sh` (lock); runs via
  `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
One fused node per router on both target models, bit-exact, barrier count drop measured by op dump, gate green.
