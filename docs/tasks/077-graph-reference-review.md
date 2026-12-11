# 077 — DSV4.1 and GLM-5.3 graphs vs the reference model code: semantic review, tests for every gap

Review + tests (+ small fixes) · branch `task/077-graph-reference-review` · Opus lane · covers `src/models/deepseek4.cpp`,
`src/models/deepseek41.cpp`, `src/models/glm-dsa.cpp`, `src/llama-graph.cpp` (`build_moe_ffn`, attention builders), the KV caches
(`src/llama-kv-cache-dsv4.cpp`, `src/llama-kv-cache-dsa.cpp`) and every fused CPU op this fork added to those graphs.

## Why
All our correctness proofs compare **our** paths against each other (fused vs unfused, SNB vs scalar, NUMA on vs off) on random-weight
tiny models. None checks that the graph computes what the published model computes. A semantic slip — a wrong eps, a missing scale,
the routed-scaling factor applied twice, a hash-routed layer treated as top-k, a Sinkhorn iteration count, a rope variant, an Engram
row index off by one, a sparse top-k that silently drops the window — gives fluent but degraded output on the real 501 GB model and
would only show as "the model feels worse". `docs/research/models.md` lists the reference sources (HF configs + modeling code).

## Work
1. For DSV4.1 (CSA attention + compressor + lightning indexer, mHC with Sinkhorn, Engram/PLE, hash + top-k routing with bias and
   routed scaling, MTP/DSpark heads) and GLM-5.3 (MLA + DSA indexer top-2048, MoE with shared expert, MTP layer): read the reference
   modeling code (public HF / GitHub sources, code only — **no weight downloads**, D30) and our graph side by side. Table per block:
   reference formula, our implementation (file:line), equal / differs / not implemented, and test coverage.
2. Pay special attention to what this fork changed: fused ops (#13/#20 HC_PRE/POST/COMB, #47 HC_MIX, #17 fused gate/up, #16/#50
   indexer, #35 sparse FA column walk, #34/#51 FA prefill, #28 FA decode), batch-invariance rules, KV cache layouts and the q8_0 KV
   default (D8), `--cache-reuse` refusal (#46).
3. For each difference: decide bug vs harmless (e.g. reassociation); for bugs write a failing test (tiny model or op-level against a
   small numpy-free reference in C++/Python stdlib) and fix it if small and clearly correct; otherwise report it with the test.

## Oracle / proof
- New tests under SDE via `bash scripts/oracle-run.sh --sde -- ...` (1–2 threads), wired into the gate if cheap.
- Any numerics fix: `scripts/kld-truth.sh` (real SmolLM2 for generic ops) + tiny-model bitexact where the change must not apply.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Per-block equivalence table for both models; every real difference has a test and a fix or a filed follow-up; gate green.
