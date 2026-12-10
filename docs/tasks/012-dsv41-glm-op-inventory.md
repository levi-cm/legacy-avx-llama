# 012 — Op inventory + barrier count per token for DSV4.1 Flash and GLM-5.3 (CPU)

Wave B · branch `task/012-op-inventory` · analysis (no engine change) · feeds fusion (M2) and barrier
budgets.

## Goal
Know exactly what the CPU executes per generated token (batch 1) for `deepseek41` and `glm-dsa`:
every graph node per layer, its op, tensor types/shapes at the D26 profile (MXFP4 experts + Q8_0 rest)
and at Q4_K for GLM, whether it runs on an SNB-optimized path or a generic/fallback/scalar one, and how
many `ggml_barrier`s it causes.

## Work
1. Static read of `src/models/deepseek41.cpp`, `src/models/glm-dsa.cpp`, `src/llama-graph.cpp`,
   `src/llama-kv-cache-dsv4.cpp` and the ggml-cpu op implementations they hit. Note env flags that change
   the graph (`LLAMA_DSV41_SPARSE`, indexer types, `--ple`/lazy Engram).
2. Dynamic confirmation on tiny models (task 003's `.dev/models/tiny/` if present; else generate a
   minimal one yourself with gguf-py **only if quick**, otherwise stay static): count nodes per graph with
   `GGML_SCHED`/graph-dump facilities or a small debug env var you add behind `#ifdef`/env (keep it tiny,
   off by default). `-t 1`, `timeout`.
3. Per op: which kernel on AVX1 (file:line), F16 table-lookup use (see `docs/research/ik-llamacpp-cpu.md`
   §3.2), whether src1 is re-quantized per op (Q/K/V and up/gate re-quantize the same activation),
   bytes read per token at the target model size (use `tools/costmodel.py` numbers if task 002 is on
   `main`, else `docs/research/models.md` tables).
4. Output `docs/research/op-inventory.md`: per-layer table, per-token totals (nodes, barriers,
   re-quantizations, fallback ops), and a ranked list of **fusion candidates** with the barriers and
   bytes each one saves (PLAN §2.2: RMSNorm+matmul, fused MoE up/gate+SwiGLU, routing top-k+norm,
   attn-out reduce + MoE input reduce, shared-src1 quantization).

## Oracle / proof
Every claim has file:line; dynamic counts show the command and output. No engine behaviour change
(if you add a debug counter, prove bit-identical output on a tiny model vs main's build).

## Done when
`docs/research/op-inventory.md` in the PR with both models, totals and the ranked fusion list.
